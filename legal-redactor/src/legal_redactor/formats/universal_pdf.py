"""Universal PDF text extraction & direct in-place replacement.

Supports:
1. Pure vector-text PDFs (delegates to font-matched pdf_io.redact_pdf)
2. Pure scanned image PDFs (RapidOCR box clustering -> cross-line matching -> pixel erase -> fitted replacement)
3. Mixed PDFs (vector pages + scanned pages)
4. Double-layer sandwich PDFs (erases both hidden text layer and raster image pixels)
5. Red/oval/square seal & stamp detection + pixel redaction across all PDF types
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf as fitz

from ..entities import apply_mapping_to_text, find_mapping_spans
from ..image_scan import detect_seals
from ..ocr_engine import collapse_cjk_spaces, ocr_image_rapidocr
from . import FIELD_BOUNDARY, pdf_io


@dataclass
class OCRSubBox:
    start: int
    end: int
    rect: fitz.Rect
    text: str


@dataclass
class OCRLineBox:
    rect: fitz.Rect
    text: str
    sub_boxes: list[OCRSubBox] = field(default_factory=list)


def _char_weight(ch: str) -> float:
    if ch in ",.;:'\"!|iIl1 ":
        return 0.34
    if ord(ch) < 128:
        return 0.56
    return 1.0


def _sub_rect_for_span(line: OCRLineBox, start: int, end: int) -> fitz.Rect:
    """Compute tight bounding rect for character slice [start, end) within a clustered OCRLineBox."""
    if not line.sub_boxes:
        return _slice_rect(line.rect, line.text, start, end)

    parts: list[fitz.Rect] = []
    for sb in line.sub_boxes:
        ov_s = max(start, sb.start)
        ov_e = min(end, sb.end)
        if ov_s < ov_e:
            local_s = ov_s - sb.start
            local_e = ov_e - sb.start
            parts.append(_slice_rect(sb.rect, sb.text, local_s, local_e))
    if not parts:
        return _slice_rect(line.rect, line.text, start, end)
    merged = fitz.Rect(parts[0])
    for r in parts[1:]:
        merged |= r
    return merged


def _slice_rect(rect: fitz.Rect, text: str, start: int, end: int) -> fitz.Rect:
    if not text or (start <= 0 and end >= len(text)):
        return fitz.Rect(rect.x0 - 0.2, rect.y0 + 0.2, rect.x1 + 0.2, max(rect.y0 + 1.0, rect.y1 - 0.2))
    weights = [_char_weight(c) for c in text]
    total_w = sum(weights) or 1.0
    left_ratio = sum(weights[:max(0, start)]) / total_w
    right_ratio = sum(weights[:min(len(text), end)]) / total_w
    w = rect.width
    x0 = rect.x0 + w * left_ratio - 0.2
    x1 = rect.x0 + w * right_ratio + 0.2
    y0 = rect.y0 + 0.2
    y1 = max(y0 + 1.0, rect.y1 - 0.2)
    return fitz.Rect(x0, y0, x1, y1)


def _sample_paper_bg_rgb(pix: fitz.Pixmap, rect: fitz.Rect, page_rect: fitz.Rect) -> tuple[float, float, float]:
    """Sample ring pixels around rect and take 75th percentile per channel to match scan paper color."""
    if pix.width <= 0 or pix.height <= 0 or page_rect.width <= 0 or page_rect.height <= 0:
        return (1.0, 1.0, 1.0)
    sx = pix.width / page_rect.width
    sy = pix.height / page_rect.height
    px0 = max(0, int((rect.x0 - page_rect.x0) * sx) - 3)
    py0 = max(0, int((rect.y0 - page_rect.y0) * sy) - 3)
    px1 = min(pix.width - 1, int((rect.x1 - page_rect.x0) * sx) + 3)
    py1 = min(pix.height - 1, int((rect.y1 - page_rect.y0) * sy) + 3)

    rs: list[int] = []
    gs: list[int] = []
    bs: list[int] = []
    n = pix.n
    samples = pix.samples

    def add_px(x: int, y: int) -> None:
        idx = (y * pix.width + x) * n
        if idx + 2 < len(samples):
            rs.append(samples[idx])
            gs.append(samples[idx + 1])
            bs.append(samples[idx + 2])

    for x in range(px0, px1 + 1, max(1, (px1 - px0) // 24 or 1)):
        add_px(x, py0)
        add_px(x, py1)
    for y in range(py0, py1 + 1, max(1, (py1 - py0) // 12 or 1)):
        add_px(px0, y)
        add_px(px1, y)

    if not rs:
        return (1.0, 1.0, 1.0)
    rs.sort()
    gs.sort()
    bs.sort()
    k = min(len(rs) - 1, int(len(rs) * 0.75))
    return (rs[k] / 255.0, gs[k] / 255.0, bs[k] / 255.0)


def _page_needs_ocr(page: fitz.Page) -> tuple[bool, str]:
    txt = page.get_text("text")
    if len(txt.strip()) < 15:
        return True, txt
    page_area = max(page.rect.get_area(), 1.0)
    for img in page.get_image_info():
        bbox = fitz.Rect(img["bbox"]) & page.rect
        if not bbox.is_empty and (bbox.get_area() / page_area) >= 0.65:
            return True, txt
    return False, txt


def _cluster_ocr_lines(raw_boxes: list[tuple[fitz.Rect, str]]) -> list[OCRLineBox]:
    """Group horizontally aligned OCR fragments into logical lines with exact sub-box char offsets."""
    if not raw_boxes:
        return []

    # Sort top-to-bottom first
    sorted_boxes = sorted(raw_boxes, key=lambda item: (item[0].y0 + item[0].y1) / 2.0)
    rows: list[list[tuple[fitz.Rect, str]]] = []

    for rect, text in sorted_boxes:
        y_mid = (rect.y0 + rect.y1) / 2.0
        h = max(rect.height, 4.0)
        placed = False
        for row in reversed(rows[-6:]):
            ref_rect = row[0][0]
            ref_mid = sum((r.y0 + r.y1) / 2.0 for r, _ in row) / len(row)
            ref_h = max(ref_rect.height, h)
            if abs(y_mid - ref_mid) <= ref_h * 0.55:
                row.append((rect, text))
                placed = True
                break
        if not placed:
            rows.append([(rect, text)])

    clustered: list[OCRLineBox] = []
    for row in rows:
        row.sort(key=lambda item: item[0].x0)
        line_text_parts: list[str] = []
        sub_boxes: list[OCRSubBox] = []
        cursor = 0
        union_rect = fitz.Rect(row[0][0])

        for idx, (rect, txt) in enumerate(row):
            union_rect |= rect
            if idx > 0:
                prev_rect, prev_txt = row[idx - 1]
                gap = rect.x0 - prev_rect.x1
                avg_char_w = max(4.0, prev_rect.width / max(1, len(prev_txt)))
                # Add a space when fragments are separated (e.g. table columns) unless both sides are CJK adjacent
                if gap > avg_char_w * 0.85:
                    line_text_parts.append(" ")
                    cursor += 1
            start = cursor
            end = start + len(txt)
            line_text_parts.append(txt)
            sub_boxes.append(OCRSubBox(start=start, end=end, rect=rect, text=txt))
            cursor = end

        clustered.append(OCRLineBox(rect=union_rect, text="".join(line_text_parts), sub_boxes=sub_boxes))

    return clustered


def ocr_pdf_page_boxes(page: fitz.Page, dpi: int = 220) -> list[OCRLineBox]:
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    sx = page.rect.width / max(pix.width, 1)
    sy = page.rect.height / max(pix.height, 1)
    png_bytes = pix.tobytes("png")

    # Apply mild contrast enhancement for low-contrast scans when OpenCV is available
    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # Only enhance if contrast is noticeably low (std < 48)
            if float(gray.std()) < 48.0:
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(gray)
                ok, buf = cv2.imencode(".png", enhanced)
                if ok:
                    png_bytes = bytes(buf)
    except Exception:
        pass

    raw_items = ocr_image_rapidocr(png_bytes)
    raw_boxes: list[tuple[fitz.Rect, str]] = []
    for item in raw_items:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        pts, raw_txt = item[0], str(item[1] or "").strip()
        if not raw_txt or not pts:
            continue
        clean_txt = collapse_cjk_spaces(raw_txt)
        xs = [float(p[0]) * sx + page.rect.x0 for p in pts]
        ys = [float(p[1]) * sy + page.rect.y0 for p in pts]
        rect = fitz.Rect(min(xs), min(ys), max(xs), max(ys))
        if not rect.is_empty:
            raw_boxes.append((rect, clean_txt))

    return _cluster_ocr_lines(raw_boxes)


def extract_universal_pdf(
    path: Path, *, flatten_form: bool = False
) -> tuple[str, dict[int, list[OCRLineBox]]]:
    """Extract text from ANY PDF (vector, scanned, mixed, or sandwich), returning (full_text, ocr_page_boxes)."""
    page_texts: list[str] = []
    widget_values: list[str] = []
    ocr_cache: dict[int, list[OCRLineBox]] = {}

    with fitz.open(str(path)) as doc:
        if flatten_form:
            pdf_io._flatten_pdf_form(doc, widget_values=widget_values)
        for page in doc:
            needs_ocr, vec_txt = _page_needs_ocr(page)
            if needs_ocr:
                boxes = ocr_pdf_page_boxes(page)
                ocr_cache[page.number] = boxes
                ocr_txt = "\n".join(b.text for b in boxes)
                if vec_txt.strip() and ocr_txt.strip():
                    # Merge both so entities present in either hidden text layer or raster scan are caught
                    page_texts.append(ocr_txt + "\n" + vec_txt)
                else:
                    page_texts.append(ocr_txt if ocr_txt.strip() else vec_txt)
            else:
                page_texts.append(vec_txt)

    joined = "\n".join(page_texts)
    return FIELD_BOUNDARY.join([joined, *widget_values]) if widget_values else joined, ocr_cache


def save_ocr_cache(cache_path: Path, full_text: str, ocr_cache: dict[int, list[OCRLineBox]]) -> None:
    payload = {
        "full_text": full_text,
        "pages": {
            str(pno): [
                {
                    "rect": [b.rect.x0, b.rect.y0, b.rect.x1, b.rect.y1],
                    "text": b.text,
                    "sub_boxes": [
                        {
                            "start": sb.start,
                            "end": sb.end,
                            "rect": [sb.rect.x0, sb.rect.y0, sb.rect.x1, sb.rect.y1],
                            "text": sb.text,
                        }
                        for sb in b.sub_boxes
                    ],
                }
                for b in boxes
            ]
            for pno, boxes in ocr_cache.items()
        },
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_ocr_cache(cache_path: Path) -> tuple[str, dict[int, list[OCRLineBox]]] | None:
    if not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        full_text = str(data.get("full_text") or "")
        ocr_cache: dict[int, list[OCRLineBox]] = {}
        for pno_str, raw_boxes in (data.get("pages") or {}).items():
            boxes: list[OCRLineBox] = []
            for rb in raw_boxes:
                sbs = [
                    OCRSubBox(
                        start=int(sb["start"]),
                        end=int(sb["end"]),
                        rect=fitz.Rect(sb["rect"]),
                        text=str(sb["text"]),
                    )
                    for sb in rb.get("sub_boxes", [])
                ]
                boxes.append(OCRLineBox(rect=fitz.Rect(rb["rect"]), text=str(rb["text"]), sub_boxes=sbs))
            ocr_cache[int(pno_str)] = boxes
        return full_text, ocr_cache
    except Exception:
        return None


def _try_erase_seal_xobjects(page: fitz.Page) -> int:
    """In vector PDFs, if a seal is an independent small/medium raster image XObject, blank it without hurting underlying text."""
    doc = page.parent
    if doc is None:
        return 0
    page_area = max(page.rect.get_area(), 1.0)
    erased = 0
    for info in page.get_images(full=True):
        xref = info[0]
        rects = page.get_image_rects(xref)
        if not rects:
            continue
        # Skip full-page background scans
        if any((r & page.rect).get_area() / page_area >= 0.45 for r in rects):
            continue
        try:
            img_dict = doc.extract_image(xref)
            img_bytes = img_dict.get("image")
            if not img_bytes:
                continue
            seals = detect_seals(img_bytes)
            if seals:
                # Replace the seal image with a tiny transparent/white 1x1 PNG so underlying vector text remains intact
                pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 2, 2), 1)
                pix.clear_with(255)
                page.replace_image(xref, pixmap=pix)
                erased += len(seals)
        except Exception:
            continue
    return erased


def _erase_red_pixels_only(pix: fitz.Pixmap, rect: fitz.Rect, page_rect: fitz.Rect) -> bytes | None:
    """Erase ONLY red seal pixels inside `rect`, preserving black/dark body text underneath."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return None
    if pix.width <= 0 or pix.height <= 0 or page_rect.width <= 0 or page_rect.height <= 0:
        return None

    sx = pix.width / page_rect.width
    sy = pix.height / page_rect.height
    x0 = max(0, int((rect.x0 - page_rect.x0) * sx))
    y0 = max(0, int((rect.y0 - page_rect.y0) * sy))
    x1 = min(pix.width, int((rect.x1 - page_rect.x0) * sx))
    y1 = min(pix.height, int((rect.y1 - page_rect.y0) * sy))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return None

    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    roi_rgb = arr[y0:y1, x0:x1, :3].copy()
    roi_bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    red_mask = cv2.inRange(hsv, (0, 45, 40), (16, 255, 255)) | cv2.inRange(
        hsv, (156, 45, 40), (180, 255, 255)
    )
    if int(red_mask.sum()) == 0:
        return None
    # Dilate slightly (1px) to remove anti-aliased pink halo while keeping black text intact
    red_mask = cv2.dilate(red_mask, np.ones((3, 3), np.uint8), iterations=1)

    bg_rgb = _sample_paper_bg_rgb(pix, rect, page_rect)
    bg_bgr = (int(bg_rgb[2] * 255), int(bg_rgb[1] * 255), int(bg_rgb[0] * 255))
    roi_bgr[red_mask > 0] = bg_bgr
    ok, buf = cv2.imencode(".png", roi_bgr)
    return bytes(buf) if ok else None


def _apply_seal_redactions(
    doc: fitz.Document,
    seal_hits_out: list[dict[str, Any]] | None = None,
    *,
    prefer_xobject: bool = False,
) -> int:
    """Detect and erase ONLY red seal pixels across all PDF pages without obscuring underlying text."""
    total_seals = 0
    for page in doc:
        if prefer_xobject:
            xobj_cnt = _try_erase_seal_xobjects(page)
            if xobj_cnt > 0:
                total_seals += xobj_cnt
                if seal_hits_out is not None:
                    seal_hits_out.append({
                        "page": page.number + 1,
                        "shape": "xobject",
                        "rect": [0.0, 0.0, 0.0, 0.0],
                    })
                continue

        pix = page.get_pixmap(dpi=180, alpha=False)
        seals = detect_seals(pix.tobytes("png"))
        if not seals:
            continue
        pr = page.rect
        for s in seals:
            nx0, ny0, nx1, ny1 = s["rect"]
            rect = fitz.Rect(
                pr.x0 + nx0 * pr.width,
                pr.y0 + ny0 * pr.height,
                pr.x0 + nx1 * pr.width,
                pr.y0 + ny1 * pr.height,
            )
            if rect.is_empty:
                continue
            clean_png = _erase_red_pixels_only(pix, rect, pr)
            if clean_png:
                page.insert_image(rect, stream=clean_png, keep_proportion=False)
                total_seals += 1
                if seal_hits_out is not None:
                    seal_hits_out.append({
                        "page": page.number + 1,
                        "shape": s.get("shape", "stamp"),
                        "rect": [round(v, 1) for v in rect],
                    })
    return total_seals


def _apply_manual_boxes(doc: fitz.Document, manual_boxes: list[dict[str, Any]]) -> int:
    """Apply user-drawn manual black/whiteout boxes: [{'page': 1, 'rect': [nx0, ny0, nx1, ny1]}]."""
    if not manual_boxes:
        return 0
    by_page: dict[int, list[list[float]]] = {}
    for item in manual_boxes:
        try:
            pno = int(item.get("page", 0)) - 1
            r = item.get("rect")
            if pno >= 0 and isinstance(r, (list, tuple)) and len(r) == 4:
                by_page.setdefault(pno, []).append([float(v) for v in r])
        except Exception:
            continue

    applied = 0
    for pno, rects in by_page.items():
        if pno < 0 or pno >= len(doc):
            continue
        page = doc[pno]
        pr = page.rect
        for nx0, ny0, nx1, ny1 in rects:
            x0 = pr.x0 + min(nx0, nx1) * pr.width
            y0 = pr.y0 + min(ny0, ny1) * pr.height
            x1 = pr.x0 + max(nx0, nx1) * pr.width
            y1 = pr.y0 + max(ny0, ny1) * pr.height
            rect = fitz.Rect(x0, y0, x1, y1) & pr
            if not rect.is_empty:
                page.add_redact_annot(rect, text="", fill=(0.12, 0.14, 0.18))
                applied += 1
        if applied:
            page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS)
    return applied


def redact_universal_pdf(
    input_path: Path,
    output_path: Path,
    mapping: list[tuple[str, str]],
    *,
    ocr_cache: dict[int, list[OCRLineBox]] | None = None,
    warnings: list[str] | None = None,
    preserve_hyperlinks: bool = False,
    preserve_bookmarks: bool = False,
    ocr_images: str = "auto",
    image_categories: set[str] | None = None,
    mode: str = "ai",
    capture_hidden_phones: pdf_io.PDFHiddenPhones | None = None,
    redact_seals: bool = False,
    seal_hits_out: list[dict[str, Any]] | None = None,
    manual_boxes: list[dict[str, Any]] | None = None,
) -> str:
    """Directly erase and replace text on ALL pages of a PDF regardless of text layer presence, plus optional seal redaction."""
    ordered_mapping = sorted(
        ((o, r) for o, r in mapping if o and o != r), key=lambda p: len(p[0]), reverse=True
    )

    if ocr_cache is None:
        _, ocr_cache = extract_universal_pdf(input_path, flatten_form=(mode == "production"))

    # Pure vector PDF fast path
    if not ocr_cache:
        out_txt = pdf_io.redact_pdf(
            input_path,
            output_path,
            mapping,
            warnings=warnings,
            preserve_hyperlinks=preserve_hyperlinks,
            preserve_bookmarks=preserve_bookmarks,
            ocr_images=ocr_images,
            image_categories=image_categories,
            mode=mode,
            capture_hidden_phones=capture_hidden_phones,
            fit_replacements=True,
        )
        if redact_seals or manual_boxes:
            doc = fitz.open(str(output_path))
            try:
                changed = False
                if redact_seals and _apply_seal_redactions(doc, seal_hits_out, prefer_xobject=True) > 0:
                    changed = True
                if manual_boxes and _apply_manual_boxes(doc, manual_boxes) > 0:
                    changed = True
                if changed:
                    tmp_out = output_path.with_name(output_path.stem + ".__seal_tmp__.pdf")
                    doc.save(str(tmp_out), deflate=True, garbage=3)
                    doc.close()
                    tmp_out.replace(output_path)
                    out_txt = pdf_io.extract_text(output_path)
            finally:
                if not doc.is_closed:
                    doc.close()
        return out_txt

    # Mixed / Sandwich / Pure Scan PDF path:
    doc_check = fitz.open(str(input_path))
    has_any_vector = any(p.get_text("text").strip() for p in doc_check)
    doc_check.close()

    working_input = input_path
    tmp_vec_out: Path | None = None
    if has_any_vector:
        tmp_vec_out = output_path.with_name(output_path.stem + ".__vec_tmp__.pdf")
        pdf_io.redact_pdf(
            input_path,
            tmp_vec_out,
            mapping,
            warnings=warnings,
            preserve_hyperlinks=preserve_hyperlinks,
            preserve_bookmarks=preserve_bookmarks,
            ocr_images="off",
            image_categories=image_categories,
            mode=mode,
            capture_hidden_phones=capture_hidden_phones,
            fit_replacements=True,
        )
        working_input = tmp_vec_out

    out_texts: list[str] = []
    doc = fitz.open(str(working_input))
    try:
        for page in doc:
            if page.number not in ocr_cache:
                out_texts.append(page.get_text("text"))
                continue

            boxes = ocr_cache[page.number]
            if not boxes:
                out_texts.append("")
                continue

            # Build full-page logical text with line offsets so cross-line entities match!
            line_offsets: list[tuple[int, int, OCRLineBox]] = []
            parts: list[str] = []
            pos = 0
            for idx, box in enumerate(boxes):
                if idx > 0:
                    parts.append("\n")
                    pos += 1
                start = pos
                end = start + len(box.text)
                parts.append(box.text)
                line_offsets.append((start, end, box))
                pos = end
            page_text = "".join(parts)

            pix = page.get_pixmap(dpi=150, alpha=False)
            pending_inserts: list[tuple[fitz.Rect, str, float]] = []
            spans = find_mapping_spans(page_text, ordered_mapping)

            for g_start, g_end, rep in spans:
                first_piece = True
                for l_start, l_end, box in line_offsets:
                    ov_s = max(g_start, l_start)
                    ov_e = min(g_end, l_end)
                    if ov_s >= ov_e:
                        continue
                    local_s = ov_s - l_start
                    local_e = ov_e - l_start
                    sub_rect = _sub_rect_for_span(box, local_s, local_e)
                    bg_rgb = _sample_paper_bg_rgb(pix, sub_rect, page.rect)
                    page.add_redact_annot(sub_rect, text="", fill=bg_rgb)
                    if first_piece:
                        est_size = max(7.5, min(16.0, box.rect.height * 0.84))
                        pending_inserts.append((sub_rect, rep, est_size))
                        first_piece = False

            if pending_inserts:
                page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS)
                occupied: list[fitz.Rect] = []
                for sub_rect, rep, est_size in pending_inserts:
                    pdf_io._insert_fitted_text(
                        page,
                        sub_rect,
                        rep,
                        occupied,
                        baseline=None,
                        target_size=est_size,
                        orig_font="Songti",
                        orig_flags=4,
                        orig_color=0x1E1E1E,
                    )

            out_texts.append(apply_mapping_to_text(page_text, ordered_mapping))

        if redact_seals:
            _apply_seal_redactions(doc, seal_hits_out)
        if manual_boxes:
            _apply_manual_boxes(doc, manual_boxes)

        if not has_any_vector:
            meta = {k: "" for k in (doc.metadata or {})}
            doc.set_metadata(meta)
            pdf_io._clear_pdf_extras(doc, warnings, preserve_bookmarks=preserve_bookmarks)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(output_path), deflate=True, garbage=3)
    finally:
        doc.close()
        if tmp_vec_out and tmp_vec_out.exists():
            tmp_vec_out.unlink(missing_ok=True)

    return "\n".join(out_texts)
