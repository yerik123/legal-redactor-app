"""Automatic PDF page orientation detection and upright normalization.

Handles both:
1. Vector PDF pages (metadata /Rotate or rotated text stream directions via PyMuPDF line['dir'])
2. Scanned/image PDF pages (fast 110 DPI RapidOCR with use_cls=False horizontal-box scoring across 0/90/180/270 deg)
"""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz

from . import universal_pdf

_OCR_NOCLS = None


def _get_ocr_nocls():
    global _OCR_NOCLS
    if _OCR_NOCLS is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_NOCLS = RapidOCR(use_cls=False)
    return _OCR_NOCLS


def _vector_fix_angle(page: fitz.Page) -> int:
    """Return clockwise degrees (0, 90, 180, 270) needed to make a vector page's text horizontal left-to-right."""
    # Evaluate visual direction after baking any existing /Rotate into content stream
    rot = page.rotation % 360
    d = page.get_text("dict")
    counts = {0: 0, 90: 0, 180: 0, 270: 0}
    for blk in d.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", []):
            txt = "".join(sp.get("text", "") for sp in line.get("spans", [])).strip()
            if not txt:
                continue
            dx, dy = line.get("dir", (1.0, 0.0))
            # Determine unrotated text angle (0=right, 90=down, 180=left, 270=up)
            if abs(dx) >= abs(dy):
                raw_ang = 0 if dx >= 0 else 180
            else:
                raw_ang = 90 if dy >= 0 else 270
            # Visual angle after page.rotation clockwise
            vis_ang = (raw_ang + rot) % 360
            # Clockwise fix needed so visual angle becomes 0
            fix = (360 - vis_ang) % 360
            counts[fix] += len(txt)
    total = sum(counts.values())
    if total < 4:
        return 0
    best_fix = max(counts, key=counts.get)
    # Only rotate if dominant orientation is clearly non-zero (> 60% of chars)
    if best_fix != 0 and counts[best_fix] >= total * 0.6:
        return best_fix
    return 0


def _score_horizontal_ocr(bgr_img) -> tuple[float, float]:
    """Return (horiz_score, vert_score) using RapidOCR(use_cls=False)."""
    ocr = _get_ocr_nocls()
    res, _ = ocr(bgr_img)
    h_score = 0.0
    v_score = 0.0
    for box, txt, conf in (res or []):
        t = (txt or "").strip()
        if not t:
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        sc = len(t) * float(conf)
        if w >= h * 0.9:
            h_score += sc
        else:
            v_score += sc
    return h_score, v_score


def _scanned_fix_angle(page: fitz.Page) -> int:
    """Detect clockwise rotation (0, 90, 180, 270) needed to make a scanned page upright."""
    import cv2
    import numpy as np

    pix = page.get_pixmap(dpi=110, alpha=False)
    if pix.width < 30 or pix.height < 30:
        return 0
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    img0 = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    h0, v0 = _score_horizontal_ocr(img0)
    # Fast path: already clearly upright horizontal text
    if h0 >= 8.0 and v0 <= h0 * 0.45:
        return 0

    scores = {0: h0}
    for fix_deg, rot_code in (
        (90, cv2.ROTATE_90_CLOCKWISE),
        (180, cv2.ROTATE_180),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
    ):
        rot_img = cv2.rotate(img0, rot_code)
        h_s, _ = _score_horizontal_ocr(rot_img)
        scores[fix_deg] = h_s

    best = max(scores, key=scores.get)
    # Require a meaningful improvement over 0° to avoid rotating blank/figure-only pages
    if best != 0 and scores[best] >= max(6.0, h0 * 1.5 + 3.0):
        return best
    return 0


def normalize_pdf_orientation(src_pdf: Path, dst_pdf: Path) -> tuple[Path, dict[int, int]]:
    """Detect and fix rotated pages in a PDF.

    Returns (effective_pdf_path, rotated_pages_map) where rotated_pages_map maps
    1-based page number -> clockwise degrees rotated. If no page needed changes,
    returns (src_pdf, {}).
    """
    src_pdf = Path(src_pdf)
    dst_pdf = Path(dst_pdf)
    rotated_pages: dict[int, int] = {}
    any_changed = False

    with fitz.open(str(src_pdf)) as doc:
        for idx, page in enumerate(doc):
            orig_rot = page.rotation % 360
            needs_ocr, _ = universal_pdf._page_needs_ocr(page)
            if needs_ocr:
                fix = _scanned_fix_angle(page)
            else:
                fix = _vector_fix_angle(page)

            if fix != 0:
                page.set_rotation((orig_rot + fix) % 360)
                page.remove_rotation()
                rotated_pages[idx + 1] = fix
                any_changed = True
            elif orig_rot != 0:
                # Bake existing /Rotate metadata into content stream so downstream tools see rotation=0
                page.remove_rotation()
                any_changed = True

        if any_changed:
            dst_pdf.parent.mkdir(parents=True, exist_ok=True)
            doc.save(str(dst_pdf), deflate=True, garbage=2)
            return dst_pdf, rotated_pages

    return src_pdf, {}
