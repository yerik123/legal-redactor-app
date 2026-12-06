"""Optional OCR of embedded images + red-seal region drafts.

Everything here degrades gracefully:
- no Tesseract  -> ``ocr_available()`` is False, callers emit a warning instead;
- no OpenCV     -> ``seal_detection_available()`` is False, ``detect_seals`` returns [].

Image hits reuse the scanned-PDF path (Tesseract TSV word boxes + structural
patterns), so the same categories/checksums apply.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".webp"}
MIN_IMAGE_SIDE = 40  # skip icons/bullets


def ocr_available() -> bool:
    try:
        from .ocr_engine import rapidocr_available, tesseract_available

        return rapidocr_available() or tesseract_available()
    except Exception:
        return False


def seal_detection_available() -> bool:
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401

        return True
    except Exception:
        return False


@dataclass
class ImageHit:
    category: str
    text: str
    box: tuple[float, float, float, float]  # pixel coords in the image

    def to_dict(self) -> dict[str, Any]:
        return {"category": self.category, "text": self.text, "box": list(self.box)}


def _png_bytes(data: bytes) -> tuple[bytes, int, int] | None:
    """Normalise any raster to PNG via PyMuPDF; None when undecodable/tiny."""
    import pymupdf as fitz

    try:
        pix = fitz.Pixmap(data)
    except Exception:
        return None
    if pix.width < MIN_IMAGE_SIDE or pix.height < MIN_IMAGE_SIDE:
        return None
    if pix.alpha or (pix.colorspace and pix.colorspace.n not in (1, 3)):
        pix = fitz.Pixmap(fitz.csRGB, pix)
        if pix.alpha:
            pix = fitz.Pixmap(pix, 0)
    return pix.tobytes("png"), pix.width, pix.height


def ocr_image_hits(
    data: bytes,
    *,
    categories: Iterable[str],
    extra_terms: Iterable[str] = (),
    lang: str = "chi_sim+eng",
    psm: int = 6,
) -> tuple[list[ImageHit], int, int, str]:
    """OCR one raster image. Returns (hits, width, height, ocr_text)."""
    from .ocr_engine import collapse_cjk_spaces, find_tessdata, find_tesseract, rapidocr_available
    from .scan_pdf import _collect_boxes, _ocr_words, _ocr_words_rapidocr

    norm = _png_bytes(data)
    if norm is None:
        return [], 0, 0, ""
    png, w, h = norm
    cats = set(categories)
    if rapidocr_available():
        words = _ocr_words_rapidocr(png)
    else:
        with tempfile.TemporaryDirectory(prefix="lr-img-") as td:
            img = Path(td) / "img.png"
            img.write_bytes(png)
            words = _ocr_words(
                img, tesseract=find_tesseract(), tessdata=find_tessdata(), lang=lang, psm=psm
            )
    hits = [ImageHit(c, t, (x0, y0, x1, y1)) for x0, y0, x1, y1, c, t in _collect_boxes(words, cats)]
    terms = [t for t in extra_terms if t and len(t) >= 2]
    if terms:
        for word in words:
            wt = collapse_cjk_spaces(word["text"])
            for term in terms:
                if term in wt or (len(wt) >= 2 and wt in term and len(wt) >= len(term) // 2):
                    hits.append(
                        ImageHit(
                            "entity",
                            term,
                            (
                                word["left"] - 3,
                                word["top"] - 3,
                                word["left"] + word["width"] + 3,
                                word["top"] + word["height"] + 3,
                            ),
                        )
                    )
                    break
    text = collapse_cjk_spaces(" ".join(wd["text"] for wd in words))
    return hits, w, h, text


def detect_seals(
    data: bytes,
    *,
    min_radius_frac: float = 0.025,
    max_radius_frac: float = 0.28,
) -> list[dict[str, Any]]:
    """Find red seals/stamps (round company seals, oval finance seals, square personal chops) via OpenCV.

    Returns normalised rect drafts: ``{"rect": [x0,y0,x1,y1] (0..1), "radius_px": r, "red_ratio": f, "shape": str}``.
    """
    if not seal_detection_available():
        return []
    import cv2
    import numpy as np

    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return []
    h, w = img.shape[:2]
    if h < 40 or w < 40:
        return []

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # 兼容浅红、正红、暗红及偏橙红印泥（扫描件常偏橙或偏暗）
    mask = cv2.inRange(hsv, (0, 50, 45), (15, 255, 255)) | cv2.inRange(
        hsv, (158, 50, 45), (180, 255, 255)
    )
    if int(mask.sum()) == 0:
        return []

    side = min(w, h)
    # 先用较小闭运算连接被签字/文字打断的印章边缘，同时不把远处的红头标题粘连进来
    k_close = max(5, int(side * 0.008) | 1)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))

    candidates: list[tuple[int, int, int, int, float, str]] = []

    # 1) 轮廓连通域检测（覆盖圆形章、椭圆形财务章、方形法人章/私章及被签字遮挡的公章）
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_box = max(18, int(side * 0.025))
    max_box = int(side * 0.42)
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < min_box or bh < min_box or bw > max_box or bh > max_box:
            continue
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if aspect > 2.2:
            # 过滤红头横线、红色表格边框线或红头文件标题行
            continue
        roi = mask[y:y + bh, x:x + bw]
        red_ratio = float((roi > 0).mean()) if roi.size else 0.0
        # 印章外接框内通常有 6%~85% 红色像素；过低可能是散落噪点
        if red_ratio < 0.06:
            continue
        # 过滤大块纯红色装饰块（非印章文字/边框）
        if bw > side * 0.18 and red_ratio > 0.88:
            continue
        pad = int(max(4, max(bw, bh) * 0.08))
        candidates.append((
            max(0, x - pad),
            max(0, y - pad),
            min(w, x + bw + pad),
            min(h, y + bh + pad),
            red_ratio,
            "stamp",
        ))

    # 2) 霍夫圆补充检测（对扫描淡化、轮廓断成多段的圆形公章兜底）
    blur = cv2.GaussianBlur(closed, (9, 9), 2)
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(10, int(side * min_radius_frac * 2)),
        param1=100,
        param2=28,
        minRadius=max(8, int(side * min_radius_frac)),
        maxRadius=int(side * max_radius_frac),
    )
    if circles is not None:
        for cx, cy, r in np.round(circles[0]).astype(int):
            x0, y0 = max(0, cx - r), max(0, cy - r)
            x1, y1 = min(w, cx + r), min(h, cy + r)
            roi = mask[y0:y1, x0:x1]
            ratio = float((roi > 0).mean()) if roi.size else 0.0
            if ratio < 0.05:
                continue
            pad = int(0.08 * r)
            candidates.append((
                max(0, x0 - pad),
                max(0, y0 - pad),
                min(w, x1 + pad),
                min(h, y1 + pad),
                ratio,
                "circle",
            ))

    # 3) 合并高度重叠的候选框（NMS/Union）
    merged: list[tuple[int, int, int, int, float, str]] = []
    for box in sorted(candidates, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        bx0, by0, bx1, by1, bratio, bshape = box
        b_area = max(1, (bx1 - bx0) * (by1 - by0))
        matched = False
        for i, (mx0, my0, mx1, my1, mratio, mshape) in enumerate(merged):
            ix0, iy0 = max(bx0, mx0), max(by0, my0)
            ix1, iy1 = min(bx1, mx1), min(by1, my1)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                m_area = max(1, (mx1 - mx0) * (my1 - my0))
                if inter / min(b_area, m_area) > 0.35:
                    merged[i] = (
                        min(bx0, mx0), min(by0, my0), max(bx1, mx1), max(by1, my1),
                        max(bratio, mratio), mshape,
                    )
                    matched = True
                    break
        if not matched:
            merged.append(box)

    out: list[dict[str, Any]] = []
    for x0, y0, x1, y1, ratio, shape in merged:
        r_px = max(x1 - x0, y1 - y0) // 2
        out.append(
            {
                "rect": [
                    round(x0 / w, 4),
                    round(y0 / h, 4),
                    round(x1 / w, 4),
                    round(y1 / h, 4),
                ],
                "radius_px": int(r_px),
                "red_ratio": round(ratio, 3),
                "shape": shape,
            }
        )
    return out


def seal_draft_for_pdf(path: Path, *, dpi: int = 150) -> dict[str, Any]:
    """Render each page and propose seal regions in the party-spec region format."""
    import pymupdf as fitz

    regions: list[dict[str, Any]] = []
    doc = fitz.open(str(path))
    try:
        for i, page in enumerate(doc, start=1):
            png = page.get_pixmap(dpi=dpi).tobytes("png")
            for seal in detect_seals(png):
                regions.append(
                    {
                        "page": i,
                        "rect": seal["rect"],
                        "category": "seal",
                        "note": f"DRAFT seal r={seal['radius_px']}px red={seal['red_ratio']} — review, then move into parties.<a|b>.regions",
                    }
                )
    finally:
        doc.close()
    return {
        "draft": True,
        "available": seal_detection_available(),
        "source": str(path),
        "notes": "Seal drafts only; nothing was redacted. Copy reviewed entries into a party spec for redact-scan --party-spec.",
        "regions": regions,
    }


def scan_docx_media(
    path: Path,
    *,
    categories: Iterable[str],
    extra_terms: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """OCR images under word/media/. Each item: {name, ocr, hits:[...]} (ocr False if skipped)."""
    import zipfile

    out: list[dict[str, Any]] = []
    can = ocr_available()
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.startswith("word/media/"):
                continue
            item: dict[str, Any] = {"name": name, "ocr": False, "hits": []}
            if can and Path(name).suffix.lower() in IMAGE_EXTS:
                try:
                    hits, w, _h, _t = ocr_image_hits(
                        z.read(name), categories=categories, extra_terms=extra_terms
                    )
                    item["ocr"] = bool(w)
                    item["hits"] = [h.to_dict() for h in hits]
                except Exception as exc:  # pragma: no cover - defensive
                    item["error"] = f"{type(exc).__name__}: {exc}"
            out.append(item)
    return out
