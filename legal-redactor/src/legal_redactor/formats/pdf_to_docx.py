"""Convert PDF (vector, scanned, mixed, or sandwich) into a clean editable .docx for flow-layout redaction.

- Vector PDFs: converted via pdf2docx (preserving tables, headings, bold/alignment).
- Scanned / Sandwich PDFs: reconstructed via RapidOCR line-clustering + python-docx
  (never embeds full-page scan raster images so original PII/seals cannot leak).
"""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
from docx import Document
from docx.shared import Pt

from . import universal_pdf


def _is_pure_vector_pdf(pdf_path: Path) -> tuple[bool, int]:
    with fitz.open(str(pdf_path)) as doc:
        page_count = len(doc)
        for page in doc:
            needs_ocr, _ = universal_pdf._page_needs_ocr(page)
            if needs_ocr:
                return False, page_count
        return True, page_count


def _build_docx_from_ocr_pages(
    pdf_path: Path,
    docx_path: Path,
    ocr_cache: dict[int, list[universal_pdf.OCRLineBox]],
    page_count: int,
) -> None:
    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "仿宋"
    normal_style.font.size = Pt(11)

    with fitz.open(str(pdf_path)) as pdf_doc:
        for pno in range(page_count):
            boxes = ocr_cache.get(pno)
            if boxes is None:
                # Vector page inside a mixed PDF
                txt = pdf_doc[pno].get_text("text")
                for para in txt.splitlines():
                    if para.strip():
                        doc.add_paragraph(para.strip())
            else:
                # Reconstruct paragraphs from OCRLineBoxes using vertical gap & indentation
                buf: list[str] = []
                prev_y1: float | None = None
                prev_h: float = 12.0
                for box in boxes:
                    t = box.text.strip()
                    if not t:
                        continue
                    h = max(box.rect.height, 8.0)
                    gap = (box.rect.y0 - prev_y1) if prev_y1 is not None else 0.0
                    is_new_para = (
                        prev_y1 is None
                        or gap > prev_h * 0.75
                        or t.endswith(("。", "！", "？", "：", ":")) and len(buf) > 0
                    )
                    if is_new_para and buf:
                        doc.add_paragraph("".join(buf))
                        buf = [t]
                    else:
                        buf.append(t)
                    prev_y1 = box.rect.y1
                    prev_h = h
                if buf:
                    doc.add_paragraph("".join(buf))

            if pno < page_count - 1:
                doc.add_page_break()

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))


def convert_pdf_to_docx(
    pdf_path: Path,
    docx_path: Path,
    *,
    ocr_cache_path: Path | None = None,
) -> tuple[bool, int]:
    """Convert any PDF to .docx. Returns (used_ocr, page_count)."""
    is_vec, page_count = _is_pure_vector_pdf(pdf_path)
    docx_path.parent.mkdir(parents=True, exist_ok=True)

    if is_vec:
        try:
            from pdf2docx import Converter

            cv = Converter(str(pdf_path))
            try:
                cv.convert(str(docx_path))
            finally:
                cv.close()
            if docx_path.is_file() and docx_path.stat().st_size > 0:
                # 自检：防止特殊字体编码 PDF 经 pdf2docx 转换后丢字/乱码
                with fitz.open(str(pdf_path)) as _pdoc:
                    src_len = sum(len(p.get_text("text").strip()) for p in _pdoc)
                conv_doc = Document(str(docx_path))
                out_len = sum(len(par.text.strip()) for par in conv_doc.paragraphs)
                out_len += sum(
                    len(cell.text.strip())
                    for tbl in conv_doc.tables
                    for row in tbl.rows
                    for cell in row.cells
                )
                if src_len == 0 or out_len >= src_len * 0.5:
                    return False, page_count
        except Exception:
            pass

        # Fallback: clean PyMuPDF text extraction to docx
        doc = Document()
        with fitz.open(str(pdf_path)) as pdf_doc:
            for pno, page in enumerate(pdf_doc):
                for line in page.get_text("text").splitlines():
                    if line.strip():
                        doc.add_paragraph(line.strip())
                if pno < len(pdf_doc) - 1:
                    doc.add_page_break()
        doc.save(str(docx_path))
        return False, page_count

    # Scanned / Mixed / Sandwich PDF -> RapidOCR + python-docx
    cached = universal_pdf.load_ocr_cache(ocr_cache_path) if ocr_cache_path else None
    if cached is not None:
        _, ocr_cache = cached
    else:
        full_text, ocr_cache = universal_pdf.extract_universal_pdf(pdf_path)
        if ocr_cache_path and ocr_cache:
            universal_pdf.save_ocr_cache(ocr_cache_path, full_text, ocr_cache)

    _build_docx_from_ocr_pages(pdf_path, docx_path, ocr_cache, page_count)
    return True, page_count
