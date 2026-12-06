"""Local-first Web UI for legal-redactor.

Runs on http://127.0.0.1:8765 with zero external dependencies.
All processing is done locally with no cloud or external network requests.
"""

from __future__ import annotations

import atexit
import json
import mimetypes
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import __version__, ocr_engine
from .formats import pdf_io
from .image_scan import seal_detection_available
from .ledger_store import load_ledger, restore_text
from .ner import ner_status
from .pipeline import PDFTextLayerError, _extract, _parse_category_list, redact_file
from .profiles_loader import list_profiles, load_profile


_AI_EXTRACT_PROMPT = """你是法律文书脱敏助手。请从下面的文本中找出所有**需要脱敏的个人和机构信息**。

需要识别：
- 自然人姓名（原告、被告、第三人、法定代表人、代理人、证人等）
- 公司/机构/单位全称或简称
- 详细地址（街道门牌号级别）

不要识别：
- 法院名称、仲裁委名称、案号
- 法条编号（如"第八十七条"）
- 普通名词、职务名称（如"原告"、"法定代表人"、"审判员"）

只输出 JSON 数组，不要任何解释。格式：
[{{"original": "张三", "category": "person"}}, {{"original": "北京某某公司", "category": "organization"}}]

category 只能是：person / organization / address

文本：
{text}"""


def _ollama_base_url() -> str:
    return os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11500").rstrip("/")


def _ollama_status() -> dict[str, Any]:
    base_url = _ollama_base_url()
    try:
        req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
        chosen = "qwen3:8b" if "qwen3:8b" in models else (
            next((m for m in models if "qwen" in m.lower()), models[0] if models else "")
        )
        return {
            "available": True,
            "base_url": base_url,
            "models": models,
            "active_model": chosen,
        }
    except Exception as exc:
        return {
            "available": False,
            "base_url": base_url,
            "models": [],
            "active_model": "",
            "error": str(exc),
        }


def _ai_extract_entities(source_text: str) -> tuple[str, list[dict[str, Any]]]:
    status = _ollama_status()
    if not status.get("available"):
        raise RuntimeError("本地大模型服务 (Ollama) 未就绪，请稍候重试或在「系统状态」查看详情")
    model = status.get("active_model") or "qwen3:8b"
    base_url = status["base_url"]

    chunk_size = 1600
    step = 1450  # 150 字滑动重叠，避免切分点漏掉人名或公司全称
    chunks = [source_text[i:i + chunk_size] for i in range(0, len(source_text), step)][:40]
    seen: set[str] = set()
    results: list[dict[str, Any]] = []
    block_words = {
        "原告", "被告", "第三人", "甲方", "乙方", "丙方", "丁方",
        "法定代表人", "委托诉讼代理人", "审判长", "审判员", "书记员",
        "最高人民法院", "中华人民共和国",
    }

    for chunk in chunks:
        if not chunk.strip():
            continue
        payload = {
            "model": model,
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_predict": 2048},
            "messages": [{"role": "user", "content": _AI_EXTRACT_PROMPT.format(text=chunk)}],
        }
        req = urllib.request.Request(
            f"{base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            resp_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if "error" in resp_data:
            raise RuntimeError(str(resp_data["error"]))
        msg = resp_data.get("message", {}) or {}
        raw = (msg.get("content") or "").strip() or (msg.get("thinking") or "").strip()
        m = re.search(r"\[.*\]", raw, re.S)
        if not m:
            continue
        try:
            items = json.loads(m.group(0))
        except Exception:
            continue
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            name = str(it.get("original", "")).strip()
            cat = str(it.get("category", "")).strip().lower()
            if len(name) < 2 or name in block_words:
                continue
            if cat not in {"person", "organization", "address"}:
                continue
            if name.endswith(("人民法院", "仲裁委员会", "检察院", "公安局")):
                continue
            if name not in source_text or name in seen:
                continue
            seen.add(name)
            results.append({
                "original": name,
                "category": cat,
                "role": "party",
                "source": "ollama",
            })
    return model, results


def _safe_filename(name: str) -> str:
    base = os.path.basename(name or "document")
    clean = re.sub(r'[^\w\u4e00-\u9fff\.\-\(\)（）\s]', '_', base)
    return clean.strip() or "document"


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def parse_multipart(content_type: str, body_bytes: bytes) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    m = re.search(r"boundary=([^;]+)", content_type)
    if not m:
        return {}, {}
    boundary = m.group(1).strip("\"'").encode("utf-8")
    delimiter = b"--" + boundary
    parts = body_bytes.split(delimiter)
    form: dict[str, str] = {}
    files: dict[str, dict[str, Any]] = {}

    for part in parts:
        if not part or part.strip() == b"--":
            continue
        if part.startswith(b"\r\n"):
            part = part[2:]
        elif part.startswith(b"\n"):
            part = part[1:]
        if b"\r\n\r\n" in part:
            header_part, content = part.split(b"\r\n\r\n", 1)
        elif b"\n\n" in part:
            header_part, content = part.split(b"\n\n", 1)
        else:
            continue
        if content.endswith(b"\r\n"):
            content = content[:-2]
        elif content.endswith(b"\n"):
            content = content[:-1]

        header_text = header_part.decode("utf-8", errors="replace")
        cd_match = re.search(
            r'Content-Disposition:\s*form-data;\s*name="([^"]+)"(?:;\s*filename="([^"]+)")?',
            header_text,
            re.I,
        )
        if not cd_match:
            continue
        field_name = cd_match.group(1)
        filename = cd_match.group(2)
        if filename:
            ct_match = re.search(r"Content-Type:\s*([^\r\n;]+)", header_text, re.I)
            ct = ct_match.group(1).strip() if ct_match else "application/octet-stream"
            _item = {
                "filename": filename,
                "content": content,
                "content_type": ct,
            }
            files[field_name] = _item
            # 多文件上传：同名 / 不同名的文件都收集到 __all__
            files.setdefault("__all__", []).append(_item)
        else:
            form[field_name] = content.decode("utf-8", errors="replace")
    return form, files


WEB_TASKS_DIR = Path(tempfile.gettempdir()) / "legal_redactor_web_tasks"
WEB_TASKS_DIR.mkdir(parents=True, exist_ok=True)
try:
    os.chmod(WEB_TASKS_DIR, 0o700)
except OSError:
    pass
atexit.register(lambda: shutil.rmtree(WEB_TASKS_DIR, ignore_errors=True))
_WEB_TASK_TTL_SECONDS = 1800.0
BATCH_JOBS: dict[str, dict[str, Any]] = {}
_BATCH_LOCK = threading.Lock()
TASK_PROGRESS: dict[str, str] = {}
_PROGRESS_LOCK = threading.Lock()


def _set_task_progress(pid: str, stage: str) -> None:
    if not pid:
        return
    with _PROGRESS_LOCK:
        TASK_PROGRESS[pid] = stage


def _glossaries_dir() -> Path:
    d = Path.home() / ".legal-redactor" / "glossaries"
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(d, 0o700)
    except OSError:
        pass
    return d


def _safe_glossary_name(raw: str) -> str:
    clean = re.sub(r"[^\w\u4e00-\u9fff\-\s]", "_", (raw or "").strip()).strip("._ ")
    return clean[:60]


def _list_glossaries() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    gdir = _glossaries_dir()
    for p in sorted(gdir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("name"):
                out.append({
                    "name": str(data["name"]),
                    "entities": list(data.get("entities") or []),
                    "allowlist": str(data.get("allowlist") or ""),
                    "updated_at": str(data.get("updated_at") or ""),
                })
        except Exception:
            continue
    return out


def _save_glossary(name: str, entities: list[dict[str, Any]], allowlist: str) -> dict[str, Any]:
    safe = _safe_glossary_name(name)
    if not safe:
        raise ValueError("词库名称不能为空")
    rec = {
        "name": safe,
        "entities": [e for e in (entities or []) if isinstance(e, dict) and str(e.get("original") or "").strip()],
        "allowlist": str(allowlist or ""),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    target = _glossaries_dir() / f"{safe}.json"
    tmp = target.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target)
    return rec


def _delete_glossary(name: str) -> bool:
    safe = _safe_glossary_name(name)
    if not safe:
        return False
    target = _glossaries_dir() / f"{safe}.json"
    if target.is_file():
        target.unlink(missing_ok=True)
        return True
    return False


def _rebuild_batch_zip(batch_dir: Path, out_dir: Path) -> Path:
    import zipfile
    zpath = batch_dir / "batch_redacted.zip"
    tmp_zpath = batch_dir / "batch_redacted.tmp.zip"
    with zipfile.ZipFile(tmp_zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out_dir.rglob("*")):
            if not f.is_file():
                continue
            if f.name.startswith(("consistency.", "entities.")):
                continue
            if f.suffix.lower() not in {".pdf", ".docx", ".txt", ".md"}:
                continue
            zi = zipfile.ZipInfo(str(f.relative_to(out_dir)))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.flag_bits |= 0x800
            zf.writestr(zi, f.read_bytes())
    tmp_zpath.replace(zpath)
    return zpath


def _serialize_redact_result(res: Any, src_text_for_count: str = "") -> dict[str, Any]:
    replacements = [
        {
            "original": e.original,
            "replacement": e.replacement,
            "category": e.category,
            "role": e.role,
            "source": e.source,
            "count": (
                src_text_for_count.count(e.original)
                if (src_text_for_count and e.original)
                else 1
            ),
        }
        for e in res.plan.entities
    ]
    suspects = [
        {
            "text": s.text,
            "category": s.category,
            "reason": s.reason,
        }
        for s in res.suspects
    ]
    return {
        "status_badge": res.status,
        "replacements": replacements,
        "replacements_count": len(replacements),
        "total_occurrences": sum(r["count"] for r in replacements),
        "suspects": suspects,
        "warnings": list(res.warnings or []),
    }


def _run_batch_job(
    batch_id: str,
    src_dir: Path,
    out_dir: Path,
    batch_dir: Path,
    *,
    mode: str,
    profile: str | None = None,
    auto_confident: bool,
    keep_raw: list[str],
    extra_raw: list[str],
    preserve_raw: list[str],
    allowlist_files: list[Path] | None,
    redact_seals: bool | None,
    redact_court_staff: bool | None,
    pdf_to_docx_mode: bool = True,
    base_entities: list[dict[str, Any]] | None = None,
    use_ai_model: bool = False,
) -> None:
    from .consistency import unify_directory
    from .formats import pdf_orient
    from .pipeline import iter_batch_inputs, redact_file, resolve_allowlist

    try:
        inputs = sorted(iter_batch_inputs(src_dir, recursive=True))
        total = len(inputs)
        with _BATCH_LOCK:
            job = BATCH_JOBS[batch_id]
            job["total"] = total
            job["items"] = [
                {
                    "name": str(p.relative_to(src_dir)),
                    "status": "queued",
                    "reason": "",
                    "replacements": [],
                    "replacements_count": 0,
                    "total_occurrences": 0,
                    "suspects": [],
                    "warnings": [],
                    "custom_entities": [],
                    "preserve": [],
                    "out_filename": "",
                    "status_badge": "PASS",
                    "ai_scanned": False,
                }
                for p in inputs
            ]

        if total == 0:
            raise RuntimeError("没有可处理的文书文件")

        batch_allow = resolve_allowlist(src_dir, allowlist_files, include_defaults=True)
        work_root = batch_dir / ".redactor"
        work_root.mkdir(parents=True, exist_ok=True)

        # 自动检测并校正旋转的 PDF 页面为正面，避免后续识别和转换错乱
        rotated_notes: dict[int, list[int]] = {}
        with _BATCH_LOCK:
            BATCH_JOBS[batch_id]["stage"] = "正在检测并校正 PDF 页面方向…"
        for idx, src in enumerate(inputs):
            if src.suffix.lower() == ".pdf":
                try:
                    fixed_pdf, rot_map = pdf_orient.normalize_pdf_orientation(
                        src, work_root / f"{idx}_oriented.pdf"
                    )
                    if fixed_pdf != src and fixed_pdf.is_file():
                        shutil.copy2(fixed_pdf, src)
                    if rot_map:
                        rotated_notes[idx] = sorted(rot_map.keys())
                except Exception:
                    pass

        combined_seed_entities: list[dict[str, Any]] = list(base_entities or [])
        batch_ai_ran = False
        if use_ai_model and _ollama_status().get("available"):
            batch_ai_ran = True
            seen_seed = {str(e.get("original") or "").strip() for e in combined_seed_entities}
            preserve_seed = set(preserve_raw or [])
            for idx, src in enumerate(inputs):
                with _BATCH_LOCK:
                    BATCH_JOBS[batch_id]["stage"] = f"正在调用大模型深度识别 ({idx + 1}/{total})：{src.name}"
                try:
                    ocr_cache_p = work_root / f"{idx}.ocr_cache.json"
                    if src.suffix.lower() == ".pdf":
                        from .formats import universal_pdf
                        cached = universal_pdf.load_ocr_cache(ocr_cache_p)
                        if cached is not None:
                            ai_txt = cached[0]
                        else:
                            ai_txt = _extract(src)
                            if not ai_txt.strip():
                                ai_txt, ocr_boxes = universal_pdf.extract_universal_pdf(src)
                                if ocr_boxes:
                                    universal_pdf.save_ocr_cache(ocr_cache_p, ai_txt, ocr_boxes)
                    else:
                        ai_txt = _extract(src)
                    if ai_txt.strip():
                        _, ai_ents = _ai_extract_entities(ai_txt)
                        for ae in ai_ents:
                            orig_val = str(ae.get("original") or "").strip()
                            if orig_val and orig_val not in seen_seed and orig_val not in preserve_seed:
                                combined_seed_entities.append(ae)
                                seen_seed.add(orig_val)
                except Exception:
                    continue

        with _BATCH_LOCK:
            BATCH_JOBS[batch_id]["stage"] = "正在跨文件统一当事人与机构替身…"

        seed_entities_path: Path | None = None
        if combined_seed_entities:
            seed_entities_path = work_root / "glossary_seed.entities.json"
            seed_entities_path.write_text(
                json.dumps({"entities": combined_seed_entities}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        pre = unify_directory(
            src_dir,
            work_root,
            mode=mode,
            profile=profile,
            entities_path=seed_entities_path,
            recursive=True,
            include_suspects=True,
            preserve=preserve_raw or None,
            keep_categories=set(keep_raw) if keep_raw else None,
            extra_categories=set(extra_raw) if extra_raw else None,
            allowlist=batch_allow,
            redact_court_staff=redact_court_staff,
        )
        effective_entities = pre.entities_path

        with _BATCH_LOCK:
            BATCH_JOBS[batch_id]["config"] = {
                "mode": mode,
                "profile": profile,
                "auto_confident": auto_confident,
                "keep_raw": list(keep_raw),
                "extra_raw": list(extra_raw),
                "preserve_raw": list(preserve_raw),
                "allowlist": sorted(batch_allow),
                "redact_seals": redact_seals,
                "redact_court_staff": redact_court_staff,
                "effective_entities": str(effective_entities) if effective_entities else "",
                "work_root": str(work_root),
                "out_dir": str(out_dir),
            }

        skipped_files: list[dict[str, str]] = []
        done_files: list[str] = []
        mode_tag = profile or mode
        for idx, src in enumerate(inputs):
            rel = src.relative_to(src_dir)
            rel_name = str(rel)
            with _BATCH_LOCK:
                job = BATCH_JOBS[batch_id]
                job["stage"] = f"正在处理 ({idx + 1}/{total})：{rel.name}"
                job["items"][idx]["status"] = "processing"

            ocr_cache_p = work_root / f"{idx}.ocr_cache.json"
            effective_src = src
            out_suffix = src.suffix
            if src.suffix.lower() == ".pdf" and pdf_to_docx_mode:
                from .formats import pdf_to_docx
                is_vec_pdf, _ = pdf_to_docx._is_pure_vector_pdf(src)
                with _BATCH_LOCK:
                    BATCH_JOBS[batch_id]["stage"] = (
                        f"正在将矢量 PDF 转为 Word (.docx) ({idx + 1}/{total})：{rel.name}"
                        if is_vec_pdf
                        else f"正在对扫描件进行本地 OCR 识别并转 Word ({idx + 1}/{total})：{rel.name}"
                    )
                conv_docx = work_root / f"{idx}_{src.stem}.converted.docx"
                pdf_to_docx.convert_pdf_to_docx(src, conv_docx, ocr_cache_path=ocr_cache_p)
                effective_src = conv_docx
                out_suffix = ".docx"
            elif src.suffix.lower() == ".pdf":
                from .formats import pdf_to_docx
                is_vec_pdf, _ = pdf_to_docx._is_pure_vector_pdf(src)
                with _BATCH_LOCK:
                    BATCH_JOBS[batch_id]["stage"] = (
                        f"正在直接对 PDF 执行规则脱敏 ({idx + 1}/{total})：{rel.name}"
                        if is_vec_pdf
                        else f"正在对扫描件进行本地 OCR 识别与原位脱敏 ({idx + 1}/{total})：{rel.name}"
                    )
            else:
                with _BATCH_LOCK:
                    BATCH_JOBS[batch_id]["stage"] = f"正在执行规则匹配与脱敏 ({idx + 1}/{total})：{rel.name}"

            out_name = f"{src.stem}.redacted-{mode_tag}{out_suffix}"
            if rel.parent != Path("."):
                out_path = out_dir / rel.parent / out_name
            else:
                out_path = out_dir / out_name
            out_path.parent.mkdir(parents=True, exist_ok=True)

            try:
                res = redact_file(
                    input_path=effective_src,
                    mode=mode,
                    profile=profile,
                    output_path=out_path,
                    entities_path=effective_entities,
                    preserve=preserve_raw or None,
                    work_dir=work_root,
                    keep_categories=set(keep_raw) if keep_raw else None,
                    extra_categories=set(extra_raw) if extra_raw else None,
                    auto_confident=auto_confident,
                    allowlist=batch_allow,
                    ledger_beside_output=True,
                    redact_court_staff=redact_court_staff,
                    redact_seals=redact_seals,
                    ocr_cache_path=ocr_cache_p,
                    sidecar_stem=f"{idx}_{out_name}",
                )
                try:
                    if src.suffix.lower() == ".pdf":
                        from .formats import universal_pdf
                        cached_cnt = universal_pdf.load_ocr_cache(ocr_cache_p)
                        src_txt_cnt = cached_cnt[0] if cached_cnt else _extract(effective_src)
                    else:
                        src_txt_cnt = _extract(effective_src)
                except Exception:
                    src_txt_cnt = ""
                ser = _serialize_redact_result(res, src_txt_cnt)
                if idx in rotated_notes:
                    p_str = "、".join(str(p) for p in rotated_notes[idx])
                    ser["warnings"].insert(0, f"已自动将第 {p_str} 页旋转校正为正面后再识别与脱敏")
                done_files.append(str(out_path.relative_to(out_dir)))
                with _BATCH_LOCK:
                    job = BATCH_JOBS[batch_id]
                    it = job["items"][idx]
                    it["status"] = "done"
                    it["src_path"] = str(src)
                    it["effective_src"] = str(effective_src)
                    it["out_path"] = str(out_path)
                    it["out_filename"] = out_name
                    it["ocr_cache_path"] = str(ocr_cache_p)
                    it["download_url"] = f"/api/download-batch-item/{batch_id}/{idx}"
                    it["ai_scanned"] = batch_ai_ran
                    it["is_pdf_output"] = (out_path.suffix.lower() == ".pdf")
                    it.update(ser)
                    job["done"] = idx + 1
            except Exception as exc:
                reason = str(exc)[:180]
                skipped_files.append({"file": rel_name, "reason": reason})
                with _BATCH_LOCK:
                    job = BATCH_JOBS[batch_id]
                    job["items"][idx]["status"] = "error"
                    job["items"][idx]["reason"] = reason
                    job["done"] = idx + 1

        with _BATCH_LOCK:
            BATCH_JOBS[batch_id]["stage"] = "正在打包生成批量脱敏结果 (.zip)…"
        _rebuild_batch_zip(batch_dir, out_dir)

        with _BATCH_LOCK:
            job = BATCH_JOBS[batch_id]
            job["finished"] = True
            job["stage"] = "全部处理完成"
            job["files"] = done_files
            job["skipped"] = skipped_files
            job["download_batch_url"] = f"/api/download-batch/{batch_id}"
    except Exception as exc:
        with _BATCH_LOCK:
            job = BATCH_JOBS[batch_id]
            job["finished"] = True
            job["error"] = f"批量脱敏失败: {exc}"


def _cleanup_expired_web_tasks(now: float | None = None) -> None:
    if not WEB_TASKS_DIR.is_dir():
        return
    cutoff = (time.time() if now is None else now) - _WEB_TASK_TTL_SECONDS
    for child in list(WEB_TASKS_DIR.iterdir()):
        try:
            if child.is_dir() and child.stat().st_mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)
        except OSError:
            continue


def _resolve_web_mode_profile(raw_mode: str, raw_profile: str | None) -> tuple[str, str | None]:
    mode_clean = (raw_mode or "ai").strip().lower()
    prof_clean = (raw_profile or "").strip().lower() or None
    if prof_clean:
        prof = load_profile(prof_clean)
        return prof.mode, prof.name
    if mode_clean not in {"ai", "production"}:
        prof = load_profile(mode_clean)
        return prof.mode, prof.name
    return mode_clean, None


class WebRequestHandler(BaseHTTPRequestHandler):
    server_version = f"legal-redactor/{__version__}"

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console output clean
        pass

    def _check_request_origin(self) -> bool:
        """Block cross-site browser requests (CSRF) and DNS-rebinding Host headers."""
        bound_host = str(getattr(self.server, "server_address", ("127.0.0.1", 0))[0]).lower()
        allowed_hosts = {"", "127.0.0.1", "localhost", "::1", bound_host}

        raw_host = (self.headers.get("Host") or "").strip()
        if raw_host.startswith("["):
            host_only = raw_host.split("]", 1)[0].lstrip("[").lower()
        else:
            host_only = raw_host.split(":", 1)[0].lower()
        if host_only not in allowed_hosts:
            self._send_json({"ok": False, "error": "Forbidden Host header"}, status=403)
            return False

        sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_site == "cross-site":
            self._send_json({"ok": False, "error": "Forbidden cross-site request"}, status=403)
            return False

        if "Origin" in self.headers:
            origin = (self.headers.get("Origin") or "").strip()
            parsed = urllib.parse.urlparse(origin)
            origin_host = (parsed.hostname or "").lower()
            if parsed.scheme not in {"http", "https"} or origin_host not in allowed_hosts - {""}:
                self._send_json({"ok": False, "error": "Forbidden Origin header"}, status=403)
                return False
        return True

    def _send_json(self, data: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, download_name: str, content_type: str | None = None) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        if not content_type:
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        file_bytes = path.read_bytes()
        encoded_name = urllib.parse.quote(download_name)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(file_bytes)))
        self.send_header(
            "Content-Disposition",
            f"attachment; filename=\"{encoded_name}\"; filename*=UTF-8''{encoded_name}",
        )
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.end_headers()
        self.wfile.write(file_bytes)

    def do_GET(self) -> None:
        if not self._check_request_origin():
            return
        _cleanup_expired_web_tasks()
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("", "/", "/index.html"):
            body = HTML_CONTENT.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/doctor":
            rapidocr = ocr_engine.rapidocr_available()
            tesseract = ocr_engine.tesseract_available()
            info = {
                "version": __version__,
                "ocr": rapidocr or tesseract,
                "rapidocr": rapidocr,
                "tesseract": tesseract,
                "opencv": seal_detection_available(),
                "ner": ner_status(),
                "ollama": _ollama_status(),
                "profiles": [load_profile(n).to_dict() for n in list_profiles()],
            }
            self._send_json(info)
            return

        if path.startswith("/api/download-batch/"):
            batch_id = path.rsplit("/", 1)[-1]
            if not re.match(r"^[a-f0-9]{12}$", batch_id):
                self.send_error(HTTPStatus.BAD_REQUEST, "Invalid batch ID")
                return
            bz = WEB_TASKS_DIR / batch_id / "batch_redacted.zip"
            if not bz.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Batch expired or not found")
                return
            try:
                data = bz.read_bytes()
            except OSError:
                self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Read failed")
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Disposition", 'attachment; filename="batch_redacted.zip"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if path.startswith("/api/task-progress/"):
            pid = path.split("/")[-1]
            with _PROGRESS_LOCK:
                stage = TASK_PROGRESS.get(pid, "")
            self._send_json({"ok": True, "stage": stage})
            return

        if path.startswith("/api/preview-info/"):
            task_id = path.split("/")[-1]
            if not re.match(r"^[a-f0-9]{12}$", task_id):
                self._send_json({"ok": False, "error": "Invalid task ID"}, status=400)
                return
            task_dir = WEB_TASKS_DIR / task_id
            meta_file = task_dir / "meta.json"
            if not meta_file.is_file():
                self._send_json({"ok": False, "error": "Task not found"}, status=404)
                return
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            out_path = task_dir / meta.get("output_filename", "")
            if out_path.suffix.lower() != ".pdf" or not out_path.is_file():
                self._send_json({"ok": True, "is_pdf": False, "page_count": 0})
                return
            import pymupdf as fitz
            with fitz.open(str(out_path)) as doc:
                self._send_json({"ok": True, "is_pdf": True, "page_count": len(doc)})
            return

        if path.startswith("/api/preview/"):
            parts = [p for p in path.split("/") if p]
            if len(parts) >= 4:
                task_id, pno_str = parts[2], parts[3]
                if re.match(r"^[a-f0-9]{12}$", task_id) and pno_str.isdigit():
                    task_dir = WEB_TASKS_DIR / task_id
                    meta_file = task_dir / "meta.json"
                    if meta_file.is_file():
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        out_path = task_dir / meta.get("output_filename", "")
                        if out_path.suffix.lower() == ".pdf" and out_path.is_file():
                            import pymupdf as fitz
                            pno = max(1, int(pno_str)) - 1
                            with fitz.open(str(out_path)) as doc:
                                if pno < len(doc):
                                    png = doc[pno].get_pixmap(dpi=135, alpha=False).tobytes("png")
                                    self.send_response(HTTPStatus.OK)
                                    self.send_header("Content-Type", "image/png")
                                    self.send_header("Content-Length", str(len(png)))
                                    self.send_header("Cache-Control", "no-store")
                                    self.end_headers()
                                    self.wfile.write(png)
                                    return
            self.send_error(HTTPStatus.NOT_FOUND, "Preview not found")
            return

        if path.startswith("/api/batch-preview-info/"):
            parts = [p for p in path.split("/") if p]
            if len(parts) >= 4:
                batch_id, idx_str = parts[2], parts[3]
                if re.match(r"^[a-f0-9]{12}$", batch_id) and idx_str.isdigit():
                    with _BATCH_LOCK:
                        job = BATCH_JOBS.get(batch_id)
                        items = list(job.get("items") or []) if job else []
                    idx = int(idx_str)
                    if 0 <= idx < len(items):
                        out_p = Path(items[idx].get("out_path") or "")
                        if out_p.suffix.lower() == ".pdf" and out_p.is_file():
                            import pymupdf as fitz
                            with fitz.open(str(out_p)) as doc:
                                self._send_json({"ok": True, "is_pdf": True, "page_count": len(doc)})
                            return
            self._send_json({"ok": True, "is_pdf": False, "page_count": 0})
            return

        if path.startswith("/api/batch-preview/"):
            parts = [p for p in path.split("/") if p]
            if len(parts) >= 5:
                batch_id, idx_str, pno_str = parts[2], parts[3], parts[4]
                if re.match(r"^[a-f0-9]{12}$", batch_id) and idx_str.isdigit() and pno_str.isdigit():
                    with _BATCH_LOCK:
                        job = BATCH_JOBS.get(batch_id)
                        items = list(job.get("items") or []) if job else []
                    idx = int(idx_str)
                    if 0 <= idx < len(items):
                        out_p = Path(items[idx].get("out_path") or "")
                        if out_p.suffix.lower() == ".pdf" and out_p.is_file():
                            import pymupdf as fitz
                            pno = max(1, int(pno_str)) - 1
                            with fitz.open(str(out_p)) as doc:
                                if pno < len(doc):
                                    png = doc[pno].get_pixmap(dpi=135, alpha=False).tobytes("png")
                                    self.send_response(HTTPStatus.OK)
                                    self.send_header("Content-Type", "image/png")
                                    self.send_header("Content-Length", str(len(png)))
                                    self.send_header("Cache-Control", "no-store")
                                    self.end_headers()
                                    self.wfile.write(png)
                                    return
            self.send_error(HTTPStatus.NOT_FOUND, "Preview not found")
            return

        if path.startswith("/api/batch-status/"):
            batch_id = path.split("/")[-1]
            if not re.match(r"^[a-f0-9]{12}$", batch_id):
                self._send_json({"ok": False, "error": "Invalid batch ID"}, status=400)
                return
            with _BATCH_LOCK:
                job = BATCH_JOBS.get(batch_id)
                snap = dict(job) if job else None
            if not snap:
                self._send_json({"ok": False, "error": "Batch job not found"}, status=404)
                return
            self._send_json({"ok": True, **snap})
            return

        if path.startswith("/api/batch-item/"):
            parts = [p for p in path.split("/") if p]
            # /api/batch-item/<batch_id>/<idx>
            if len(parts) >= 4:
                batch_id, idx_str = parts[2], parts[3]
                if re.match(r"^[a-f0-9]{12}$", batch_id) and idx_str.isdigit():
                    with _BATCH_LOCK:
                        job = BATCH_JOBS.get(batch_id)
                        items = list(job.get("items") or []) if job else []
                    idx = int(idx_str)
                    if 0 <= idx < len(items):
                        self._send_json({"ok": True, "item": dict(items[idx])})
                        return
            self._send_json({"ok": False, "error": "批量文件项不存在"}, status=404)
            return

        if path == "/api/glossaries":
            self._send_json({"ok": True, "glossaries": _list_glossaries()})
            return

        if path.startswith("/api/batch-ledger/"):
            batch_id = path.split("/")[-1]
            if not re.match(r"^[a-f0-9]{12}$", batch_id):
                self._send_json({"ok": False, "error": "Invalid batch ID"}, status=400)
                return
            with _BATCH_LOCK:
                job = BATCH_JOBS.get(batch_id)
                items = list(job.get("items") or []) if job else []
            if not job:
                self._send_json({"ok": False, "error": "Batch job not found"}, status=404)
                return
            seen_pairs: set[tuple[str, str]] = set()
            merged_entities: list[dict[str, Any]] = []
            for it in items:
                if it.get("status") != "done":
                    continue
                for r in (it.get("replacements") or []):
                    orig = str(r.get("original") or "").strip()
                    rep = str(r.get("replacement") or "").strip()
                    if not orig or not rep:
                        continue
                    key = (orig, rep)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    merged_entities.append({
                        "original": orig,
                        "replacement": rep,
                        "category": r.get("category") or "other",
                        "role": r.get("role") or "party",
                    })
            ledger_obj = {
                "version": "1.0",
                "mode": "ai",
                "batch_id": batch_id,
                "entities": merged_entities,
            }
            qs = urllib.parse.parse_qs(parsed.query)
            if qs.get("download", ["0"])[0] == "1":
                raw_json = json.dumps(ledger_obj, ensure_ascii=False, indent=2).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw_json)))
                self.send_header("Content-Disposition", 'attachment; filename="batch_unified.ledger.json"')
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw_json)
                return
            self._send_json({"ok": True, "ledger": ledger_obj, "count": len(merged_entities)})
            return

        if path.startswith("/api/task-text/"):
            task_id = path.split("/")[-1]
            if not re.match(r"^[a-f0-9]{12}$", task_id):
                self._send_json({"ok": False, "error": "Invalid task ID"}, status=400)
                return
            task_dir = WEB_TASKS_DIR / task_id
            meta_file = task_dir / "meta.json"
            if not meta_file.is_file():
                self._send_json({"ok": False, "error": "任务已过期或不存在"}, status=404)
                return
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                out_p = task_dir / meta.get("output_filename", "")
                if not out_p.is_file():
                    self._send_json({"ok": False, "error": "脱敏输出文件不存在"}, status=404)
                    return
                txt = _extract(out_p)
                self._send_json({"ok": True, "text": txt, "char_count": len(txt)})
            except Exception as exc:
                self._send_json({"ok": False, "error": f"正文提取失败: {exc}"}, status=500)
            return

        if path.startswith("/api/batch-item-text/"):
            parts = [p for p in path.split("/") if p]
            if len(parts) >= 4:
                batch_id, idx_str = parts[2], parts[3]
                if re.match(r"^[a-f0-9]{12}$", batch_id) and idx_str.isdigit():
                    with _BATCH_LOCK:
                        job = BATCH_JOBS.get(batch_id)
                        items = list(job.get("items") or []) if job else []
                    idx = int(idx_str)
                    if 0 <= idx < len(items):
                        out_p = Path(items[idx].get("out_path") or "")
                        if out_p.is_file():
                            try:
                                txt = _extract(out_p)
                                self._send_json({"ok": True, "text": txt, "char_count": len(txt)})
                                return
                            except Exception as exc:
                                self._send_json({"ok": False, "error": f"正文提取失败: {exc}"}, status=500)
                                return
            self._send_json({"ok": False, "error": "批量文件不存在"}, status=404)
            return

        if path.startswith("/api/download-batch-item/"):
            parts = [p for p in path.split("/") if p]
            # /api/download-batch-item/<batch_id>/<idx>
            if len(parts) >= 4:
                batch_id, idx_str = parts[2], parts[3]
                if re.match(r"^[a-f0-9]{12}$", batch_id) and idx_str.isdigit():
                    with _BATCH_LOCK:
                        job = BATCH_JOBS.get(batch_id)
                        items = list(job.get("items") or []) if job else []
                    idx = int(idx_str)
                    if 0 <= idx < len(items):
                        out_p = Path(items[idx].get("out_path") or "")
                        dl_name = items[idx].get("out_filename") or out_p.name
                        if out_p.is_file():
                            self._send_file(out_p, dl_name)
                            return
            self.send_error(HTTPStatus.NOT_FOUND, "Batch item file not found")
            return

        if path.startswith("/api/download/"):
            parts = [p for p in path.split("/") if p]
            # /api/download/<task_id>/<kind>
            if len(parts) >= 4:
                task_id = parts[2]
                kind = parts[3]
                if not re.match(r"^[a-f0-9]{12}$", task_id):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid task ID")
                    return
                task_dir = WEB_TASKS_DIR / task_id
                meta_file = task_dir / "meta.json"
                if not meta_file.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Task expired or not found")
                    return
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Invalid task meta")
                    return

                if kind == "file":
                    out_path = task_dir / meta.get("output_filename", "output")
                    dl_name = meta.get("download_filename", out_path.name)
                    self._send_file(out_path, dl_name)
                    return
                elif kind == "audit":
                    audit_path = task_dir / meta.get("audit_filename", "audit.md")
                    dl_name = meta.get("audit_download_name", "audit.md")
                    self._send_file(audit_path, dl_name, content_type="text/markdown; charset=utf-8")
                    return
                elif kind == "ledger":
                    ledger_path = Path(meta.get("ledger_path", ""))
                    if not ledger_path.is_file():
                        ledger_path = task_dir / meta.get("ledger_filename", "ledger.json")
                    dl_name = meta.get("ledger_download_name", "ledger.json")
                    self._send_file(ledger_path, dl_name, content_type="application/json; charset=utf-8")
                    return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        if not self._check_request_origin():
            return
        _cleanup_expired_web_tasks()
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        content_type = self.headers.get("Content-Type", "")
        content_length = int(self.headers.get("Content-Length", 0))

        if content_length > 150 * 1024 * 1024:  # 150 MB safety limit
            self._send_json({"ok": False, "error": "文件过大：单次上传总大小上限 150MB。多选时请分批上传，或先拆分大文件。"}, status=413)
            return

        body_bytes = self.rfile.read(content_length)

        if path == "/api/inspect":
            form, files = parse_multipart(content_type, body_bytes)
            file_item = files.get("file")
            if not file_item:
                self._send_json({"ok": False, "error": "未接收到上传文件"}, status=400)
                return

            filename = _safe_filename(file_item["filename"])
            suffix = Path(filename).suffix.lower()
            content = file_item["content"]
            size = len(content)

            is_pdf = suffix == ".pdf"
            is_docx = suffix == ".docx"
            page_count = 0
            has_text_layer = True
            mixed_scan_pages: list[int] = []
            preview = ""

            try:
                if is_pdf:
                    import pymupdf as fitz

                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                        tmp.write(content)
                        tmp_path = Path(tmp.name)
                    try:
                        with fitz.open(str(tmp_path)) as doc:
                            page_count = len(doc)
                        text, scan_pages = pdf_io.extract_text_with_scan_pages(tmp_path)
                        has_text = bool(text.strip())
                        has_text_layer = has_text and not scan_pages
                        if has_text:
                            mixed_scan_pages = scan_pages
                        preview = text.strip()[:400]
                    finally:
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass
                elif is_docx:
                    from .formats import docx_io

                    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
                        tmp.write(content)
                        tmp_path = Path(tmp.name)
                    try:
                        text = docx_io.extract_text(tmp_path)
                        preview = text.strip()[:400]
                        page_count = 1  # docx doesn't expose fixed page count without Word engine
                    finally:
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass
                else:
                    text = content.decode("utf-8", errors="replace")
                    preview = text.strip()[:400]
            except Exception as exc:
                self._send_json({"ok": False, "error": f"文档预检解析失败: {exc}"}, status=400)
                return

            self._send_json({
                "ok": True,
                "filename": filename,
                "suffix": suffix,
                "size": size,
                "size_formatted": _format_size(size),
                "is_pdf": is_pdf,
                "is_docx": is_docx,
                "page_count": page_count,
                "has_text_layer": has_text_layer,
                "mixed_scan_pages": mixed_scan_pages,
                "preview": preview,
            })
            return

        if path == "/api/ai-extract":
            form, files = parse_multipart(content_type, body_bytes)
            file_item = files.get("file")
            reuse_task_id = (form.get("reuse_task_id") or "").strip()
            src_text = ""

            try:
                if file_item:
                    safe_name = _safe_filename(file_item["filename"])
                    suffix = Path(safe_name).suffix.lower() or ".txt"
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                        tmp.write(file_item["content"])
                        tmp_path = Path(tmp.name)
                    try:
                        if suffix == ".pdf":
                            from .formats import universal_pdf
                            src_text = _extract(tmp_path)
                            if not src_text.strip():
                                src_text, _ = universal_pdf.extract_universal_pdf(tmp_path)
                        else:
                            src_text = _extract(tmp_path)
                    finally:
                        tmp_path.unlink(missing_ok=True)
                elif re.match(r"^[a-f0-9]{12}$", reuse_task_id):
                    prev_dir = WEB_TASKS_DIR / reuse_task_id
                    prev_meta_file = prev_dir / "meta.json"
                    if prev_meta_file.is_file():
                        prev_meta = json.loads(prev_meta_file.read_text(encoding="utf-8"))
                        prev_in = prev_dir / prev_meta.get("input_filename", "")
                        if prev_in.is_file():
                            if prev_in.suffix.lower() == ".pdf":
                                from .formats import universal_pdf
                                prev_cache = prev_dir / "ocr_cache.json"
                                cached = universal_pdf.load_ocr_cache(prev_cache)
                                if cached is not None:
                                    src_text = cached[0]
                                else:
                                    src_text = _extract(prev_in)
                                    if not src_text.strip():
                                        src_text, ocr_boxes = universal_pdf.extract_universal_pdf(prev_in)
                                        if ocr_boxes:
                                            universal_pdf.save_ocr_cache(prev_cache, src_text, ocr_boxes)
                            else:
                                src_text = _extract(prev_in)
            except Exception as exc:
                self._send_json({"ok": False, "error": f"文档文本提取失败: {exc}"}, status=400)
                return

            if not src_text.strip():
                self._send_json({"ok": False, "error": "未能提取到有效文本（扫描件不支持直接文本推理）"}, status=400)
                return

            try:
                model_used, ai_entities = _ai_extract_entities(src_text)
                self._send_json({
                    "ok": True,
                    "model": model_used,
                    "entities": ai_entities,
                })
            except Exception as exc:
                self._send_json({"ok": False, "error": f"AI 模型识别失败: {exc}"}, status=500)
            return

        if path == "/api/batch-manual-redact":
            try:
                payload = json.loads(body_bytes.decode("utf-8"))
            except Exception:
                self._send_json({"ok": False, "error": "无效 JSON"}, status=400)
                return
            batch_id = str(payload.get("batch_id") or "").strip()
            idx = int(payload.get("idx", -1))
            manual_boxes = payload.get("manual_boxes") or []
            if not re.match(r"^[a-f0-9]{12}$", batch_id) or idx < 0 or not manual_boxes:
                self._send_json({"ok": False, "error": "参数无效或未提供涂黑框"}, status=400)
                return
            with _BATCH_LOCK:
                job = BATCH_JOBS.get(batch_id)
                items = list(job.get("items") or []) if job else []
                cfg = dict(job.get("config") or {}) if job else {}
            if not (0 <= idx < len(items)):
                self._send_json({"ok": False, "error": "批量文件索引不存在"}, status=404)
                return
            out_p = Path(items[idx].get("out_path") or "")
            if out_p.suffix.lower() != ".pdf" or not out_p.is_file():
                self._send_json({"ok": False, "error": "仅「直接 PDF 脱敏」输出支持手动补涂黑"}, status=400)
                return
            try:
                import pymupdf as fitz
                from .formats.universal_pdf import _apply_manual_boxes

                batch_dir = WEB_TASKS_DIR / batch_id
                out_dir = Path(cfg.get("out_dir") or (batch_dir / "out"))
                doc = fitz.open(str(out_p))
                try:
                    _apply_manual_boxes(doc, manual_boxes)
                    tmp_pdf = out_p.with_name(out_p.stem + ".__manual_tmp__.pdf")
                    doc.save(str(tmp_pdf), deflate=True, garbage=3)
                finally:
                    doc.close()
                tmp_pdf.replace(out_p)
                _rebuild_batch_zip(batch_dir, out_dir)
                self._send_json({"ok": True})
            except Exception as exc:
                self._send_json({"ok": False, "error": f"手动涂黑失败: {exc}"}, status=500)
            return

        if path == "/api/batch-item-redact":
            try:
                payload = json.loads(body_bytes.decode("utf-8"))
            except Exception:
                self._send_json({"ok": False, "error": "无效 JSON"}, status=400)
                return
            batch_id = str(payload.get("batch_id") or "").strip()
            idx = int(payload.get("idx", -1))
            custom_entities = payload.get("entities") or []
            preserve_list = [str(p).strip() for p in (payload.get("preserve") or []) if str(p).strip()]
            if not re.match(r"^[a-f0-9]{12}$", batch_id) or idx < 0:
                self._send_json({"ok": False, "error": "参数无效"}, status=400)
                return
            with _BATCH_LOCK:
                job = BATCH_JOBS.get(batch_id)
                items = list(job.get("items") or []) if job else []
                cfg = dict(job.get("config") or {}) if job else {}
            if not (0 <= idx < len(items)):
                self._send_json({"ok": False, "error": "批量文件索引不存在"}, status=404)
                return
            item = dict(items[idx])
            out_p = Path(item.get("out_path") or "")
            src_p = Path(item.get("src_path") or "")
            eff_src = Path(item.get("effective_src") or "")
            if not eff_src.is_file():
                eff_src = src_p
            if not eff_src.is_file() or not out_p:
                self._send_json({"ok": False, "error": "源文件已过期，请重新批量上传"}, status=404)
                return
            ocr_cache_p = Path(item.get("ocr_cache_path") or "") if item.get("ocr_cache_path") else None
            try:
                batch_dir = WEB_TASKS_DIR / batch_id
                out_dir = Path(cfg.get("out_dir") or (batch_dir / "out"))
                work_root = Path(cfg.get("work_root") or (batch_dir / ".redactor"))
                preserve_set = set(preserve_list) | set(cfg.get("preserve_raw") or [])

                # 合并批量基础统一实体 + 本文件自定义实体（本文件自定义优先，且排除本文件保留原文项）
                merged_map: dict[str, dict[str, Any]] = {}
                base_ent_str = cfg.get("effective_entities") or ""
                if base_ent_str and Path(base_ent_str).is_file():
                    try:
                        base_data = json.loads(Path(base_ent_str).read_text(encoding="utf-8"))
                        base_rows = base_data.get("entities") if isinstance(base_data, dict) else base_data
                        for row in (base_rows or []):
                            orig = str(row.get("original") or "").strip()
                            if orig and not any(orig == p or orig in p for p in preserve_set):
                                merged_map[orig] = dict(row)
                    except Exception:
                        pass
                for ce in custom_entities:
                    if not isinstance(ce, dict):
                        continue
                    orig = str(ce.get("original") or "").strip()
                    if not orig or orig in preserve_set:
                        continue
                    merged_map[orig] = {
                        "original": orig,
                        "replacement": str(ce.get("replacement") or "").strip(),
                        "category": str(ce.get("category") or "other").strip(),
                        "role": str(ce.get("role") or "party").strip(),
                        "source": str(ce.get("source") or "manual").strip(),
                    }

                item_ent_path: Path | None = None
                if merged_map:
                    item_ent_path = work_root / f"{idx}_item_entities.json"
                    item_ent_path.write_text(
                        json.dumps({"entities": list(merged_map.values())}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

                res = redact_file(
                    input_path=eff_src,
                    mode=cfg.get("mode", "ai"),
                    profile=cfg.get("profile"),
                    output_path=out_p,
                    entities_path=item_ent_path,
                    preserve=sorted(preserve_set) if preserve_set else None,
                    work_dir=work_root,
                    keep_categories=set(cfg.get("keep_raw") or []) or None,
                    extra_categories=set(cfg.get("extra_raw") or []) or None,
                    auto_confident=bool(cfg.get("auto_confident", True)),
                    allowlist=set(cfg.get("allowlist") or []) or None,
                    ledger_beside_output=True,
                    redact_court_staff=cfg.get("redact_court_staff"),
                    redact_seals=cfg.get("redact_seals"),
                    ocr_cache_path=ocr_cache_p,
                    sidecar_stem=f"{idx}_{out_p.name}",
                )
                try:
                    if src_p.suffix.lower() == ".pdf" and ocr_cache_p:
                        from .formats import universal_pdf
                        cached_cnt = universal_pdf.load_ocr_cache(ocr_cache_p)
                        src_txt_cnt = cached_cnt[0] if cached_cnt else _extract(eff_src)
                    else:
                        src_txt_cnt = _extract(eff_src)
                except Exception:
                    src_txt_cnt = ""
                ser = _serialize_redact_result(res, src_txt_cnt)

                with _BATCH_LOCK:
                    it = BATCH_JOBS[batch_id]["items"][idx]
                    it.update(ser)
                    it["custom_entities"] = list(custom_entities)
                    it["preserve"] = list(preserve_list)
                    if payload.get("ai_scanned") is True:
                        it["ai_scanned"] = True
                    updated_snap = dict(it)

                _rebuild_batch_zip(batch_dir, out_dir)
                self._send_json({"ok": True, "item": updated_snap})
            except Exception as exc:
                self._send_json({"ok": False, "error": f"更新该文件脱敏失败: {exc}"}, status=500)
            return

        if path == "/api/batch-item-ai-extract":
            try:
                payload = json.loads(body_bytes.decode("utf-8"))
            except Exception:
                self._send_json({"ok": False, "error": "无效 JSON"}, status=400)
                return
            batch_id = str(payload.get("batch_id") or "").strip()
            idx = int(payload.get("idx", -1))
            if not re.match(r"^[a-f0-9]{12}$", batch_id) or idx < 0:
                self._send_json({"ok": False, "error": "参数无效"}, status=400)
                return
            with _BATCH_LOCK:
                job = BATCH_JOBS.get(batch_id)
                items = list(job.get("items") or []) if job else []
            if not (0 <= idx < len(items)):
                self._send_json({"ok": False, "error": "批量文件索引不存在"}, status=404)
                return
            it = items[idx]
            src_p = Path(it.get("src_path") or "")
            eff_src = Path(it.get("effective_src") or "")
            ocr_cache_p = Path(it.get("ocr_cache_path") or "") if it.get("ocr_cache_path") else None
            src_text = ""
            try:
                if src_p.suffix.lower() == ".pdf" and ocr_cache_p:
                    from .formats import universal_pdf
                    cached = universal_pdf.load_ocr_cache(ocr_cache_p)
                    if cached is not None:
                        src_text = cached[0]
                if not src_text.strip() and eff_src.is_file():
                    src_text = _extract(eff_src)
                if not src_text.strip() and src_p.is_file():
                    src_text = _extract(src_p)
            except Exception as exc:
                self._send_json({"ok": False, "error": f"文本提取失败: {exc}"}, status=400)
                return
            if not src_text.strip():
                self._send_json({"ok": False, "error": "未能提取到有效文本"}, status=400)
                return
            try:
                model_used, ai_entities = _ai_extract_entities(src_text)
                self._send_json({"ok": True, "model": model_used, "entities": ai_entities})
            except Exception as exc:
                self._send_json({"ok": False, "error": f"AI 模型识别失败: {exc}"}, status=500)
            return

        if path == "/api/glossaries":
            try:
                payload = json.loads(body_bytes.decode("utf-8"))
                rec = _save_glossary(
                    str(payload.get("name") or ""),
                    list(payload.get("entities") or []),
                    str(payload.get("allowlist") or ""),
                )
                self._send_json({"ok": True, "glossary": rec, "glossaries": _list_glossaries()})
            except Exception as exc:
                self._send_json({"ok": False, "error": f"保存词库失败: {exc}"}, status=400)
            return

        if path == "/api/glossaries/delete":
            try:
                payload = json.loads(body_bytes.decode("utf-8"))
                _delete_glossary(str(payload.get("name") or ""))
                self._send_json({"ok": True, "glossaries": _list_glossaries()})
            except Exception as exc:
                self._send_json({"ok": False, "error": f"删除词库失败: {exc}"}, status=400)
            return

        if path == "/api/redact-batch-paths":
            # 高性能批量：只接收本地文件路径，避免 base64 大字符串阻塞 WebView
            expected_tok = os.environ.get("LEGAL_REDACTOR_TOKEN", "")
            if expected_tok and self.headers.get("X-LR-Token", "") != expected_tok:
                self._send_json({"ok": False, "error": "Unauthorized local path access"}, status=403)
                return
            try:
                payload = json.loads(body_bytes.decode("utf-8"))
            except Exception:
                self._send_json({"ok": False, "error": "无效 JSON"}, status=400)
                return
            paths = payload.get("paths") or []
            if not paths:
                self._send_json({"ok": False, "error": "未收到文件路径"}, status=400)
                return
            try:
                mode, profile = _resolve_web_mode_profile(
                    str(payload.get("mode", "ai")), payload.get("profile")
                )
            except Exception as exc:
                self._send_json({"ok": False, "error": f"无效的脱敏模式/配置: {exc}"}, status=400)
                return
            auto_confident = bool(payload.get("auto_confident", True))
            keep_raw = payload.get("keep_categories") or []
            extra_raw = payload.get("extra_categories") or []
            preserve_raw = payload.get("preserve") or []
            allowlist_raw = str(payload.get("allowlist") or "")
            redact_seals_val = payload.get("redact_seals")
            redact_seals = bool(redact_seals_val) if redact_seals_val is not None else None
            redact_court_staff_val = payload.get("redact_court_staff")
            redact_court_staff = bool(redact_court_staff_val) if redact_court_staff_val is not None else None
            pdf_to_docx_mode = bool(payload.get("pdf_to_docx", True))
            use_ai_model_paths = bool(payload.get("use_ai_model", False))
            base_entities_paths = payload.get("entities") or []
            if isinstance(base_entities_paths, dict):
                base_entities_paths = list(base_entities_paths.get("entities") or [])

            batch_id = uuid.uuid4().hex[:12]
            batch_dir = WEB_TASKS_DIR / batch_id
            src_dir = batch_dir / "src"
            out_dir = batch_dir / "out"
            src_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            allowlist_files: list[Path] | None = None
            if allowlist_raw.strip():
                af = batch_dir / "allow.txt"
                af.write_text(allowlist_raw, encoding="utf-8")
                allowlist_files = [af]

            import shutil as _sh
            copied = 0
            for raw_path in paths:
                pth = Path(str(raw_path)).expanduser()
                if not pth.is_file():
                    continue
                base_name = Path(str(raw_path)).name
                safe_name = re.sub(r"[^\w\u4e00-\u9fff.\-]", "_", base_name) or "doc"
                target = src_dir / safe_name
                n = 1
                while target.exists():
                    target = target.with_name(f"{Path(safe_name).stem}_{n}{Path(safe_name).suffix}")
                    n += 1
                try:
                    _sh.copy2(pth, target)
                    copied += 1
                except OSError:
                    continue
            if copied == 0:
                self._send_json({"ok": False, "error": "没有可读取的文件"}, status=400)
                return

            with _BATCH_LOCK:
                BATCH_JOBS[batch_id] = {
                    "batch_id": batch_id,
                    "total": copied,
                    "done": 0,
                    "stage": "正在准备批量任务…",
                    "items": [],
                    "files": [],
                    "skipped": [],
                    "finished": False,
                    "error": "",
                    "download_batch_url": "",
                }

            threading.Thread(
                target=_run_batch_job,
                args=(batch_id, src_dir, out_dir, batch_dir),
                kwargs={
                    "mode": mode,
                    "profile": profile,
                    "auto_confident": auto_confident,
                    "keep_raw": keep_raw,
                    "extra_raw": extra_raw,
                    "preserve_raw": preserve_raw,
                    "allowlist_files": allowlist_files,
                    "redact_seals": redact_seals,
                    "redact_court_staff": redact_court_staff,
                    "pdf_to_docx_mode": pdf_to_docx_mode,
                    "base_entities": base_entities_paths or None,
                    "use_ai_model": use_ai_model_paths,
                },
                daemon=True,
            ).start()

            self._send_json({"ok": True, "batch_id": batch_id, "async": True})
            return

        if path == "/api/redact-batch":
            ctype = self.headers.get("Content-Type", "")
            form, files = parse_multipart(ctype, body_bytes)
            all_files = files.get("__all__", [])
            if not all_files:
                self._send_json({"ok": False, "error": "未收到文件"}, status=400)
                return

            try:
                mode, profile = _resolve_web_mode_profile(
                    form.get("mode", "ai"), form.get("profile")
                )
            except Exception as exc:
                self._send_json({"ok": False, "error": f"无效的脱敏模式/配置: {exc}"}, status=400)
                return

            batch_id = uuid.uuid4().hex[:12]
            batch_dir = WEB_TASKS_DIR / batch_id
            batch_dir.mkdir(parents=True, exist_ok=True)
            src_dir = batch_dir / "src"
            out_dir = batch_dir / "out"
            src_dir.mkdir(exist_ok=True)
            out_dir.mkdir(exist_ok=True)

            auto_confident = form.get("auto_confident", "true").lower() == "true"
            pdf_to_docx_mode = form.get("pdf_to_docx", "true").lower() == "true"
            use_ai_model_mp = form.get("use_ai_model", "false").lower() == "true"
            redact_seals = (
                True if form.get("redact_seals") == "true"
                else (False if form.get("redact_seals") == "false" else None)
            )
            redact_court_staff = (
                True if form.get("redact_court_staff") == "true"
                else (False if form.get("redact_court_staff") == "false" else None)
            )
            keep_raw = [c.strip() for c in form.get("keep_categories", "").split(",") if c.strip()]
            extra_raw = [c.strip() for c in form.get("extra_categories", "").split(",") if c.strip()]
            preserve_raw = [v.strip() for v in form.get("preserve", "").split("\n") if v.strip()]
            allowlist_raw = form.get("allowlist", "")
            allowlist_files_mp: list[Path] | None = None
            if allowlist_raw.strip():
                af = batch_dir / "allow.txt"
                af.write_text(allowlist_raw, encoding="utf-8")
                allowlist_files_mp = [af]
            base_entities_mp: list[dict[str, Any]] = []
            ents_mp_raw = (form.get("entities") or "").strip()
            if ents_mp_raw:
                try:
                    parsed_mp = json.loads(ents_mp_raw)
                    base_entities_mp = list(parsed_mp.get("entities") or []) if isinstance(parsed_mp, dict) else list(parsed_mp)
                except Exception:
                    base_entities_mp = []

            saved: list[Path] = []
            for _item in all_files:
                fname = _item.get("filename") or "doc"
                data = _item.get("content") or b""
                # 保留文件夹下的相对子目录（来自"选择文件夹"），
                # 但清洗每段名称中的危险字符，并阻止路径穿越
                parts = [re.sub(r"[^\w\u4e00-\u9fff.\-]", "_", seg) or "_"
                         for seg in fname.replace("\\", "/").split("/") if seg not in ("", ".", "..")]
                if not parts:
                    parts = ["doc"]
                safe = Path(*parts)
                target = src_dir / safe
                n = 1
                while target.exists():
                    target = target.with_name(f"{target.stem}_{n}{target.suffix}")
                    n += 1
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                saved.append(target)

            with _BATCH_LOCK:
                BATCH_JOBS[batch_id] = {
                    "batch_id": batch_id,
                    "total": len(saved),
                    "done": 0,
                    "stage": "正在准备批量任务…",
                    "items": [],
                    "files": [],
                    "skipped": [],
                    "finished": False,
                    "error": "",
                    "download_batch_url": "",
                }

            threading.Thread(
                target=_run_batch_job,
                args=(batch_id, src_dir, out_dir, batch_dir),
                kwargs={
                    "mode": mode,
                    "profile": profile,
                    "auto_confident": auto_confident,
                    "keep_raw": keep_raw,
                    "extra_raw": extra_raw,
                    "preserve_raw": preserve_raw,
                    "allowlist_files": allowlist_files_mp,
                    "redact_seals": redact_seals,
                    "redact_court_staff": redact_court_staff,
                    "pdf_to_docx_mode": pdf_to_docx_mode,
                    "base_entities": base_entities_mp or None,
                    "use_ai_model": use_ai_model_mp,
                },
                daemon=True,
            ).start()

            self._send_json({"ok": True, "batch_id": batch_id, "async": True})
            return

        if path == "/api/redact-file":
            form, files = parse_multipart(content_type, body_bytes)
            file_item = files.get("file")
            reuse_task_id = (form.get("reuse_task_id") or "").strip()
            safe_name = ""
            content = b""

            if file_item:
                safe_name = _safe_filename(file_item["filename"])
                content = file_item["content"]
            elif re.match(r"^[a-f0-9]{12}$", reuse_task_id):
                prev_dir = WEB_TASKS_DIR / reuse_task_id
                prev_meta_file = prev_dir / "meta.json"
                if prev_meta_file.is_file():
                    try:
                        prev_meta = json.loads(prev_meta_file.read_text(encoding="utf-8"))
                        prev_in = prev_dir / prev_meta.get("input_filename", "")
                        if prev_in.is_file():
                            safe_name = prev_in.name
                            content = prev_in.read_bytes()
                    except Exception:
                        pass

            if not safe_name or not content:
                self._send_json({"ok": False, "error": "未接收到上传文件或原任务已过期，请重新选择文件"}, status=400)
                return

            try:
                mode, profile = _resolve_web_mode_profile(
                    form.get("mode", "ai"), form.get("profile")
                )
            except Exception as exc:
                self._send_json({"ok": False, "error": f"无效的脱敏模式/配置: {exc}"}, status=400)
                return
            auto_confident = form.get("auto_confident", "true").lower() == "true"
            use_ai_model = form.get("use_ai_model", "false").lower() == "true"
            pdf_to_docx_mode = form.get("pdf_to_docx", "true").lower() == "true"
            redact_seals = (
                True if form.get("redact_seals") == "true"
                else (False if form.get("redact_seals") == "false" else None)
            )
            redact_court_staff = (
                True if form.get("redact_court_staff") == "true"
                else (False if form.get("redact_court_staff") == "false" else None)
            )
            ocr_images = form.get("ocr_images", "auto")

            keep_categories_raw = form.get("keep_categories", "")
            extra_categories_raw = form.get("extra_categories", "")
            preserve_raw = form.get("preserve", "")
            entities_raw = form.get("entities", "")
            allowlist_raw = form.get("allowlist", "")

            keep_cats = [c.strip() for c in keep_categories_raw.split(",") if c.strip()]
            extra_cats = [c.strip() for c in extra_categories_raw.split(",") if c.strip()]
            preserve_list = [p.strip() for p in preserve_raw.splitlines() if p.strip()]

            task_id = uuid.uuid4().hex[:12]
            progress_id = re.sub(r"[^a-zA-Z0-9_-]", "", (form.get("progress_id") or "").strip())[:32]
            task_dir = WEB_TASKS_DIR / task_id
            task_dir.mkdir(parents=True, exist_ok=True)

            in_path = task_dir / safe_name
            in_path.write_bytes(content)

            rotated_pages_list: list[int] = []
            ocr_cache_path = task_dir / "ocr_cache.json"
            prev_converted_docx: Path | None = None
            if re.match(r"^[a-f0-9]{12}$", reuse_task_id):
                _set_task_progress(progress_id, "正在复用已解析文档结构并准备重算…")
                prev_cache = WEB_TASKS_DIR / reuse_task_id / "ocr_cache.json"
                if prev_cache.is_file():
                    shutil.copy2(prev_cache, ocr_cache_path)
                cand_conv = WEB_TASKS_DIR / reuse_task_id / f"{in_path.stem}.converted.docx"
                if cand_conv.is_file():
                    prev_converted_docx = cand_conv
            elif in_path.suffix.lower() == ".pdf":
                _set_task_progress(progress_id, "正在检测并校正 PDF 旋转页面…")
                try:
                    from .formats import pdf_orient
                    fixed_pdf, rot_map = pdf_orient.normalize_pdf_orientation(
                        in_path, task_dir / f"{in_path.stem}.oriented.pdf"
                    )
                    if fixed_pdf != in_path and fixed_pdf.is_file():
                        shutil.copy2(fixed_pdf, in_path)
                    if rot_map:
                        rotated_pages_list = sorted(rot_map.keys())
                except Exception:
                    pass
            else:
                _set_task_progress(progress_id, "正在读取文档内容…")

            manual_boxes_raw = (form.get("manual_boxes") or "").strip()
            manual_boxes: list[dict[str, Any]] = []
            if manual_boxes_raw:
                try:
                    manual_boxes = json.loads(manual_boxes_raw)
                except Exception:
                    manual_boxes = []

            merged_entities: list[dict[str, Any]] = []
            if entities_raw.strip():
                try:
                    parsed_entities = json.loads(entities_raw)
                    if isinstance(parsed_entities, dict):
                        merged_entities = list(parsed_entities.get("entities") or [])
                    elif isinstance(parsed_entities, list):
                        merged_entities = list(parsed_entities)
                except Exception as exc:
                    if progress_id:
                        with _PROGRESS_LOCK:
                            TASK_PROGRESS.pop(progress_id, None)
                    self._send_json({"ok": False, "error": f"自定义实体 JSON 格式有误: {exc}"}, status=400)
                    return

            if use_ai_model and _ollama_status().get("available"):
                try:
                    if in_path.suffix.lower() == ".pdf":
                        from .formats import universal_pdf
                        cached = universal_pdf.load_ocr_cache(ocr_cache_path)
                        if cached is not None:
                            ai_src_text = cached[0]
                        else:
                            _set_task_progress(progress_id, "正在提取 PDF 文字（扫描页将自动执行本地 RapidOCR 识别）…")
                            ai_src_text, ocr_boxes = universal_pdf.extract_universal_pdf(
                                in_path, flatten_form=(mode == "production")
                            )
                            if ocr_boxes:
                                universal_pdf.save_ocr_cache(ocr_cache_path, ai_src_text, ocr_boxes)
                    else:
                        ai_src_text = _extract(in_path)
                    if ai_src_text.strip():
                        _set_task_progress(progress_id, "正在调用本地大模型 (qwen3:8b) 深度识别人名与机构…")
                        _, ai_ents = _ai_extract_entities(ai_src_text)
                        existing_orig = {str(e.get("original") or "").strip() for e in merged_entities}
                        preserve_set_tmp = set(preserve_list)
                        for ae in ai_ents:
                            orig_val = str(ae.get("original") or "").strip()
                            if orig_val and orig_val not in existing_orig and orig_val not in preserve_set_tmp:
                                merged_entities.append(ae)
                                existing_orig.add(orig_val)
                except Exception:
                    pass

            entities_path: Path | None = None
            if merged_entities:
                entities_path = task_dir / "entities.json"
                entities_path.write_text(
                    json.dumps({"entities": merged_entities}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

            allowlist_files: list[Path] | None = None
            if allowlist_raw.strip():
                allow_file = task_dir / "allow.txt"
                allow_file.write_text(allowlist_raw, encoding="utf-8")
                allowlist_files = [allow_file]

            suffix = in_path.suffix.lower()
            stem = in_path.stem

            # 若开启 PDF -> Word 转换，先转为流式 .docx 再脱敏，彻底避免 PDF 遮字
            effective_in_path = in_path
            if suffix == ".pdf" and pdf_to_docx_mode:
                from .formats import pdf_to_docx
                converted_docx = task_dir / f"{stem}.converted.docx"
                if prev_converted_docx is not None and prev_converted_docx.is_file():
                    shutil.copy2(prev_converted_docx, converted_docx)
                else:
                    is_vec_pdf, _ = pdf_to_docx._is_pure_vector_pdf(in_path)
                    _set_task_progress(
                        progress_id,
                        "正在将矢量 PDF 转为 Word (.docx) 格式…"
                        if is_vec_pdf
                        else "正在通过本地 RapidOCR 识别扫描件文字并转为 Word (.docx)…",
                    )
                    pdf_to_docx.convert_pdf_to_docx(in_path, converted_docx, ocr_cache_path=ocr_cache_path)
                effective_in_path = converted_docx
                suffix = ".docx"
            elif suffix == ".pdf":
                from .formats import pdf_to_docx
                is_vec_pdf, _ = pdf_to_docx._is_pure_vector_pdf(in_path)
                _set_task_progress(
                    progress_id,
                    "正在直接对 PDF 执行规则匹配与原位脱敏…"
                    if is_vec_pdf
                    else "正在对扫描件 PDF 进行本地 RapidOCR 识别与原位脱敏…",
                )
            else:
                _set_task_progress(progress_id, "正在执行本地规则匹配与脱敏替换…")

            out_name = f"{stem}.redacted{suffix}"
            out_path = task_dir / out_name

            # Standard redaction pipeline
            try:
                if suffix == ".docx" and in_path.suffix.lower() == ".pdf":
                    _set_task_progress(progress_id, "正在对转换后的 Word (.docx) 执行规则脱敏与替身替换…")
                res = redact_file(
                    input_path=effective_in_path,
                    mode=mode,
                    output_path=out_path,
                    entities_path=entities_path,
                    preserve=preserve_list,
                    work_dir=task_dir,
                    keep_categories=keep_cats,
                    extra_categories=extra_cats,
                    auto_confident=auto_confident,
                    allowlist_files=allowlist_files,
                    profile=profile,
                    redact_court_staff=redact_court_staff,
                    redact_seals=redact_seals,
                    ocr_cache_path=ocr_cache_path,
                    manual_boxes=manual_boxes or None,
                    ocr_images=ocr_images,
                )

                try:
                    if in_path.suffix.lower() == ".pdf":
                        from .formats import universal_pdf
                        cached_cnt = universal_pdf.load_ocr_cache(ocr_cache_path)
                        src_text_for_count = cached_cnt[0] if cached_cnt else _extract(in_path)
                    else:
                        src_text_for_count = _extract(in_path)
                except Exception:
                    src_text_for_count = ""

                audit_text = ""
                audit_filename = f"{stem}.audit.md"
                if res.audit_md_path and res.audit_md_path.is_file():
                    audit_filename = res.audit_md_path.name
                    audit_text = res.audit_md_path.read_text(encoding="utf-8", errors="replace")

                ledger_filename = f"{stem}.ledger.json"
                ledger_data: dict[str, Any] = {}
                if res.ledger_path and res.ledger_path.is_file():
                    ledger_filename = res.ledger_path.name
                    try:
                        ledger_data = json.loads(res.ledger_path.read_text(encoding="utf-8"))
                    except Exception:
                        ledger_data = {}

                meta_info = {
                    "task_id": task_id,
                    "input_filename": safe_name,
                    "output_filename": out_name,
                    "download_filename": out_name,
                    "audit_filename": audit_filename,
                    "audit_download_name": f"{stem}.audit.md",
                    "ledger_path": str(res.ledger_path) if res.ledger_path else "",
                    "ledger_filename": ledger_filename,
                    "ledger_download_name": f"{stem}.ledger.json",
                }
                (task_dir / "meta.json").write_text(json.dumps(meta_info, ensure_ascii=False), encoding="utf-8")

                replacements = [
                    {
                        "original": e.original,
                        "replacement": e.replacement,
                        "category": e.category,
                        "role": e.role,
                        "source": e.source,
                        "count": (
                            src_text_for_count.count(e.original)
                            if (src_text_for_count and e.original)
                            else 1
                        ),
                    }
                    for e in res.plan.entities
                ]
                suspects = [
                    {
                        "text": s.text,
                        "category": s.category,
                        "reason": s.reason,
                    }
                    for s in res.suspects
                ]

                warnings_out = list(res.warnings or [])
                if rotated_pages_list:
                    p_str = "、".join(str(p) for p in rotated_pages_list)
                    warnings_out.insert(0, f"已自动将第 {p_str} 页旋转校正为正面后再识别与脱敏")

                self._send_json({
                    "ok": res.ok,
                    "task_id": task_id,
                    "status": res.status,
                    "is_scan": False,
                    "out_filename": out_name,
                    "replacements_count": len(replacements),
                    "total_occurrences": sum(r["count"] for r in replacements),
                    "replacements": replacements,
                    "suspects": suspects,
                    "warnings": warnings_out,
                    "audit_text": audit_text,
                    "ledger": ledger_data,
                    "download_file_url": f"/api/download/{task_id}/file",
                    "download_audit_url": f"/api/download/{task_id}/audit",
                    "download_ledger_url": f"/api/download/{task_id}/ledger",
                })
            except PDFTextLayerError as exc:
                shutil.rmtree(task_dir, ignore_errors=True)
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self._send_json({"ok": False, "error": f"脱敏处理失败: {exc}"}, status=500)
            finally:
                if progress_id:
                    with _PROGRESS_LOCK:
                        TASK_PROGRESS.pop(progress_id, None)
            return

        if path == "/api/redact-text":
            try:
                data = json.loads(body_bytes.decode("utf-8"))
            except Exception:
                self._send_json({"ok": False, "error": "Invalid JSON body"}, status=400)
                return

            text = data.get("text", "")
            if not text.strip():
                self._send_json({"ok": False, "error": "脱敏文本内容不能为空"}, status=400)
                return

            try:
                mode, profile = _resolve_web_mode_profile(
                    str(data.get("mode", "ai")), data.get("profile")
                )
            except Exception as exc:
                self._send_json({"ok": False, "error": f"无效的脱敏模式/配置: {exc}"}, status=400)
                return
            auto_confident = bool(data.get("auto_confident", True))
            keep_cats = data.get("keep_categories", [])
            extra_cats = data.get("extra_categories", [])
            preserve = data.get("preserve", [])

            with tempfile.TemporaryDirectory(prefix="legal-redactor-web-text-") as tmp:
                tmp_dir = Path(tmp)
                in_file = tmp_dir / "input.txt"
                out_file = tmp_dir / "output.txt"
                in_file.write_text(text, encoding="utf-8")

                try:
                    res = redact_file(
                        input_path=in_file,
                        mode=mode,
                        output_path=out_file,
                        work_dir=tmp_dir,
                        keep_categories=keep_cats,
                        extra_categories=extra_cats,
                        auto_confident=auto_confident,
                        preserve=preserve,
                        profile=profile,
                    )
                    redacted_text = out_file.read_text(encoding="utf-8")
                    ledger_data = {}
                    if res.ledger_path and res.ledger_path.is_file():
                        ledger_data = json.loads(res.ledger_path.read_text(encoding="utf-8"))

                    replacements = [
                        {
                            "original": e.original,
                            "replacement": e.replacement,
                            "category": e.category,
                            "role": e.role,
                        }
                        for e in res.plan.entities
                    ]
                    suspects = [
                        {"text": s.text, "category": s.category, "reason": s.reason}
                        for s in res.suspects
                    ]

                    self._send_json({
                        "ok": res.ok,
                        "status": res.status,
                        "redacted_text": redacted_text,
                        "replacements": replacements,
                        "suspects": suspects,
                        "warnings": res.warnings,
                        "ledger": ledger_data,
                    })
                except Exception as exc:
                    self._send_json({"ok": False, "error": f"文本脱敏失败: {exc}"}, status=500)
            return

        if path == "/api/restore-text":
            try:
                data = json.loads(body_bytes.decode("utf-8"))
            except Exception:
                self._send_json({"ok": False, "error": "Invalid JSON body"}, status=400)
                return

            text = data.get("text", "")
            ledger = data.get("ledger")
            if not isinstance(ledger, dict):
                self._send_json({"ok": False, "error": "请提供有效的 ledger 账本对象"}, status=400)
                return

            try:
                restored, warns = restore_text(text, ledger)
                self._send_json({
                    "ok": True,
                    "restored_text": restored,
                    "warnings": warns,
                })
            except Exception as exc:
                self._send_json({"ok": False, "error": f"还原失败: {exc}"}, status=500)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")


def _find_available_port(start_port: int, max_attempts: int = 10) -> int:
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def run_server(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> int:
    actual_port = _find_available_port(port)
    server_address = (host, actual_port)

    try:
        httpd = ThreadingHTTPServer(server_address, WebRequestHandler)
    except OSError as exc:
        print(f"ERROR: 无法绑定本地地址 {host}:{actual_port} ({exc})", file=sys.stderr)
        return 1

    url = f"http://{host}:{actual_port}"
    print("=" * 66)
    print("  中国法律文书本地脱敏助手 · 网页版服务已就绪")
    print("  Local-first Chinese Legal Document Redaction Web UI")
    print("=" * 66)
    print(f"  > 本地访问地址: {url}")
    print(f"  > 运行模式:     100% 本地运算 (127.0.0.1) · 零网络上传")
    print("  > 支持格式:     PDF (矢量文字层 / 扫描件)、Word (.docx)、文本")
    print("  按 Ctrl+C 停止服务")
    print("=" * 66)

    if open_browser:
        def _open():
            time.sleep(0.5)
            try:
                webbrowser.open(url)
            except Exception:
                pass
        threading.Thread(target=_open, daemon=True).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止本地 Web 服务...")
    finally:
        httpd.server_close()
        print("本地 Web 服务已关闭。")
    return 0


HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>法律文件本地脱敏</title>
<style>
:root {
  --bg-canvas: #f5f6f8;
  --bg-surface: #ffffff;
  --bg-subtle: #f8fafc;
  --bg-muted: #f1f5f9;
  --text-main: #0f172a;
  --text-secondary: #475569;
  --text-muted: #64748b;
  --text-faint: #94a3b8;
  --border: #e2e8f0;
  --border-strong: #cbd5e1;
  --brand: #0f172a;
  --brand-hover: #1e293b;
  --brand-fg: #ffffff;
  --accent: #2563eb;
  --accent-hover: #1d4ed8;
  --accent-soft: #eff6ff;
  --accent-border: #bfdbfe;
  --success: #059669;
  --success-bg: #ecfdf5;
  --success-border: #a7f3d0;
  --warning: #d97706;
  --warning-bg: #fffbeb;
  --warning-border: #fde68a;
  --danger: #dc2626;
  --danger-bg: #fef2f2;
  --danger-border: #fecaca;
  --radius-lg: 14px;
  --radius-md: 10px;
  --radius-sm: 8px;
  --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
  --shadow-card: 0 1px 3px rgba(15, 23, 42, 0.05), 0 6px 16px -4px rgba(15, 23, 42, 0.04);
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg-canvas: #0b0f17;
    --bg-surface: #131a26;
    --bg-subtle: #192231;
    --bg-muted: #212c3f;
    --text-main: #f1f5f9;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --text-faint: #64748b;
    --border: #1e293b;
    --border-strong: #334155;
    --brand: #3b82f6;
    --brand-hover: #2563eb;
    --brand-fg: #ffffff;
    --accent: #60a5fa;
    --accent-hover: #93c5fd;
    --accent-soft: rgba(59, 130, 246, 0.14);
    --accent-border: rgba(96, 165, 250, 0.32);
    --success: #34d399;
    --success-bg: rgba(16, 185, 129, 0.12);
    --success-border: rgba(52, 211, 153, 0.28);
    --warning: #fbbf24;
    --warning-bg: rgba(245, 158, 11, 0.12);
    --warning-border: rgba(251, 191, 36, 0.28);
    --danger: #f87171;
    --danger-bg: rgba(239, 68, 68, 0.12);
    --danger-border: rgba(248, 113, 113, 0.28);
    --shadow-card: 0 4px 20px rgba(0, 0, 0, 0.35);
  }
}

* { box-sizing: border-box; margin: 0; padding: 0; }

body {
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  background: var(--bg-canvas);
  color: var(--text-main);
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
  padding: 28px 32px 48px;
}

.container {
  max-width: 1120px;
  margin: 0 auto;
}

.icon {
  width: 16px;
  height: 16px;
  stroke: currentColor;
  stroke-width: 1.75;
  fill: none;
  stroke-linecap: round;
  stroke-linejoin: round;
  flex-shrink: 0;
}
.icon-lg { width: 26px; height: 26px; stroke-width: 1.5; }
.icon-sm { width: 14px; height: 14px; stroke-width: 1.8; }

/* Top Header */
header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  margin-bottom: 24px;
  flex-wrap: wrap;
}

.brand {
  display: flex;
  align-items: center;
  gap: 14px;
}

.brand-mark {
  width: 40px;
  height: 40px;
  border-radius: 11px;
  background: var(--brand);
  color: var(--brand-fg);
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: var(--shadow-sm);
}

.brand-text h1 {
  font-size: 19px;
  font-weight: 650;
  letter-spacing: -0.01em;
  display: flex;
  align-items: center;
  gap: 10px;
}

.author-pill {
  font-size: 11.5px;
  font-weight: 500;
  color: var(--text-secondary);
  background: var(--bg-surface);
  border: 1px solid var(--border);
  padding: 2px 9px;
  border-radius: 999px;
}

.brand-text p {
  font-size: 12.5px;
  color: var(--text-muted);
  margin-top: 2px;
}

.status-group {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  padding: 6px 12px;
  border-radius: 999px;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-secondary);
  box-shadow: var(--shadow-sm);
}

.dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--success);
}
.dot-muted { background: var(--text-faint); }
.dot-warn { background: var(--warning); }

/* Segmented Navigation */
.nav-bar {
  display: inline-flex;
  background: var(--bg-muted);
  padding: 4px;
  border-radius: 11px;
  border: 1px solid var(--border);
  margin-bottom: 22px;
  gap: 2px;
}

.tab-btn {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  background: transparent;
  border: none;
  padding: 8px 16px;
  font-size: 13.5px;
  font-weight: 550;
  color: var(--text-muted);
  cursor: pointer;
  border-radius: 8px;
  transition: all 0.16s ease;
}

.tab-btn:hover {
  color: var(--text-main);
}

.tab-btn.active {
  background: var(--bg-surface);
  color: var(--text-main);
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
}

/* Cards */
.card {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 24px;
  box-shadow: var(--shadow-card);
  margin-bottom: 18px;
}

.card-subtle {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 16px 18px;
}

.section-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-muted);
  letter-spacing: 0.03em;
  margin-bottom: 10px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

/* Mode Cards */
.mode-grid {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 10px;
}

@media (max-width: 900px) {
  .mode-grid { grid-template-columns: repeat(2, 1fr); }
}

.mode-card {
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  border-radius: var(--radius-md);
  padding: 12px 14px;
  cursor: pointer;
  transition: all 0.15s ease;
  text-align: left;
  position: relative;
}

.mode-card:hover {
  border-color: var(--border-strong);
  background: var(--bg-surface);
}

.mode-card.active {
  border-color: var(--accent);
  background: var(--accent-soft);
  box-shadow: 0 0 0 1px var(--accent);
}

.mode-card-title {
  font-size: 13.5px;
  font-weight: 600;
  color: var(--text-main);
  margin-bottom: 3px;
}

.mode-card-desc {
  font-size: 11.5px;
  color: var(--text-muted);
  line-height: 1.4;
}

/* Options Toolbar */
.options-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 14px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
}

.toggle-group {
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
}

.checkbox-label {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 13px;
  color: var(--text-secondary);
  cursor: pointer;
  user-select: none;
}

.checkbox-label input[type="checkbox"] {
  accent-color: var(--accent);
  width: 15px;
  height: 15px;
  cursor: pointer;
}

.drawer-triggers {
  display: flex;
  gap: 8px;
}

.drawer-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  background: transparent;
  border: 1px solid var(--border);
  color: var(--text-secondary);
  font-size: 12.5px;
  font-weight: 500;
  padding: 5px 11px;
  border-radius: 7px;
  cursor: pointer;
  transition: all 0.15s;
}

.drawer-btn:hover, .drawer-btn.open {
  background: var(--bg-muted);
  color: var(--text-main);
  border-color: var(--border-strong);
}

.drawer-panel {
  margin-top: 14px;
  padding: 16px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
}

.cat-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(158px, 1fr));
  gap: 8px;
}

.cat-item {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 12.5px;
  color: var(--text-secondary);
  padding: 7px 10px;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 7px;
  cursor: pointer;
  user-select: none;
}

.cat-item:hover { border-color: var(--border-strong); }
.cat-item input { accent-color: var(--accent); cursor: pointer; }

/* Upload Dropzone */
.dropzone {
  border: 1.5px dashed var(--border-strong);
  border-radius: var(--radius-lg);
  background: var(--bg-subtle);
  padding: 44px 24px;
  text-align: center;
  cursor: pointer;
  transition: all 0.18s ease;
}

.dropzone:hover, .dropzone.dragover {
  border-color: var(--accent);
  background: var(--accent-soft);
}

.dropzone-icon-wrap {
  width: 52px;
  height: 52px;
  border-radius: 14px;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: center;
  margin: 0 auto 14px;
  color: var(--text-secondary);
  box-shadow: var(--shadow-sm);
}

.dropzone:hover .dropzone-icon-wrap {
  color: var(--accent);
  border-color: var(--accent-border);
}

.dropzone-title {
  font-size: 15.5px;
  font-weight: 600;
  color: var(--text-main);
  margin-bottom: 5px;
}

.multi-hint {
  margin-top: 14px;
  padding: 9px 14px;
  display: inline-flex;
  align-items: center;
  gap: 9px;
  background: rgba(37, 99, 235, 0.10);
  border: 1px solid rgba(37, 99, 235, 0.35);
  border-radius: 10px;
  font-size: 12.5px;
  color: var(--text-muted, #94a3b8);
  line-height: 1.5;
  max-width: 100%;
  text-align: left;
}
.pick-actions {
  margin-top: 14px;
  display: flex;
  gap: 10px;
  justify-content: center;
  flex-wrap: wrap;
}
.pick-btn {
  padding: 8px 18px;
  border-radius: 9px;
  border: 1px solid rgba(37, 99, 235, 0.5);
  background: rgba(37, 99, 235, 0.12);
  color: #93c5fd;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: all .15s;
}
.pick-btn:hover { background: #2563eb; color: #fff; border-color: #2563eb; }
.folder-hint {
  margin-top: 8px;
  font-size: 11.5px;
  color: var(--text-muted, #94a3b8);
  opacity: .85;
}

.multi-badge {
  flex-shrink: 0;
  padding: 2px 9px;
  border-radius: 6px;
  background: #2563eb;
  color: #fff;
  font-size: 11.5px;
  font-weight: 600;
  letter-spacing: .3px;
}

.dropzone-sub {
  font-size: 13px;
  color: var(--text-muted);
}

/* Active File Bar */
.file-info-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 13px 16px;
}

.file-meta {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  font-size: 14px;
}

/* Badges */
.badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2.5px 8.5px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.badge-pdf { background: var(--danger-bg); color: var(--danger); border: 1px solid var(--danger-border); }
.badge-docx { background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent-border); }
.badge-txt { background: var(--bg-muted); color: var(--text-secondary); border: 1px solid var(--border); }
.badge-success { background: var(--success-bg); color: var(--success); border: 1px solid var(--success-border); }
.badge-warning { background: var(--warning-bg); color: var(--warning); border: 1px solid var(--warning-border); }
.badge-danger { background: var(--danger-bg); color: var(--danger); border: 1px solid var(--danger-border); }
.badge-accent { background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent-border); }

/* Buttons */
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  padding: 9px 16px;
  border-radius: var(--radius-sm);
  font-size: 13.5px;
  font-weight: 550;
  cursor: pointer;
  border: 1px solid transparent;
  transition: all 0.15s ease;
  text-decoration: none;
  white-space: nowrap;
  user-select: none;
}

.btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.btn-primary {
  background: var(--brand);
  color: var(--brand-fg);
}
.btn-primary:hover:not(:disabled) {
  background: var(--brand-hover);
}

.btn-accent {
  background: var(--accent);
  color: #ffffff;
}
.btn-accent:hover:not(:disabled) {
  background: var(--accent-hover);
}

.btn-secondary {
  background: var(--bg-surface);
  border-color: var(--border-strong);
  color: var(--text-main);
}
.btn-secondary:hover:not(:disabled) {
  background: var(--bg-muted);
}

.btn-ghost {
  background: transparent;
  color: var(--text-secondary);
  padding: 5px 9px;
  font-size: 12.5px;
}
.btn-ghost:hover:not(:disabled) {
  background: var(--bg-muted);
  color: var(--text-main);
}

.btn-sm {
  padding: 6px 12px;
  font-size: 12.5px;
}

/* Inputs */
.form-control, select, textarea {
  width: 100%;
  padding: 9px 12px;
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  background: var(--bg-surface);
  color: var(--text-main);
  font-size: 13.5px;
  font-family: inherit;
  outline: none;
  transition: border-color 0.15s, box-shadow 0.15s;
}

.form-control:focus, select:focus, textarea:focus {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px var(--accent-soft);
}

/* Alerts & Progress */
.alert {
  padding: 12px 15px;
  border-radius: var(--radius-md);
  font-size: 13px;
  margin-top: 14px;
  display: flex;
  align-items: flex-start;
  gap: 10px;
  line-height: 1.55;
}
.alert-warning { background: var(--warning-bg); color: var(--warning); border: 1px solid var(--warning-border); }
.alert-danger { background: var(--danger-bg); color: var(--danger); border: 1px solid var(--danger-border); }
.alert-success { background: var(--success-bg); color: var(--success); border: 1px solid var(--success-border); }
.alert-info { background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent-border); }

.processing-bar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 18px 20px;
  border-radius: var(--radius-md);
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  margin-top: 16px;
  font-size: 14px;
  font-weight: 500;
}

.spinner {
  display: inline-block;
  width: 16px;
  height: 16px;
  border: 2px solid var(--border-strong);
  border-radius: 50%;
  border-top-color: var(--accent);
  animation: spin 0.75s linear infinite;
  flex-shrink: 0;
}
.btn .spinner {
  border-color: rgba(255,255,255,0.3);
  border-top-color: #ffffff;
}

@keyframes spin { to { transform: rotate(360deg); } }

/* Deliverable Bar */
.deliverable-card {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  flex-wrap: wrap;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 18px 22px;
  box-shadow: var(--shadow-card);
  margin-bottom: 18px;
}

.deliverable-info {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.deliverable-title {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 15.5px;
  font-weight: 600;
}

.deliverable-sub {
  font-size: 12.5px;
  color: var(--text-muted);
}

.deliverable-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

/* Workbench Table & Add Entity Drawer */
.workbench-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}

.workbench-title-group {
  display: flex;
  align-items: center;
  gap: 10px;
}

.workbench-title-group h3 {
  font-size: 16px;
  font-weight: 650;
}

.workbench-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.search-input {
  width: 200px;
  padding: 6px 11px;
  font-size: 12.5px;
}

.add-drawer {
  background: var(--bg-subtle);
  border: 1px solid var(--accent-border);
  border-radius: var(--radius-md);
  padding: 16px 18px;
  margin-bottom: 16px;
}

.add-drawer-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}

.mode-switch-inline {
  display: inline-flex;
  background: var(--bg-muted);
  border-radius: 7px;
  padding: 2px;
  border: 1px solid var(--border);
}

.mode-switch-inline button {
  border: none;
  background: transparent;
  font-size: 12px;
  font-weight: 550;
  color: var(--text-muted);
  padding: 4px 10px;
  border-radius: 5px;
  cursor: pointer;
}

.mode-switch-inline button.active {
  background: var(--bg-surface);
  color: var(--text-main);
  box-shadow: var(--shadow-sm);
}

.add-form-row {
  display: grid;
  grid-template-columns: 1.3fr 1.1fr 140px auto;
  gap: 10px;
  align-items: end;
}

@media (max-width: 820px) {
  .add-form-row { grid-template-columns: 1fr; }
}

.field-label {
  display: block;
  font-size: 12px;
  font-weight: 550;
  color: var(--text-secondary);
  margin-bottom: 5px;
}

.table-wrap {
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  background: var(--bg-surface);
}

table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
  text-align: left;
}

th, td {
  padding: 11px 14px;
  border-bottom: 1px solid var(--border);
  vertical-align: middle;
}

tbody tr:last-child td {
  border-bottom: none;
}

tbody tr:hover {
  background: var(--bg-subtle);
}

th {
  background: var(--bg-subtle);
  font-weight: 600;
  font-size: 12px;
  color: var(--text-muted);
}

.orig-code {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12.5px;
  background: var(--bg-muted);
  padding: 2.5px 7px;
  border-radius: 5px;
  color: var(--text-main);
  word-break: break-all;
}

.rep-cell {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
  color: var(--accent);
  cursor: pointer;
  padding: 3px 7px;
  border-radius: 6px;
  border: 1px solid transparent;
  transition: all 0.12s;
}

.rep-cell:hover {
  background: var(--accent-soft);
  border-color: var(--accent-border);
}

.rep-cell .edit-hint {
  opacity: 0;
  color: var(--text-faint);
  transition: opacity 0.12s;
}
.rep-cell:hover .edit-hint {
  opacity: 1;
}

.inline-edit-wrap {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.inline-edit-input {
  width: 150px;
  padding: 4px 8px;
  font-size: 12.5px;
  border: 1px solid var(--accent);
  border-radius: 6px;
  background: var(--bg-surface);
  color: var(--text-main);
  outline: none;
}

.add-bottom-bar {
  margin-top: 12px;
  width: 100%;
  padding: 10px;
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius-sm);
  background: var(--bg-subtle);
  color: var(--text-secondary);
  font-size: 13px;
  font-weight: 550;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  transition: all 0.15s;
}

.add-bottom-bar:hover {
  border-color: var(--accent);
  color: var(--accent);
  background: var(--accent-soft);
}

.preserved-bar {
  margin-top: 12px;
  padding: 10px 14px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  font-size: 12.5px;
  color: var(--text-muted);
}

.chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 999px;
  background: var(--bg-surface);
  border: 1px solid var(--border-strong);
  color: var(--text-secondary);
  font-size: 12px;
}

.chip button {
  border: none;
  background: none;
  color: var(--text-muted);
  cursor: pointer;
  font-size: 13px;
  line-height: 1;
}
.chip button:hover { color: var(--danger); }

.empty-state {
  text-align: center;
  padding: 32px 16px;
  color: var(--text-muted);
  font-size: 13.5px;
}

/* Diff Panes (Tab 2 & Tab 3) */
.diff-box {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 16px;
}

@media (max-width: 780px) {
  .diff-box { grid-template-columns: 1fr; }
}

.diff-pane h4 {
  font-size: 13px;
  font-weight: 600;
  margin-bottom: 8px;
  color: var(--text-secondary);
}

.diff-pane textarea {
  height: 360px;
  resize: vertical;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, monospace;
  font-size: 13px;
  line-height: 1.65;
}

footer {
  margin-top: 36px;
  padding-top: 18px;
  border-top: 1px solid var(--border);
  color: var(--text-faint);
  font-size: 12px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}

.hidden { display: none !important; }

/* AI Feeding Purpose Banner & Batch Expandable Detail */
.purpose-banner {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  padding: 13px 16px;
  border-radius: var(--radius-md);
  background: var(--accent-soft);
  border: 1px solid var(--accent-border);
  font-size: 13px;
  color: var(--text-secondary);
  line-height: 1.6;
}
.purpose-banner strong {
  color: var(--text-main);
}
.batch-item-wrap {
  border-bottom: 1px solid var(--border);
}
.batch-item-wrap:last-child {
  border-bottom: none;
}
.batch-detail-panel {
  margin: 4px 0 14px;
  padding: 16px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
}
.glossary-bar {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 12px;
  padding-top: 12px;
  border-top: 1px dashed var(--border);
  font-size: 12.5px;
  color: var(--text-muted);
}
.glossary-bar select {
  width: auto;
  min-width: 190px;
  padding: 5px 10px;
  font-size: 12.5px;
}
.text-check-box {
  max-height: 360px;
  overflow-y: auto;
  padding: 14px 16px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  font-size: 13px;
  line-height: 1.75;
  white-space: pre-wrap;
  word-break: break-word;
  color: var(--text-main);
}
.hl-rep {
  background: var(--accent-soft);
  color: var(--accent);
  border-radius: 4px;
  padding: 0 3px;
  font-weight: 550;
}
.hl-warn {
  background: var(--warning-bg);
  color: var(--warning);
  border: 1px dashed var(--warning-border);
  border-radius: 4px;
  padding: 0 4px;
  cursor: pointer;
  font-weight: 600;
}
.hl-warn:hover {
  background: var(--danger-bg);
  color: var(--danger);
  border-color: var(--danger-border);
}
</style>
</head>
<body>

<div class="container">
  <!-- HEADER -->
  <header>
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">
        <svg class="icon icon-lg" viewBox="0 0 24 24" style="width:22px;height:22px;">
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
          <path d="m9 12 2 2 4-4"></path>
        </svg>
      </div>
      <div class="brand-text">
        <h1>
          法律文件本地脱敏
          <span class="author-pill">由 wyk 定制封装</span>
        </h1>
        <p>PDF · Word · 文本高保真去标识与替身还原工作台</p>
      </div>
    </div>
    <div class="status-group">
      <div class="status-pill" id="llmTopBadge" title="内置本地大模型运行状态">
        <span class="dot dot-muted" id="llmTopDot"></span>
        <span id="llmTopText">内置模型检测中</span>
      </div>
      <div class="status-pill">
        <span class="dot"></span>
        <span>100% 本地离线 · 数据不离机</span>
      </div>
    </div>
  </header>

  <!-- SEGMENTED TABS -->
  <nav class="nav-bar" role="tablist">
    <button class="tab-btn active" onclick="switchTab('file-tab')">
      <svg class="icon icon-sm" viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
      文档脱敏
    </button>
    <button class="tab-btn" onclick="switchTab('text-tab')">
      <svg class="icon icon-sm" viewBox="0 0 24 24"><line x1="17" y1="10" x2="3" y2="10"/><line x1="21" y1="6" x2="3" y2="6"/><line x1="21" y1="14" x2="3" y2="14"/><line x1="17" y1="18" x2="3" y2="18"/></svg>
      纯文本洗稿
    </button>
    <button class="tab-btn" onclick="switchTab('restore-tab')">
      <svg class="icon icon-sm" viewBox="0 0 24 24"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>
      AI 回复还原
    </button>
    <button class="tab-btn" onclick="switchTab('doctor-tab')">
      <svg class="icon icon-sm" viewBox="0 0 24 24"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>
      系统组件
    </button>
  </nav>

  <!-- TAB 1: DOCUMENT REDACTION -->
  <div id="file-tab" class="tab-content">

    <!-- Step 1: AI-Feeding Purpose Intro & Options -->
    <div class="card" style="padding:20px 22px;">
      <div class="purpose-banner">
        <svg class="icon" viewBox="0 0 24 24" style="color:var(--accent);margin-top:2px;"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>
        <div>
          <strong>专为「放心投喂 AI」设计的本机离线脱敏工具：</strong>
          自动识别并替身化法律文书中的当事人、公司机构、地址、案号、联系方式与红色印章；
          <strong>PDF 会自动校正旋转页面并转为 Word (.docx) 脱敏</strong>（避免遮字、方便人工复核与直接发给 AI），后续可通过「AI 回复还原」一键恢复真实名称。
        </div>
      </div>

      <div class="options-bar">
        <div class="toggle-group">
          <label class="checkbox-label">
            <input type="checkbox" id="fileAutoConfident" checked onchange="onConfigChanged()">
            自动识别文书人名与机构
          </label>
          <label class="checkbox-label">
            <input type="checkbox" id="fileKeepUscc" onchange="onKeepUsccToggle()">
            保留统一社会信用代码
          </label>
          <label class="checkbox-label">
            <input type="checkbox" id="fileRedactCourtStaff" checked onchange="onConfigChanged()">
            隐去审判人员姓名
          </label>
          <label class="checkbox-label">
            <input type="checkbox" id="fileRedactSeals" checked onchange="onConfigChanged()">
            遮盖红色印章/公章
          </label>
          <label class="checkbox-label" title="默认仅用本地规则引擎（秒出结果、不发烫）；勾选后上传时自动调用本地大模型 qwen3:8b 深度识别（耗时稍长、可能引起电脑发烫）">
            <input type="checkbox" id="fileUseAiModel" onchange="onConfigChanged(true)">
            启用本地大模型深度识别（可能会引起电脑发烫）
          </label>
          <div style="display:inline-flex;align-items:center;gap:6px;flex-wrap:wrap;padding:3px 8px;background:var(--bg-subtle);border:1px solid var(--border);border-radius:8px;">
            <span style="font-size:12.5px;color:var(--text-muted);font-weight:550;">PDF 处理方式：</span>
            <input type="checkbox" id="filePdfToDocx" checked class="hidden" aria-hidden="true">
            <div class="mode-switch-inline">
              <button type="button" id="btnPdfModeDocx" class="active" onclick="setPdfOutputMode(true)" title="先将 PDF 转为可编辑 Word (.docx) 再脱敏，排版整齐不遮字">转为 Word (.docx) 脱敏</button>
              <button type="button" id="btnPdfModePdf" onclick="setPdfOutputMode(false)" title="保留 PDF 格式，直接原位擦除并替换文字">直接 PDF 脱敏</button>
            </div>
          </div>
        </div>

        <div class="drawer-triggers">
          <button type="button" class="drawer-btn" id="btnDrawerCats" onclick="toggleDrawer('fileCategories', 'btnDrawerCats')">
            <svg class="icon icon-sm" viewBox="0 0 24 24"><polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></svg>
            信息类型筛选
          </button>
          <button type="button" class="drawer-btn" id="btnDrawerAllow" onclick="toggleDrawer('fileAdvanced', 'btnDrawerAllow')">
            <svg class="icon icon-sm" viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
            全局白名单
          </button>
        </div>
      </div>

      <!-- Drawer 1: 18 Structural Categories -->
      <div id="fileCategories" class="drawer-panel hidden">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;">
          <span style="font-size:12.5px;color:var(--text-muted);">勾选需要脱敏的结构化信息类型（取消勾选将保留原文）：</span>
          <div style="display:flex;gap:6px;">
            <button type="button" class="btn btn-secondary btn-sm" onclick="catAll(true)">全选</button>
            <button type="button" class="btn btn-secondary btn-sm" onclick="resetCatsForMode()">恢复模式默认</button>
          </div>
        </div>
        <div id="categoryGrid" class="cat-grid">
          <label class="cat-item"><input type="checkbox" class="cat-box" value="id_card" checked onchange="onCatBoxChange()"> 身份证号</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="mobile" checked onchange="onCatBoxChange()"> 手机号</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="landline" checked onchange="onCatBoxChange()"> 座机电话</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="email" checked onchange="onCatBoxChange()"> 电子邮箱</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="bank_account" checked onchange="onCatBoxChange()"> 银行账号</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="uscc" checked onchange="onCatBoxChange()"> 社会信用代码</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="passport" checked onchange="onCatBoxChange()"> 护照号</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="hk_mo_permit" checked onchange="onCatBoxChange()"> 港澳通行证</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="plate" checked onchange="onCatBoxChange()"> 车牌号</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="property_cert" checked onchange="onCatBoxChange()"> 不动产权证</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="wechat_qq" checked onchange="onCatBoxChange()"> 微信 / QQ</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="ip" checked onchange="onCatBoxChange()"> IP 地址</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="mac" checked onchange="onCatBoxChange()"> MAC 地址</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="birth_date" checked onchange="onCatBoxChange()"> 出生日期</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="case_number" checked onchange="onCatBoxChange()"> 案号</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="notary_number" checked onchange="onCatBoxChange()"> 公证号</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="share_code" checked onchange="onCatBoxChange()"> 网盘分享码</label>
          <label class="cat-item"><input type="checkbox" class="cat-box" value="url" onchange="onCatBoxChange()"> 网址链接</label>
        </div>
      </div>

      <!-- Drawer 2: Global Allowlist -->
      <div id="fileAdvanced" class="drawer-panel hidden">
        <label class="field-label">原样保留白名单（每行一个词，在任何模式下均不脱敏）</label>
        <textarea id="fileAllowlist" rows="3" placeholder="例如：最高人民法院&#10;浙江省高级人民法院&#10;民法典"></textarea>
        <div style="margin-top:8px;display:flex;justify-content:flex-end;">
          <button type="button" class="btn btn-secondary btn-sm" onclick="onConfigChanged()">应用白名单</button>
        </div>
      </div>
    </div>

    <!-- Step 2: Upload Dropzone & Active File Card -->
    <div class="card" style="padding:20px 22px;">
      <div class="dropzone" id="fileDropzone" role="button" tabindex="0">
        <div class="dropzone-icon-wrap">
          <svg class="icon icon-lg" viewBox="0 0 24 24">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
            <polyline points="17 8 12 3 7 8"/>
            <line x1="12" y1="3" x2="12" y2="15"/>
          </svg>
        </div>
        <div class="dropzone-title">点击选择或拖拽法律文书至此处</div>
        <div class="dropzone-sub">支持 PDF、Word (.docx)、TXT、MD（单次上传总量上限 150MB）</div>
        <div class="multi-hint">
          <span class="multi-badge">可多选</span>
          <span>一次选多份可批量脱敏，同一人物/单位在各文件中自动使用统一替身，并打包下载 ZIP</span>
        </div>
        <div class="pick-actions">
          <button type="button" class="pick-btn" id="btnPickFiles">📄 选择文件</button>
          <button type="button" class="pick-btn" id="btnPickFolder">📁 选择整个文件夹</button>
        </div>
        <div class="folder-hint">
          选择文件夹时会自动递归收集其中的 PDF / Word / TXT / MD 文书（忽略隐藏文件与系统文件）
        </div>
      </div>

      <input type="file" id="folderInput" webkitdirectory directory multiple
             onchange="handleFilesPicked(this.files)"
             style="position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0;">
      <input type="file" id="fileInput" multiple accept=".pdf,.docx,.txt,.md" onchange="handleFilesPicked(this.files)"
             style="position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0;">
      <textarea id="fileEntitiesJson" class="hidden" aria-hidden="true"></textarea>

      <!-- 批量结果面板 -->
      <div id="batchPanel" class="hidden" style="margin-top:16px;border:1px solid var(--border);border-radius:12px;padding:16px;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;">
          <strong style="font-size:15px;">批量脱敏进度 <span id="batchCount" style="color:var(--text-muted);font-weight:400;"></span></strong>
          <span id="batchElapsed" style="font-size:12px;color:var(--text-muted);margin-left:auto;margin-right:8px;"></span>
          <button type="button" id="btnLoadBatchLedger" class="btn btn-secondary btn-sm hidden" onclick="loadBatchLedgerToRestore()" title="将本批统一替身账本载入「AI 回复还原」页">载入到 AI 回复还原</button>
          <a id="btnDownloadBatchLedger" class="btn btn-secondary btn-sm hidden" href="#" download="batch_unified.ledger.json" title="单独导出本批统一还原账本（请勿发给 AI）">导出统一账本</a>
          <a id="btnDownloadBatch" class="btn btn-primary hidden" href="#" download="batch_redacted.zip" style="font-size:13px;padding:8px 16px;">📦 打包下载全部文档 (.zip)</a>
        </div>
        <div id="batchProgressWrap" style="margin-bottom:12px;">
          <div style="display:flex;justify-content:space-between;font-size:12.5px;color:var(--text-secondary);margin-bottom:6px;">
            <span id="batchProgressText">准备中…</span>
            <strong id="batchProgressPct">0%</strong>
          </div>
          <div style="width:100%;height:8px;background:var(--bg-muted);border-radius:999px;overflow:hidden;">
            <div id="batchProgressFill" style="width:0%;height:100%;background:var(--accent);border-radius:999px;transition:width 0.25s ease;"></div>
          </div>
        </div>
        <div id="batchList"></div>
      </div>

      <div id="fileInfoBar" class="file-info-bar hidden">
        <div class="file-meta">
          <span id="fileBadge" class="badge badge-pdf">PDF</span>
          <strong id="fileName" style="font-weight:600;">文档.pdf</strong>
          <span id="fileSize" style="color:var(--text-muted);font-size:13px;">(0 KB)</span>
          <span id="fileTextLayerBadge" class="badge badge-success hidden">矢量文字层就绪</span>
          <span id="fileScanBadge" class="badge badge-warning hidden">纯扫描件图片</span>
        </div>
        <div style="display:flex;align-items:center;gap:8px;">
          <button type="button" id="fileStartBtn" class="btn btn-secondary btn-sm" onclick="startFileRedact()">
            <svg class="icon icon-sm" viewBox="0 0 24 24"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>
            <span>重新执行脱敏</span>
          </button>
          <label for="fileInput" class="btn btn-secondary btn-sm" style="margin:0;cursor:pointer;">更换文件</label>
          <button type="button" class="btn btn-ghost btn-sm" onclick="resetFile()" title="清空当前文件">清空</button>
        </div>
      </div>

      <div id="scannedAlert" class="alert alert-warning hidden">
        <div>
          <strong>检测到该 PDF 为纯扫描件图片（无可提取文字层）：</strong><br>
          扫描件仅支持在「诉讼提交模式」下调用本地 OCR 将证件号、手机号、银行账号等物理坐标涂黑遮盖。确认模式后请点击右侧「开始扫描件涂黑」。
        </div>
      </div>

      <div id="mixedScanAlert" class="alert alert-danger hidden">
        <div>
          <strong>检测到该 PDF 混有无文字层的扫描页（<span id="mixedScanPages"></span>）：</strong><br>
          混合扫描页无法直接进行矢量文字替换，请先完成整份 OCR 转换后再导入脱敏。
        </div>
      </div>

      <div id="processingBanner" class="processing-bar hidden">
        <span class="spinner"></span>
        <span id="processingText">正在解析文档并生成替换清单…</span>
      </div>
    </div>

    <!-- Step 3: Deliverable Download & Interactive Replacement Workbench -->
    <div id="fileResultPanel" class="hidden">

      <!-- Deliverable Summary Bar -->
      <div class="deliverable-card">
        <div class="deliverable-info">
          <div class="deliverable-title">
            <span id="resultStatusBadge" class="badge badge-success">已完成</span>
            <span id="resultSummaryText">脱敏文档已就绪</span>
          </div>
          <div class="deliverable-sub" id="resultSubSummary">
            已为您自动识别并替换敏感信息，可在下方查看明细或随时补充替换项
          </div>
        </div>
        <div class="deliverable-actions">
          <button type="button" id="btnTogglePreview" class="btn btn-accent hidden" onclick="togglePdfPreview()">
            <svg class="icon icon-sm" viewBox="0 0 24 24"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>
            PDF 预览与手动涂黑
          </button>
          <button type="button" id="btnCopySingleText" class="btn btn-accent" onclick="copySingleRedactedText(this)" title="一键复制脱敏后的纯文本，可直接粘贴发给外部 AI">
            <svg class="icon icon-sm" viewBox="0 0 24 24"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
            <span>复制脱敏全文</span>
          </button>
          <a id="btnDownloadFile" class="btn btn-primary" href="#" download>
            <svg class="icon icon-sm" viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
            下载脱敏后文档
          </a>
          <a id="btnDownloadLedger" class="btn btn-secondary" href="#" download>导出还原账本</a>
          <a id="btnDownloadAudit" class="btn btn-secondary" href="#" download title="含未脱敏原文对照，请勿外发">审计报告</a>
        </div>
      </div>

      <div id="fileResultAlerts" style="margin-bottom:16px;"></div>

      <!-- PDF Preview & Manual Box Redaction Panel (only shown for direct PDF output) -->
      <div id="pdfPreviewCard" class="card hidden" style="margin-bottom:18px;">
        <div class="workbench-header">
          <div class="workbench-title-group">
            <h3>PDF 效果预览与手动补涂黑</h3>
            <span class="badge badge-txt" id="previewPageBadge">第 1 / 1 页</span>
          </div>
          <div class="workbench-actions">
            <button type="button" class="btn btn-secondary btn-sm" onclick="changePreviewPage(-1)">上一页</button>
            <button type="button" class="btn btn-secondary btn-sm" onclick="changePreviewPage(1)">下一页</button>
            <button type="button" class="btn btn-ghost btn-sm" onclick="undoManualBox()">撤销一框</button>
            <button type="button" class="btn btn-accent btn-sm" id="btnApplyManualBoxes" onclick="applyManualRedactions()">应用手动涂黑 (<span id="manualBoxCount">0</span>)</button>
            <button type="button" class="btn btn-ghost btn-sm" onclick="togglePdfPreview()">收起</button>
          </div>
        </div>
        <div id="previewModeHint" style="font-size:12.5px;color:var(--text-muted);margin-bottom:10px;">
          直接用鼠标在下方页面图像上拖拽框选遗漏的手写签名、模糊印章或照片区域，完成后点击「应用手动涂黑」即可物理擦除。
        </div>
        <div id="previewStage" style="position:relative;display:inline-block;max-width:100%;border:1px solid var(--border);border-radius:8px;overflow:hidden;background:#e2e8f0;user-select:none;cursor:crosshair;">
          <img id="previewImg" src="" alt="PDF 预览" style="display:block;max-width:100%;height:auto;pointer-events:none;">
          <canvas id="previewCanvas" style="position:absolute;left:0;top:0;width:100%;height:100%;"></canvas>
        </div>
      </div>

      <!-- Collapsible Redacted Text Spot-Check Card -->
      <div class="card" style="padding:14px 18px;margin-bottom:16px;" id="singleTextCheckCard">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <strong style="font-size:14px;">抽查脱敏后正文（防遗漏复核）</strong>
            <span id="singleTextCheckBadge" class="badge badge-txt">点击展开抽查</span>
          </div>
          <button type="button" id="btnToggleSingleTextCheck" class="btn btn-secondary btn-sm" onclick="toggleSingleTextCheck()">展开抽查 ▼</button>
        </div>
        <div id="singleTextCheckBody" class="hidden" style="margin-top:12px;">
          <div style="font-size:12px;color:var(--text-muted);margin-bottom:8px;">
            <span class="hl-rep">浅蓝</span> = 已替身化内容 · <span class="hl-warn" style="cursor:default;">浅黄</span> = 疑似残留长数字/机构（<strong>点击黄标词可一键加入替换</strong>）
          </div>
          <div id="singleTextCheckContent" class="text-check-box"></div>
        </div>
      </div>

      <!-- Interactive Replacements Workbench -->
      <div class="card" id="replacementsSection">
        <div class="workbench-header">
          <div class="workbench-title-group">
            <h3>已替换信息清单</h3>
            <span class="badge badge-accent"><span id="replacementsCount">0</span> 项</span>
          </div>
          <div class="workbench-actions">
            <input type="text" id="repSearchInput" class="form-control search-input" placeholder="搜索原文或替身…" oninput="filterReplacementsTable()">
            <button type="button" id="btnAiDeepScan" class="btn btn-secondary btn-sm" onclick="runAiDeepScan()">
              <svg class="icon icon-sm" viewBox="0 0 24 24"><path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/></svg>
              <span>本地大模型补充识别脱敏</span>
            </button>
            <button type="button" id="btnToggleAddEntity" class="btn btn-accent btn-sm" onclick="openAddEntityDrawer()">
              <svg class="icon icon-sm" viewBox="0 0 24 24"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
              <span>增加替换信息</span>
            </button>
          </div>
        </div>

        <!-- Inline Add Entity Drawer -->
        <div id="addEntityDrawer" class="add-drawer hidden">
          <div class="add-drawer-top">
            <div style="display:flex;align-items:center;gap:12px;">
              <strong style="font-size:13.5px;">新增自定义替换项</strong>
              <div class="mode-switch-inline">
                <button type="button" id="tabAddSingle" class="active" onclick="switchAddMode('single')">单条添加</button>
                <button type="button" id="tabAddBatch" onclick="switchAddMode('batch')">多行批量添加</button>
              </div>
            </div>
            <button type="button" class="btn btn-ghost btn-sm" onclick="closeAddEntityDrawer()">收起</button>
          </div>

          <!-- Single Add -->
          <div id="addSingleForm" class="add-form-row">
            <div>
              <label class="field-label">需要替换的原文（必填）</label>
              <input type="text" id="newOrigInput" class="form-control" placeholder="如：张三、星河科技、建国路88号" onkeydown="if(event.key==='Enter')submitSingleEntity()">
            </div>
            <div>
              <label class="field-label">替换为（选填，留空自动分配）</label>
              <input type="text" id="newRepInput" class="form-control" placeholder="留空自动生成如 某甲 / 某单位A；也可指定如 张某" onkeydown="if(event.key==='Enter')submitSingleEntity()">
            </div>
            <div>
              <label class="field-label">信息类别</label>
              <select id="newCatSelect" class="form-control">
                <option value="auto" selected>自动判断</option>
                <option value="person">人名 / 当事人</option>
                <option value="organization">机构 / 公司</option>
                <option value="address">详细地址</option>
                <option value="other">其他敏感词</option>
              </select>
            </div>
            <div>
              <button type="button" class="btn btn-primary" onclick="submitSingleEntity()">添加并更新文档</button>
            </div>
          </div>

          <!-- Batch Add -->
          <div id="addBatchForm" class="hidden">
            <label class="field-label">每行输入一条；支持直接写「原文」（自动生成替身），或用「原文 = 替身」指定替换词</label>
            <textarea id="newBatchTextarea" rows="4" placeholder="王五&#10;杭州某某网络科技有限公司&#10;李某某 = 李某"></textarea>
            <div style="margin-top:10px;display:flex;justify-content:flex-end;gap:8px;">
              <button type="button" class="btn btn-primary btn-sm" onclick="submitBatchEntities()">批量添加并更新文档</button>
            </div>
          </div>
        </div>

        <div class="table-wrap">
          <table id="replacementsTable">
            <thead>
              <tr>
                <th style="width:30%;">原文内容</th>
                <th style="width:4%;text-align:center;"></th>
                <th style="width:26%;">替换为（点击可改）</th>
                <th style="width:14%;">类别</th>
                <th style="width:14%;">命中 / 来源</th>
                <th style="width:12%;text-align:right;">操作</th>
              </tr>
            </thead>
            <tbody id="replacementsTbody"></tbody>
          </table>
        </div>

        <button type="button" class="add-bottom-bar" onclick="openAddEntityDrawer()">
          <svg class="icon icon-sm" viewBox="0 0 24 24"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
          增加需要替换的信息
        </button>

        <!-- Preserved / Exempted Bar -->
        <div id="preservedBar" class="preserved-bar hidden">
          <span>已设为保留原文（不脱敏）：</span>
          <div id="preservedChips" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
        </div>
      </div>

      <!-- Suspects Section -->
      <div id="suspectsSection" class="card hidden">
        <div class="workbench-header" style="margin-bottom:10px;">
          <div class="workbench-title-group">
            <h3 style="font-size:15px;">疑似漏网信息复核</h3>
            <span class="badge badge-warning"><span id="suspectsCount">0</span> 处待确认</span>
          </div>
          <span style="font-size:12.5px;color:var(--text-muted);">如确需脱敏，点击右侧「加入替换」即可一键生效</span>
        </div>
        <div class="table-wrap">
          <table id="suspectsTable">
            <thead>
              <tr>
                <th>疑似敏感词</th>
                <th>推测类别</th>
                <th>提示依据</th>
                <th style="text-align:right;">快捷操作</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

    </div>
  </div>

  <!-- TAB 2: TEXT REDACT -->
  <div id="text-tab" class="tab-content hidden">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:18px;flex-wrap:wrap;gap:12px;">
        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
          <span class="badge badge-accent">AI 投喂模式</span>
          <label class="checkbox-label">
            <input type="checkbox" id="textAutoConfident" checked> 自动识别人名与单位
          </label>
        </div>
        <div style="display:flex;gap:8px;">
          <button class="btn btn-primary" onclick="startTextRedact()">立即脱敏文本</button>
          <button class="btn btn-secondary" onclick="copyRedactedText()">复制结果</button>
        </div>
      </div>

      <div class="diff-box">
        <div class="diff-pane">
          <h4>原始法律文书片段</h4>
          <textarea id="textSourceInput" placeholder="在此粘贴起诉状、答辩状、合同条款或案件摘录…"></textarea>
        </div>
        <div class="diff-pane">
          <h4>脱敏后替身文本（可安全发给外部大模型）</h4>
          <textarea id="textOutput" readonly placeholder="点击上方「立即脱敏文本」后在此生成结果…"></textarea>
        </div>
      </div>

      <div id="textResultBar" class="hidden" style="margin-top:16px;display:flex;justify-content:space-between;align-items:center;background:var(--bg-subtle);border:1px solid var(--border);padding:10px 16px;border-radius:10px;">
        <div>
          状态：<span id="textStatusBadge" class="badge badge-success">PASS</span>
          <span id="textHitsCount" style="margin-left:10px;font-size:13px;color:var(--text-muted);">替换 0 处</span>
        </div>
        <button class="btn btn-secondary btn-sm" onclick="exportCurrentLedger()">导出本次还原账本 (.json)</button>
      </div>
    </div>
  </div>

  <!-- TAB 3: RESTORE -->
  <div id="restore-tab" class="tab-content hidden">
    <div class="card">
      <div style="margin-bottom:16px;">
        <h3 style="font-size:16px;font-weight:650;margin-bottom:4px;">AI 回复当事人真实身份还原</h3>
        <p style="font-size:13px;color:var(--text-muted);">
          本机完成文档或文本脱敏后会自动载入对应账本（也可手动粘贴账本 JSON），将外部 AI 含「某甲」「某单位A」的回复一键还原为真实名称。
        </p>
      </div>

      <div style="margin-bottom:16px;">
        <label class="field-label">1. 还原账本 Ledger JSON（已在脱敏后自动同步）</label>
        <textarea id="restoreLedgerInput" rows="3" style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;" placeholder='{"entities": [{"original": "张三", "replacement": "某甲"}]}'></textarea>
      </div>

      <div class="diff-box">
        <div class="diff-pane">
          <h4>2. 粘贴含替身的 AI 回复内容</h4>
          <textarea id="restoreSourceInput" placeholder="例如：结合在案证据，原告某甲与被告某单位A之间的买卖合同关系成立…"></textarea>
        </div>
        <div class="diff-pane">
          <h4>3. 还原后的真实文书内容</h4>
          <textarea id="restoreOutput" readonly placeholder="点击下方「一键还原真实名称」后在此输出…"></textarea>
        </div>
      </div>

      <div style="margin-top:16px;display:flex;gap:10px;">
        <button class="btn btn-primary" onclick="startRestore()">一键还原真实名称</button>
        <button class="btn btn-secondary" onclick="copyRestoredText()">复制还原结果</button>
      </div>

      <div id="restoreAlerts" style="margin-top:12px;"></div>
    </div>
  </div>

  <!-- TAB 4: DOCTOR -->
  <div id="doctor-tab" class="tab-content hidden">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
        <div>
          <h3 style="font-size:16px;font-weight:650;margin-bottom:4px;">本机离线组件与大模型状态</h3>
          <p style="font-size:13px;color:var(--text-muted);">全部引擎、OCR 模型与大语言模型均封装于应用内部，无需联网即可独立运行。</p>
        </div>
        <button type="button" class="btn btn-secondary btn-sm" onclick="fetchDoctorInfo()">刷新检测</button>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th style="width:26%;">核心组件</th>
              <th style="width:22%;">运行状态</th>
              <th>能力说明</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>内置本地大模型 (Ollama)</strong></td>
              <td id="docOllama"><span class="spinner"></span></td>
              <td>驱动「AI 模型深度补扫」，识别无固定前缀的自然人名、公司简称与地址</td>
            </tr>
            <tr>
              <td><strong>PyMuPDF 矢量引擎</strong></td>
              <td><span class="badge badge-success">已内置就绪</span></td>
              <td>PDF 文字层原位擦除重写、自适应原文字号、元数据与书签清理</td>
            </tr>
            <tr>
              <td><strong>Word 原位引擎 (python-docx)</strong></td>
              <td><span class="badge badge-success">已内置就绪</span></td>
              <td>Word (.docx) 保持原排版样式精确替换、批注与修订清理</td>
            </tr>
            <tr>
              <td><strong>RapidOCR 离线视觉引擎</strong></td>
              <td id="docRapidOCR"><span class="spinner"></span></td>
              <td>内置 ONNX 离线中文 OCR 模型，处理扫描件与内嵌图片敏感信息</td>
            </tr>
            <tr>
              <td><strong>Tesseract OCR 辅助引擎</strong></td>
              <td id="docTesseract"><span class="spinner"></span></td>
              <td>可选外部 OCR 引擎（未安装时自动使用内置 RapidOCR）</td>
            </tr>
            <tr>
              <td><strong>OpenCV 图像检测</strong></td>
              <td id="docOpenCV"><span class="spinner"></span></td>
              <td>内嵌图像与印章区域辅助视觉处理</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <footer>
    <span>法律文件本地脱敏 · 全程本机闭环运算 (127.0.0.1)</span>
    <span>输出文书提交前建议结合人工复核</span>
  </footer>
</div>
<script>
let currentFile = null;
let currentTaskId = '';
let currentLedgerData = null;
let customEntities = [];
let preservedSet = new Set();
let lastReplacements = [];
let lastSuspects = [];
let catsCustomized = false;

const ALL_CATS = [
  'id_card', 'mobile', 'landline', 'email', 'bank_account', 'uscc',
  'passport', 'hk_mo_permit', 'plate', 'property_cert', 'wechat_qq',
  'ip', 'mac', 'birth_date', 'case_number', 'notary_number', 'share_code', 'url'
];

const PROD_DEFAULT_CATS = new Set([
  'id_card', 'mobile', 'landline', 'email', 'bank_account', 'uscc',
  'passport', 'hk_mo_permit', 'plate', 'property_cert', 'wechat_qq', 'ip', 'mac'
]);

const MINIMAL_DEFAULT_CATS = new Set(['id_card', 'mobile', 'email', 'bank_account']);

const CAT_LABELS = {
  person: '人名 / 当事人',
  organization: '机构 / 单位',
  address: '详细地址',
  amount: '金额数值',
  work_title: '作品名称',
  account: '账户名称',
  id_card: '身份证号',
  mobile: '手机号码',
  landline: '座机电话',
  email: '电子邮箱',
  bank_account: '银行账号',
  uscc: '社会信用代码',
  passport: '护照号码',
  hk_mo_permit: '港澳通行证',
  plate: '车牌号码',
  property_cert: '不动产权证',
  wechat_qq: '微信 / QQ',
  ip: 'IP 地址',
  mac: 'MAC 地址',
  birth_date: '出生日期',
  case_number: '案件案号',
  notary_number: '公证书号',
  share_code: '网盘分享码',
  url: '网址链接',
  url_secret: '敏感链接参数',
  seal: '红色印章/公章',
  other: '自定义敏感词'
};

const SOURCE_LABELS = {
  manual: '手动添加',
  ollama: 'AI 模型',
  'auto-confident': '智能识别',
  structural: '规则匹配',
  vision: '图像视觉',
  agent: '自定义规则'
};

function getCatLabel(cat) {
  return CAT_LABELS[cat] || cat || '其他';
}

function getSourceLabel(src) {
  return SOURCE_LABELS[src] || src || '自动识别';
}

function guessCategory(word) {
  if (/(公司|集团|事务所|合伙|银行|医院|学校|委员会|研究院|中心|局|院|协会|厂|店|行|部)$/.test(word)) {
    return 'organization';
  }
  if (/(省|市|区|县|镇|乡|村|路|街|道|号|巷|弄|苑|大厦|广场|单元|楼|室)/.test(word) && word.length > 4) {
    return 'address';
  }
  if (word.length >= 2 && word.length <= 5 && /^[\u4e00-\u9fa5·]+$/.test(word)) {
    return 'person';
  }
  return 'other';
}

function switchTab(tabId) {
  document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(c => c.classList.add('hidden'));

  const targetBtn = Array.from(document.querySelectorAll('.tab-btn')).find(
    b => (b.getAttribute('onclick') || '').includes(tabId)
  );
  if (targetBtn) targetBtn.classList.add('active');

  const target = document.getElementById(tabId);
  if (target) target.classList.remove('hidden');

  if (tabId === 'doctor-tab') {
    fetchDoctorInfo();
  }
}

function toggleDrawer(drawerId, btnId) {
  const el = document.getElementById(drawerId);
  const btn = document.getElementById(btnId);
  if (!el) return;
  const willOpen = el.classList.contains('hidden');
  el.classList.toggle('hidden', !willOpen);
  if (btn) btn.classList.toggle('open', willOpen);
}

function syncCatsToMode() {
  const keepUscc = document.getElementById('fileKeepUscc').checked;
  document.querySelectorAll('.cat-box').forEach(box => {
    const v = box.value;
    if (v === 'uscc' && keepUscc) {
      box.checked = false;
      return;
    }
    box.checked = (v !== 'url');
  });
}

function onKeepUsccToggle() {
  const keep = document.getElementById('fileKeepUscc').checked;
  const usccBox = document.querySelector('.cat-box[value="uscc"]');
  if (usccBox) usccBox.checked = !keep;
  onConfigChanged();
}

function onCatBoxChange() {
  catsCustomized = true;
  const usccBox = document.querySelector('.cat-box[value="uscc"]');
  if (usccBox) {
    document.getElementById('fileKeepUscc').checked = !usccBox.checked;
  }
  onConfigChanged();
}

function catAll(on) {
  catsCustomized = true;
  document.querySelectorAll('.cat-box').forEach(b => { b.checked = on; });
  document.getElementById('fileKeepUscc').checked = !on;
  onConfigChanged();
}

function resetCatsForMode() {
  catsCustomized = false;
  syncCatsToMode();
  onConfigChanged();
}

function setPdfOutputMode(toDocx) {
  const cb = document.getElementById('filePdfToDocx');
  if (cb) cb.checked = Boolean(toDocx);
  const bDocx = document.getElementById('btnPdfModeDocx');
  const bPdf = document.getElementById('btnPdfModePdf');
  if (bDocx) bDocx.classList.toggle('active', Boolean(toDocx));
  if (bPdf) bPdf.classList.toggle('active', !toDocx);
  if (toDocx) {
    appliedManualBoxes = [];
    manualRedactionBoxes = [];
    if (typeof updateManualBoxCount === 'function') updateManualBoxCount();
    const pc = document.getElementById('pdfPreviewCard');
    if (pc) pc.classList.add('hidden');
  }
  onConfigChanged(false);
}

function collectBatchCategoryOptions() {
  const keepSet = new Set();
  const extraSet = new Set();
  if (document.getElementById('fileKeepUscc')?.checked) {
    keepSet.add('uscc');
  }
  if (catsCustomized) {
    const checked = new Set(Array.from(document.querySelectorAll('.cat-box:checked')).map(b => b.value));
    ALL_CATS.forEach(c => {
      if (checked.has(c)) extraSet.add(c);
      else keepSet.add(c);
    });
  }
  return { keep: Array.from(keepSet), extra: Array.from(extraSet) };
}

function onConfigChanged(runAiNow) {
  if (!currentFile) return;
  const isScanned = !document.getElementById('fileScanBadge').classList.contains('hidden');
  const hasMixed = !document.getElementById('mixedScanAlert').classList.contains('hidden');
  if (!isScanned && !hasMixed) {
    startFileRedact(runAiNow === true ? true : false);
  }
}

// Drag & Drop + File Input Hook (Compatible with Launcher.swift native bridge)
const dropzone = document.getElementById('fileDropzone');
dropzone.addEventListener('click', (e) => {
  e.preventDefault();
  const inp = document.getElementById('fileInput');
  if (inp) inp.click();
});
dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    document.getElementById('fileInput').click();
  }
});
dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.classList.add('dragover');
});
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  if (e.dataTransfer.files.length > 0) {
    handleFilesPicked(e.dataTransfer.files);
  }
});

// 两个取文件按钮：选择多个文件 / 选择整个文件夹
document.addEventListener('DOMContentLoaded', function() {
  const bf = document.getElementById('btnPickFiles');
  const bd = document.getElementById('btnPickFolder');
  if (bf) bf.addEventListener('click', function(e){ e.stopPropagation(); document.getElementById('fileInput').click(); });
  if (bd) bd.addEventListener('click', function(e){ e.stopPropagation(); document.getElementById('folderInput').click(); });
});

// 过滤掉非文书、隐藏文件和系统垃圾文件
function filterDocs(files) {
  const OK = ['.pdf', '.docx', '.txt', '.md'];
  return Array.from(files || []).filter(function(f) {
    const n = (f.name || '').toLowerCase();
    if (n.startsWith('.')) return false;                  // 隐藏文件
    if (n === 'thumbs.db' || n === '.ds_store') return false;
    if (n.includes('/~$')) return false;                  // Office 临时文件
    if (!OK.some(function(ext){ return n.endsWith(ext); })) return false;
    return f.size > 0;
  });
}

// 批量入口：单文件走原流程，多文件走批量流程
async function handleFilesPicked(fileList) {
  const raw = Array.from(fileList || []);
  const files = filterDocs(raw);
  if (!files.length) {
    if (raw.length) alert('所选内容中没有可处理的文书（支持 PDF / DOCX / TXT / MD）');
    return;
  }
  const skipped = raw.length - files.length;
  if (skipped > 0) {
    console.log('已忽略 ' + skipped + ' 个非文书或隐藏文件');
  }
  if (files.length === 1) {
    document.getElementById('batchPanel').classList.add('hidden');
    return handleFileSelect(files[0]);
  }
  return handleBatchSelect(files);
}

// 原生多选回调（Launcher.swift 注入）
window.__onNativeFiles = function(list) {
  try {
    const files = (list || []).map(function(it) {
      const bin = atob(it.b64), arr = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
      const n = it.name || 'doc.pdf';
      const mime = n.toLowerCase().endsWith('.pdf') ? 'application/pdf'
                 : n.toLowerCase().endsWith('.docx') ? 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
                 : 'text/plain';
      return new File([arr], n, {type: mime});
    });
    handleFilesPicked(files);
  } catch (e) { alert('批量导入失败: ' + e); }
};

// 原生路径回调：多文件/文件夹走这里，不传文件内容，只传路径
window.__onNativePaths = function(list) {
  const paths = (list || []).map(function(it){ return it.path; }).filter(Boolean);
  const names = (list || []).map(function(it){ return it.name || it.path; });
  if (!paths.length) return;
  return handleBatchByPaths(paths, names);
};

// 按路径批量脱敏（性能路径：文件由后端直接读盘）
async function handleBatchByPaths(paths, names) {
  currentBatchId = '';
  batchItemsState = [];
  batchExpandedSet = new Set();
  batchSearchMap = {};
  batchAddOpenSet = new Set();
  batchAddModeMap = {};
  batchAiQueue = [];
  batchAiRunningIdx = -1;

  const panel = document.getElementById('batchPanel');
  const listEl = document.getElementById('batchList');
  panel.classList.remove('hidden');
  document.getElementById('fileInfoBar').classList.add('hidden');
  document.getElementById('fileResultPanel').classList.add('hidden');
  document.getElementById('batchCount').textContent = '(' + paths.length + ' 个文件)';
  listEl.innerHTML = names.map(function(n) {
    return '<div class="batch-item-wrap"><div class="batch-row" style="display:flex;justify-content:space-between;padding:8px 0;font-size:13px;">'
      + '<span>' + escapeHtml(n) + '</span><span style="color:var(--text-muted);">排队中…</span></div></div>';
  }).join('');

  const t0 = Date.now();
  const tick = setInterval(function(){
    const el = document.getElementById('batchElapsed');
    if (el) el.textContent = '已处理 ' + Math.floor((Date.now()-t0)/1000) + ' 秒…（请勿关闭窗口）';
  }, 1000);

  const ctrl = new AbortController();
  const timer = setTimeout(function(){ ctrl.abort(); }, 10 * 60 * 1000);
  const catOpts = collectBatchCategoryOptions();

  try {
    const res = await fetch('/api/redact-batch-paths', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-LR-Token': window.__lrToken || ''
      },
      body: JSON.stringify({
        paths: paths,
        mode: 'ai',
        auto_confident: document.getElementById('fileAutoConfident')?.checked ? true : false,
        redact_seals: document.getElementById('fileRedactSeals')?.checked ? true : false,
        pdf_to_docx: document.getElementById('filePdfToDocx')?.checked ? true : false,
        use_ai_model: document.getElementById('fileUseAiModel')?.checked ? true : false,
        redact_court_staff: document.getElementById('fileRedactCourtStaff')?.checked ? true : false,
        allowlist: (document.getElementById('fileAllowlist')?.value || '').trim(),
        keep_categories: catOpts.keep,
        extra_categories: catOpts.extra
      }),
      signal: ctrl.signal
    });
    clearTimeout(timer);
    const data = await res.json();
    if (!data.ok) { clearInterval(tick); alert('批量脱敏失败: ' + (data.error || '未知错误')); return; }
    if (data.async && data.batch_id) {
      await pollBatchProgress(data.batch_id, t0, tick);
      return;
    }
  } catch (e) {
    clearTimeout(timer); clearInterval(tick);
    alert((e && e.name === 'AbortError') ? '处理超时（10 分钟），请分批处理' : '批量请求异常: ' + e);
  }
}

let activeBatchPollId = '';
let currentBatchId = '';
let batchItemsState = [];
let batchExpandedSet = new Set();
let batchSearchMap = {};
let batchAddOpenSet = new Set();
let batchAddModeMap = {};
let batchAiQueue = [];
let batchAiRunningIdx = -1;
let ollamaReady = false;
let singleAiScanned = false;

async function pollBatchProgress(batchId, t0, tick) {
  activeBatchPollId = batchId;
  currentBatchId = batchId;
  batchItemsState = [];
  const fillEl = document.getElementById('batchProgressFill');
  const pctEl = document.getElementById('batchProgressPct');
  const txtEl = document.getElementById('batchProgressText');
  const dlBtn = document.getElementById('btnDownloadBatch');
  const loadLedBtn = document.getElementById('btnLoadBatchLedger');
  const dlLedBtn = document.getElementById('btnDownloadBatchLedger');
  if (dlBtn) dlBtn.classList.add('hidden');
  if (loadLedBtn) loadLedBtn.classList.add('hidden');
  if (dlLedBtn) dlLedBtn.classList.add('hidden');

  while (activeBatchPollId === batchId) {
    await new Promise(r => setTimeout(r, 550));
    try {
      const r = await fetch(`/api/batch-status/${batchId}`);
      const st = await r.json();
      if (!st.ok) continue;

      const total = Math.max(1, st.total || 1);
      const done = st.done || 0;
      const pct = st.finished ? 100 : Math.min(96, Math.round((done / total) * 90) + 5);
      if (fillEl) fillEl.style.width = pct + '%';
      if (pctEl) pctEl.textContent = pct + '%';
      if (txtEl) txtEl.textContent = st.stage || '正在处理…';

      if (st.items && st.items.length) {
        batchItemsState = st.items;
        renderBatchList();
      }

      if (st.finished) {
        clearInterval(tick);
        const el = document.getElementById('batchElapsed');
        if (el) el.textContent = '用时 ' + Math.round((Date.now() - t0) / 1000) + ' 秒';
        if (st.error) {
          alert(st.error);
          return;
        }
        const okCount = (st.files || []).length;
        const errCount = (st.skipped || []).length;
        document.getElementById('batchCount').textContent = errCount
          ? `(${okCount} 成功 / ${errCount} 失败)`
          : `(${okCount} 个文件已完成)`;
        if (dlBtn && st.download_batch_url) {
          dlBtn.href = st.download_batch_url;
          dlBtn.classList.remove('hidden');
        }
        if (loadLedBtn) loadLedBtn.classList.remove('hidden');
        if (dlLedBtn) {
          dlLedBtn.href = `/api/batch-ledger/${batchId}?download=1`;
          dlLedBtn.classList.remove('hidden');
        }
        return;
      }
    } catch (e) {
      // ignore transient poll error
    }
  }
}

function renderBatchList() {
  const listEl = document.getElementById('batchList');
  if (!listEl) return;
  listEl.innerHTML = batchItemsState.map((it, idx) => {
    const isExpanded = batchExpandedSet.has(idx);
    let rightHtml = '<span style="color:var(--text-muted);">⏳ 排队中</span>';
    let rowStyle = '';
    if (it.status === 'processing') {
      rightHtml = '<span style="color:var(--accent);font-weight:600;">🔄 处理中…</span>';
    } else if (it.status === 'done') {
      const repCount = (it.replacements || []).length;
      const toggleLabel = isExpanded ? '收起详情 ▲' : '展开详情 ▼';
      const dlLink = it.download_url
        ? `<a class="btn btn-ghost btn-sm" style="padding:3px 9px;font-size:12px;" href="${escapeHtml(it.download_url)}" download="${escapeHtml(it.out_filename || '')}">下载</a>`
        : '';
      let aiBtnHtml = '';
      if (it.ai_scanned) {
        const addTag = it.ai_added_count > 0 ? ` (+${it.ai_added_count})` : '';
        aiBtnHtml = `<button type="button" class="btn btn-ghost btn-sm" style="padding:3px 9px;font-size:12px;color:var(--success);margin-right:4px;" disabled title="已完成本地大模型补充识别">✓ 已大模型补扫${addTag}</button>`;
      } else if (batchAiRunningIdx === idx) {
        aiBtnHtml = `<button type="button" class="btn btn-secondary btn-sm" style="padding:3px 9px;font-size:12px;margin-right:4px;" disabled><span class="spinner" style="width:11px;height:11px;"></span>大模型识别中…</button>`;
      } else if (batchAiQueue.includes(idx)) {
        aiBtnHtml = `<button type="button" class="btn btn-secondary btn-sm" style="padding:3px 9px;font-size:12px;margin-right:4px;" disabled>⏳ 排队等待大模型…</button>`;
      } else {
        aiBtnHtml = `<button type="button" class="btn btn-secondary btn-sm" style="padding:3px 9px;font-size:12px;margin-right:4px;" onclick="enqueueBatchItemAiScan(${idx})" title="仅对本文件调用本地大模型补充识别漏网人名与机构">本地大模型补充识别脱敏</button>`;
      }
      const pdfPrevBtn = it.is_pdf_output
        ? `<button type="button" class="btn btn-secondary btn-sm" style="padding:3px 9px;font-size:12px;margin-right:4px;" onclick="openBatchPdfPreview('${currentBatchId}', ${idx})" title="预览脱敏后 PDF 并手动拉框补涂黑">👁 预览/涂黑</button>`
        : '';
      rightHtml = `<span class="badge badge-accent" style="margin-right:6px;">替换 ${repCount} 项</span>`
        + aiBtnHtml
        + pdfPrevBtn
        + `<button type="button" class="btn btn-secondary btn-sm" style="padding:3px 10px;font-size:12px;margin-right:4px;" onclick="toggleBatchItemDetail(${idx})">${toggleLabel}</button>`
        + `<button type="button" class="btn btn-ghost btn-sm" style="padding:3px 9px;font-size:12px;" onclick="copyBatchItemText(${idx}, this)" title="复制本文件脱敏纯文本">复制文本</button>`
        + dlLink
        + `<span style="color:var(--success);font-weight:600;margin-left:6px;">✅</span>`;
    } else if (it.status === 'error') {
      rightHtml = `<span style="color:var(--danger);font-size:12px;">⚠️ ${escapeHtml(it.reason || '失败')}</span>`;
      rowStyle = 'color:var(--danger);';
    }
    const detailHtml = (it.status === 'done' && isExpanded)
      ? `<div id="batch-detail-${idx}" class="batch-detail-panel">${buildBatchItemDetailHtml(idx)}</div>`
      : '';
    return `<div class="batch-item-wrap">
      <div class="batch-row" style="display:flex;justify-content:space-between;align-items:center;gap:12px;padding:9px 0;font-size:13.5px;${rowStyle}">
        <span style="font-weight:500;">${escapeHtml(it.name)}${it.out_filename ? ` <span style="font-size:12px;color:var(--text-muted);font-weight:400;">→ ${escapeHtml(it.out_filename)}</span>` : ''}</span>
        <span style="display:flex;align-items:center;flex-shrink:0;">${rightHtml}</span>
      </div>
      ${detailHtml}
    </div>`;
  }).join('');
}

function toggleBatchItemDetail(idx) {
  if (batchExpandedSet.has(idx)) {
    batchExpandedSet.delete(idx);
  } else {
    batchExpandedSet.add(idx);
  }
  renderBatchList();
}

function buildBatchItemDetailHtml(idx) {
  const it = batchItemsState[idx];
  if (!it) return '';
  const reps = it.replacements || [];
  const suspects = it.suspects || [];
  const warnings = it.warnings || [];
  const preserveList = it.preserve || [];
  const query = (batchSearchMap[idx] || '').trim().toLowerCase();
  const addOpen = batchAddOpenSet.has(idx);
  const addMode = batchAddModeMap[idx] || 'single';

  const warnsHtml = warnings.length
    ? `<div class="alert alert-warning" style="margin-top:0;margin-bottom:12px;"><div>${warnings.map(w => '• ' + escapeHtml(w)).join('<br>')}</div></div>`
    : '';

  const filtered = reps
    .map((item, rIdx) => ({ item, rIdx }))
    .filter(({ item }) => {
      if (!query) return true;
      return (item.original || '').toLowerCase().includes(query) ||
             (item.replacement || '').toLowerCase().includes(query) ||
             getCatLabel(item.category).toLowerCase().includes(query);
    });

  const rowsHtml = filtered.length === 0
    ? `<tr><td colspan="6" class="empty-state">${reps.length === 0 ? '当前未检测到需替换的信息，可点击右上方「增加替换信息」或「AI 模型深度补扫」补充' : '没有匹配当前搜索词的替换项'}</td></tr>`
    : filtered.map(({ item, rIdx }) => {
        const isCustomOnly = (item.source === 'manual' || item.source === 'ollama');
        const actionLabel = isCustomOnly ? '移除' : '保留原文';
        const countText = item.count ? `${item.count} 处` : '1 处';
        return `<tr>
          <td><span class="orig-code">${escapeHtml(item.original)}</span></td>
          <td style="text-align:center;color:var(--text-faint);">→</td>
          <td id="batch-rep-cell-${idx}-${rIdx}">
            <span class="rep-cell" onclick="editBatchReplacementInline(${idx}, ${rIdx})" title="点击自定义替换后的文字">
              <span>${escapeHtml(item.replacement)}</span>
              <svg class="icon icon-sm edit-hint" viewBox="0 0 24 24" style="width:12px;height:12px;"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>
            </span>
          </td>
          <td><span class="badge badge-txt">${escapeHtml(getCatLabel(item.category))}</span></td>
          <td style="color:var(--text-muted);font-size:12.5px;">${countText} · ${escapeHtml(getSourceLabel(item.source))}</td>
          <td style="text-align:right;">
            <button type="button" class="btn btn-ghost btn-sm" onclick="handleBatchRowAction(${idx}, ${rIdx})">${actionLabel}</button>
          </td>
        </tr>`;
      }).join('');

  const addDrawerHtml = addOpen ? `
    <div class="add-drawer" style="margin-bottom:12px;">
      <div class="add-drawer-top">
        <div style="display:flex;align-items:center;gap:12px;">
          <strong style="font-size:13px;">新增本文件替换项</strong>
          <div class="mode-switch-inline">
            <button type="button" class="${addMode === 'single' ? 'active' : ''}" onclick="switchBatchAddMode(${idx}, 'single')">单条添加</button>
            <button type="button" class="${addMode === 'batch' ? 'active' : ''}" onclick="switchBatchAddMode(${idx}, 'batch')">多行批量添加</button>
          </div>
        </div>
        <button type="button" class="btn btn-ghost btn-sm" onclick="toggleBatchAddDrawer(${idx}, false)">收起</button>
      </div>
      ${addMode === 'single' ? `
        <div class="add-form-row">
          <div>
            <label class="field-label">需要替换的原文（必填）</label>
            <input type="text" id="bNewOrig-${idx}" class="form-control" placeholder="如：张三、星河科技" onkeydown="if(event.key==='Enter')submitBatchSingleEntity(${idx})">
          </div>
          <div>
            <label class="field-label">替换为（选填，留空自动分配）</label>
            <input type="text" id="bNewRep-${idx}" class="form-control" placeholder="留空自动生成如 某甲 / 某单位A" onkeydown="if(event.key==='Enter')submitBatchSingleEntity(${idx})">
          </div>
          <div>
            <label class="field-label">信息类别</label>
            <select id="bNewCat-${idx}" class="form-control">
              <option value="auto" selected>自动判断</option>
              <option value="person">人名 / 当事人</option>
              <option value="organization">机构 / 公司</option>
              <option value="address">详细地址</option>
              <option value="other">其他敏感词</option>
            </select>
          </div>
          <div>
            <button type="button" class="btn btn-primary" onclick="submitBatchSingleEntity(${idx})">添加并更新本文件</button>
          </div>
        </div>
      ` : `
        <div>
          <label class="field-label">每行输入一条；支持直接写「原文」，或用「原文 = 替身」指定替换词</label>
          <textarea id="bNewBatch-${idx}" rows="3" placeholder="王五&#10;杭州某某网络科技有限公司&#10;李某某 = 李某"></textarea>
          <div style="margin-top:8px;display:flex;justify-content:flex-end;">
            <button type="button" class="btn btn-primary btn-sm" onclick="submitBatchMultiEntities(${idx})">批量添加并更新本文件</button>
          </div>
        </div>
      `}
    </div>` : '';

  const preservedHtml = preserveList.length ? `
    <div class="preserved-bar">
      <span>本文件已设为保留原文：</span>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        ${preserveList.map((orig, pIdx) => `<span class="chip"><span>${escapeHtml(orig)}</span><button type="button" title="取消豁免" onclick="restoreBatchPreserved(${idx}, ${pIdx})">×</button></span>`).join('')}
      </div>
    </div>` : '';

  const suspectsHtml = suspects.length ? `
    <div style="margin-top:14px;">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
        <strong style="font-size:13.5px;">疑似漏网信息复核</strong>
        <span class="badge badge-warning">${suspects.length} 处待确认</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>疑似敏感词</th><th>推测类别</th><th>提示依据</th><th style="text-align:right;">快捷操作</th></tr></thead>
          <tbody>
            ${suspects.map((s, sIdx) => `<tr>
              <td><span class="orig-code" style="color:var(--warning);">${escapeHtml(s.text)}</span></td>
              <td><span class="badge badge-txt">${escapeHtml(getCatLabel(s.category))}</span></td>
              <td style="color:var(--text-muted);font-size:12.5px;">${escapeHtml(s.reason || '上下文疑似敏感名称')}</td>
              <td style="text-align:right;"><button type="button" class="btn btn-secondary btn-sm" onclick="promoteBatchSuspect(${idx}, ${sIdx})">＋ 加入替换</button></td>
            </tr>`).join('')}
          </tbody>
        </table>
      </div>
    </div>` : '';

  return `
    ${warnsHtml}
    <div class="workbench-header" style="margin-bottom:10px;">
      <div class="workbench-title-group">
        <strong style="font-size:14px;">已替换信息清单</strong>
        <span class="badge badge-accent">${reps.length} 项 · 共 ${it.total_occurrences || reps.length} 处</span>
      </div>
      <div class="workbench-actions">
        <input type="text" class="form-control search-input" style="width:160px;" placeholder="搜索原文或替身…" value="${escapeHtml(batchSearchMap[idx] || '')}" oninput="onBatchSearchInput(${idx}, this.value)">
        <button type="button" id="bTextCheckBtn-${idx}" class="btn btn-secondary btn-sm" onclick="toggleBatchItemTextCheck(${idx})">抽查正文 ▼</button>
        <button type="button" class="btn btn-accent btn-sm" onclick="toggleBatchAddDrawer(${idx}, true)">＋ 增加替换信息</button>
      </div>
    </div>
    <div id="bTextCheckWrap-${idx}" class="hidden" style="margin-bottom:12px;">
      <div style="font-size:12px;color:var(--text-muted);margin-bottom:6px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <span><span class="hl-rep">浅蓝</span> = 已替身 · <span class="hl-warn" style="cursor:default;">浅黄</span> = 疑似残留（点击黄标词可一键加入替换）</span>
        <span id="bTextCheckBadge-${idx}" class="badge badge-txt"></span>
      </div>
      <div id="bTextCheckBox-${idx}" class="text-check-box"></div>
    </div>
    ${addDrawerHtml}
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th style="width:28%;">原文内容</th>
            <th style="width:4%;text-align:center;"></th>
            <th style="width:24%;">替换为（点击可改）</th>
            <th style="width:14%;">类别</th>
            <th style="width:16%;">命中 / 来源</th>
            <th style="width:14%;text-align:right;">操作</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>
    ${preservedHtml}
    ${suspectsHtml}
  `;
}

function onBatchSearchInput(idx, val) {
  batchSearchMap[idx] = val || '';
  const panel = document.getElementById(`batch-detail-${idx}`);
  if (panel) panel.innerHTML = buildBatchItemDetailHtml(idx);
}

function toggleBatchAddDrawer(idx, open) {
  if (open) batchAddOpenSet.add(idx);
  else batchAddOpenSet.delete(idx);
  const panel = document.getElementById(`batch-detail-${idx}`);
  if (panel) panel.innerHTML = buildBatchItemDetailHtml(idx);
}

function switchBatchAddMode(idx, mode) {
  batchAddModeMap[idx] = mode;
  const panel = document.getElementById(`batch-detail-${idx}`);
  if (panel) panel.innerHTML = buildBatchItemDetailHtml(idx);
}

function editBatchReplacementInline(idx, rIdx) {
  const it = batchItemsState[idx];
  const rep = it && it.replacements && it.replacements[rIdx];
  if (!rep) return;
  const cell = document.getElementById(`batch-rep-cell-${idx}-${rIdx}`);
  if (!cell) return;
  cell.innerHTML = `
    <div class="inline-edit-wrap">
      <input type="text" id="b-inline-input-${idx}-${rIdx}" class="inline-edit-input" value="${escapeHtml(rep.replacement)}"
             onkeydown="if(event.key==='Enter')saveBatchInlineReplacement(${idx}, ${rIdx});if(event.key==='Escape')renderBatchList();">
      <button type="button" class="btn btn-primary btn-sm" style="padding:4px 9px;" onclick="saveBatchInlineReplacement(${idx}, ${rIdx})">确定</button>
      <button type="button" class="btn btn-ghost btn-sm" style="padding:4px 7px;" onclick="renderBatchList()">取消</button>
    </div>`;
  const inp = document.getElementById(`b-inline-input-${idx}-${rIdx}`);
  if (inp) { inp.focus(); inp.select(); }
}

function upsertBatchItemCustom(it, orig, rep, cat, source) {
  const cleanOrig = (orig || '').trim();
  if (!cleanOrig) return false;
  it.preserve = (it.preserve || []).filter(p => p !== cleanOrig);
  it.custom_entities = it.custom_entities || [];
  const resolvedCat = (!cat || cat === 'auto') ? guessCategory(cleanOrig) : cat;
  const rec = { original: cleanOrig, replacement: (rep || '').trim(), category: resolvedCat, role: 'party', source: source || 'manual' };
  const ei = it.custom_entities.findIndex(e => e.original === cleanOrig);
  if (ei >= 0) it.custom_entities[ei] = rec;
  else it.custom_entities.push(rec);
  return true;
}

async function recomputeBatchItem(idx) {
  const it = batchItemsState[idx];
  if (!it || !currentBatchId) return;
  const panel = document.getElementById(`batch-detail-${idx}`);
  if (panel) panel.style.opacity = '0.6';
  try {
    const res = await fetch('/api/batch-item-redact', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        batch_id: currentBatchId,
        idx: idx,
        entities: it.custom_entities || [],
        preserve: it.preserve || [],
        ai_scanned: Boolean(it.ai_scanned),
      }),
    });
    const data = await res.json();
    if (!data.ok) {
      alert('更新该文件失败: ' + (data.error || '未知错误'));
      if (panel) panel.style.opacity = '1';
      return;
    }
    batchItemsState[idx] = data.item;
    renderBatchList();
  } catch (err) {
    if (panel) panel.style.opacity = '1';
    alert('更新该文件请求异常: ' + err);
  }
}

async function saveBatchInlineReplacement(idx, rIdx) {
  const it = batchItemsState[idx];
  const rep = it && it.replacements && it.replacements[rIdx];
  const inp = document.getElementById(`b-inline-input-${idx}-${rIdx}`);
  if (!rep || !inp) return;
  const newRep = inp.value.trim();
  if (!newRep || newRep === rep.replacement) {
    renderBatchList();
    return;
  }
  upsertBatchItemCustom(it, rep.original, newRep, rep.category || 'other', 'manual');
  await recomputeBatchItem(idx);
}

async function handleBatchRowAction(idx, rIdx) {
  const it = batchItemsState[idx];
  const rep = it && it.replacements && it.replacements[rIdx];
  if (!rep) return;
  const orig = rep.original;
  it.custom_entities = it.custom_entities || [];
  const hadCustom = it.custom_entities.some(e => e.original === orig);
  it.custom_entities = it.custom_entities.filter(e => e.original !== orig);
  if (!hadCustom || rep.source !== 'manual') {
    it.preserve = Array.from(new Set([...(it.preserve || []), orig]));
  }
  await recomputeBatchItem(idx);
}

async function restoreBatchPreserved(idx, pIdx) {
  const it = batchItemsState[idx];
  if (!it || !it.preserve) return;
  it.preserve.splice(pIdx, 1);
  await recomputeBatchItem(idx);
}

async function promoteBatchSuspect(idx, sIdx) {
  const it = batchItemsState[idx];
  const s = it && it.suspects && it.suspects[sIdx];
  if (!s || !s.text) return;
  upsertBatchItemCustom(it, s.text, '', s.category || guessCategory(s.text), 'manual');
  await recomputeBatchItem(idx);
}

async function submitBatchSingleEntity(idx) {
  const it = batchItemsState[idx];
  const origInp = document.getElementById(`bNewOrig-${idx}`);
  const repInp = document.getElementById(`bNewRep-${idx}`);
  const catSel = document.getElementById(`bNewCat-${idx}`);
  if (!it || !origInp) return;
  const orig = origInp.value.trim();
  if (!orig) { alert('请输入需要替换的原文内容'); origInp.focus(); return; }
  upsertBatchItemCustom(it, orig, repInp ? repInp.value.trim() : '', catSel ? catSel.value : 'auto', 'manual');
  await recomputeBatchItem(idx);
}

async function submitBatchMultiEntities(idx) {
  const it = batchItemsState[idx];
  const ta = document.getElementById(`bNewBatch-${idx}`);
  if (!it || !ta) return;
  const lines = ta.value.split('\n').map(l => l.trim()).filter(Boolean);
  if (!lines.length) { alert('请至少输入一行需要替换的信息'); ta.focus(); return; }
  lines.forEach(line => {
    const eq = line.indexOf('=');
    if (eq > 0) upsertBatchItemCustom(it, line.slice(0, eq).trim(), line.slice(eq + 1).trim(), 'auto', 'manual');
    else upsertBatchItemCustom(it, line, '', 'auto', 'manual');
  });
  await recomputeBatchItem(idx);
}

function enqueueBatchItemAiScan(idx) {
  const it = batchItemsState[idx];
  if (!it || !currentBatchId || it.ai_scanned) return;
  if (!ollamaReady) {
    alert('当前未检测到已就绪的本地大模型（qwen3:8b）。\n\n若首次启动时跳过了模型下载，可重启应用联网完成一次性下载；当前已由本地规则引擎完成脱敏。');
    return;
  }
  if (batchAiRunningIdx === idx || batchAiQueue.includes(idx)) return;
  batchAiQueue.push(idx);
  renderBatchList();
  processBatchAiQueue();
}

async function processBatchAiQueue() {
  if (batchAiRunningIdx >= 0 || !batchAiQueue.length) return;
  const idx = batchAiQueue.shift();
  const it = batchItemsState[idx];
  if (!it || !currentBatchId) {
    processBatchAiQueue();
    return;
  }
  batchAiRunningIdx = idx;
  renderBatchList();
  try {
    const res = await fetch('/api/batch-item-ai-extract', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ batch_id: currentBatchId, idx }),
    });
    const data = await res.json();
    if (!data.ok) {
      alert(`「${it.name}」大模型补充识别失败：` + (data.error || '未知错误'));
    } else {
      const existing = new Set((it.replacements || []).map(r => r.original));
      const pres = new Set(it.preserve || []);
      let added = 0;
      (data.entities || []).forEach(ent => {
        if (!ent.original || pres.has(ent.original) || existing.has(ent.original)) return;
        if (upsertBatchItemCustom(it, ent.original, '', ent.category || 'person', 'ollama')) {
          existing.add(ent.original);
          added++;
        }
      });
      it.ai_scanned = true;
      it.ai_added_count = added;
      if (added > 0) {
        await recomputeBatchItem(idx);
        if (batchItemsState[idx]) {
          batchItemsState[idx].ai_scanned = true;
          batchItemsState[idx].ai_added_count = added;
        }
      }
    }
  } catch (err) {
    alert(`「${it.name}」大模型补充识别请求异常：` + err);
  } finally {
    batchAiRunningIdx = -1;
    renderBatchList();
    processBatchAiQueue();
  }
}

// 多文件批量脱敏
async function handleBatchSelect(files) {
  const totalBytes = files.reduce(function(a, f) { return a + f.size; }, 0);
  const LIMIT = 150 * 1024 * 1024;
  if (totalBytes > LIMIT) {
    alert('所选 ' + files.length + ' 个文件合计 ' + formatSize(totalBytes)
      + '，超过单次上限 150MB。\n\n请分批选择，或先拆分大文件后重试。');
    return;
  }
  currentBatchId = '';
  batchItemsState = [];
  batchExpandedSet = new Set();
  batchSearchMap = {};
  batchAddOpenSet = new Set();
  batchAddModeMap = {};
  batchAiQueue = [];
  batchAiRunningIdx = -1;

  const panel = document.getElementById('batchPanel');
  const listEl = document.getElementById('batchList');
  panel.classList.remove('hidden');
  // 明确告知这是耗时操作，避免用户以为卡死
  const totalMB = (totalBytes / 1024 / 1024).toFixed(1);
  const est = Math.max(5, Math.round(totalBytes / 1024 / 1024 * 3));
  const el0 = document.getElementById('batchElapsed');
  if (el0) el0.textContent = '共 ' + totalMB + ' MB，预计 ' + est + ' 秒左右…';
  document.getElementById('fileInfoBar').classList.add('hidden');
  document.getElementById('fileResultPanel').classList.add('hidden');
  document.getElementById('batchCount').textContent = '(' + files.length + ' 个文件)';
  listEl.innerHTML = files.map(function(f) {
    return '<div class="batch-item-wrap"><div class="batch-row" style="display:flex;justify-content:space-between;padding:8px 0;font-size:13px;">'
      + '<span>' + escapeHtml(f.name) + '</span>'
      + '<span style="color:var(--text-muted);">' + formatSize(f.size) + ' · 处理中…</span></div></div>';
  }).join('');

  const fd = new FormData();
  files.forEach(function(f) { fd.append('files', f, f.name); });
  fd.append('mode', 'ai');
  fd.append('auto_confident', document.getElementById('fileAutoConfident')?.checked ? 'true' : 'false');
  fd.append('redact_seals', document.getElementById('fileRedactSeals')?.checked ? 'true' : 'false');
  fd.append('pdf_to_docx', document.getElementById('filePdfToDocx')?.checked ? 'true' : 'false');
  fd.append('use_ai_model', document.getElementById('fileUseAiModel')?.checked ? 'true' : 'false');
  fd.append('redact_court_staff', document.getElementById('fileRedactCourtStaff')?.checked ? 'true' : 'false');
  const allowVal = (document.getElementById('fileAllowlist')?.value || '').trim();
  if (allowVal) fd.append('allowlist', allowVal);
  const catOptsMp = collectBatchCategoryOptions();
  if (catOptsMp.keep.length) fd.append('keep_categories', catOptsMp.keep.join(','));
  if (catOptsMp.extra.length) fd.append('extra_categories', catOptsMp.extra.join(','));

  // 实时耗时计时器，让用户知道还在跑而不是卡死
  const t0 = Date.now();
  const tick = setInterval(function(){
    const sec = Math.floor((Date.now() - t0) / 1000);
    const st = document.getElementById('batchElapsed');
    if (st) st.textContent = '已处理 ' + sec + ' 秒…（文件多或含扫描页时需要更久，请勿关闭窗口）';
  }, 1000);

  // 超时保护：10 分钟后主动放弃并提示，而不是无限转圈
  const ctrl = new AbortController();
  const timer = setTimeout(function(){ ctrl.abort(); }, 10 * 60 * 1000);

  try {
    const res = await fetch('/api/redact-batch', {method: 'POST', body: fd, signal: ctrl.signal});
    clearTimeout(timer);
    let data;
    try {
      data = await res.json();
    } catch (parseErr) {
      clearInterval(tick);
      throw new Error('服务返回异常（HTTP ' + res.status + '），可能处理超时或文件过多');
    }
    if (!data.ok) { clearInterval(tick); alert('批量脱敏失败: ' + (data.error || '未知错误')); return; }
    if (data.async && data.batch_id) {
      await pollBatchProgress(data.batch_id, t0, tick);
      return;
    }
    if (!data.ok) { alert('批量脱敏失败: ' + (data.error || '未知错误')); return; }
    document.getElementById('btnDownloadBatch').href = data.download_batch_url;
    const sec = Math.round((Date.now() - t0) / 1000);
    const st = document.getElementById('batchElapsed');
    if (st) st.textContent = '用时 ' + sec + ' 秒';
    listEl.innerHTML = (data.files || []).map(function(n) {
      return '<div class="batch-row" style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid var(--border);font-size:13px;">'
        + '<span>' + n + '</span><span style="color:#16a34a;">✅ 已完成</span></div>';
    }).join('');
  } catch (e) {
    clearTimeout(timer); clearInterval(tick);
    const msg = (e && e.name === 'AbortError')
      ? '处理超过 10 分钟仍未完成，已中止。\n\n建议分批选择文件（每批 3-5 份）：\n选文件 → 框选一部分 → 处理完成后再选下一批。'
      : '批量请求异常: ' + e;
    alert(msg);
    const st = document.getElementById('batchElapsed');
    if (st) st.textContent = '处理失败';
  }
}

async function handleFileSelect(file) {
  if (!file) return;
  currentFile = file;
  currentTaskId = '';
  customEntities = [];
  preservedSet = new Set();
  lastReplacements = [];
  lastSuspects = [];
  singleAiScanned = false;
  appliedManualBoxes = [];
  manualRedactionBoxes = [];
  activeBatchPreview = null;
  updateManualBoxCount();
  const pc1 = document.getElementById('pdfPreviewCard');
  if (pc1) pc1.classList.add('hidden');
  const aiBtn0 = document.getElementById('btnAiDeepScan');
  if (aiBtn0) { aiBtn0.disabled = false; const sp = aiBtn0.querySelector('span'); if (sp) sp.textContent = '本地大模型补充识别脱敏'; }
  const bp = document.getElementById('batchPanel');
  if (bp) bp.classList.add('hidden');
  const tcBody = document.getElementById('singleTextCheckBody');
  if (tcBody) tcBody.classList.add('hidden');
  const tcBtn = document.getElementById('btnToggleSingleTextCheck');
  if (tcBtn) tcBtn.textContent = '展开抽查 ▼';
  const tcBadge = document.getElementById('singleTextCheckBadge');
  if (tcBadge) { tcBadge.className = 'badge badge-txt'; tcBadge.textContent = '点击展开抽查'; }

  document.getElementById('fileName').textContent = file.name;
  document.getElementById('fileSize').textContent = `(${formatSize(file.size)})`;

  const ext = file.name.split('.').pop().toLowerCase();
  const badge = document.getElementById('fileBadge');
  badge.className = 'badge';
  if (ext === 'pdf') {
    badge.classList.add('badge-pdf');
    badge.textContent = 'PDF';
  } else if (ext === 'docx') {
    badge.classList.add('badge-docx');
    badge.textContent = 'DOCX';
  } else {
    badge.classList.add('badge-txt');
    badge.textContent = ext.toUpperCase();
  }

  document.getElementById('fileInfoBar').classList.remove('hidden');
  document.getElementById('fileDropzone').classList.add('hidden');
  document.getElementById('mixedScanAlert').classList.add('hidden');
  document.getElementById('scannedAlert').classList.add('hidden');
  document.getElementById('fileResultPanel').classList.add('hidden');
  showProcessing(true, '正在预检文档结构…');

  const formData = new FormData();
  formData.append('file', file);
  try {
    const res = await fetch('/api/inspect', { method: 'POST', body: formData });
    const data = await res.json();
    if (!data.ok) {
      showProcessing(false);
      alert('文档预检失败：' + (data.error || '未知错误'));
      resetFile();
      return;
    }

    // 任意 PDF（含扫描件、混合页）均可直接脱敏：universal_pdf 会 OCR 定位后原位擦除并写入新文字
    document.getElementById('fileStartBtn').disabled = false;
    document.getElementById('fileScanBadge').classList.add('hidden');
    document.getElementById('mixedScanAlert').classList.add('hidden');
    if (data.is_pdf && !data.has_text_layer) {
      document.getElementById('fileTextLayerBadge').classList.add('hidden');
      const sa = document.getElementById('scannedAlert');
      if (sa) {
        sa.classList.remove('hidden');
        sa.textContent = '无文字层扫描页将自动通过本地 OCR 原位擦除并替换为新文字';
      }
    } else if (data.is_pdf) {
      document.getElementById('fileTextLayerBadge').classList.remove('hidden');
      const sa = document.getElementById('scannedAlert');
      if (sa) sa.classList.add('hidden');
    } else {
      document.getElementById('fileTextLayerBadge').classList.add('hidden');
      const sa = document.getElementById('scannedAlert');
      if (sa) sa.classList.add('hidden');
    }
    document.getElementById('fileStartBtn').querySelector('span').textContent = '重新执行脱敏';

    // 上传后自动识别并展示已替换信息清单
    await startFileRedact();
  } catch (err) {
    showProcessing(false);
    alert('本地服务通信异常：' + err);
    resetFile();
  }
}

function resetFile() {
  currentFile = null;
  currentTaskId = '';
  customEntities = [];
  preservedSet = new Set();
  lastReplacements = [];
  lastSuspects = [];
  singleAiScanned = false;
  appliedManualBoxes = [];
  manualRedactionBoxes = [];
  activeBatchPreview = null;
  updateManualBoxCount();
  const pc1 = document.getElementById('pdfPreviewCard');
  if (pc1) pc1.classList.add('hidden');
  const aiBtn0 = document.getElementById('btnAiDeepScan');
  if (aiBtn0) { aiBtn0.disabled = false; const sp = aiBtn0.querySelector('span'); if (sp) sp.textContent = '本地大模型补充识别脱敏'; }
  document.getElementById('fileInput').value = '';
  document.getElementById('fileInfoBar').classList.add('hidden');
  document.getElementById('fileDropzone').classList.remove('hidden');
  document.getElementById('scannedAlert').classList.add('hidden');
  document.getElementById('mixedScanAlert').classList.add('hidden');
  document.getElementById('fileResultPanel').classList.add('hidden');
  showProcessing(false);
}

function showProcessing(visible, text) {
  const bar = document.getElementById('processingBanner');
  if (text) document.getElementById('processingText').textContent = text;
  bar.classList.toggle('hidden', !visible);
}

function formatSize(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}
async function startFileRedact(runAiNow) {
  if (!currentFile) return;
  const startBtn = document.getElementById('fileStartBtn');
  startBtn.disabled = true;
  const useAi = (runAiNow === true || (!currentTaskId && runAiNow !== false))
    && Boolean(document.getElementById('fileUseAiModel')?.checked);
  const progressId = 'p' + Math.random().toString(36).slice(2, 12);
  showProcessing(true, useAi
    ? '正在准备文件并启用本地大模型深度识别…'
    : '正在读取文件并检测文档结构…');

  const formData = new FormData();
  formData.append('progress_id', progressId);
  if (currentTaskId) {
    formData.append('reuse_task_id', currentTaskId);
  } else {
    formData.append('file', currentFile);
  }
  formData.append('mode', 'ai');
  formData.append('auto_confident', document.getElementById('fileAutoConfident').checked ? 'true' : 'false');
  formData.append('redact_court_staff', document.getElementById('fileRedactCourtStaff').checked ? 'true' : 'false');
  formData.append('redact_seals', document.getElementById('fileRedactSeals')?.checked ? 'true' : 'false');
  formData.append('pdf_to_docx', document.getElementById('filePdfToDocx')?.checked ? 'true' : 'false');
  formData.append('use_ai_model', useAi ? 'true' : 'false');

  const keepSet = new Set();
  const extraSet = new Set();
  if (document.getElementById('fileKeepUscc').checked) {
    keepSet.add('uscc');
  }
  if (catsCustomized) {
    const checked = new Set(Array.from(document.querySelectorAll('.cat-box:checked')).map(b => b.value));
    ALL_CATS.forEach(c => {
      if (checked.has(c)) {
        extraSet.add(c);
      } else {
        keepSet.add(c);
      }
    });
  }
  if (keepSet.size > 0) formData.append('keep_categories', Array.from(keepSet).join(','));
  if (extraSet.size > 0) formData.append('extra_categories', Array.from(extraSet).join(','));

  if (customEntities.length > 0) {
    const entsJson = JSON.stringify({ entities: customEntities });
    document.getElementById('fileEntitiesJson').value = entsJson;
    formData.append('entities', entsJson);
  } else {
    document.getElementById('fileEntitiesJson').value = '';
  }

  if (preservedSet.size > 0) {
    formData.append('preserve', Array.from(preservedSet).join('\n'));
  }

  const allowlist = document.getElementById('fileAllowlist').value.trim();
  if (allowlist) formData.append('allowlist', allowlist);
  const allManualBoxes = (typeof appliedManualBoxes !== 'undefined' ? appliedManualBoxes : []).concat(
    typeof manualRedactionBoxes !== 'undefined' ? manualRedactionBoxes : []
  );
  if (allManualBoxes.length > 0) {
    formData.append('manual_boxes', JSON.stringify(allManualBoxes));
  }

  let progActive = true;
  const progTimer = setInterval(async () => {
    if (!progActive) return;
    try {
      const pr = await fetch(`/api/task-progress/${progressId}`);
      const pd = await pr.json();
      if (progActive && pd.ok && pd.stage) {
        showProcessing(true, pd.stage);
      }
    } catch (e) {}
  }, 450);

  try {
    let res = await fetch('/api/redact-file', { method: 'POST', body: formData });
    let data = await res.json();

    // 若原 task 缓存过期，自动附带原文件重试一次
    if (!data.ok && currentTaskId && (data.error || '').includes('过期')) {
      currentTaskId = '';
      formData.delete('reuse_task_id');
      formData.append('file', currentFile);
      res = await fetch('/api/redact-file', { method: 'POST', body: formData });
      data = await res.json();
    }

    progActive = false;
    clearInterval(progTimer);
    startBtn.disabled = false;
    showProcessing(false);

    if (!data.ok && !data.out_filename) {
      alert('脱敏处理未完成：' + (data.error || '未知错误'));
      return false;
    }

    if (data.task_id) currentTaskId = data.task_id;
    if (data.ledger && Object.keys(data.ledger).length > 0) {
      currentLedgerData = data.ledger;
      document.getElementById('restoreLedgerInput').value = JSON.stringify(data.ledger, null, 2);
    }

    renderFileResult(data);
    return true;
  } catch (err) {
    progActive = false;
    clearInterval(progTimer);
    startBtn.disabled = false;
    showProcessing(false);
    alert('请求失败：' + err);
    return false;
  }
}

function renderFileResult(data) {
  const panel = document.getElementById('fileResultPanel');
  panel.classList.remove('hidden');

  const statusBadge = document.getElementById('resultStatusBadge');
  statusBadge.className = 'badge';
  if (data.status === 'PASS') {
    statusBadge.classList.add('badge-success');
    statusBadge.textContent = '脱敏通过';
  } else if (data.status === 'WARN') {
    statusBadge.classList.add('badge-warning');
    statusBadge.textContent = '建议复核';
  } else {
    statusBadge.classList.add('badge-danger');
    statusBadge.textContent = '存在残留风险';
  }

  document.getElementById('resultSummaryText').textContent = data.out_filename || '脱敏结果已生成';

  const repList = data.replacements || [];
  lastReplacements = repList;
  lastSuspects = data.suspects || [];
  // 缓存大模型识别出的实体，避免后续单条增改重跑时重复调用大模型
  repList.forEach(r => {
    if (r.source === 'ollama' && r.original && !customEntities.some(e => e.original === r.original)) {
      customEntities.push({
        original: r.original,
        replacement: '',
        category: r.category || 'person',
        role: r.role || 'party',
        source: 'ollama',
      });
    }
  });

  if (data.is_scan) {
    document.getElementById('resultSubSummary').textContent =
      `已按 OCR 坐标完成物理涂黑（共遮盖 ${data.hits_count || 0} 处结构化敏感信息），交付前请逐页人工复核`;
    document.getElementById('replacementsSection').classList.add('hidden');
  } else {
    const totalOcc = data.total_occurrences || repList.length;
    document.getElementById('resultSubSummary').textContent =
      `已识别 ${repList.length} 类敏感词项，全文共完成 ${totalOcc} 处替换 · 支持随时新增或调整替换内容`;
    document.getElementById('replacementsSection').classList.remove('hidden');
  }

  const btnFile = document.getElementById('btnDownloadFile');
  btnFile.href = data.download_file_url || data.download_url || '#';
  btnFile.download = data.out_filename || 'redacted_document';

  const btnPrev = document.getElementById('btnTogglePreview');
  const prevCard = document.getElementById('pdfPreviewCard');
  const isPdfOut = (data.out_filename || '').toLowerCase().endsWith('.pdf');
  if (btnPrev) btnPrev.classList.toggle('hidden', !isPdfOut);
  if (isPdfOut && prevCard) {
    activeBatchPreview = null;
    const alertsDiv = document.getElementById('fileResultAlerts');
    if (alertsDiv && alertsDiv.parentNode && prevCard.parentNode !== alertsDiv.parentNode) {
      alertsDiv.parentNode.insertBefore(prevCard, alertsDiv.nextSibling);
    }
    prevCard.classList.remove('hidden');
    const hintEl = document.getElementById('previewModeHint');
    if (hintEl) {
      hintEl.textContent = '当前为「直接 PDF 脱敏」输出：用鼠标在下方页面图像上拖拽框选遗漏区域，点击「应用手动涂黑」即可物理擦除。';
    }
    (async () => {
      try {
        const res = await fetch(`/api/preview-info/${currentTaskId}`);
        const info = await res.json();
        previewTotalPages = Math.max(1, info.page_count || 1);
        if (previewPage > previewTotalPages || previewPage < 1) previewPage = 1;
        loadPreviewPage();
      } catch (e) {}
    })();
  } else if (prevCard) {
    prevCard.classList.add('hidden');
  }

  const btnAudit = document.getElementById('btnDownloadAudit');
  if (data.download_audit_url) {
    btnAudit.href = data.download_audit_url;
    btnAudit.classList.remove('hidden');
  } else {
    btnAudit.classList.add('hidden');
  }

  const btnLedger = document.getElementById('btnDownloadLedger');
  if (data.download_ledger_url) {
    btnLedger.href = data.download_ledger_url;
    btnLedger.classList.remove('hidden');
  } else {
    btnLedger.classList.add('hidden');
  }

  const alertsDiv = document.getElementById('fileResultAlerts');
  alertsDiv.innerHTML = '';
  if (data.warnings && data.warnings.length > 0) {
    const alertBox = document.createElement('div');
    alertBox.className = 'alert alert-warning';
    alertBox.innerHTML = '<div>' + data.warnings.map(w => '• ' + escapeHtml(w)).join('<br>') + '</div>';
    alertsDiv.appendChild(alertBox);
  }

  renderReplacementsTable();
  renderPreservedBar();
  renderSuspectsTable();
  refreshSingleTextCheckIfOpen();
}

function renderReplacementsTable() {
  const query = (document.getElementById('repSearchInput').value || '').trim().toLowerCase();
  document.getElementById('replacementsCount').textContent = lastReplacements.length;
  const tbody = document.getElementById('replacementsTbody');
  tbody.innerHTML = '';

  const filtered = lastReplacements
    .map((item, index) => ({ item, index }))
    .filter(({ item }) => {
      if (!query) return true;
      return (item.original || '').toLowerCase().includes(query) ||
             (item.replacement || '').toLowerCase().includes(query) ||
             getCatLabel(item.category).toLowerCase().includes(query);
    });

  if (filtered.length === 0) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td colspan="6" class="empty-state">${
      lastReplacements.length === 0
        ? '当前未检测到需替换的信息，可点击右上方「增加替换信息」或「AI 模型深度补扫」补充'
        : '没有匹配当前搜索词的替换项'
    }</td>`;
    tbody.appendChild(tr);
    return;
  }

  filtered.forEach(({ item, index }) => {
    const isCustomOnly = (item.source === 'manual' || item.source === 'ollama');
    const actionLabel = isCustomOnly ? '移除' : '保留原文';
    const actionTitle = isCustomOnly ? '从自定义替换列表中移除此项' : '不脱敏该词，在文档中保留原样';
    const countText = item.count ? `${item.count} 处` : '1 处';

    const tr = document.createElement('tr');
    tr.id = `rep-row-${index}`;
    tr.innerHTML = `
      <td><span class="orig-code">${escapeHtml(item.original)}</span></td>
      <td style="text-align:center;color:var(--text-faint);">→</td>
      <td id="rep-cell-wrap-${index}">
        <span class="rep-cell" onclick="editReplacementInline(${index})" title="点击自定义替换后的文字">
          <span>${escapeHtml(item.replacement)}</span>
          <svg class="icon icon-sm edit-hint" viewBox="0 0 24 24" style="width:12px;height:12px;"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>
        </span>
      </td>
      <td><span class="badge badge-txt">${escapeHtml(getCatLabel(item.category))}</span></td>
      <td style="color:var(--text-muted);font-size:12.5px;">${countText} · ${escapeHtml(getSourceLabel(item.source))}</td>
      <td style="text-align:right;">
        <button type="button" class="btn btn-ghost btn-sm" onclick="handleRowAction(${index})" title="${actionTitle}">${actionLabel}</button>
      </td>
    `;
    tbody.appendChild(tr);
  });
}

function filterReplacementsTable() {
  renderReplacementsTable();
}

function editReplacementInline(index) {
  const item = lastReplacements[index];
  if (!item) return;
  const cell = document.getElementById(`rep-cell-wrap-${index}`);
  if (!cell) return;

  cell.innerHTML = `
    <div class="inline-edit-wrap">
      <input type="text" id="inline-rep-input-${index}" class="inline-edit-input" value="${escapeHtml(item.replacement)}"
             onkeydown="if(event.key==='Enter')saveInlineReplacement(${index});if(event.key==='Escape')renderReplacementsTable();">
      <button type="button" class="btn btn-primary btn-sm" style="padding:4px 9px;" onclick="saveInlineReplacement(${index})">确定</button>
      <button type="button" class="btn btn-ghost btn-sm" style="padding:4px 7px;" onclick="renderReplacementsTable()">取消</button>
    </div>
  `;
  const inp = document.getElementById(`inline-rep-input-${index}`);
  if (inp) {
    inp.focus();
    inp.select();
  }
}

async function saveInlineReplacement(index) {
  const item = lastReplacements[index];
  const inp = document.getElementById(`inline-rep-input-${index}`);
  if (!item || !inp) return;
  const newRep = inp.value.trim();
  if (!newRep || newRep === item.replacement) {
    renderReplacementsTable();
    return;
  }
  upsertCustomEntity(item.original, newRep, item.category || 'other', 'manual');
  await startFileRedact();
}

async function handleRowAction(index) {
  const item = lastReplacements[index];
  if (!item) return;
  if (item.category === 'seal' || item.source === 'vision') {
    const sealBox = document.getElementById('fileRedactSeals');
    if (sealBox) sealBox.checked = false;
    await startFileRedact(false);
    return;
  }
  const orig = item.original;
  const hadCustom = customEntities.some(e => e.original === orig);
  customEntities = customEntities.filter(e => e.original !== orig);
  if (!hadCustom || item.source !== 'manual') {
    preservedSet.add(orig);
  }
  await startFileRedact(false);
}

function renderPreservedBar() {
  const bar = document.getElementById('preservedBar');
  const wrap = document.getElementById('preservedChips');
  wrap.innerHTML = '';
  if (preservedSet.size === 0) {
    bar.classList.add('hidden');
    return;
  }
  bar.classList.remove('hidden');
  Array.from(preservedSet).forEach(orig => {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.innerHTML = `<span>${escapeHtml(orig)}</span>`;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = '×';
    btn.title = '取消豁免，重新脱敏此项';
    btn.onclick = () => restorePreserved(orig);
    chip.appendChild(btn);
    wrap.appendChild(chip);
  });
}

async function restorePreserved(orig) {
  preservedSet.delete(orig);
  await startFileRedact();
}

function renderSuspectsTable() {
  document.getElementById('suspectsCount').textContent = lastSuspects.length;
  const suspSection = document.getElementById('suspectsSection');
  if (lastSuspects.length === 0) {
    suspSection.classList.add('hidden');
    return;
  }
  suspSection.classList.remove('hidden');
  const stbody = document.querySelector('#suspectsTable tbody');
  stbody.innerHTML = '';
  lastSuspects.forEach((s, idx) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><span class="orig-code" style="color:var(--warning);">${escapeHtml(s.text)}</span></td>
      <td><span class="badge badge-txt">${escapeHtml(getCatLabel(s.category))}</span></td>
      <td style="color:var(--text-muted);font-size:12.5px;">${escapeHtml(s.reason || '上下文疑似敏感名称')}</td>
      <td style="text-align:right;">
        <button type="button" class="btn btn-secondary btn-sm" onclick="promoteSuspect(${idx})">＋ 加入替换</button>
      </td>
    `;
    stbody.appendChild(tr);
  });
}

async function promoteSuspect(idx) {
  const s = lastSuspects[idx];
  if (!s || !s.text) return;
  upsertCustomEntity(s.text, '', s.category || guessCategory(s.text), 'manual');
  await startFileRedact();
}

// Add Entity Drawer Controls
function openAddEntityDrawer() {
  const drawer = document.getElementById('addEntityDrawer');
  drawer.classList.remove('hidden');
  drawer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  const inp = document.getElementById('newOrigInput');
  if (inp && !document.getElementById('addSingleForm').classList.contains('hidden')) {
    setTimeout(() => inp.focus(), 80);
  }
}

function closeAddEntityDrawer() {
  document.getElementById('addEntityDrawer').classList.add('hidden');
}

function switchAddMode(mode) {
  const isSingle = (mode === 'single');
  document.getElementById('tabAddSingle').classList.toggle('active', isSingle);
  document.getElementById('tabAddBatch').classList.toggle('active', !isSingle);
  document.getElementById('addSingleForm').classList.toggle('hidden', !isSingle);
  document.getElementById('addBatchForm').classList.toggle('hidden', isSingle);
}

function upsertCustomEntity(orig, rep, cat, source) {
  const cleanOrig = (orig || '').trim();
  if (!cleanOrig) return false;
  preservedSet.delete(cleanOrig);
  const resolvedCat = (!cat || cat === 'auto') ? guessCategory(cleanOrig) : cat;
  const existingIdx = customEntities.findIndex(e => e.original === cleanOrig);
  const record = {
    original: cleanOrig,
    replacement: (rep || '').trim(),
    category: resolvedCat,
    role: 'party',
    source: source || 'manual'
  };
  if (existingIdx >= 0) {
    customEntities[existingIdx] = record;
  } else {
    customEntities.push(record);
  }
  return true;
}

async function submitSingleEntity() {
  const origInput = document.getElementById('newOrigInput');
  const repInput = document.getElementById('newRepInput');
  const catSelect = document.getElementById('newCatSelect');

  const orig = origInput.value.trim();
  if (!orig) {
    alert('请输入需要替换的原文内容');
    origInput.focus();
    return;
  }
  upsertCustomEntity(orig, repInput.value.trim(), catSelect.value, 'manual');
  origInput.value = '';
  repInput.value = '';
  catSelect.value = 'auto';
  await startFileRedact();
}

async function submitBatchEntities() {
  const ta = document.getElementById('newBatchTextarea');
  const lines = ta.value.split('\n').map(l => l.trim()).filter(Boolean);
  if (lines.length === 0) {
    alert('请至少输入一行需要替换的信息');
    ta.focus();
    return;
  }
  let added = 0;
  lines.forEach(line => {
    const eqIdx = line.indexOf('=');
    if (eqIdx > 0) {
      const orig = line.slice(0, eqIdx).trim();
      const rep = line.slice(eqIdx + 1).trim();
      if (upsertCustomEntity(orig, rep, 'auto', 'manual')) added++;
    } else {
      if (upsertCustomEntity(line, '', 'auto', 'manual')) added++;
    }
  });
  if (added > 0) {
    ta.value = '';
    await startFileRedact();
  }
}

async function runAiDeepScan() {
  if (!currentFile) return;
  if (!ollamaReady) {
    alert('当前未检测到已就绪的本地大模型（qwen3:8b）。\n\n若首次启动时跳过了模型下载，可重启应用联网完成一次性下载；当前已由本地规则引擎完成脱敏。');
    return;
  }
  const btn = document.getElementById('btnAiDeepScan');
  const origHtml = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner" style="width:13px;height:13px;"></span><span>本地大模型识别中…</span>';
  showProcessing(true, '正在调用内置大模型 (qwen3:8b) 深度识别人名、机构与地址，首次加载约需 10–25 秒…');

  const formData = new FormData();
  if (currentTaskId) {
    formData.append('reuse_task_id', currentTaskId);
  } else {
    formData.append('file', currentFile);
  }

  try {
    const res = await fetch('/api/ai-extract', { method: 'POST', body: formData });
    const data = await res.json();
    btn.disabled = false;
    btn.innerHTML = origHtml;
    showProcessing(false);

    if (!data.ok) {
      alert(data.error || 'AI 模型深度识别未成功');
      return;
    }

    const existingOrigs = new Set(lastReplacements.map(r => r.original));
    let newCount = 0;
    (data.entities || []).forEach(ent => {
      if (!ent.original || preservedSet.has(ent.original) || existingOrigs.has(ent.original)) {
        return;
      }
      if (upsertCustomEntity(ent.original, '', ent.category || 'person', 'ollama')) {
        existingOrigs.add(ent.original);
        newCount++;
      }
    });

    if (newCount > 0) {
      await startFileRedact(false);
      singleAiScanned = true;
      const spDone = btn.querySelector('span');
      if (spDone) spDone.textContent = `✓ 已大模型补扫 (+${newCount})`;
      const alertsDiv = document.getElementById('fileResultAlerts');
      const infoBox = document.createElement('div');
      infoBox.className = 'alert alert-success';
      infoBox.textContent = `内置大模型 (${data.model}) 补充识别出 ${newCount} 项新敏感实体，已自动加入替换清单并更新文档。`;
      alertsDiv.prepend(infoBox);
    } else {
      singleAiScanned = true;
      const spDone = btn.querySelector('span');
      if (spDone) spDone.textContent = '✓ 已大模型补扫';
      const alertsDiv = document.getElementById('fileResultAlerts');
      const infoBox = document.createElement('div');
      infoBox.className = 'alert alert-info';
      infoBox.textContent = `内置大模型 (${data.model}) 复核完毕，当前清单已覆盖识别到的敏感实体。`;
      alertsDiv.prepend(infoBox);
    }
  } catch (err) {
    btn.disabled = false;
    btn.innerHTML = origHtml;
    showProcessing(false);
    alert('调用内置模型异常：' + err);
  }
}

// TAB 2: TEXT REDACT
async function startTextRedact() {
  const text = document.getElementById('textSourceInput').value.trim();
  if (!text) {
    alert('请先粘贴需要脱敏的文本内容');
    return;
  }
  const mode = 'ai';
  const autoConf = document.getElementById('textAutoConfident').checked;

  try {
    const res = await fetch('/api/redact-text', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, mode, auto_confident: autoConf })
    });
    const data = await res.json();
    if (!data.ok) {
      alert('文本脱敏失败：' + (data.error || '未知错误'));
      return;
    }
    document.getElementById('textOutput').value = data.redacted_text;
    currentLedgerData = data.ledger;

    document.getElementById('textResultBar').classList.remove('hidden');
    const badge = document.getElementById('textStatusBadge');
    badge.className = 'badge ' + (data.status === 'PASS' ? 'badge-success' : 'badge-warning');
    badge.textContent = data.status === 'PASS' ? '脱敏通过' : '建议复核';
    document.getElementById('textHitsCount').textContent = `已替换 ${data.replacements.length} 项敏感信息`;

    if (data.ledger && Object.keys(data.ledger).length > 0) {
      document.getElementById('restoreLedgerInput').value = JSON.stringify(data.ledger, null, 2);
    }
  } catch (err) {
    alert('请求异常：' + err);
  }
}

function copyRedactedText() {
  const out = document.getElementById('textOutput').value;
  if (!out) return;
  navigator.clipboard.writeText(out).then(() => {
    alert('已复制脱敏文本到剪贴板。');
  });
}

function exportCurrentLedger() {
  if (!currentLedgerData) {
    alert('当前没有可导出的账本');
    return;
  }
  const blob = new Blob([JSON.stringify(currentLedgerData, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'text_redaction.ledger.json';
  a.click();
}

// TAB 3: RESTORE
async function startRestore() {
  const text = document.getElementById('restoreSourceInput').value.trim();
  const ledgerStr = document.getElementById('restoreLedgerInput').value.trim();
  if (!text) {
    alert('请粘贴含替身的 AI 回复文本');
    return;
  }
  if (!ledgerStr) {
    alert('请先完成一次脱敏或手动粘贴对应的 Ledger 账本 JSON');
    return;
  }

  let ledger;
  try {
    ledger = JSON.parse(ledgerStr);
  } catch (e) {
    alert('Ledger 账本 JSON 格式有误：' + e);
    return;
  }

  try {
    const res = await fetch('/api/restore-text', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, ledger })
    });
    const data = await res.json();
    if (!data.ok) {
      alert('还原失败：' + (data.error || '未知错误'));
      return;
    }
    document.getElementById('restoreOutput').value = data.restored_text;

    const alertBox = document.getElementById('restoreAlerts');
    alertBox.innerHTML = '';
    if (data.warnings && data.warnings.length > 0) {
      alertBox.innerHTML = '<div class="alert alert-warning"><div>' +
        data.warnings.map(w => '• ' + escapeHtml(w)).join('<br>') + '</div></div>';
    } else {
      alertBox.innerHTML = '<div class="alert alert-success">真实当事人名称已完整还原。</div>';
    }
  } catch (err) {
    alert('还原请求异常：' + err);
  }
}

function copyRestoredText() {
  const out = document.getElementById('restoreOutput').value;
  if (!out) return;
  navigator.clipboard.writeText(out).then(() => {
    alert('已复制还原后的真实文本到剪贴板。');
  });
}

// TAB 4 & HEADER: DOCTOR / OLLAMA STATUS
async function fetchDoctorInfo() {
  try {
    const res = await fetch('/api/doctor');
    const data = await res.json();

    const ollama = data.ollama || {};
    ollamaReady = Boolean(ollama.available && ollama.active_model);
    const topDot = document.getElementById('llmTopDot');
    const topText = document.getElementById('llmTopText');
    if (ollama.available && ollama.active_model) {
      topDot.className = 'dot';
      topText.textContent = `内置模型 ${ollama.active_model} 已就绪`;
      const docOllama = document.getElementById('docOllama');
      if (docOllama) {
        docOllama.innerHTML = `<span class="badge badge-success">运行中 (${escapeHtml(ollama.active_model)})</span>`;
      }
    } else if (ollama.available) {
      topDot.className = 'dot dot-warn';
      topText.textContent = '模型服务已启动 (未检出模型)';
      const docOllama = document.getElementById('docOllama');
      if (docOllama) docOllama.innerHTML = '<span class="badge badge-warning">服务在线 · 未发现模型</span>';
    } else {
      topDot.className = 'dot dot-muted';
      topText.textContent = '规则引擎就绪';
      const docOllama = document.getElementById('docOllama');
      if (docOllama) docOllama.innerHTML = '<span class="badge badge-txt">未连接 (仅启用本地规则引擎)</span>';
    }

    const elRapid = document.getElementById('docRapidOCR');
    if (elRapid) {
      elRapid.innerHTML = data.rapidocr
        ? '<span class="badge badge-success">已内置就绪</span>'
        : '<span class="badge badge-warning">未安装</span>';
    }

    const elTess = document.getElementById('docTesseract');
    if (elTess) {
      elTess.innerHTML = data.tesseract
        ? '<span class="badge badge-success">已就绪 (chi_sim)</span>'
        : (data.rapidocr
            ? '<span class="badge badge-txt">免安装 (已由内置 RapidOCR 接管)</span>'
            : '<span class="badge badge-warning">未安装</span>');
    }

    const elCv = document.getElementById('docOpenCV');
    if (elCv) {
      elCv.innerHTML = data.opencv
        ? '<span class="badge badge-success">已内置就绪</span>'
        : '<span class="badge badge-txt">未启用</span>';
    }
  } catch (e) {
    console.error(e);
  }
}

function escapeHtml(str) {
  if (str === null || str === undefined) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

// ===== Feature 1: 批量统一账本载入 =====
async function loadBatchLedgerToRestore() {
  if (!currentBatchId) return;
  try {
    const res = await fetch(`/api/batch-ledger/${currentBatchId}`);
    const data = await res.json();
    if (!data.ok || !data.ledger) {
      alert('获取批量统一账本失败：' + (data.error || '未知错误'));
      return;
    }
    currentLedgerData = data.ledger;
    document.getElementById('restoreLedgerInput').value = JSON.stringify(data.ledger, null, 2);
    switchTab('restore-tab');
    alert(`已将本批统一账本（共 ${data.count || 0} 项替身映射）载入「AI 回复还原」页，可直接粘贴 AI 回复进行还原。`);
  } catch (err) {
    alert('载入账本异常：' + err);
  }
}

// ===== Feature 2: 一键复制脱敏全文 =====
async function copyTextToClipboard(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (e) {}
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.position = 'fixed';
  ta.style.left = '-9999px';
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try { ok = document.execCommand('copy'); } catch (e) {}
  document.body.removeChild(ta);
  return ok;
}

async function copySingleRedactedText(btn) {
  if (!currentTaskId) return;
  const origHtml = btn ? btn.innerHTML : '';
  if (btn) btn.disabled = true;
  try {
    const res = await fetch(`/api/task-text/${currentTaskId}`);
    const data = await res.json();
    if (!data.ok) { alert(data.error || '提取脱敏全文失败'); return; }
    const ok = await copyTextToClipboard(data.text || '');
    if (ok && btn) {
      btn.textContent = `✓ 已复制 (${data.char_count || 0} 字)`;
      setTimeout(() => { btn.innerHTML = origHtml; btn.disabled = false; }, 1800);
      return;
    }
    alert('已提取正文，但剪贴板写入失败');
  } catch (err) {
    alert('复制失败：' + err);
  }
  if (btn) { btn.innerHTML = origHtml; btn.disabled = false; }
}

async function copyBatchItemText(idx, btn) {
  if (!currentBatchId) return;
  const origText = btn ? btn.textContent : '';
  if (btn) { btn.disabled = true; btn.textContent = '复制中…'; }
  try {
    const res = await fetch(`/api/batch-item-text/${currentBatchId}/${idx}`);
    const data = await res.json();
    if (!data.ok) { alert(data.error || '提取文本失败'); return; }
    const ok = await copyTextToClipboard(data.text || '');
    if (ok && btn) {
      btn.textContent = `✓ 已复制`;
      setTimeout(() => { btn.textContent = origText; btn.disabled = false; }, 1600);
      return;
    }
  } catch (err) {
    alert('复制失败：' + err);
  }
  if (btn) { btn.textContent = origText; btn.disabled = false; }
}

// ===== Feature 4: 脱敏后正文抽查（蓝标替身 + 黄标疑似残留点击补脱敏） =====
let _spotCheckResidualWords = [];
function renderHighlightedRedactedText(text, replacements, mode, batchIdx) {
  const repTokens = Array.from(new Set(
    (replacements || []).map(r => (r.replacement || '').trim()).filter(s => s.length >= 2)
  )).sort((a, b) => b.length - a.length);

  const repEscaped = repTokens.map(s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const repPart = repEscaped.length ? `(${repEscaped.join('|')})` : '(?!)';
  const warnPart = '(\\d{7,}|[\\u4e00-\\u9fff]{2,14}(?:有限责任公司|股份有限公司|有限公司|集团公司|律师事务所|会计师事务所|研究院|医院|银行))';
  const combined = new RegExp(`${repPart}|${warnPart}`, 'g');

  const safeCourts = /(人民法院|人民检察院|仲裁委员会|公证处|公安局)$/;
  let warnCount = 0;
  let lastIdx = 0;
  let html = '';
  let m;
  while ((m = combined.exec(text)) !== null) {
    if (m.index > lastIdx) {
      html += escapeHtml(text.slice(lastIdx, m.index));
    }
    const token = m[0];
    if (m[1]) {
      html += `<span class="hl-rep" title="已替身化内容">${escapeHtml(token)}</span>`;
    } else if (m[2] && !safeCourts.test(token) && !token.startsWith('某单位') && !token.startsWith('某公司')) {
      warnCount++;
      const wIdx = _spotCheckResidualWords.length;
      _spotCheckResidualWords.push(token);
      const onclickExpr = mode === 'batch'
        ? `quickAddBatchResidual(${batchIdx}, ${wIdx})`
        : `quickAddSingleResidual(${wIdx})`;
      html += `<span class="hl-warn" onclick="${onclickExpr}" title="疑似残留敏感信息，点击一键加入替换">${escapeHtml(token)}</span>`;
    } else {
      html += escapeHtml(token);
    }
    lastIdx = combined.lastIndex;
  }
  if (lastIdx < text.length) {
    html += escapeHtml(text.slice(lastIdx));
  }
  return { html, warnCount };
}

async function toggleSingleTextCheck() {
  const body = document.getElementById('singleTextCheckBody');
  const btn = document.getElementById('btnToggleSingleTextCheck');
  if (!body || !currentTaskId) return;
  const willOpen = body.classList.contains('hidden');
  body.classList.toggle('hidden', !willOpen);
  if (btn) btn.textContent = willOpen ? '收起抽查 ▲' : '展开抽查 ▼';
  if (willOpen) {
    await loadSingleTextCheck();
  }
}

async function refreshSingleTextCheckIfOpen() {
  const body = document.getElementById('singleTextCheckBody');
  if (body && !body.classList.contains('hidden') && currentTaskId) {
    await loadSingleTextCheck();
  }
}

async function loadSingleTextCheck() {
  const box = document.getElementById('singleTextCheckContent');
  const badge = document.getElementById('singleTextCheckBadge');
  if (!box || !currentTaskId) return;
  box.textContent = '正在加载脱敏后正文…';
  try {
    const res = await fetch(`/api/task-text/${currentTaskId}`);
    const data = await res.json();
    if (!data.ok) { box.textContent = '加载失败：' + (data.error || ''); return; }
    _spotCheckResidualWords = [];
    const { html, warnCount } = renderHighlightedRedactedText(data.text || '', lastReplacements, 'single', -1);
    box.innerHTML = html || '<span style="color:var(--text-muted);">（正文为空）</span>';
    if (badge) {
      if (warnCount > 0) {
        badge.className = 'badge badge-warning';
        badge.textContent = `发现 ${warnCount} 处疑似残留（点击黄标词可补脱敏）`;
      } else {
        badge.className = 'badge badge-success';
        badge.textContent = `抽查通过 · 共 ${data.char_count || 0} 字，未见明显残留`;
      }
    }
  } catch (err) {
    box.textContent = '加载异常：' + err;
  }
}

async function quickAddSingleResidual(wIdx) {
  const word = _spotCheckResidualWords[wIdx];
  if (!word) return;
  if (!confirm(`将「${word}」加入替换清单并立即重新脱敏吗？`)) return;
  upsertCustomEntity(word, '', guessCategory(word), 'manual');
  await startFileRedact(false);
}

async function toggleBatchItemTextCheck(idx) {
  const wrap = document.getElementById(`bTextCheckWrap-${idx}`);
  const btn = document.getElementById(`bTextCheckBtn-${idx}`);
  const box = document.getElementById(`bTextCheckBox-${idx}`);
  const badge = document.getElementById(`bTextCheckBadge-${idx}`);
  if (!wrap || !currentBatchId) return;
  const willOpen = wrap.classList.contains('hidden');
  wrap.classList.toggle('hidden', !willOpen);
  if (btn) btn.textContent = willOpen ? '收起正文 ▲' : '抽查正文 ▼';
  if (!willOpen) return;
  if (box) box.textContent = '正在加载脱敏后正文…';
  try {
    const res = await fetch(`/api/batch-item-text/${currentBatchId}/${idx}`);
    const data = await res.json();
    if (!data.ok) { if (box) box.textContent = '加载失败：' + (data.error || ''); return; }
    const it = batchItemsState[idx] || {};
    const { html, warnCount } = renderHighlightedRedactedText(data.text || '', it.replacements || [], 'batch', idx);
    if (box) box.innerHTML = html || '<span style="color:var(--text-muted);">（正文为空）</span>';
    if (badge) {
      if (warnCount > 0) {
        badge.className = 'badge badge-warning';
        badge.textContent = `${warnCount} 处疑似残留`;
      } else {
        badge.className = 'badge badge-success';
        badge.textContent = `未见明显残留 (${data.char_count || 0} 字)`;
      }
    }
  } catch (err) {
    if (box) box.textContent = '加载异常：' + err;
  }
}

async function quickAddBatchResidual(idx, wIdx) {
  const word = _spotCheckResidualWords[wIdx];
  const it = batchItemsState[idx];
  if (!word || !it) return;
  if (!confirm(`将「${word}」加入本文件替换清单并立即更新本文件与 ZIP 吗？`)) return;
  upsertBatchItemCustom(it, word, '', guessCategory(word), 'manual');
  await recomputeBatchItem(idx);
}

// ===== PDF Preview & Manual Box Redaction (only when outputting PDF directly) =====
let previewPage = 1;
let previewTotalPages = 1;
let appliedManualBoxes = [];
let manualRedactionBoxes = [];
let activeBatchPreview = null;
let dragStartPt = null;
let dragCurrentPt = null;

function initPreviewCanvas() {
  const canvas = document.getElementById('previewCanvas');
  if (!canvas) return;
  canvas.addEventListener('mousedown', (e) => {
    const rect = canvas.getBoundingClientRect();
    dragStartPt = { x: (e.clientX - rect.left) / rect.width, y: (e.clientY - rect.top) / rect.height };
    dragCurrentPt = dragStartPt;
  });
  canvas.addEventListener('mousemove', (e) => {
    if (!dragStartPt) return;
    const rect = canvas.getBoundingClientRect();
    dragCurrentPt = {
      x: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
    };
    drawPreviewBoxes();
  });
  window.addEventListener('mouseup', () => {
    if (!dragStartPt || !dragCurrentPt) return;
    const x0 = Math.min(dragStartPt.x, dragCurrentPt.x);
    const y0 = Math.min(dragStartPt.y, dragCurrentPt.y);
    const x1 = Math.max(dragStartPt.x, dragCurrentPt.x);
    const y1 = Math.max(dragStartPt.y, dragCurrentPt.y);
    dragStartPt = null;
    dragCurrentPt = null;
    if ((x1 - x0) > 0.01 && (y1 - y0) > 0.01) {
      manualRedactionBoxes.push({ page: previewPage, rect: [x0, y0, x1, y1] });
      updateManualBoxCount();
    }
    drawPreviewBoxes();
  });
}

function updateManualBoxCount() {
  const el = document.getElementById('manualBoxCount');
  if (el) el.textContent = manualRedactionBoxes.length;
}

function drawPreviewBoxes() {
  const canvas = document.getElementById('previewCanvas');
  const img = document.getElementById('previewImg');
  if (!canvas || !img) return;
  canvas.width = img.clientWidth || 600;
  canvas.height = img.clientHeight || 800;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  ctx.strokeStyle = '#ef4444';
  ctx.fillStyle = 'rgba(15, 23, 42, 0.45)';
  ctx.lineWidth = 2;
  manualRedactionBoxes.filter(b => b.page === previewPage).forEach(b => {
    const [x0, y0, x1, y1] = b.rect;
    ctx.fillRect(x0 * canvas.width, y0 * canvas.height, (x1 - x0) * canvas.width, (y1 - y0) * canvas.height);
    ctx.strokeRect(x0 * canvas.width, y0 * canvas.height, (x1 - x0) * canvas.width, (y1 - y0) * canvas.height);
  });

  if (dragStartPt && dragCurrentPt) {
    const x0 = Math.min(dragStartPt.x, dragCurrentPt.x) * canvas.width;
    const y0 = Math.min(dragStartPt.y, dragCurrentPt.y) * canvas.height;
    const w = Math.abs(dragCurrentPt.x - dragStartPt.x) * canvas.width;
    const h = Math.abs(dragCurrentPt.y - dragStartPt.y) * canvas.height;
    ctx.fillStyle = 'rgba(37, 99, 235, 0.25)';
    ctx.strokeStyle = '#2563eb';
    ctx.fillRect(x0, y0, w, h);
    ctx.strokeRect(x0, y0, w, h);
  }
}

async function togglePdfPreview() {
  const card = document.getElementById('pdfPreviewCard');
  if (!card) return;
  const willOpen = card.classList.contains('hidden');
  card.classList.toggle('hidden', !willOpen);
  if (willOpen && currentTaskId) {
    try {
      const res = await fetch(`/api/preview-info/${currentTaskId}`);
      const info = await res.json();
      previewTotalPages = Math.max(1, info.page_count || 1);
      previewPage = 1;
      loadPreviewPage();
    } catch (e) {}
  }
}

async function openBatchPdfPreview(batchId, idx) {
  const card = document.getElementById('pdfPreviewCard');
  if (!card) return;
  const itemName = (batchItemsState[idx] && batchItemsState[idx].name) || ('文件 #' + (idx + 1));
  activeBatchPreview = { batchId, idx, name: itemName };
  manualRedactionBoxes = [];
  updateManualBoxCount();
  const hintEl = document.getElementById('previewModeHint');
  if (hintEl) {
    hintEl.textContent = `当前预览批量文件「${itemName}」：拖拽框选遗漏区域后点击「应用手动涂黑」，将物理擦除并自动更新打包 ZIP。`;
  }
  const batchPanel = document.getElementById('batchPanel');
  if (batchPanel && batchPanel.parentNode) {
    batchPanel.parentNode.insertBefore(card, batchPanel.nextSibling);
  }
  card.classList.remove('hidden');
  try {
    const res = await fetch(`/api/batch-preview-info/${batchId}/${idx}`);
    const info = await res.json();
    previewTotalPages = Math.max(1, info.page_count || 1);
    previewPage = 1;
    loadPreviewPage();
    card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } catch (e) {}
}

function loadPreviewPage() {
  const img = document.getElementById('previewImg');
  document.getElementById('previewPageBadge').textContent = `第 ${previewPage} / ${previewTotalPages} 页`;
  img.onload = () => drawPreviewBoxes();
  if (activeBatchPreview) {
    img.src = `/api/batch-preview/${activeBatchPreview.batchId}/${activeBatchPreview.idx}/${previewPage}?t=${Date.now()}`;
  } else if (currentTaskId) {
    img.src = `/api/preview/${currentTaskId}/${previewPage}?t=${Date.now()}`;
  }
}

function changePreviewPage(delta) {
  const next = previewPage + delta;
  if (next < 1 || next > previewTotalPages) return;
  previewPage = next;
  loadPreviewPage();
}

function undoManualBox() {
  for (let i = manualRedactionBoxes.length - 1; i >= 0; i--) {
    if (manualRedactionBoxes[i].page === previewPage) {
      manualRedactionBoxes.splice(i, 1);
      break;
    }
  }
  updateManualBoxCount();
  drawPreviewBoxes();
}

async function applyManualRedactions() {
  if (!manualRedactionBoxes || manualRedactionBoxes.length === 0) {
    alert('请先用鼠标在下方页面图像上拖拽框选需要涂黑的区域。');
    return;
  }
  const btn = document.getElementById('btnApplyManualBoxes');
  const origText = btn ? btn.innerHTML : '';
  if (btn) {
    btn.disabled = true;
    btn.textContent = '正在应用涂黑…';
  }
  try {
    if (activeBatchPreview) {
      const res = await fetch('/api/batch-manual-redact', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          batch_id: activeBatchPreview.batchId,
          idx: activeBatchPreview.idx,
          manual_boxes: manualRedactionBoxes,
        }),
      });
      const data = await res.json();
      if (!data.ok) {
        alert('手动涂黑失败: ' + (data.error || '未知错误'));
        return;
      }
      manualRedactionBoxes = [];
      updateManualBoxCount();
      loadPreviewPage();
      return;
    }

    if (!currentFile) {
      alert('当前没有可操作的文档，请先上传文件。');
      return;
    }
    const ok = await startFileRedact(false);
    if (!ok) return;
    appliedManualBoxes = appliedManualBoxes.concat(manualRedactionBoxes);
    manualRedactionBoxes = [];
    updateManualBoxCount();
    if (!document.getElementById('pdfPreviewCard').classList.contains('hidden')) {
      loadPreviewPage();
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = origText;
      updateManualBoxCount();
    }
  }
}

document.addEventListener('DOMContentLoaded', () => {
  fetchDoctorInfo();
  initPreviewCanvas();
});
</script>
</body>
</html>
"""
