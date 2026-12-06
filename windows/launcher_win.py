"""法律文书脱敏 — Windows 桌面启动器

职责：
1. 拉起内置 ollama.exe（127.0.0.1:11500，OLLAMA_KEEP_ALIVE=3m，隐藏控制台黑框）
2. 轻量包首次启动检测 qwen3:8b manifest，缺失时带进度条下载，支持重试或先用离线规则进入
3. 分配空闲本地端口与随机 LEGAL_REDACTOR_TOKEN，拉起内置 Web 服务
4. 用 Windows 原生 Edge WebView2 (pywebview) 承载界面，注入原生多选文件/文件夹与另存为桥接
5. 关闭窗口时清理 ollama.exe 与 Web 服务子进程
"""

from __future__ import annotations

import base64
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import webview

OLLAMA_PORT = 11500
CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def _bundle_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _app_data_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    d = base / "LegalRedactorApp"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _models_dir(root: Path) -> Path:
    bundled = root / "resources" / "models"
    manifests = bundled / "manifests"
    if manifests.is_dir() and any(manifests.iterdir()):
        return bundled
    user_models = _app_data_dir() / "models"
    user_models.mkdir(parents=True, exist_ok=True)
    return user_models


def _needs_model_download(models_dir: Path) -> bool:
    qwen_manifest = models_dir / "manifests" / "registry.ollama.ai" / "library" / "qwen3" / "8b"
    if qwen_manifest.is_file():
        return False
    manifests = models_dir / "manifests"
    if not manifests.is_dir():
        return True
    return not any(manifests.iterdir())


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.25)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _find_free_port(start: int = 8765) -> int:
    for p in range(start, start + 40):
        if not _port_open(p):
            return p
    return start


def _wait_for_port(port: int, timeout: int = 90) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _port_open(port):
            return True
        time.sleep(0.3)
    return False


def _parse_pull_status(text: str) -> tuple[float, str, str, str] | None:
    matches = re.findall(r"(\d{1,3})%", text)
    if not matches:
        return None
    pct = float(matches[-1])
    last_idx = text.rfind(matches[-1] + "%")
    tail = text[last_idx + len(matches[-1]) + 1:] if last_idx >= 0 else ""
    size = ""
    speed = ""
    eta = ""
    m_size = re.search(r"[\d.]+\s*[KMG]B\s*/\s*[\d.]+\s*[KMG]B", tail)
    if m_size:
        size = m_size.group(0).replace(" ", "")
    m_speed = re.search(r"[\d.]+\s*[KMG]?B/s", tail)
    if m_speed:
        speed = m_speed.group(0)
    m_eta = re.search(r"\b\d+[hms](?:\d+[hms])*\b", tail)
    if m_eta:
        eta = m_eta.group(0)
    return pct, size, speed, eta


def _status_html(title: str) -> str:
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body{{font-family:"Microsoft YaHei UI","Segoe UI",sans-serif;display:flex;align-items:center;
         justify-content:center;height:100vh;margin:0;background:#f5f6f8;color:#0f172a;}}
    .box{{text-align:center;max-width:440px;padding:38px 42px;background:#fff;border:1px solid #e2e8f0;
         border-radius:16px;box-shadow:0 8px 24px -6px rgba(15,23,42,.08);}}
    h2{{font-size:17px;font-weight:600;margin:0 0 8px;}}
    p{{font-size:13px;color:#64748b;line-height:1.65;margin:0 0 20px;}}
    .spin{{width:22px;height:22px;border:2.5px solid #e2e8f0;border-top-color:#0f172a;border-radius:50%;
          animation:r .8s linear infinite;margin:0 auto;}}
    @keyframes r{{to{{transform:rotate(360deg);}}}}
    </style></head><body><div class="box">
      <h2>{title}</h2>
      <p>正在初始化内置离线引擎与本地模型环境<br>全程本机闭环运行，案卷数据绝不外传</p>
      <div class="spin"></div>
    </div></body></html>"""


def _progress_html() -> str:
    return """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body{font-family:"Microsoft YaHei UI","Segoe UI",sans-serif;background:#0f172a;color:#e2e8f0;
         display:flex;align-items:center;justify-content:center;height:100vh;margin:0;}
    .box{max-width:520px;text-align:center;padding:30px;}
    h2{font-size:19px;font-weight:600;margin:0 0 14px;}
    p{font-size:13.5px;color:#94a3b8;line-height:1.8;margin:0 0 24px;}
    .bar{width:100%;height:8px;background:#1e293b;border-radius:5px;overflow:hidden;margin-bottom:12px;}
    .fill{height:100%;width:0%;background:linear-gradient(90deg,#3b82f6,#60a5fa);transition:width .4s ease;}
    .pct{font-size:22px;font-weight:600;color:#60a5fa;}
    .meta{display:flex;gap:18px;justify-content:center;margin-top:10px;font-size:12.5px;color:#64748b;min-height:18px;}
    </style></head><body><div class="box">
      <h2>首次使用需下载中文识别模型</h2>
      <p>约 4.9 GB，仅需下载一次，之后完全离线可用。<br>下载期间请保持网络连接，不要关闭窗口。</p>
      <div class="bar"><div class="fill" id="fill"></div></div>
      <div class="pct" id="pct">准备中…</div>
      <div class="meta"><span id="speed"></span><span id="size"></span><span id="eta"></span></div>
    </div></body></html>"""


def _download_failed_html() -> str:
    return """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body{font-family:"Microsoft YaHei UI","Segoe UI",sans-serif;background:#0f172a;color:#e2e8f0;
         display:flex;align-items:center;justify-content:center;height:100vh;margin:0;}
    .box{max-width:460px;text-align:center;padding:32px;background:#1e293b;border-radius:14px;border:1px solid #334155;}
    h2{font-size:18px;margin:0 0 10px;}
    p{font-size:13.5px;color:#94a3b8;line-height:1.7;margin:0 0 22px;}
    .btns{display:flex;gap:10px;justify-content:center;}
    button{padding:9px 18px;border-radius:8px;border:none;font-size:13.5px;font-weight:600;cursor:pointer;}
    .primary{background:#3b82f6;color:#fff;}
    .sec{background:#334155;color:#e2e8f0;}
    </style></head><body><div class="box">
      <h2>中文大模型下载未完成</h2>
      <p>可能是当前网络离线或连接超时。您可以重试下载，或先跳过下载、直接使用内置离线规则与 OCR 引擎进入工作台。</p>
      <div class="btns">
        <button class="primary" onclick="window.pywebview.api.model_action('retry')">重试下载</button>
        <button class="sec" onclick="window.pywebview.api.model_action('skip')">先用离线规则进入</button>
      </div>
    </div></body></html>"""


class WinBridgeApi:
    def __init__(self, launcher: "WindowsLauncher") -> None:
        self._l = launcher

    def model_action(self, action: str) -> None:
        if action == "retry":
            threading.Thread(target=self._l.download_and_boot, daemon=True).start()
        else:
            threading.Thread(target=self._l.boot_web_and_load, daemon=True).start()

    def pick_files(self, mode: str = "files") -> None:
        win = self._l.window
        if not win:
            return
        if mode == "folder":
            res = win.create_file_dialog(webview.FOLDER_DIALOG)
            if not res:
                return
            root = Path(res[0])
            exts = {".pdf", ".docx", ".txt", ".md"}
            urls = sorted(
                p for p in root.rglob("*")
                if p.is_file() and p.suffix.lower() in exts and not p.name.startswith(".") and not p.name.startswith("~$")
            )
            if not urls:
                win.evaluate_js("alert('文件夹里没有可处理的文书（支持 PDF / DOCX / TXT / MD）');")
                return
            if len(urls) == 1:
                self._inject_single_file(urls[0])
                return
            items = [{"path": str(u), "name": str(u.relative_to(root))} for u in urls]
            win.evaluate_js(f"window.__onNativePaths && window.__onNativePaths({json.dumps(items, ensure_ascii=False)});")
            return

        res = win.create_file_dialog(
            webview.OPEN_DIALOG,
            allow_multiple=True,
            file_types=("法律文书 (*.pdf;*.docx;*.txt;*.md)", "所有文件 (*.*)"),
        )
        if not res:
            return
        paths = [Path(p) for p in res]
        if len(paths) == 1:
            self._inject_single_file(paths[0])
            return
        items = [{"path": str(p), "name": p.name} for p in paths]
        win.evaluate_js(f"window.__onNativePaths && window.__onNativePaths({json.dumps(items, ensure_ascii=False)});")

    def _inject_single_file(self, p: Path) -> None:
        win = self._l.window
        if not win:
            return
        try:
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            name_json = json.dumps(p.name, ensure_ascii=False)
            win.evaluate_js(f"window.__onNativeFile && window.__onNativeFile({json.dumps(b64)}, {name_json});")
        except Exception as exc:
            win.evaluate_js(f"alert({json.dumps('读取文件失败: ' + str(exc), ensure_ascii=False)});")

    def save_download(self, payload: dict[str, Any]) -> None:
        win = self._l.window
        if not win:
            return
        name = str(payload.get("name") or "脱敏文档")
        data: bytes | None = None
        if payload.get("b64"):
            data = base64.b64decode(payload["b64"])
        elif payload.get("url"):
            req = urllib.request.Request(str(payload["url"]), headers={"Cache-Control": "no-cache"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
        if data is None:
            return
        dest = win.create_file_dialog(webview.SAVE_DIALOG, save_filename=name)
        if dest:
            out_p = Path(dest[0] if isinstance(dest, (list, tuple)) else dest)
            out_p.write_bytes(data)


class WindowsLauncher:
    def __init__(self) -> None:
        self.root = _bundle_root()
        self.models_dir = _models_dir(self.root)
        self.auth_token = uuid.uuid4().hex
        self.web_port = _find_free_port(8765)
        self.ollama_proc: subprocess.Popen | None = None
        self.web_proc: subprocess.Popen | None = None
        self.window: webview.Window | None = None
        self.terminating = False

    def launch_ollama_if_needed(self) -> None:
        if self.ollama_proc and self.ollama_proc.poll() is None:
            return
        if _port_open(OLLAMA_PORT):
            return
        ollama_exe = self.root / "resources" / "ollama" / "ollama.exe"
        if not ollama_exe.is_file():
            return
        env = os.environ.copy()
        env["OLLAMA_MODELS"] = str(self.models_dir)
        env["OLLAMA_HOST"] = f"127.0.0.1:{OLLAMA_PORT}"
        env["OLLAMA_KEEP_ALIVE"] = "3m"
        self.ollama_proc = subprocess.Popen(
            [str(ollama_exe), "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
        )

    def launch_web_if_needed(self) -> None:
        if self.web_proc and self.web_proc.poll() is None:
            return
        if _port_open(self.web_port):
            return
        py_exe = self.root / "resources" / "python" / "python.exe"
        site_pkgs = self.root / "resources" / "python" / "Lib" / "site-packages"
        if not py_exe.is_file():
            py_exe = Path(sys.executable)
        env = os.environ.copy()
        env["OLLAMA_BASE_URL"] = f"http://127.0.0.1:{OLLAMA_PORT}"
        env["LEGAL_REDACTOR_TOKEN"] = self.auth_token
        if site_pkgs.is_dir():
            env["PYTHONPATH"] = str(site_pkgs)
        log_path = _app_data_dir() / "web.log"
        log_fh = open(log_path, "a", encoding="utf-8")
        self.web_proc = subprocess.Popen(
            [str(py_exe), "-m", "legal_redactor.cli", "web", "--host", "127.0.0.1", "--port", str(self.web_port), "--no-browser"],
            env=env,
            stdout=log_fh,
            stderr=log_fh,
            creationflags=CREATE_NO_WINDOW,
        )

    def inject_bridge(self) -> None:
        if not self.window:
            return
        js = f"""
        (function(){{
          window.__lrToken = {json.dumps(self.auth_token)};
          if (window.__dlHooked) return; window.__dlHooked = true;
          document.addEventListener('click', function(e){{
            var a = e.target.closest ? e.target.closest('a[href]') : null;
            if (!a) return;
            var href = a.getAttribute('href') || '';
            var isDownload = a.hasAttribute('download') || href.indexOf('/api/download/') >= 0;
            if (isDownload && href && href !== '#') {{
              e.preventDefault();
              var name = a.getAttribute('download') || '';
              if (href.indexOf('blob:') === 0) {{
                fetch(href).then(function(r){{ return r.arrayBuffer(); }}).then(function(buf){{
                  var bytes = new Uint8Array(buf), bin = '';
                  for (var i = 0; i < bytes.byteLength; i++) bin += String.fromCharCode(bytes[i]);
                  window.pywebview.api.save_download({{b64: btoa(bin), name: name}});
                }});
              }} else {{
                window.pywebview.api.save_download({{url: new URL(href, location.href).href, name: name}});
              }}
            }}
          }}, true);

          document.addEventListener('click', function(e){{
            var el = e.target;
            while (el && el !== document.body) {{
              if (el.id === 'btnPickFolder') {{
                e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
                window.pywebview.api.pick_files('folder');
                return;
              }}
              if (el.id === 'btnPickFiles' || el.id === 'fileDropzone' || (el.tagName === 'LABEL' && el.getAttribute('for') === 'fileInput')) {{
                e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
                window.pywebview.api.pick_files('files');
                return;
              }}
              el = el.parentElement;
            }}
          }}, true);

          window.__onNativeFile = function(b64, name) {{
            var bin = atob(b64), arr = new Uint8Array(bin.length);
            for (var i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
            var mime = name.toLowerCase().endsWith('.pdf') ? 'application/pdf'
                     : name.toLowerCase().endsWith('.docx')
                       ? 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
                       : 'text/plain';
            var file = new File([arr], name, {{type: mime}});
            if (typeof handleFileSelect === 'function') handleFileSelect(file);
          }};
        }})();
        """
        self.window.evaluate_js(js)

    def boot_web_and_load(self) -> None:
        self.launch_web_if_needed()
        _wait_for_port(self.web_port, timeout=120)
        if self.window:
            self.window.load_url(f"http://127.0.0.1:{self.web_port}")
            time.sleep(0.6)
            self.inject_bridge()

    def download_and_boot(self) -> None:
        if _needs_model_download(self.models_dir):
            ollama_exe = self.root / "resources" / "ollama" / "ollama.exe"
            if ollama_exe.is_file():
                if self.window:
                    self.window.load_html(_progress_html())
                env = os.environ.copy()
                env["OLLAMA_MODELS"] = str(self.models_dir)
                env["OLLAMA_HOST"] = f"127.0.0.1:{OLLAMA_PORT}"
                proc = subprocess.Popen(
                    [str(ollama_exe), "pull", "qwen3:8b"],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=CREATE_NO_WINDOW,
                )
                buf = ""
                if proc.stdout:
                    while True:
                        ch = proc.stdout.read(128)
                        if not ch:
                            break
                        buf = (buf + ch)[-8192:]
                        st = _parse_pull_status(buf)
                        if st and self.window:
                            pct, sz, sp, eta = st
                            eta_txt = f"剩余 {eta}" if eta else ""
                            self.window.evaluate_js(
                                f"var f=document.getElementById('fill'),p=document.getElementById('pct'),"
                                f"sp=document.getElementById('speed'),sz=document.getElementById('size'),et=document.getElementById('eta');"
                                f"if(f)f.style.width='{pct}%';if(p)p.textContent='{int(pct)}%';"
                                f"if(sp)sp.textContent={json.dumps(sp)};if(sz)sz.textContent={json.dumps(sz)};if(et)et.textContent={json.dumps(eta_txt)};"
                            )
                rc = proc.wait()
                if rc != 0:
                    if self.window:
                        self.window.load_html(_download_failed_html())
                    return
        self.boot_web_and_load()

    def startup(self) -> None:
        self.launch_ollama_if_needed()
        _wait_for_port(OLLAMA_PORT, timeout=60)
        self.download_and_boot()

    def shutdown(self) -> None:
        self.terminating = True
        for proc in (self.web_proc, self.ollama_proc):
            if proc and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass


def main() -> None:
    launcher = WindowsLauncher()
    api = WinBridgeApi(launcher)
    win = webview.create_window(
        "法律文件本地脱敏",
        html=_status_html("正在启动本地引擎与模型服务…"),
        width=1220,
        height=840,
        min_size=(860, 620),
        js_api=api,
    )
    launcher.window = win
    win.events.loaded += lambda: launcher.inject_bridge() if (win.get_current_url() or "").startswith("http://127.0.0.1:") else None
    win.events.closed += launcher.shutdown
    webview.start(launcher.startup, gui="edgechromium")


if __name__ == "__main__":
    main()
