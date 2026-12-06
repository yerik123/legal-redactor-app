import Cocoa
import WebKit
import UniformTypeIdentifiers

// 法律文书脱敏 — 启动器
// 职责：拉起内置 Ollama 与本机 Web 服务，用 WKWebView 承载界面，守护子进程健康，退出时清理子进程。

final class AppDelegate: NSObject, NSApplicationDelegate, WKScriptMessageHandler, WKUIDelegate {
    var window: NSWindow!
    var webView: WKWebView!
    var ollamaProc: Process?
    var webProc: Process?
    var isTerminating = false
    let authToken = UUID().uuidString

    let ollamaPort = 11500
    var webPort = 8765

    func findFreePort(startingAt start: Int) -> Int {
        for p in start..<(start + 40) {
            if !portOpen(p) { return p }
        }
        return start
    }

    var bundleResources: String {
        return Bundle.main.resourcePath ?? "."
    }

    var appDataDir: String {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = base.appendingPathComponent("LegalRedactorApp")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.path
    }

    /// 模型目录：优先用户 Application Support（轻量包首次下载到这里）；
    /// 若包内自带模型则用包内，避免重复占用磁盘。
    var modelsDir: URL {
        let bundled = URL(fileURLWithPath: bundleResources).appendingPathComponent("models")
        let manifests = bundled.appendingPathComponent("manifests")
        let hasBundled = (try? FileManager.default.contentsOfDirectory(atPath: manifests.path).isEmpty) == false
        if hasBundled { return bundled }
        let userModels = URL(fileURLWithPath: appDataDir).appendingPathComponent("models")
        try? FileManager.default.createDirectory(at: userModels, withIntermediateDirectories: true)
        return userModels
    }

    /// 检查轻量包是否需要首次下载模型（精确校验 qwen3:8b manifest 文件）
    var needsModelDownload: Bool {
        let qwenManifest = modelsDir
            .appendingPathComponent("manifests/registry.ollama.ai/library/qwen3/8b")
        if FileManager.default.fileExists(atPath: qwenManifest.path) {
            return false
        }
        let manifests = modelsDir.appendingPathComponent("manifests")
        let items = (try? FileManager.default.contentsOfDirectory(atPath: manifests.path)) ?? []
        return items.isEmpty
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        createWindow()
        showStatus("正在启动本地引擎与模型服务…")
        DispatchQueue.global().async {
            // 始终为当前实例分配未被占用的本地端口，避免连到旧进程导致 authToken 不匹配或代码陈旧
            self.webPort = self.findFreePort(startingAt: 8765)
            // 先起 ollama（下载模型需要它在线）
            self.launchOllamaIfNeeded()
            self.waitForPort(self.ollamaPort, timeout: 60)
            // 轻量包：模型缺失则先下载，带进度条
            self.downloadModelIfNeeded { ok in
                guard ok else { return }
                self.launchWebIfNeeded()
                self.waitForPort(self.webPort, timeout: 120)
                DispatchQueue.main.async {
                    self.loadUI()
                    self.startWatchdog()
                }
            }
        }
    }

    func createWindow() {
        let rect = NSRect(x: 0, y: 0, width: 1220, height: 840)
        window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "法律文件本地脱敏"
        window.minSize = NSSize(width: 860, height: 620)
        window.center()
        window.setFrameAutosaveName("MainWindow")

        let config = WKWebViewConfiguration()
        config.preferences.setValue(true, forKey: "developerExtrasEnabled")

        let hook = """
        (function(){
          window.__lrToken = "\(authToken)";
          if (window.__dlHooked) return; window.__dlHooked = true;
          window.__lrHookVersion = "pick-v3";
          document.addEventListener('click', function(e){
            var a = e.target.closest ? e.target.closest('a[href]') : null;
            if (!a) return;
            var href = a.getAttribute('href') || '';
            var isDownload = a.hasAttribute('download')
                          || href.indexOf('/api/download/') >= 0;
            if (isDownload && href && href !== '#') {
              e.preventDefault();
              var name = a.getAttribute('download') || '';
              if (href.indexOf('blob:') === 0) {
                fetch(href).then(function(r){ return r.arrayBuffer(); }).then(function(buf){
                  var bytes = new Uint8Array(buf);
                  var bin = '';
                  for (var i = 0; i < bytes.byteLength; i++) bin += String.fromCharCode(bytes[i]);
                  window.webkit.messageHandlers.download.postMessage({b64: btoa(bin), name: name});
                });
              } else {
                window.webkit.messageHandlers.download.postMessage(
                  {url: new URL(href, location.href).href, name: name});
              }
            }
          }, true);

          function isPickTarget(el) {
            while (el && el !== document.body) {
              if (el.id === 'fileDropzone') return true;
              if (el.tagName === 'LABEL' && el.getAttribute('for') === 'fileInput') return true;
              el = el.parentElement;
            }
            return false;
          }
          document.addEventListener('click', function(e){
            // 文件夹按钮
            var el = e.target;
            while (el && el !== document.body) {
              if (el.id === 'btnPickFolder') {
                e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
                window.webkit.messageHandlers.pickFile.postMessage({mode: 'folder'});
                return;
              }
              if (el.id === 'btnPickFiles') {
                e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
                window.webkit.messageHandlers.pickFile.postMessage({mode: 'files'});
                return;
              }
              el = el.parentElement;
            }
            if (isPickTarget(e.target)) {
              e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
              window.webkit.messageHandlers.pickFile.postMessage({mode: 'files'});
            }
          }, true);
          document.addEventListener('keydown', function(e){
            if ((e.key === 'Enter' || e.key === ' ') && isPickTarget(e.target)) {
              e.preventDefault();
              window.webkit.messageHandlers.pickFile.postMessage({});
            }
          }, true);
          window.__onNativeFile = function(b64, name) {
            try {
              var bin = atob(b64), arr = new Uint8Array(bin.length);
              for (var i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
              var mime = name.toLowerCase().endsWith('.pdf') ? 'application/pdf'
                       : name.toLowerCase().endsWith('.docx')
                         ? 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
                         : 'text/plain';
              var file = new File([arr], name, {type: mime});
              if (typeof handleFileSelect === 'function') {
                handleFileSelect(file);
                return;
              }
              var inp = document.getElementById('fileInput');
              if (!inp) return;
              var dt = new DataTransfer();
              dt.items.add(file);
              inp.files = dt.files;
              inp.dispatchEvent(new Event('change', {bubbles: true}));
            } catch (err) {
              alert('文件导入失败: ' + err);
            }
          };
        })();
        """
        let userScript = WKUserScript(source: hook,
                                      injectionTime: .atDocumentEnd,
                                      forMainFrameOnly: true)
        config.userContentController.addUserScript(userScript)
        config.userContentController.add(self, name: "download")
        config.userContentController.add(self, name: "pickFile")
        config.userContentController.add(self, name: "modelAction")
        webView = WKWebView(frame: rect, configuration: config)
        webView.uiDelegate = self

        window.contentView = webView
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func showStatus(_ title: String) {
        DispatchQueue.main.async {
            let page = """
            <html><head><meta charset="utf-8">
            <style>
            :root { --bg:#f5f6f8; --card:#ffffff; --fg:#0f172a; --muted:#64748b; --border:#e2e8f0; --brand:#0f172a; }
            @media (prefers-color-scheme: dark) {
              :root { --bg:#0b0f17; --card:#131a26; --fg:#f1f5f9; --muted:#94a3b8; --border:#1e293b; --brand:#3b82f6; }
            }
            body {
              font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","PingFang SC",sans-serif;
              display:flex;align-items:center;justify-content:center;height:100vh;margin:0;
              background:var(--bg);color:var(--fg);-webkit-font-smoothing:antialiased;
            }
            .box {
              text-align:center;max-width:420px;padding:38px 42px;background:var(--card);
              border:1px solid var(--border);border-radius:16px;
              box-shadow:0 8px 24px -6px rgba(15,23,42,0.06);
            }
            .mark {
              width:44px;height:44px;border-radius:12px;background:var(--brand);color:#fff;
              display:flex;align-items:center;justify-content:center;margin:0 auto 18px;
            }
            h2 { font-size:17px;font-weight:600;margin:0 0 8px; }
            p { font-size:13px;color:var(--muted);line-height:1.65;margin:0 0 20px; }
            .spin {
              width:20px;height:20px;border:2px solid var(--border);border-top-color:var(--brand);
              border-radius:50%;animation:r 0.8s linear infinite;margin:0 auto;
            }
            @keyframes r { to { transform:rotate(360deg); } }
            </style></head>
            <body><div class="box">
              <div class="mark">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
                  <path d="m9 12 2 2 4-4"></path>
                </svg>
              </div>
              <h2>\(title)</h2>
              <p>正在初始化内置离线引擎与本地模型环境<br>全程本机闭环运行，案卷数据绝不外传</p>
              <div class="spin"></div>
            </div></body></html>
            """
            self.webView.loadHTMLString(page, baseURL: nil)
        }
    }

    func launchOllamaIfNeeded() {
        if let p = ollamaProc, p.isRunning { return }
        if portOpen(ollamaPort) { return }
        let ollamaBin = bundleResources + "/ollama/ollama"
        guard FileManager.default.isExecutableFile(atPath: ollamaBin) else { return }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: ollamaBin)
        p.arguments = ["serve"]
        var env = ProcessInfo.processInfo.environment
        env["OLLAMA_MODELS"] = modelsDir.path
        env["OLLAMA_HOST"] = "127.0.0.1:\(ollamaPort)"
        env["OLLAMA_KEEP_ALIVE"] = "3m"
        p.environment = env
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        try? p.run()
        ollamaProc = p
    }

    func launchWebIfNeeded() {
        if let p = webProc, p.isRunning { return }
        if portOpen(webPort) { return }
        let py = bundleResources + "/python-framework/Python.framework/Versions/3.12/bin/python3.12"
        let p = Process()
        p.executableURL = URL(fileURLWithPath: py)
        p.arguments = ["-m", "legal_redactor.cli", "web",
                       "--host", "127.0.0.1", "--port", "\(webPort)", "--no-browser"]
        var env = ProcessInfo.processInfo.environment
        env["OLLAMA_BASE_URL"] = "http://127.0.0.1:\(ollamaPort)"
        env["LEGAL_REDACTOR_TOKEN"] = authToken
        // 不覆盖 HOME：账本固定写到 ~/.legal-redactor/ledgers/
        env["PYTHONHOME"] = bundleResources + "/python-framework/Python.framework/Versions/3.12"
        env["PYTHONPATH"] = bundleResources + "/venv/lib/python3.12/site-packages"
        env["PYTHONNOUSERSITE"] = "1"
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        p.environment = env
        let logPath = appDataDir + "/web.log"
        if !FileManager.default.fileExists(atPath: logPath) {
            FileManager.default.createFile(atPath: logPath, contents: nil)
        }
        if let fh = FileHandle(forWritingAtPath: logPath) {
            fh.seekToEndOfFile()
            p.standardOutput = fh
            p.standardError = fh
        } else {
            p.standardOutput = FileHandle.nullDevice
            p.standardError = FileHandle.nullDevice
        }
        try? p.run()
        webProc = p
    }

    /// 首次启动下载模型（轻量包路径）
    func downloadModelIfNeeded(completion: @escaping (Bool) -> Void) {
        guard needsModelDownload else { completion(true); return }

        DispatchQueue.main.async {
            self.showProgress("首次使用需下载中文识别模型", detail: "约 4.9 GB，仅需下载一次，之后完全离线可用。\n下载期间请保持网络连接，不要关闭窗口。")
        }

        let ollamaBin = bundleResources + "/ollama/ollama"
        let task = Process()
        task.executableURL = URL(fileURLWithPath: ollamaBin)
        task.arguments = ["pull", "qwen3:8b"]
        var env = ProcessInfo.processInfo.environment
        env["OLLAMA_MODELS"] = modelsDir.path
        env["OLLAMA_HOST"] = "127.0.0.1:\(ollamaPort)"
        task.environment = env

        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = pipe

        var buffer = Data()
        pipe.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if chunk.isEmpty { return }
            buffer.append(chunk)
            if let text = String(data: buffer, encoding: .utf8),
               let st = self.parsePullStatus(text) {
                DispatchQueue.main.async {
                    self.updateProgress(st.pct, size: st.size, speed: st.speed, eta: st.eta)
                }
            }
            if buffer.count > 65536 { buffer = Data() }
        }

        task.terminationHandler = { proc in
            pipe.fileHandleForReading.readabilityHandler = nil
            let ok = proc.terminationStatus == 0
            if ok {
                completion(true)
            } else {
                DispatchQueue.main.async {
                    self.showDownloadFailedUI()
                }
            }
        }

        do {
            try task.run()
        } catch {
            DispatchQueue.main.async {
                self.alert("无法启动下载", "错误：\(error.localizedDescription)")
            }
            completion(false)
        }
    }

    /// 从 ollama pull 的进度输出里解析百分比
    /// 从 ollama 输出里解析进度信息。
    /// 典型行：pulling a3de86cd1c13:  45% ▕█████░░░░░▏ 2.2 GB/4.9 GB  11 MB/s  4m5s
    func parsePullStatus(_ text: String) -> (pct: Double, size: String, speed: String, eta: String)? {
        // 仅取最后一次出现的百分比，避免被早期进度卡住
        let regex = try? NSRegularExpression(pattern: #"(\d{1,3})%"#)
        let ns = text as NSString
        let matches = regex?.matches(in: text, range: NSRange(location: 0, length: ns.length)) ?? []
        guard let last = matches.last, let pr = Range(last.range, in: text) else { return nil }
        let pct = Double(text[pr].replacingOccurrences(of: "%", with: "")) ?? 0
        let tail = String(text[pr.upperBound...])
        var size = "", speed = "", eta = ""
        if let r = tail.range(of: #"[\d.]+\s*[KMG]B\s*/\s*[\d.]+\s*[KMG]B"#, options: .regularExpression) {
            size = String(tail[r]).replacingOccurrences(of: " ", with: "")
        }
        if let r = tail.range(of: #"[\d.]+\s*[KMG]?B/s"#, options: .regularExpression) {
            speed = String(tail[r])
        }
        if let r = tail.range(of: #"\b\d+[hms](\d+[hms])*\b"#, options: .regularExpression) {
            eta = String(tail[r])
        }
        return (pct, size, speed, eta)
    }

    func showDownloadFailedUI() {
        let html = """
        <html><head><meta charset="utf-8"><style>
        body{font-family:-apple-system,"PingFang SC",sans-serif;background:#0f172a;color:#e2e8f0;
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
          <button class="primary" onclick="window.webkit.messageHandlers.modelAction.postMessage({action:'retry'})">重试下载</button>
          <button class="sec" onclick="window.webkit.messageHandlers.modelAction.postMessage({action:'skip'})">先用离线规则进入</button>
        </div>
        </div></body></html>
        """
        webView.loadHTMLString(html, baseURL: nil)
    }

    func showProgress(_ title: String, detail: String) {
        let html = """
        <html><head><meta charset="utf-8"><style>
        body{font-family:-apple-system,"PingFang SC",sans-serif;background:#0f172a;color:#e2e8f0;
             display:flex;align-items:center;justify-content:center;height:100vh;margin:0;}
        .box{max-width:520px;text-align:center;padding:30px;}
        h2{font-size:19px;font-weight:600;margin:0 0 14px;}
        p{font-size:13.5px;color:#94a3b8;line-height:1.8;white-space:pre-line;margin:0 0 24px;}
        .bar{width:100%;height:8px;background:#1e293b;border-radius:5px;overflow:hidden;margin-bottom:12px;}
        .fill{height:100%;width:0%;background:linear-gradient(90deg,#3b82f6,#60a5fa);
              transition:width .4s ease;}
        .pct{font-size:22px;font-weight:600;color:#60a5fa;}
        .meta{display:flex;gap:18px;justify-content:center;margin-top:10px;
              font-size:12.5px;color:#64748b;min-height:18px;}
        .meta span{white-space:nowrap;}
        </style></head><body><div class="box">
        <h2>\(title)</h2><p>\(detail)</p>
        <div class="bar"><div class="fill" id="fill"></div></div>
        <div class="pct" id="pct">准备中…</div>
        <div class="meta">
          <span id="speed"></span>
          <span id="size"></span>
          <span id="eta"></span>
        </div>
        </div></body></html>
        """
        DispatchQueue.main.async {
            self.webView.loadHTMLString(html, baseURL: nil)
        }
    }

    func updateProgress(_ pct: Double, size: String = "", speed: String = "", eta: String = "") {
        let js = """
        (function(){
          var f = document.getElementById('fill');
          var p = document.getElementById('pct');
          var sp = document.getElementById('speed');
          var sz = document.getElementById('size');
          var et = document.getElementById('eta');
          if (f) f.style.width = '\(pct)%';
          if (p) p.textContent = '\(Int(pct))%';
          if (sp) sp.textContent = '\(speed)';
          if (sz) sz.textContent = '\(size)';
          if (et) et.textContent = '\(eta.isEmpty ? "" : "剩余 " + eta)';
        })();
        """
        webView.evaluateJavaScript(js, completionHandler: nil)
    }

    func startWatchdog() {
        Timer.scheduledTimer(withTimeInterval: 6.0, repeats: true) { [weak self] _ in
            guard let self = self, !self.isTerminating else { return }
            DispatchQueue.global().async {
                self.launchOllamaIfNeeded()
                self.launchWebIfNeeded()
            }
        }
    }

    func waitForPort(_ port: Int, timeout: Int) {
        let deadline = Date().addingTimeInterval(Double(timeout))
        while Date() < deadline {
            if portOpen(port) { return }
            Thread.sleep(forTimeInterval: 0.35)
        }
    }

    func portOpen(_ port: Int) -> Bool {
        let s = socket(AF_INET, SOCK_STREAM, 0)
        if s < 0 { return false }
        defer { close(s) }
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(port).bigEndian
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        let r = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(s, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        return r == 0
    }

    func loadUI() {
        if let url = URL(string: "http://127.0.0.1:\(webPort)") {
            webView.load(URLRequest(url: url))
        }
    }

    func saveDataWithPanel(_ data: Data, suggestedName: String) {
        DispatchQueue.main.async {
            let panel = NSSavePanel()
            panel.nameFieldStringValue = suggestedName.isEmpty ? "脱敏文档" : suggestedName
            panel.canCreateDirectories = true
            if panel.runModal() == .OK, let dest = panel.url {
                do {
                    try data.write(to: dest)
                    NSSound(named: "Glass")?.play()
                } catch {
                    self.alert("保存失败", "无法写入文件：\(error.localizedDescription)")
                }
            }
        }
    }

    func handleDownload(urlString: String, suggestedName: String) {
        guard let url = URL(string: urlString) else { return }
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalAndRemoteCacheData, timeoutInterval: 120)
        req.httpMethod = "GET"
        URLSession.shared.dataTask(with: req) { data, _, error in
            if let error = error {
                DispatchQueue.main.async {
                    self.alert("下载失败", "无法获取文件：\(error.localizedDescription)")
                }
                return
            }
            guard let data = data else {
                DispatchQueue.main.async {
                    self.alert("下载失败", "返回数据为空")
                }
                return
            }
            self.saveDataWithPanel(data, suggestedName: suggestedName)
        }.resume()
    }

    func alert(_ title: String, _ msg: String) {
        let a = NSAlert()
        a.messageText = title
        a.informativeText = msg
        a.alertStyle = .warning
        a.runModal()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ notification: Notification) {
        isTerminating = true
        ollamaProc?.terminate()
        webProc?.terminate()
    }
}

extension AppDelegate {
    func webView(_ webView: WKWebView,
                 runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.canChooseFiles = true
        var types: [UTType] = []
        for ext in ["pdf", "docx", "txt", "md"] {
            if let t = UTType(filenameExtension: ext) { types.append(t) }
        }
        panel.allowedContentTypes = types
        panel.title = "选择要脱敏的文书"
        panel.prompt = "选择"
        if panel.runModal() == .OK, let url = panel.url {
            completionHandler([url])
        } else {
            completionHandler(nil)
        }
    }

    func handlePickFile(mode: String = "files") {
        let panel = NSOpenPanel()
        let isFolder = (mode == "folder")
        panel.allowsMultipleSelection = !isFolder
        panel.canChooseDirectories = isFolder
        panel.canChooseFiles = !isFolder
        panel.prompt = "选择"
        if isFolder {
            panel.title = "选择包含待脱敏文书的文件夹"
            panel.message = "将递归收集文件夹内所有 PDF / Word / TXT / MD 文书"
        } else {
            panel.title = "选择要脱敏的文书"
            panel.message = "可按住 Command 或 Shift 键一次选择多份文件，批量脱敏后打包下载"
            var types: [UTType] = []
            for ext in ["pdf", "docx", "txt", "md"] {
                if let t = UTType(filenameExtension: ext) { types.append(t) }
            }
            panel.allowedContentTypes = types
        }
        guard panel.runModal() == .OK, !panel.urls.isEmpty else { return }

        // 文件夹模式：递归收集文书
        var urls: [URL] = panel.urls
        if isFolder {
            let exts: Set<String> = ["pdf", "docx", "txt", "md"]
            var collected: [URL] = []
            for root in panel.urls {
                if let en = FileManager.default.enumerator(
                    at: root, includingPropertiesForKeys: [.isRegularFileKey],
                    options: [.skipsHiddenFiles, .skipsPackageDescendants]
                ) {
                    for case let f as URL in en where exts.contains(f.pathExtension.lowercased()) {
                        collected.append(f)
                    }
                }
            }
            urls = collected.sorted { $0.path < $1.path }
            if urls.isEmpty {
                alert("文件夹里没有可处理的文书", "支持 PDF / DOCX / TXT / MD。")
                return
            }
        }

        // 仅 1 个文件（无论是直接选还是文件夹里只有 1 个）均直接读取并走单文件精细工作台
        if urls.count == 1, let only = urls.first {
            guard let data = try? Data(contentsOf: only) else {
                alert("读取失败", "无法读取所选文件")
                return
            }
            let b64 = data.base64EncodedString()
            let name = only.lastPathComponent.escapedForJS()
            let js = "window.__onNativeFile && window.__onNativeFile('\(b64)','\(name)')"
            webView.evaluateJavaScript(js) { _, err in
                if let err = err { NSLog("LR: 注入文件失败 \(err)") }
            }
            return
        }

        var items: [[String: String]] = []
        for url in urls {
            var name = url.lastPathComponent
            if isFolder, let root = panel.urls.first {
                name = url.path.replacingOccurrences(of: root.path + "/", with: "")
            }
            items.append(["path": url.path, "name": name])
        }
        guard let jsonData = try? JSONSerialization.data(withJSONObject: items),
              let jsonStr = String(data: jsonData, encoding: .utf8) else {
            alert("读取失败", "无法序列化所选文件列表")
            return
        }
        let js = "window.__onNativePaths && window.__onNativePaths(\(jsonStr))"
        webView.evaluateJavaScript(js) { _, err in
            if let err = err { NSLog("LR: 批量注入失败 \(err)") }
        }
    }

    func webView(_ webView: WKWebView,
                 runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping () -> Void) {
        let a = NSAlert()
        a.messageText = "提示"
        a.informativeText = message
        a.alertStyle = .informational
        a.addButton(withTitle: "确定")
        a.runModal()
        completionHandler()
    }

    func webView(_ webView: WKWebView,
                 runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping (Bool) -> Void) {
        let a = NSAlert()
        a.messageText = "确认"
        a.informativeText = message
        a.alertStyle = .warning
        a.addButton(withTitle: "确定")
        a.addButton(withTitle: "取消")
        completionHandler(a.runModal() == .alertFirstButtonReturn)
    }

    func webView(_ webView: WKWebView,
                 runJavaScriptTextInputPanelWithPrompt prompt: String,
                 defaultText: String?,
                 initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping (String?) -> Void) {
        let a = NSAlert()
        a.messageText = "输入名称"
        a.informativeText = prompt
        a.alertStyle = .informational
        a.addButton(withTitle: "确定")
        a.addButton(withTitle: "取消")
        let input = NSTextField(frame: NSRect(x: 0, y: 0, width: 280, height: 24))
        input.stringValue = defaultText ?? ""
        a.accessoryView = input
        a.window.initialFirstResponder = input
        if a.runModal() == .alertFirstButtonReturn {
            completionHandler(input.stringValue)
        } else {
            completionHandler(nil)
        }
    }

    func userContentController(_ userContentController: WKUserContentController,
                               didReceive message: WKScriptMessage) {
        if message.name == "modelAction" {
            let body = message.body as? [String: Any]
            let action = (body?["action"] as? String) ?? ""
            DispatchQueue.global().async {
                if action == "retry" {
                    self.downloadModelIfNeeded { ok in
                        guard ok else { return }
                        self.launchWebIfNeeded()
                        self.waitForPort(self.webPort, timeout: 120)
                        DispatchQueue.main.async {
                            self.loadUI()
                            self.startWatchdog()
                        }
                    }
                } else {
                    self.launchWebIfNeeded()
                    self.waitForPort(self.webPort, timeout: 120)
                    DispatchQueue.main.async {
                        self.loadUI()
                        self.startWatchdog()
                    }
                }
            }
            return
        }
        if message.name == "pickFile" {
            let body = message.body as? [String: Any]
            let mode = (body?["mode"] as? String) ?? "files"
            handlePickFile(mode: mode)
            return
        }
        guard message.name == "download",
              let body = message.body as? [String: Any] else { return }
        let name = (body["name"] as? String) ?? ""
        if let b64 = body["b64"] as? String, let data = Data(base64Encoded: b64) {
            saveDataWithPanel(data, suggestedName: name)
            return
        }
        if let url = body["url"] as? String {
            handleDownload(urlString: url, suggestedName: name)
        }
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()

extension String {
    /// 转义为可安全嵌入 JS 单引号字符串
    func escapedForJS() -> String {
        return self.replacingOccurrences(of: "\\", with: "\\\\")
                   .replacingOccurrences(of: "'", with: "\\'")
                   .replacingOccurrences(of: "\n", with: " ")
    }
}
