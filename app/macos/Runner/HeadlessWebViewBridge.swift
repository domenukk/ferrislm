import Cocoa
import Darwin
import Foundation
import WebKit

private typealias FlmNativeWebViewInvokeFn = @convention(c) (
  UnsafePointer<UInt8>?,
  Int,
  UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?,
  UnsafeMutablePointer<Int>?
) -> Int32

private typealias FlmNativeWebViewFreeFn = @convention(c) (
  UnsafeMutablePointer<UInt8>?,
  Int
) -> Void

private typealias FlmRegisterNativeWebViewBridgeFn = @convention(c) (
  FlmNativeWebViewInvokeFn?,
  FlmNativeWebViewFreeFn?
) -> Void

/// Headless, ephemeral macOS `WKWebView` sandbox host for Rust's `webview_inspect` tool.
///
/// Dynamically resolves `flm_ffi_register_native_webview_bridge` from the bundled
/// `libflm_ffi.dylib` (`Contents/Frameworks/libflm_ffi.dylib` or already-loaded process symbols)
/// so macOS shares full native `WKWebView` parity with `app/ios/Runner/HeadlessWebViewBridge.swift`.
final class HeadlessWebViewBridge: NSObject {
  static let shared = HeadlessWebViewBridge()

  private static let maxSessions = 4
  private static let defaultWidth: CGFloat = 1280
  private static let defaultHeight: CGFloat = 800
  private static let operationTimeoutSeconds: TimeInterval = 15.0
  private static let ffiSymbolName = "flm_ffi_register_native_webview_bridge"
  private static let ffiDylibFileName = "libflm_ffi.dylib"
  private static let lock = NSLock()
  private static var isRegistered = false
  private static var cachedRegisterFn: FlmRegisterNativeWebViewBridgeFn?

  private var sessions: [String: HeadlessMacWebViewSession] = [:]
  private var lruOrder: [String] = []
  private var offscreenHostWindow: NSWindow?

  private static func resolveRegisterFunction() -> FlmRegisterNativeWebViewBridgeFn? {
    if let cached = cachedRegisterFn {
      return cached
    }
    if let sym = dlsym(UnsafeMutableRawPointer(bitPattern: -2), ffiSymbolName) {
      let fn = unsafeBitCast(sym, to: FlmRegisterNativeWebViewBridgeFn.self)
      cachedRegisterFn = fn
      return fn
    }
    if let frameworksPath = Bundle.main.privateFrameworksPath {
      let dylibPath = (frameworksPath as NSString).appendingPathComponent(ffiDylibFileName)
      if let handle = dlopen(dylibPath, RTLD_NOW | RTLD_GLOBAL),
        let sym = dlsym(handle, ffiSymbolName)
      {
        let fn = unsafeBitCast(sym, to: FlmRegisterNativeWebViewBridgeFn.self)
        cachedRegisterFn = fn
        return fn
      }
    }
    NSLog("[HeadlessWebViewBridge] symbol %@ unavailable in process or Frameworks/%@", ffiSymbolName, ffiDylibFileName)
    return nil
  }

  static func register() {
    lock.lock()
    defer { lock.unlock() }
    guard !isRegistered else { return }
    guard let registerFn = resolveRegisterFunction() else { return }
    registerFn(flmMacNativeWebViewInvoke, flmMacNativeWebViewFree)
    isRegistered = true
  }

  static func unregister() {
    lock.lock()
    defer { lock.unlock() }
    guard isRegistered else { return }
    if let registerFn = resolveRegisterFunction() {
      registerFn(nil, nil)
    }
    isRegistered = false
    DispatchQueue.main.async {
      shared.purgeAllSessions()
    }
  }

  func purgeAllSessions() {
    if Thread.isMainThread {
      tearDownAllOnMain()
    } else {
      DispatchQueue.main.async { [weak self] in
        self?.tearDownAllOnMain()
      }
    }
  }

  private func tearDownAllOnMain() {
    for (_, session) in sessions {
      session.dispose()
    }
    sessions.removeAll()
    lruOrder.removeAll()
    offscreenHostWindow?.orderOut(nil)
    offscreenHostWindow?.close()
    offscreenHostWindow = nil
  }

  private func ensureOffscreenHostView() -> NSView? {
    if let existing = offscreenHostWindow?.contentView {
      return existing
    }
    let window = NSWindow(
      contentRect: NSRect(x: -4096, y: -4096, width: Self.defaultWidth, height: Self.defaultHeight),
      styleMask: [.borderless],
      backing: .buffered,
      defer: false
    )
    window.isReleasedWhenClosed = false
    window.alphaValue = 0.01
    window.ignoresMouseEvents = true
    window.collectionBehavior = [.transient, .ignoresCycle]
    let content = NSView(frame: NSRect(x: 0, y: 0, width: Self.defaultWidth, height: Self.defaultHeight))
    window.contentView = content
    offscreenHostWindow = window
    return content
  }

  private func session(for sessionId: String, createIfMissing: Bool) -> HeadlessMacWebViewSession? {
    if let existing = sessions[sessionId] {
      lruOrder.removeAll { $0 == sessionId }
      lruOrder.append(sessionId)
      existing.attachIfPossible(to: ensureOffscreenHostView())
      return existing
    }
    guard createIfMissing else { return nil }
    while lruOrder.count >= Self.maxSessions, let oldestId = lruOrder.first {
      lruOrder.removeFirst()
      sessions.removeValue(forKey: oldestId)?.dispose()
    }
    let created = HeadlessMacWebViewSession(
      sessionId: sessionId,
      viewportSize: CGSize(width: Self.defaultWidth, height: Self.defaultHeight),
      hostView: ensureOffscreenHostView()
    )
    sessions[sessionId] = created
    lruOrder.append(sessionId)
    return created
  }

  private func closeSession(_ sessionId: String) {
    lruOrder.removeAll { $0 == sessionId }
    sessions.removeValue(forKey: sessionId)?.dispose()
  }

  func dispatchSync(requestData: Data) -> Data {
    let request: NativeMacWebViewRequestPayload
    do {
      request = try JSONDecoder().decode(NativeMacWebViewRequestPayload.self, from: requestData)
    } catch {
      return Self.encodeError("Failed to decode native WebView request JSON: \(error.localizedDescription)")
    }

    if Thread.isMainThread {
      var reply: Data?
      var finished = false
      executeOnMain(request: request) { data in
        reply = data
        finished = true
      }
      let deadline = Date(timeIntervalSinceNow: Self.operationTimeoutSeconds)
      while !finished && Date() < deadline {
        RunLoop.current.run(mode: .default, before: Date(timeIntervalSinceNow: 0.01))
      }
      return reply ?? Self.encodeError("native WebView action '\(request.action)' timed out on main runloop")
    }

    let semaphore = DispatchSemaphore(value: 0)
    let box = MacResultBox()
    DispatchQueue.main.async {
      self.executeOnMain(request: request) { data in
        box.complete(with: data, semaphore: semaphore)
      }
    }
    let waitResult = semaphore.wait(timeout: .now() + Self.operationTimeoutSeconds)
    if waitResult == .timedOut {
      return Self.encodeError("native WebView action '\(request.action)' timed out after \(Int(Self.operationTimeoutSeconds))s")
    }
    return box.value ?? Self.encodeError("native WebView action '\(request.action)' returned no data")
  }

  private func executeOnMain(
    request: NativeMacWebViewRequestPayload,
    completion: @escaping (Data) -> Void
  ) {
    var settled = false
    let finishOnce: (Data) -> Void = { data in
      if settled { return }
      settled = true
      completion(data)
    }

    let timeoutItem = DispatchWorkItem {
      finishOnce(
        Self.encodeError("native WebView action '\(request.action)' timed out on macOS WKWebView")
      )
    }
    DispatchQueue.main.asyncAfter(deadline: .now() + Self.operationTimeoutSeconds - 0.5, execute: timeoutItem)

    let complete: (Data) -> Void = { data in
      timeoutItem.cancel()
      finishOnce(data)
    }

    let sessionId = request.sessionId
    switch request.action {
    case "close_session":
      closeSession(sessionId)
      complete(Self.encodeSimpleOk())
    case "load_html":
      guard let session = session(for: sessionId, createIfMissing: true) else {
        complete(Self.encodeError("failed to initialize macOS WKWebView session"))
        return
      }
      session.loadHtml(
        html: request.html ?? "",
        urlHint: request.url,
        workspaceRoot: request.workspaceRoot,
        allowExternalNavigation: request.allowExternalNavigation,
        completion: complete
      )
    case "navigate":
      guard let session = session(for: sessionId, createIfMissing: true) else {
        complete(Self.encodeError("failed to initialize macOS WKWebView session"))
        return
      }
      session.navigate(request: request, completion: complete)
    case "snapshot":
      guard let session = session(for: sessionId, createIfMissing: false) else {
        complete(Self.encodeError("no active macOS WKWebView session '\(sessionId)'"))
        return
      }
      session.inspectSnapshot(completion: complete)
    case "click":
      guard let session = session(for: sessionId, createIfMissing: false) else {
        complete(Self.encodeError("no active macOS WKWebView session '\(sessionId)'"))
        return
      }
      session.click(selector: request.selector, x: request.x, y: request.y, completion: complete)
    case "input":
      guard let session = session(for: sessionId, createIfMissing: false) else {
        complete(Self.encodeError("no active macOS WKWebView session '\(sessionId)'"))
        return
      }
      session.input(selector: request.selector ?? "", value: request.value ?? "", completion: complete)
    case "select":
      guard let session = session(for: sessionId, createIfMissing: false) else {
        complete(Self.encodeError("no active macOS WKWebView session '\(sessionId)'"))
        return
      }
      session.select(selector: request.selector ?? "", value: request.value ?? "", completion: complete)
    case "scroll":
      guard let session = session(for: sessionId, createIfMissing: false) else {
        complete(Self.encodeError("no active macOS WKWebView session '\(sessionId)'"))
        return
      }
      session.scroll(
        selector: request.selector,
        deltaX: request.deltaX ?? 0.0,
        deltaY: request.deltaY ?? 0.0,
        completion: complete
      )
    case "press_key":
      guard let session = session(for: sessionId, createIfMissing: false) else {
        complete(Self.encodeError("no active macOS WKWebView session '\(sessionId)'"))
        return
      }
      session.pressKey(key: request.key ?? "", selector: request.selector, completion: complete)
    case "hover":
      guard let session = session(for: sessionId, createIfMissing: false) else {
        complete(Self.encodeError("no active macOS WKWebView session '\(sessionId)'"))
        return
      }
      session.hover(selector: request.selector ?? "", completion: complete)
    case "evaluate_js":
      guard let session = session(for: sessionId, createIfMissing: true) else {
        complete(Self.encodeError("failed to initialize macOS WKWebView session"))
        return
      }
      session.evaluateJs(script: request.script ?? "", completion: complete)
    case "screenshot":
      guard let session = session(for: sessionId, createIfMissing: false) else {
        complete(Self.encodeError("no active macOS WKWebView session '\(sessionId)'"))
        return
      }
      session.captureScreenshot(completion: complete)
    default:
      complete(Self.encodeError("unsupported native WebView action '\(request.action)'"))
    }
  }

  static func encodeSimpleOk() -> Data {
    encodeDict(["ok": true])
  }

  static func encodeError(_ message: String) -> Data {
    encodeDict(["ok": false, "error": message])
  }

  static func encodeDict(_ dict: [String: Any]) -> Data {
    (try? JSONSerialization.data(withJSONObject: dict, options: []))
      ?? Data("{\"ok\":false,\"error\":\"json serialization failed\"}".utf8)
  }
}

private final class MacResultBox {
  private let lock = NSLock()
  private var completed = false
  var value: Data?

  func complete(with data: Data, semaphore: DispatchSemaphore) {
    lock.lock()
    if completed {
      lock.unlock()
      return
    }
    completed = true
    value = data
    lock.unlock()
    semaphore.signal()
  }
}

private struct NativeMacWebViewRequestPayload: Decodable {
  let action: String
  let sessionId: String
  let html: String?
  let url: String?
  let filePath: String?
  let workspaceRoot: String?
  let allowExternalNavigation: Bool
  let selector: String?
  let x: Double?
  let y: Double?
  let value: String?
  let deltaX: Double?
  let deltaY: Double?
  let key: String?
  let script: String?

  enum CodingKeys: String, CodingKey {
    case action
    case sessionId = "session_id"
    case html
    case url
    case filePath = "file_path"
    case workspaceRoot = "workspace_root"
    case allowExternalNavigation = "allow_external_navigation"
    case selector
    case x
    case y
    case value
    case deltaX = "delta_x"
    case deltaY = "delta_y"
    case key
    case script
  }

  init(from decoder: Decoder) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    action = try container.decode(String.self, forKey: .action)
    sessionId = try container.decode(String.self, forKey: .sessionId)
    html = try container.decodeIfPresent(String.self, forKey: .html)
    url = try container.decodeIfPresent(String.self, forKey: .url)
    filePath = try container.decodeIfPresent(String.self, forKey: .filePath)
    workspaceRoot = try container.decodeIfPresent(String.self, forKey: .workspaceRoot)
    allowExternalNavigation = try container.decodeIfPresent(Bool.self, forKey: .allowExternalNavigation) ?? false
    selector = try container.decodeIfPresent(String.self, forKey: .selector)
    x = try container.decodeIfPresent(Double.self, forKey: .x)
    y = try container.decodeIfPresent(Double.self, forKey: .y)
    value = try container.decodeIfPresent(String.self, forKey: .value)
    deltaX = try container.decodeIfPresent(Double.self, forKey: .deltaX)
    deltaY = try container.decodeIfPresent(Double.self, forKey: .deltaY)
    key = try container.decodeIfPresent(String.self, forKey: .key)
    script = try container.decodeIfPresent(String.self, forKey: .script)
  }
}

private final class HeadlessMacWebViewSession: NSObject, WKNavigationDelegate, WKUIDelegate {
  let sessionId: String
  private let webView: WKWebView
  private var allowedWorkspaceRootPath: String?
  private var allowedLoopbackAuthority: String?
  private var allowExternalNavigation = false
  private var currentUrlHint: String?
  private var pendingNavCompletion: ((Result<Void, Error>) -> Void)?
  private var isDisposed = false

  init(sessionId: String, viewportSize: CGSize, hostView: NSView?) {
    self.sessionId = sessionId
    let config = WKWebViewConfiguration()
    config.websiteDataStore = .nonPersistent()
    config.defaultWebpagePreferences.allowsContentJavaScript = true
    config.suppressesIncrementalRendering = false
    let controller = WKUserContentController()
    controller.addUserScript(
      WKUserScript(
        source: HeadlessWebViewScripts.bootstrapHookScript,
        injectionTime: .atDocumentStart,
        forMainFrameOnly: true
      )
    )
    config.userContentController = controller

    let frame = NSRect(origin: .zero, size: viewportSize)
    let wv = WKWebView(frame: frame, configuration: config)
    wv.allowsBackForwardNavigationGestures = false
    wv.allowsLinkPreview = false
    if #available(macOS 13.3, *) {
      wv.isInspectable = false
    }
    self.webView = wv
    super.init()
    wv.navigationDelegate = self
    wv.uiDelegate = self
    attachIfPossible(to: hostView)
  }

  func attachIfPossible(to container: NSView?) {
    guard !isDisposed, let container = container, webView.superview == nil else { return }
    container.addSubview(webView)
  }

  func dispose() {
    isDisposed = true
    if let pending = pendingNavCompletion {
      pendingNavCompletion = nil
      pending(.failure(MacBridgeError("session closed")))
    }
    webView.stopLoading()
    webView.navigationDelegate = nil
    webView.uiDelegate = nil
    webView.configuration.userContentController.removeAllUserScripts()
    webView.removeFromSuperview()
  }

  private func applySubresourcePolicy(then proceed: @escaping () -> Void) {
    let controller = webView.configuration.userContentController
    controller.removeAllContentRuleLists()
    if allowExternalNavigation {
      proceed()
      return
    }
    var rulesJson = "[{\"trigger\":{\"url-filter\":\"^https?://\"},\"action\":{\"type\":\"block\"}}"
    if let auth = allowedLoopbackAuthority, let colonIdx = auth.lastIndex(of: ":") {
      let portStr = String(auth[auth.index(after: colonIdx)...])
      if !portStr.isEmpty && portStr.allSatisfy(\.isNumber) {
        // WebKit WKContentRuleList rejects regex alternation `|`; emit one rule per loopback host.
        let hosts = ["127\\\\.0\\\\.0\\\\.1", "localhost", "\\\\[::1\\\\]"]
        for host in hosts {
          rulesJson += ",{\"trigger\":{\"url-filter\":\"^https?://\(host):\(portStr)$\"},\"action\":{\"type\":\"ignore-previous-rules\"}}"
          rulesJson += ",{\"trigger\":{\"url-filter\":\"^https?://\(host):\(portStr)[/?#]\"},\"action\":{\"type\":\"ignore-previous-rules\"}}"
        }
      }
    }
    rulesJson += "]"
    let ruleId = "flm_ssrf_\(sessionId)_\(allowedLoopbackAuthority ?? "offline")"
    WKContentRuleListStore.default().compileContentRuleList(
      forIdentifier: ruleId,
      encodedContentRuleList: rulesJson
    ) { [weak self] ruleList, err in
      if let err = err {
        NSLog("[HeadlessWebViewBridge] WKContentRuleList compile error: %@", err.localizedDescription)
      }
      if let ruleList = ruleList {
        self?.webView.configuration.userContentController.add(ruleList)
      }
      proceed()
    }
  }

  func loadHtml(
    html: String,
    urlHint: String?,
    workspaceRoot: String?,
    allowExternalNavigation: Bool,
    completion: @escaping (Data) -> Void
  ) {
    self.allowExternalNavigation = allowExternalNavigation
    self.allowedLoopbackAuthority = nil
    self.currentUrlHint = urlHint
    if let root = workspaceRoot, !root.isEmpty {
      let rootUrl = URL(fileURLWithPath: root, isDirectory: true)
        .standardizedFileURL.resolvingSymlinksInPath()
      self.allowedWorkspaceRootPath = rootUrl.path
    } else {
      self.allowedWorkspaceRootPath = nil
    }

    var baseUrl: URL? = URL(string: "about:blank")
    if let hint = urlHint, let parsed = URL(string: hint),
      let scheme = parsed.scheme?.lowercased(),
      scheme == "http" || scheme == "https"
    {
      if let host = parsed.host?.lowercased(), Self.isLoopbackHost(host) {
        let port = parsed.port ?? (scheme == "https" ? 443 : 80)
        self.allowedLoopbackAuthority = "\(Self.normalizeLoopbackHost(host)):\(port)"
        baseUrl = parsed
      } else if allowExternalNavigation {
        baseUrl = parsed
      }
    }

    finishNavigation { [weak self] result in
      guard let self = self else {
        completion(HeadlessWebViewBridge.encodeError("session deallocated"))
        return
      }
      switch result {
      case .success:
        self.inspectSnapshot(completion: completion)
      case .failure(let err):
        completion(HeadlessWebViewBridge.encodeError("macOS WKWebView load_html failed: \(err.localizedDescription)"))
      }
    }
    applySubresourcePolicy { [weak self] in
      self?.webView.loadHTMLString(html, baseURL: baseUrl)
    }
  }

  func navigate(request: NativeMacWebViewRequestPayload, completion: @escaping (Data) -> Void) {
    self.allowExternalNavigation = request.allowExternalNavigation
    self.allowedLoopbackAuthority = nil
    self.allowedWorkspaceRootPath = nil

    if let filePath = request.filePath, !filePath.isEmpty {
      let fileUrl = URL(fileURLWithPath: filePath).standardizedFileURL.resolvingSymlinksInPath()
      let rootPath = request.workspaceRoot ?? fileUrl.deletingLastPathComponent().path
      let rootUrl = URL(fileURLWithPath: rootPath, isDirectory: true)
        .standardizedFileURL.resolvingSymlinksInPath()
      guard Self.isPath(fileUrl.path, containedIn: rootUrl.path) else {
        completion(
          HeadlessWebViewBridge.encodeError(
            "PermissionDenied: file target escapes workspace root"
          )
        )
        return
      }
      self.allowedWorkspaceRootPath = rootUrl.path
      self.currentUrlHint = request.url ?? fileUrl.lastPathComponent
      finishNavigation { [weak self] result in
        guard let self = self else {
          completion(HeadlessWebViewBridge.encodeError("session deallocated"))
          return
        }
        switch result {
        case .success:
          self.inspectSnapshot(completion: completion)
        case .failure(let err):
          completion(
            HeadlessWebViewBridge.encodeError(
              "macOS WKWebView file load failed: \(err.localizedDescription)"
            )
          )
        }
      }
      applySubresourcePolicy { [weak self] in
        self?.webView.loadFileURL(fileUrl, allowingReadAccessTo: rootUrl)
      }
      return
    }

    guard let rawUrl = request.url, let targetUrl = URL(string: rawUrl),
      let scheme = targetUrl.scheme?.lowercased(),
      scheme == "http" || scheme == "https"
    else {
      completion(HeadlessWebViewBridge.encodeError("invalid navigate target URL"))
      return
    }
    self.currentUrlHint = rawUrl
    if let host = targetUrl.host?.lowercased(), Self.isLoopbackHost(host) {
      let port = targetUrl.port ?? (scheme == "https" ? 443 : 80)
      self.allowedLoopbackAuthority = "\(Self.normalizeLoopbackHost(host)):\(port)"
    }

    finishNavigation { [weak self] result in
      guard let self = self else {
        completion(HeadlessWebViewBridge.encodeError("session deallocated"))
        return
      }
      switch result {
      case .success:
        self.inspectSnapshot(completion: completion)
      case .failure(let err):
        completion(
          HeadlessWebViewBridge.encodeError(
            "macOS WKWebView navigation failed: \(err.localizedDescription)"
          )
        )
      }
    }
    var urlRequest = URLRequest(url: targetUrl)
    urlRequest.cachePolicy = .reloadIgnoringLocalCacheData
    urlRequest.timeoutInterval = 10.0
    applySubresourcePolicy { [weak self] in
      _ = self?.webView.load(urlRequest)
    }
  }

  func inspectSnapshot(completion: @escaping (Data) -> Void) {
    let hint = currentUrlHint ?? webView.url?.absoluteString ?? ""
    runSnapshotAction(
      script: HeadlessWebViewScripts.snapshotActionScript,
      arguments: ["urlHint": hint],
      actionName: "snapshot",
      completion: completion
    )
  }

  func click(selector: String?, x: Double?, y: Double?, completion: @escaping (Data) -> Void) {
    let args: [String: Any] = [
      "selector": selector ?? NSNull(),
      "x": x ?? NSNull(),
      "y": y ?? NSNull(),
      "urlHint": currentUrlHint ?? webView.url?.absoluteString ?? "",
    ]
    let wasUrl = webView.url?.absoluteString
    webView.callAsyncJavaScript(
      HeadlessWebViewScripts.clickActionScript,
      arguments: args,
      in: nil,
      in: .page
    ) { [weak self] result in
      guard let self = self else {
        completion(HeadlessWebViewBridge.encodeError("session deallocated"))
        return
      }
      if self.webView.isLoading || (self.webView.url?.absoluteString != wasUrl && self.webView.isLoading) {
        self.finishNavigation { _ in
          self.inspectSnapshot(completion: completion)
        }
        return
      }
      switch result {
      case .success(let value):
        completion(Self.jsonStringOrError(value, fallbackAction: "click"))
      case .failure(let err):
        completion(HeadlessWebViewBridge.encodeError("click failed: \(err.localizedDescription)"))
      }
    }
  }

  func input(selector: String, value: String, completion: @escaping (Data) -> Void) {
    runSnapshotAction(
      script: HeadlessWebViewScripts.inputActionScript,
      arguments: [
        "selector": selector,
        "value": value,
        "urlHint": currentUrlHint ?? webView.url?.absoluteString ?? "",
      ],
      actionName: "input",
      completion: completion
    )
  }

  func select(selector: String, value: String, completion: @escaping (Data) -> Void) {
    runSnapshotAction(
      script: HeadlessWebViewScripts.selectActionScript,
      arguments: [
        "selector": selector,
        "value": value,
        "urlHint": currentUrlHint ?? webView.url?.absoluteString ?? "",
      ],
      actionName: "select",
      completion: completion
    )
  }

  func scroll(selector: String?, deltaX: Double, deltaY: Double, completion: @escaping (Data) -> Void) {
    runSnapshotAction(
      script: HeadlessWebViewScripts.scrollActionScript,
      arguments: [
        "selector": selector ?? NSNull(),
        "deltaX": deltaX,
        "deltaY": deltaY,
        "urlHint": currentUrlHint ?? webView.url?.absoluteString ?? "",
      ],
      actionName: "scroll",
      completion: completion
    )
  }

  func pressKey(key: String, selector: String?, completion: @escaping (Data) -> Void) {
    runSnapshotAction(
      script: HeadlessWebViewScripts.pressKeyActionScript,
      arguments: [
        "key": key,
        "selector": selector ?? NSNull(),
        "urlHint": currentUrlHint ?? webView.url?.absoluteString ?? "",
      ],
      actionName: "press_key",
      completion: completion
    )
  }

  func hover(selector: String, completion: @escaping (Data) -> Void) {
    runSnapshotAction(
      script: HeadlessWebViewScripts.hoverActionScript,
      arguments: [
        "selector": selector,
        "urlHint": currentUrlHint ?? webView.url?.absoluteString ?? "",
      ],
      actionName: "hover",
      completion: completion
    )
  }

  func evaluateJs(script: String, completion: @escaping (Data) -> Void) {
    runSnapshotAction(
      script: HeadlessWebViewScripts.evaluateActionScript,
      arguments: [
        "script": script,
        "urlHint": currentUrlHint ?? webView.url?.absoluteString ?? "",
      ],
      actionName: "evaluate_js",
      completion: completion
    )
  }

  func captureScreenshot(completion: @escaping (Data) -> Void) {
    let config = WKSnapshotConfiguration()
    config.rect = CGRect(origin: .zero, size: webView.bounds.size)
    webView.takeSnapshot(with: config) { image, error in
      if let error = error {
        completion(
          HeadlessWebViewBridge.encodeError(
            "macOS WKWebView takeSnapshot failed: \(error.localizedDescription)"
          )
        )
        return
      }
      guard
        let image = image,
        let tiff = image.tiffRepresentation,
        let rep = NSBitmapImageRep(data: tiff),
        let pngData = rep.representation(using: .png, properties: [:])
      else {
        completion(HeadlessWebViewBridge.encodeError("macOS WKWebView takeSnapshot returned empty image"))
        return
      }
      let dataUrl = "data:image/png;base64,\(pngData.base64EncodedString())"
      completion(
        HeadlessWebViewBridge.encodeDict([
          "ok": true,
          "screenshot_data_url": dataUrl,
        ])
      )
    }
  }

  private func runSnapshotAction(
    script: String,
    arguments: [String: Any],
    actionName: String,
    completion: @escaping (Data) -> Void
  ) {
    webView.callAsyncJavaScript(script, arguments: arguments, in: nil, in: .page) { result in
      switch result {
      case .success(let value):
        completion(Self.jsonStringOrError(value, fallbackAction: actionName))
      case .failure(let err):
        completion(
          HeadlessWebViewBridge.encodeError("\(actionName) failed: \(err.localizedDescription)")
        )
      }
    }
  }

  private static func jsonStringOrError(_ value: Any?, fallbackAction: String) -> Data {
    if let jsonStr = value as? String, let data = jsonStr.data(using: .utf8) {
      return data
    }
    return HeadlessWebViewBridge.encodeError(
      "native WebView action '\(fallbackAction)' returned unexpected JS payload"
    )
  }

  private func finishNavigation(completion: @escaping (Result<Void, Error>) -> Void) {
    if let previous = pendingNavCompletion {
      pendingNavCompletion = nil
      previous(.failure(MacBridgeError("navigation superseded by a newer request")))
    }
    pendingNavCompletion = completion
  }

  // MARK: - WKNavigationDelegate

  func webView(
    _ webView: WKWebView,
    decidePolicyFor navigationAction: WKNavigationAction,
    decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
  ) {
    guard let url = navigationAction.request.url else {
      decisionHandler(.cancel)
      return
    }
    let scheme = url.scheme?.lowercased() ?? ""
    if scheme == "about" {
      decisionHandler(.allow)
      return
    }
    if scheme == "file" {
      guard let rootPath = allowedWorkspaceRootPath else {
        decisionHandler(.cancel)
        return
      }
      let targetPath = url.standardizedFileURL.resolvingSymlinksInPath().path
      decisionHandler(Self.isPath(targetPath, containedIn: rootPath) ? .allow : .cancel)
      return
    }
    if scheme == "http" || scheme == "https" {
      if allowExternalNavigation {
        decisionHandler(.allow)
        return
      }
      if let host = url.host?.lowercased(), Self.isLoopbackHost(host),
        let allowedAuth = allowedLoopbackAuthority
      {
        let port = url.port ?? (scheme == "https" ? 443 : 80)
        let candidate = "\(Self.normalizeLoopbackHost(host)):\(port)"
        decisionHandler(candidate == allowedAuth ? .allow : .cancel)
        return
      }
      decisionHandler(.cancel)
      return
    }
    decisionHandler(.cancel)
  }

  func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
    guard let completion = pendingNavCompletion else { return }
    pendingNavCompletion = nil
    DispatchQueue.main.asyncAfter(deadline: .now() + 0.02) {
      completion(.success(()))
    }
  }

  func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
    guard let completion = pendingNavCompletion else { return }
    pendingNavCompletion = nil
    completion(.failure(error))
  }

  func webView(
    _ webView: WKWebView,
    didFailProvisionalNavigation navigation: WKNavigation!,
    withError error: Error
  ) {
    guard let completion = pendingNavCompletion else { return }
    pendingNavCompletion = nil
    completion(.failure(error))
  }

  func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
    if let completion = pendingNavCompletion {
      pendingNavCompletion = nil
      completion(.failure(MacBridgeError("WKWebView WebContent process terminated")))
    }
  }

  // MARK: - WKUIDelegate

  func webView(
    _ webView: WKWebView,
    createWebViewWith configuration: WKWebViewConfiguration,
    for navigationAction: WKNavigationAction,
    windowFeatures: WKWindowFeatures
  ) -> WKWebView? {
    nil
  }

  func webView(
    _ webView: WKWebView,
    runJavaScriptAlertPanelWithMessage message: String,
    initiatedByFrame frame: WKFrameInfo,
    completionHandler: @escaping () -> Void
  ) {
    completionHandler()
  }

  func webView(
    _ webView: WKWebView,
    runJavaScriptConfirmPanelWithMessage message: String,
    initiatedByFrame frame: WKFrameInfo,
    completionHandler: @escaping (Bool) -> Void
  ) {
    completionHandler(false)
  }

  func webView(
    _ webView: WKWebView,
    runJavaScriptTextInputPanelWithPrompt prompt: String,
    defaultText: String?,
    initiatedByFrame frame: WKFrameInfo,
    completionHandler: @escaping (String?) -> Void
  ) {
    completionHandler(defaultText)
  }

  // MARK: - Path & Loopback Helpers

  private static func isPath(_ candidate: String, containedIn root: String) -> Bool {
    let trimmedRoot = root.hasSuffix("/") ? String(root.dropLast()) : root
    if candidate == trimmedRoot { return true }
    return candidate.hasPrefix(trimmedRoot + "/")
  }

  private static func isLoopbackHost(_ lowerHost: String) -> Bool {
    lowerHost == "127.0.0.1" || lowerHost == "localhost" || lowerHost == "::1" || lowerHost == "[::1]"
  }

  private static func normalizeLoopbackHost(_ lowerHost: String) -> String {
    if lowerHost == "localhost" { return "127.0.0.1" }
    if lowerHost == "[::1]" { return "::1" }
    return lowerHost
  }
}

private struct MacBridgeError: LocalizedError {
  let message: String
  init(_ message: String) { self.message = message }
  var errorDescription: String? { message }
}

private let flmMacNativeWebViewInvoke: FlmNativeWebViewInvokeFn = { reqPtr, reqLen, outPtr, outLen in
  guard let outPtr = outPtr, let outLen = outLen else {
    return -1
  }
  let requestData: Data
  if let reqPtr = reqPtr, reqLen > 0 {
    requestData = Data(bytes: reqPtr, count: reqLen)
  } else {
    requestData = Data()
  }
  let responseData = HeadlessWebViewBridge.shared.dispatchSync(requestData: requestData)
  let count = responseData.count
  guard count > 0 else {
    outPtr.pointee = nil
    outLen.pointee = 0
    return 0
  }
  let buf = UnsafeMutablePointer<UInt8>.allocate(capacity: count)
  responseData.copyBytes(to: buf, count: count)
  outPtr.pointee = buf
  outLen.pointee = count
  return 0
}

private let flmMacNativeWebViewFree: FlmNativeWebViewFreeFn = { ptr, _ in
  ptr?.deallocate()
}
