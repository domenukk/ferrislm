import Flutter
import UIKit
import UniformTypeIdentifiers

/// First-party iOS `FlutterMethodChannel` handlers replacing `url_launcher` and `file_picker`.
final class PlatformPickerLauncherPlugin: NSObject, FlutterPlugin, UIDocumentPickerDelegate {
  private enum ChannelName {
    static let urlLauncher = "com.ferrislm.app/url_launcher"
    static let filePicker = "com.ferrislm.app/file_picker"
  }

  private enum MethodName {
    static let launchUrl = "launchUrl"
    static let pickFiles = "pickFiles"
    static let pickDirectory = "pickDirectory"
    static let saveFile = "saveFile"
  }

  private enum ArgKey {
    static let url = "url"
    static let nonBrowserOnly = "nonBrowserOnly"
    static let allowMultiple = "allowMultiple"
    static let withData = "withData"
    static let mimeTypes = "mimeTypes"
    static let allowedExtensions = "allowedExtensions"
    static let fileName = "fileName"
    static let bytes = "bytes"
  }

  private enum PayloadKey {
    static let name = "name"
    static let path = "path"
    static let bytes = "bytes"
  }

  private enum UriScheme {
    static let blocked: Set<String> = ["javascript", "vbscript"]
    static let browserOnly: Set<String> = ["http", "https", "data"]
  }

  private enum MimeWildcard {
    static let image = "image/*"
    static let video = "video/*"
    static let audio = "audio/*"
  }

  private enum ErrorCode {
    static let pickerBusy = "picker_busy"
    static let activityUnavailable = "activity_unavailable"
    static let ioError = "io_error"
  }

  private enum Defaults {
    static let exportFileName = "export.dat"
    static let pathSeparator = "/"
    static let safeSeparatorReplacement = "_"
  }

  private static var shared: PlatformPickerLauncherPlugin?

  private enum PickerMode {
    case files(withData: Bool)
    case directory
    case save(tempUrl: URL)
  }

  private var urlChannel: FlutterMethodChannel?
  private var pickerChannel: FlutterMethodChannel?
  private var pendingResult: FlutterResult?
  private var pendingMode: PickerMode?

  static func register(with registrar: FlutterPluginRegistrar) {
    let instance = PlatformPickerLauncherPlugin()
    let urlChannel = FlutterMethodChannel(
      name: ChannelName.urlLauncher,
      binaryMessenger: registrar.messenger()
    )
    let pickerChannel = FlutterMethodChannel(
      name: ChannelName.filePicker,
      binaryMessenger: registrar.messenger()
    )
    instance.urlChannel = urlChannel
    instance.pickerChannel = pickerChannel
    shared = instance
    urlChannel.setMethodCallHandler { call, result in
      instance.handleUrlCall(call, result: result)
    }
    pickerChannel.setMethodCallHandler { call, result in
      instance.handlePickerCall(call, result: result)
    }
  }

  private func handleUrlCall(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    guard call.method == MethodName.launchUrl else {
      result(FlutterMethodNotImplemented)
      return
    }
    let args = call.arguments as? [String: Any]
    let rawUrl = (args?[ArgKey.url] as? String)?
      .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    let nonBrowserOnly = (args?[ArgKey.nonBrowserOnly] as? Bool) ?? false
    guard !rawUrl.isEmpty, let url = URL(string: rawUrl), let scheme = url.scheme?.lowercased() else {
      result(false)
      return
    }
    if UriScheme.blocked.contains(scheme) {
      result(false)
      return
    }
    if nonBrowserOnly && UriScheme.browserOnly.contains(scheme) {
      result(false)
      return
    }
    DispatchQueue.main.async {
      UIApplication.shared.open(url, options: [:]) { launched in
        result(launched)
      }
    }
  }

  private func handlePickerCall(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    DispatchQueue.main.async {
      guard self.pendingResult == nil else {
        result(
          FlutterError(
            code: ErrorCode.pickerBusy,
            message: "A document picker is already open",
            details: nil
          )
        )
        return
      }
      guard let presenter = Self.topViewController() else {
        result(
          FlutterError(
            code: ErrorCode.activityUnavailable,
            message: "No view controller available",
            details: nil
          )
        )
        return
      }
      let args = call.arguments as? [String: Any]
      switch call.method {
      case MethodName.pickFiles:
        let allowMultiple = (args?[ArgKey.allowMultiple] as? Bool) ?? false
        let withData = (args?[ArgKey.withData] as? Bool) ?? true
        let mimeTypes = (args?[ArgKey.mimeTypes] as? [String]) ?? []
        let allowedExtensions = (args?[ArgKey.allowedExtensions] as? [String]) ?? []
        let contentTypes = Self.resolveContentTypes(
          mimeTypes: mimeTypes,
          allowedExtensions: allowedExtensions
        )
        let picker = UIDocumentPickerViewController(
          forOpeningContentTypes: contentTypes,
          asCopy: true
        )
        picker.allowsMultipleSelection = allowMultiple
        picker.delegate = self
        self.pendingResult = result
        self.pendingMode = .files(withData: withData)
        presenter.present(picker, animated: true)

      case MethodName.pickDirectory:
        let picker = UIDocumentPickerViewController(forOpeningContentTypes: [UTType.folder])
        picker.allowsMultipleSelection = false
        picker.delegate = self
        self.pendingResult = result
        self.pendingMode = .directory
        presenter.present(picker, animated: true)

      case MethodName.saveFile:
        let rawName = ((args?[ArgKey.fileName] as? String) ?? Defaults.exportFileName)
          .replacingOccurrences(
            of: Defaults.pathSeparator,
            with: Defaults.safeSeparatorReplacement
          )
        let fileName = rawName.isEmpty ? Defaults.exportFileName : rawName
        let typedBytes = args?[ArgKey.bytes] as? FlutterStandardTypedData
        let data = typedBytes?.data ?? Data()
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        do {
          try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
          let tempUrl = tempDir.appendingPathComponent(fileName)
          try data.write(to: tempUrl, options: .atomic)
          let picker = UIDocumentPickerViewController(forExporting: [tempUrl], asCopy: true)
          picker.delegate = self
          self.pendingResult = result
          self.pendingMode = .save(tempUrl: tempUrl)
          presenter.present(picker, animated: true)
        } catch {
          try? FileManager.default.removeItem(at: tempDir)
          result(
            FlutterError(
              code: ErrorCode.ioError,
              message: error.localizedDescription,
              details: nil
            )
          )
        }

      default:
        result(FlutterMethodNotImplemented)
      }
    }
  }

  func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
    guard let callback = pendingResult, let mode = pendingMode else { return }
    pendingResult = nil
    pendingMode = nil
    switch mode {
    case .files(let withData):
      var items: [[String: Any]] = []
      for url in urls {
        let scoped = url.startAccessingSecurityScopedResource()
        defer {
          if scoped { url.stopAccessingSecurityScopedResource() }
        }
        var entry: [String: Any] = [
          PayloadKey.name: url.lastPathComponent,
          PayloadKey.path: url.path,
        ]
        if withData, let data = try? Data(contentsOf: url) {
          entry[PayloadKey.bytes] = FlutterStandardTypedData(bytes: data)
        }
        items.append(entry)
      }
      callback(items)

    case .directory:
      guard let url = urls.first else {
        callback(nil)
        return
      }
      _ = url.startAccessingSecurityScopedResource()
      callback(url.path)

    case .save(let tempUrl):
      try? FileManager.default.removeItem(at: tempUrl.deletingLastPathComponent())
      callback(urls.first?.absoluteString)
    }
  }

  func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
    guard let callback = pendingResult else { return }
    if case .save(let tempUrl) = pendingMode {
      try? FileManager.default.removeItem(at: tempUrl.deletingLastPathComponent())
    }
    pendingResult = nil
    pendingMode = nil
    callback(nil)
  }

  private static func resolveContentTypes(
    mimeTypes: [String],
    allowedExtensions: [String]
  ) -> [UTType] {
    var out: [UTType] = []
    for mime in mimeTypes {
      if mime == MimeWildcard.image {
        out.append(.image)
      } else if mime == MimeWildcard.video {
        out.append(.movie)
      } else if mime == MimeWildcard.audio {
        out.append(.audio)
      } else if let ut = UTType(mimeType: mime) {
        out.append(ut)
      }
    }
    if out.isEmpty {
      for rawExt in allowedExtensions {
        let ext = rawExt.trimmingCharacters(in: CharacterSet(charactersIn: " .")).lowercased()
        if !ext.isEmpty, let ut = UTType(filenameExtension: ext) {
          out.append(ut)
        }
      }
    }
    return out.isEmpty ? [.item] : out
  }

  private static func topViewController() -> UIViewController? {
    let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
    let root = scenes.flatMap(\.windows).first(where: \.isKeyWindow)?.rootViewController
      ?? scenes.flatMap(\.windows).first?.rootViewController
    var current = root
    while let presented = current?.presentedViewController {
      current = presented
    }
    return current
  }
}
