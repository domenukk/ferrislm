import Flutter
import UIKit
import UniformTypeIdentifiers

/// Folder picker + security-scoped bookmark store for the workspace browser.
///
/// Wire contract mirrors `app/lib/src/core/platform/storage_access_bridge.dart`.
/// Picked folders are returned as `native_fs` roots (a plain path the Rust
/// sandbox can walk) and their security scope is re-acquired from persisted
/// bookmarks at every launch so the path stays readable across restarts.
/// Android document-tree methods are answered with a typed `unsupported` error.
final class StorageAccessPlugin: NSObject, FlutterPlugin, UIDocumentPickerDelegate {
  private static let channelName = "com.ferrislm.app/storage_access"
  private static let bookmarksDefaultsKey = "ai.ferrislm.storage_access.bookmarks"
  private static let accessNativeFs = "native_fs"

  private enum Method: String {
    case capabilities, pickFolder, persistedTreeUris, externalFilesDirs, releaseTree
    case treeList, treeRead, treeWrite, treeDelete, treeMkdir
  }

  private enum ErrorCode: String {
    case permissionDenied = "permission_denied"
    case notFound = "not_found"
    case io
    case invalidArgument = "invalid_argument"
    case unsupported
    case activityUnavailable = "activity_unavailable"
  }

  private var pendingPick: FlutterResult?
  /// Security-scoped URLs currently held open, keyed by filesystem path.
  private var scopedUrls: [String: URL] = [:]

  static func register(with registrar: FlutterPluginRegistrar) {
    let channel = FlutterMethodChannel(name: channelName, binaryMessenger: registrar.messenger())
    let instance = StorageAccessPlugin()
    instance.restorePersistedBookmarks()
    registrar.addMethodCallDelegate(instance, channel: channel)
  }

  func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    guard let method = Method(rawValue: call.method) else {
      result(FlutterMethodNotImplemented)
      return
    }
    switch method {
    case .capabilities:
      result([
        "canPickFolder": true,
        "supportsDocumentTrees": false,
        "supportsExternalFilesDirs": false,
      ])
    case .pickFolder:
      presentFolderPicker(result)
    case .persistedTreeUris:
      result(currentPersistedEntries())
    case .externalFilesDirs:
      result([[String: Any]]())
    case .releaseTree:
      releaseScope(call, result)
    case .treeList, .treeRead, .treeWrite, .treeDelete, .treeMkdir:
      result(flutterError(.unsupported, "\(call.method) requires Android document trees"))
    }
  }

  private func currentPersistedEntries() -> [[String: Any]] {
    scopedUrls.keys.sorted().compactMap { path in
      guard let url = scopedUrls[path] else { return nil }
      return [
        "access": Self.accessNativeFs,
        "pathOrUri": url.path,
        "uri": url.path,
        "displayName": url.lastPathComponent,
        "writable": FileManager.default.isWritableFile(atPath: url.path),
      ]
    }
  }

  // MARK: - Picker

  private func presentFolderPicker(_ result: @escaping FlutterResult) {
    guard pendingPick == nil else {
      result(flutterError(.invalidArgument, "a folder picker is already open"))
      return
    }
    guard let presenter = Self.topViewController() else {
      result(flutterError(.activityUnavailable, "no view controller available to present the picker"))
      return
    }
    guard #available(iOS 14.0, *) else {
      result(flutterError(.unsupported, "folder picking requires iOS 14 or newer"))
      return
    }
    let picker = UIDocumentPickerViewController(forOpeningContentTypes: [UTType.folder])
    picker.allowsMultipleSelection = false
    picker.delegate = self
    pendingPick = result
    presenter.present(picker, animated: true)
  }

  func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
    guard let result = pendingPick else { return }
    pendingPick = nil
    guard let url = urls.first else {
      result(nil)
      return
    }
    guard url.startAccessingSecurityScopedResource() else {
      result(flutterError(.permissionDenied, "could not open security scope for \(url.path)"))
      return
    }
    do {
      let bookmark = try url.bookmarkData(options: [], includingResourceValuesForKeys: nil, relativeTo: nil)
      var store = persistedBookmarks()
      store[url.path] = bookmark
      UserDefaults.standard.set(store, forKey: Self.bookmarksDefaultsKey)
      scopedUrls[url.path] = url
      result([
        "access": Self.accessNativeFs,
        "pathOrUri": url.path,
        "displayName": url.lastPathComponent,
        "writable": FileManager.default.isWritableFile(atPath: url.path),
      ])
    } catch {
      url.stopAccessingSecurityScopedResource()
      result(flutterError(.io, "bookmark creation failed: \(error.localizedDescription)"))
    }
  }

  func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
    guard let result = pendingPick else { return }
    pendingPick = nil
    result(nil)
  }

  // MARK: - Bookmarks

  private func persistedBookmarks() -> [String: Data] {
    UserDefaults.standard.dictionary(forKey: Self.bookmarksDefaultsKey) as? [String: Data] ?? [:]
  }

  private func restorePersistedBookmarks() {
    var store = persistedBookmarks()
    for (path, data) in store {
      var stale = false
      do {
        let url = try URL(
          resolvingBookmarkData: data,
          options: [],
          relativeTo: nil,
          bookmarkDataIsStale: &stale
        )
        guard !stale, url.startAccessingSecurityScopedResource() else {
          store.removeValue(forKey: path)
          continue
        }
        scopedUrls[path] = url
      } catch {
        NSLog("[StorageAccessPlugin] Removing unresolvable bookmark for %@: %@", path, error.localizedDescription)
        store.removeValue(forKey: path)
      }
    }
    UserDefaults.standard.set(store, forKey: Self.bookmarksDefaultsKey)
  }

  private func releaseScope(_ call: FlutterMethodCall, _ result: @escaping FlutterResult) {
    guard let args = call.arguments as? [String: Any], let path = args["uri"] as? String else {
      result(flutterError(.invalidArgument, "missing string argument 'uri'"))
      return
    }
    var store = persistedBookmarks()
    guard store.removeValue(forKey: path) != nil else {
      result(flutterError(.notFound, "no persisted bookmark for \(path)"))
      return
    }
    UserDefaults.standard.set(store, forKey: Self.bookmarksDefaultsKey)
    scopedUrls.removeValue(forKey: path)?.stopAccessingSecurityScopedResource()
    result(nil)
  }

  // MARK: - Helpers

  private func flutterError(_ code: ErrorCode, _ message: String) -> FlutterError {
    FlutterError(code: code.rawValue, message: message, details: nil)
  }

  private static func topViewController() -> UIViewController? {
    let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
    let keyWindow = scenes.flatMap { $0.windows }.first { $0.isKeyWindow }
    var top = keyWindow?.rootViewController
    while let presented = top?.presentedViewController {
      top = presented
    }
    return top
  }
}
