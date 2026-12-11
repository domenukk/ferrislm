import Cocoa
import Darwin
import FlutterMacOS

/// Folder picker + security-scoped bookmark store for the workspace browser.
///
/// Wire contract mirrors `app/lib/src/core/platform/storage_access_bridge.dart`.
/// Picked folders are returned as `native_fs` roots (a plain path the Rust
/// sandbox can walk) and their security scope is re-acquired from persisted
/// app-scoped bookmarks at every launch. Falls back cleanly from
/// `.withSecurityScope` to standard bookmarks in non-sandboxed (`flutter run -d macos`
/// / Developer ID CLI) builds where `.withSecurityScope` throws.
final class StorageAccessPlugin: NSObject, FlutterPlugin {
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

  private var pickerOpen = false
  /// Granted folder URLs currently held open, keyed by filesystem path.
  private var scopedUrls: [String: URL] = [:]
  /// Subset of `scopedUrls` keys holding an active sandbox security scope.
  private var securityScopedPaths: Set<String> = []

  static func register(with registrar: FlutterPluginRegistrar) {
    let channel = FlutterMethodChannel(name: channelName, binaryMessenger: registrar.messenger)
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
    guard !pickerOpen else {
      result(flutterError(.invalidArgument, "a folder picker is already open"))
      return
    }
    guard let window = NSApplication.shared.keyWindow ?? NSApplication.shared.windows.first else {
      result(flutterError(.activityUnavailable, "no window available to present the folder picker"))
      return
    }
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.allowsMultipleSelection = false
    panel.canCreateDirectories = true
    pickerOpen = true
    panel.beginSheetModal(for: window) { [weak self] response in
      guard let self = self else { return }
      self.pickerOpen = false
      guard response == .OK, let url = panel.url else {
        result(nil)
        return
      }
      self.grantAndPersist(url, result)
    }
  }

  private func createBookmarkData(for url: URL) throws -> (data: Data, securityScoped: Bool) {
    do {
      let scoped = try url.bookmarkData(
        options: [.withSecurityScope],
        includingResourceValuesForKeys: nil,
        relativeTo: nil
      )
      return (scoped, true)
    } catch {
      let plain = try url.bookmarkData(
        options: [],
        includingResourceValuesForKeys: nil,
        relativeTo: nil
      )
      return (plain, false)
    }
  }

  private func resolveBookmarkData(_ data: Data) throws -> (url: URL, stale: Bool, securityScoped: Bool) {
    var stale = false
    do {
      let scopedUrl = try URL(
        resolvingBookmarkData: data,
        options: [.withSecurityScope],
        relativeTo: nil,
        bookmarkDataIsStale: &stale
      )
      return (scopedUrl, stale, true)
    } catch {
      stale = false
      let plainUrl = try URL(
        resolvingBookmarkData: data,
        options: [],
        relativeTo: nil,
        bookmarkDataIsStale: &stale
      )
      return (plainUrl, stale, false)
    }
  }

  static func canonicalUrl(for url: URL) -> URL {
    if let resolved = realpath(url.path, nil) {
      defer { free(resolved) }
      return URL(fileURLWithPath: String(cString: resolved), isDirectory: url.hasDirectoryPath)
    }
    return url.standardizedFileURL
  }

  func grantAndPersist(_ url: URL, _ result: @escaping FlutterResult) {
    let canonicalUrl = Self.canonicalUrl(for: url)
    do {
      let created = try createBookmarkData(for: canonicalUrl)
      if created.securityScoped {
        guard canonicalUrl.startAccessingSecurityScopedResource() else {
          result(flutterError(.permissionDenied, "could not open security scope for \(canonicalUrl.path)"))
          return
        }
        securityScopedPaths.insert(canonicalUrl.path)
      } else {
        guard FileManager.default.isReadableFile(atPath: canonicalUrl.path) else {
          result(flutterError(.permissionDenied, "directory is not readable: \(canonicalUrl.path)"))
          return
        }
      }
      var store = persistedBookmarks()
      store[canonicalUrl.path] = created.data
      UserDefaults.standard.set(store, forKey: Self.bookmarksDefaultsKey)
      scopedUrls[canonicalUrl.path] = canonicalUrl
      result([
        "access": Self.accessNativeFs,
        "pathOrUri": canonicalUrl.path,
        "displayName": canonicalUrl.lastPathComponent,
        "writable": FileManager.default.isWritableFile(atPath: canonicalUrl.path),
      ])
    } catch {
      result(flutterError(.io, "bookmark creation failed: \(error.localizedDescription)"))
    }
  }

  // MARK: - Bookmarks

  private func persistedBookmarks() -> [String: Data] {
    UserDefaults.standard.dictionary(forKey: Self.bookmarksDefaultsKey) as? [String: Data] ?? [:]
  }

  func restorePersistedBookmarks() {
    var store = persistedBookmarks()
    for (path, data) in store {
      do {
        let resolved = try resolveBookmarkData(data)
        if resolved.stale {
          store.removeValue(forKey: path)
          continue
        }
        if resolved.securityScoped {
          guard resolved.url.startAccessingSecurityScopedResource() else {
            store.removeValue(forKey: path)
            continue
          }
          securityScopedPaths.insert(path)
        } else if !FileManager.default.isReadableFile(atPath: resolved.url.path) {
          store.removeValue(forKey: path)
          continue
        }
        scopedUrls[path] = resolved.url
      } catch {
        NSLog("[StorageAccessPlugin] Removing unresolvable macOS bookmark for %@: %@", path, error.localizedDescription)
        store.removeValue(forKey: path)
      }
    }
    UserDefaults.standard.set(store, forKey: Self.bookmarksDefaultsKey)
  }

  private func releaseScope(_ call: FlutterMethodCall, _ result: @escaping FlutterResult) {
    guard let args = call.arguments as? [String: Any], let rawPath = args["uri"] as? String else {
      result(flutterError(.invalidArgument, "missing string argument 'uri'"))
      return
    }
    let canonicalPath = Self.canonicalUrl(for: URL(fileURLWithPath: rawPath)).path
    var store = persistedBookmarks()
    let key: String
    if store.removeValue(forKey: canonicalPath) != nil {
      key = canonicalPath
    } else if store.removeValue(forKey: rawPath) != nil {
      key = rawPath
    } else {
      result(flutterError(.notFound, "no persisted bookmark for \(rawPath)"))
      return
    }
    UserDefaults.standard.set(store, forKey: Self.bookmarksDefaultsKey)
    if let url = scopedUrls.removeValue(forKey: key), securityScopedPaths.remove(key) != nil {
      url.stopAccessingSecurityScopedResource()
    }
    result(nil)
  }

  private func flutterError(_ code: ErrorCode, _ message: String) -> FlutterError {
    FlutterError(code: code.rawValue, message: message, details: nil)
  }
}
