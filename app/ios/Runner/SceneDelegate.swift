import Flutter
import UIKit

class SceneDelegate: FlutterSceneDelegate {
  override func scene(
    _ scene: UIScene,
    willConnectTo session: UISceneSession,
    options connectionOptions: UIScene.ConnectionOptions
  ) {
    super.scene(scene, willConnectTo: session, options: connectionOptions)
    DispatchQueue.main.async { [weak self] in
      FoldablePosturePlugin.shared.attach(to: self?.window?.rootViewController?.view)
    }
    guard let appDelegate = UIApplication.shared.delegate as? AppDelegate else {
      return
    }
    for urlContext in connectionOptions.urlContexts {
      appDelegate.forwardInboundDeepLink(urlContext.url)
    }
  }

  override func windowScene(
    _ windowScene: UIWindowScene,
    didUpdate previousCoordinateSpace: UICoordinateSpace,
    interfaceOrientation previousInterfaceOrientation: UIInterfaceOrientation,
    traitCollection previousTraitCollection: UITraitCollection
  ) {
    // FlutterSceneDelegate adopts UIWindowSceneDelegate without implementing this @optional
    // selector at runtime; calling super unconditionally throws NSInvalidArgumentException.
    if FlutterSceneDelegate.instancesRespond(
      to: #selector(
        UIWindowSceneDelegate.windowScene(
          _:
          didUpdate:
          interfaceOrientation:
          traitCollection:
        )
      )
    ) {
      super.windowScene(
        windowScene,
        didUpdate: previousCoordinateSpace,
        interfaceOrientation: previousInterfaceOrientation,
        traitCollection: previousTraitCollection
      )
    }
    FoldablePosturePlugin.shared.attach(to: window?.rootViewController?.view)
    FoldablePosturePlugin.shared.refreshReservedRegions()
  }

  override func scene(
    _ scene: UIScene,
    openURLContexts URLContexts: Set<UIOpenURLContext>
  ) {
    // FlutterSceneDelegate forwards URLContexts to AppDelegate.application(_:open:options:),
    // which invokes forwardInboundDeepLink(_:) exactly once.
    super.scene(scene, openURLContexts: URLContexts)
  }

  override func sceneDidEnterBackground(_ scene: UIScene) {
    super.sceneDidEnterBackground(scene)
    (UIApplication.shared.delegate as? AppDelegate)?.handleSceneDidEnterBackground(
      UIApplication.shared
    )
  }

  override func sceneWillEnterForeground(_ scene: UIScene) {
    super.sceneWillEnterForeground(scene)
    (UIApplication.shared.delegate as? AppDelegate)?.handleSceneWillEnterForeground(
      UIApplication.shared
    )
  }
}
