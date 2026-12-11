package dev.flutter.plugins.integration_test

import io.flutter.embedding.engine.plugins.FlutterPlugin

/**
 * Release-only no-op shim for `integration_test` so `GeneratedPluginRegistrant`
 * compiles cleanly in release builds when `flutter-plugin-loader` excludes dev_dependencies.
 */
class IntegrationTestPlugin : FlutterPlugin {
    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) = Unit

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) = Unit
}
