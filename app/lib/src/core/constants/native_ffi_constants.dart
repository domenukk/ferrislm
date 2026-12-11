abstract final class NativeFfiConstants {
  static const String libFlmFfiSo = 'libflm_ffi.so';
  static const String libFlmFfiDylib = 'libflm_ffi.dylib';
  static const String flmFfiDll = 'flm_ffi.dll';
  static const String libFlmMarkdownSo = 'libflm_markdown.so';
  static const String libFlmMarkdownDylib = 'libflm_markdown.dylib';
  static const String flmMarkdownDll = 'flm_markdown.dll';
  static const String macFrameworkBinary = 'flm_ffi.framework/flm_ffi';
  static const String frameworksDir = 'Frameworks';

  static const String envLibFlmFfiPath = 'LIBFLM_FFI_PATH';
  static const String envCargoTargetDir = 'CARGO_TARGET_DIR';

  static const String windowsMsvcrtDll = 'msvcrt.dll';
  static const String mallocSymbol = 'malloc';
  static const String freeSymbol = 'free';

  static const String symbolSshVaultDispatch = 'flm_ffi_ssh_vault_dispatch';
  static const String symbolLastSshVaultPtr = 'flm_ffi_last_ssh_vault_ptr';
  static const String symbolProbeHardware = 'flm_ffi_probe_hardware';
  static const String symbolLastHardwareProbePtr =
      'flm_ffi_last_hardware_probe_ptr';
  static const String symbolDispatchKeyAction = 'flm_ffi_dispatch_key_action';
  static const String symbolLastKeyActionPtr = 'flm_ffi_last_key_action_ptr';
  static const String symbolSlashDispatch = 'flm_ffi_slash_dispatch';
  static const String symbolBenchmarkDispatch = 'flm_ffi_benchmark_dispatch';
  static const String symbolCatalogueDispatch = 'flm_ffi_catalogue_dispatch';
  static const String symbolConversationDispatch =
      'flm_ffi_conversation_dispatch';
  static const String symbolTurnControlDispatch =
      'flm_ffi_turn_control_dispatch';
  static const String symbolDiagnosticsDispatch =
      'flm_ffi_diagnostics_dispatch';
  static const String symbolDeviceBridgeDispatch =
      'flm_ffi_device_bridge_dispatch';
  static const String symbolPersonalAssistantDispatch =
      'flm_ffi_personal_assistant_dispatch';
  static const String symbolWorkspaceInspectDispatch =
      'flm_ffi_workspace_inspect_dispatch';
  static const String symbolStateBundleDispatch =
      'flm_ffi_state_bundle_dispatch';
  static const String symbolExportStateBundleBytes =
      'flm_ffi_export_state_bundle_bytes';
  static const String symbolLastStateBundleBytesPtr =
      'flm_ffi_last_state_bundle_bytes_ptr';
  static const String symbolImportStateBundleBytes =
      'flm_ffi_import_state_bundle_bytes';
  static const String symbolStorageDispatch = 'flm_ffi_storage_dispatch';
  static const String symbolTrainingDispatch = 'flm_ffi_training_dispatch';
  static const String symbolEmbeddedServerDispatch =
      'flm_ffi_embedded_server_dispatch';
  static const String symbolLastDomainRpcPtr = 'flm_ffi_last_domain_rpc_ptr';
  static const String symbolCountTokens = 'flm_ffi_count_tokens';
  static const String symbolCleanSpeech = 'flm_ffi_clean_text_for_speech';
  static const String symbolLastCleanedSpeechPtr =
      'flm_ffi_last_cleaned_speech_ptr';
  static const String symbolVadReset = 'flm_ffi_vad_reset';
  static const String symbolVadProcessPcm16 = 'flm_ffi_vad_process_pcm16';
  static const String symbolLastVadMetricsPtr = 'flm_ffi_last_vad_metrics_ptr';
  static const String symbolParseDeeplink = 'flm_ffi_parse_deeplink';
  static const String symbolLastDeeplinkPtr = 'flm_ffi_last_deeplink_ptr';
  static const String symbolLastMarkdownJsonPtr =
      'flm_ffi_last_markdown_json_ptr';
  static const String symbolParseMarkdownAst = 'flm_ffi_parse_markdown_ast';
  static const String symbolParseMarkdownStreamingAst =
      'flm_ffi_parse_markdown_streaming_ast';
  static const String symbolParseMarkdownStreamingDelta =
      'flm_ffi_parse_markdown_streaming_delta';
  static const String symbolDisposeMarkdownStream =
      'flm_ffi_dispose_markdown_stream';
  static const String symbolHighlightSourceFile =
      'flm_ffi_highlight_source_file';
  static const String symbolExtractReaderMarkdown =
      'flm_ffi_extract_reader_markdown';
  static const String symbolParseLatexAst = 'flm_ffi_parse_latex_ast';
  static const String symbolExpandInlineMath = 'flm_ffi_expand_inline_math';
  static const String symbolClassifyAsciiArt = 'flm_ffi_classify_ascii_art';

  static const String profileRelease = 'release';
  static const String profileDebug = 'debug';
  static const String buildNativeDir = 'build/native';
  static const String appBuildNativeDir = 'app/build/native';

  static const int maxAncestorSearchDepth = 10;

  static const String errEmptySshVaultResponse =
      'Empty response from flm_ffi_ssh_vault_dispatch';
  static const String errSshVaultNotBound =
      'flm_ffi_ssh_vault_dispatch symbol is not bound';
}
