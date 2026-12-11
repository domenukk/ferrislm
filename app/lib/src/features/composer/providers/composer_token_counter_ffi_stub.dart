/// Returns `false` on Web/non-IO targets where BPE tokenization runs via `flm_web_bg.wasm`.
bool get isNativeTokenCounterReady => false;

/// Web/non-IO stub for `flm_ffi_count_tokens` native C-ABI lookup (`L150.D.1`).
int? tryCountTokensViaNativeFfi(String text) {
  return null;
}
