# flm-audio

Pure-Rust neural speech synthesis and audio codec crate for `ferrisLM`, designed to run across desktop, mobile (iOS/Android), and WebAssembly (`wasm32-unknown-unknown`) without subprocesses or native C libraries.

## What's Included

- **`pocket_tts` (`PocketTtsModel`)**: Offline `24,000 Hz` `PocketTTS` (`FlowLM` + `FlowNet` + `Mimi` `SEANet`) text-to-speech engine with in-memory byte loading (`PocketTtsModel::load_from_bytes`) for mobile/Web/OPFS and directory loading (`PocketTtsModel::load_from_dir`) for native hosts.
- **`audio_resampler` (`AudioSpeechDecoder`)**: Polyphase Blackman-windowed sinc resampler (`resample_sinc_to_16khz`) and multi-codebook RVQ neural speech vocoder (`speech_vocoder.safetensors`).
- **`rvq_codec`**: `.safetensors` checkpoint loaders (`from_safetensors`, `from_safetensors_archive`, `from_safetensors_file`), RVQ token quantization/synthesis, and `<|audio_bos|>...<|audio_eos|>` discrete token formatting/parsing.
- **`tensors`**: Float tensor decoding (`F32`, `F16`, `BF16`) from `flm_safetensors::SafeTensors` archives.
- **`gpu` (`GpuSeanetDecoder`, `GpuRvqVocoder`, optional)**: Persistent-weight `gpu-compute` + `wgsl-tmpl` compute acceleration executing all `Mimi` `SEANet` passes (`ELU` + causal `conv1d` / `conv_transpose1d` + residual add + clamp) inside a single GPU submission with zero intermediate CPU readbacks.

## Feature Flags

- `default = []`: 100% GPU-free CPU SIMD execution (`wasm32-unknown-unknown` ready, zero GPU runtime dependencies).
- `gpu`: Backend-agnostic `ComputeDevice` acceleration (`GpuSeanetDecoder`, `GpuRvqVocoder`, `PocketTtsModel::attach_gpu_device`).
- `wgpu`: Cross-platform WebGPU / `wgpu` backend (Vulkan, Metal, DX12, and browser WebGPU on `wasm32`).
- `vulkan`: Direct native Vulkan 1.1+ backend via `gpu-compute/vulkan`.

## Usage

```rust,ignore
use flm_audio::pocket_tts::PocketTtsModel;

// Cross-platform (desktop, mobile, and wasm32/OPFS):
let model = PocketTtsModel::load_from_bytes(
    weights_safetensors,
    tokenizer_json,
    &[("alba", alba_embedding_safetensors)],
)?;

// Optional GPU acceleration (requires `--features wgpu` on native targets):
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
model.attach_default_wgpu_device()?;

let pcm_24khz = model.synthesize("Hello from ferrisLM.", "alba");
```
