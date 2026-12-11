//! End-to-end multimodal encoding (`VisionPatchProjector`, `AudioMelFrontend`, `AudioEncoder`),
//! GPU recurrent state stepping, and hidden-state splicing on [`Model`].

use std::sync::Arc;

use crate::{
    model::Model,
    modules::{
        audio::{AudioEncoder, AudioMelFrontend},
        pocket_tts::quantize_pcm16_sample,
        recurrent::{Mamba2SsdState, RecurrentLayerState, Rwkv7State},
        vision::VisionPatchProjector,
    },
};

mod gpu_bridges;
mod layers;

pub use layers::compute_video_mrope_temporal_positions;

/// Default vision encoder spatial patch size in pixels (`14`).
pub const DEFAULT_VISION_PATCH_SIZE: usize = 14;
/// Number of RGB colour channels (`3`).
pub(super) const RGB_CHANNELS: usize = 3;
/// Default number of log-Mel spectrogram bins (`80`).
pub const DEFAULT_AUDIO_N_MELS: usize = 80;
/// Default STFT hop length (`160` samples = `10ms` at `16kHz`).
pub(super) const DEFAULT_AUDIO_HOP_LENGTH: usize = 160;
/// Default STFT Hann window size (`400` samples = `25ms` at `16kHz`).
pub(super) const DEFAULT_AUDIO_WINDOW_SIZE: usize = 400;
/// Default FFT size (`512` points).
const DEFAULT_AUDIO_N_FFT: usize = 512;
/// Stride of `conv2` in [`AudioEncoder`] (`2`).
pub(super) const AUDIO_CONV2_STRIDE: usize = 2;
/// Spatial-temporal pooling factor (`2`) for `pool_video_patches_2x2`.
pub(super) const VIDEO_POOL_FACTOR_2X2: usize = 2;
/// Minimum PCM samples synthesized when encoding short audio slices (`1600` samples = `100ms`).
pub(super) const MIN_PCM_SAMPLES_FOR_MEL: usize = 1600;
/// Normalizer (`1.0 / 255.0`) for 8-bit pixel channel bytes.
pub(super) const PIXEL_U8_NORM_SCALE: f32 = 1.0 / 255.0;

const TUBELET_BASE_WEIGHT: f32 = 0.85;
const TUBELET_DIFF_WEIGHT: f32 = 0.15;

const ERR_ZERO_GRID_DIMS: &str = "multimodal grid dimensions must be non-zero";
const ERR_VISION_PROJECTOR_INIT: &str = "failed to initialize VisionPatchProjector";
const ERR_VISION_RESIZE_PAD: &str = "failed to resize and pad RGB image for VisionPatchProjector";
pub(super) const ERR_VISION_PROJECT: &str =
    "failed to project image patches in VisionPatchProjector";
const ERR_VIDEO_POOL_2X2: &str = "failed to pool video patch embeddings in VisionPatchProjector";
const ERR_AUDIO_FRONTEND_INIT: &str = "failed to initialize AudioMelFrontend";
pub(super) const ERR_AUDIO_MEL_PROCESS: &str =
    "failed to compute log-Mel spectrogram in AudioMelFrontend";
const ERR_AUDIO_ENCODER_INIT: &str = "failed to initialize AudioEncoder";
const ERR_AUDIO_FORWARD_MEL: &str = "failed to encode Mel frames in AudioEncoder";
pub(super) const ERR_FORWARD_EMPTY_EMBEDDINGS: &str =
    "forward_with_embeddings called with zero tokens";
const DEV_NAME_CPU: &str = "cpu";

impl Model {
    /// Attach an explicit [`VisionPatchProjector`] to this model.
    #[must_use]
    pub fn with_vision_projector(mut self, projector: VisionPatchProjector) -> Self {
        self.vision_projector = Some(Arc::new(projector));
        self
    }

    /// Attach an explicit [`VisionPatchProjector`] in-place on this model (`L145.C.1`).
    pub fn set_vision_projector(&mut self, projector: VisionPatchProjector) {
        self.vision_projector = Some(Arc::new(projector));
    }

    /// Return a reference to the explicit [`VisionPatchProjector`] attached to this model, if any (`L145.C.1`).
    #[must_use]
    pub const fn vision_projector(&self) -> Option<&Arc<VisionPatchProjector>> {
        self.vision_projector.as_ref()
    }

    /// Attach an explicit [`AudioEncoder`] to this model.
    #[must_use]
    pub fn with_audio_encoder(mut self, encoder: AudioEncoder) -> Self {
        self.audio_encoder = Some(Arc::new(encoder));
        self
    }

    /// Attach an explicit [`crate::modules::audio::AudioSpeechDecoder`] to this model (`L167.A.2`).
    #[must_use]
    pub fn with_speech_vocoder(
        mut self,
        vocoder: crate::modules::audio::AudioSpeechDecoder,
    ) -> Self {
        self.set_speech_vocoder(vocoder);
        self
    }

    /// Attach an explicit [`crate::modules::audio::AudioSpeechDecoder`] in-place on this model (`L167.A.2`).
    pub fn set_speech_vocoder(&mut self, vocoder: crate::modules::audio::AudioSpeechDecoder) {
        self.speech_vocoder = Some(Arc::new(vocoder));
    }

    /// Return a reference to the explicit [`crate::modules::audio::AudioSpeechDecoder`] attached to this model, if any (`L167.A.2`).
    #[must_use]
    pub const fn speech_vocoder(&self) -> Option<&Arc<crate::modules::audio::AudioSpeechDecoder>> {
        self.speech_vocoder.as_ref()
    }

    /// Load and attach real checkpoint multimodal tower weights (`vision_tower` / `embed_vision`,
    /// `audio_tower` / `embed_audio`, and `speech_vocoder`) from a `SafeTensors` checkpoint if present (`L105.C.1`, `L167.A.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if weight extraction or dequantization fails.
    pub fn load_multimodal_towers_if_present(
        mut self,
        st: &flm_safetensors::SafeTensors,
        quant_gs: usize,
    ) -> flm_common::Result<Self> {
        let hidden = self.config.hidden_size;
        if let Some(vision_proj) =
            crate::loader::layers::load_checkpoint_vision_projector_if_present(
                st, hidden, quant_gs,
            )?
        {
            self = self.with_vision_projector(vision_proj);
        }
        if let Some(audio_enc) =
            crate::loader::layers::load_checkpoint_audio_encoder_if_present(st, hidden, quant_gs)?
        {
            self = self.with_audio_encoder(audio_enc);
        }
        if let Some(vocoder) =
            crate::loader::multimodal_loader::load_checkpoint_speech_vocoder_if_present(st)?
        {
            tracing::debug!(
                rvq_levels = vocoder.rvq_codebooks.len(),
                upsample_stride = vocoder.upsample_stride,
                "Loaded checkpoint RVQ speech vocoder"
            );
            self = self.with_speech_vocoder(vocoder);
        }
        Ok(self)
    }

    /// Returns `true` when this model exposes vision capability via an eagerly attached projector,
    /// deferred `SafeTensors` vision tower, or validated lazy `mmproj-*.gguf` descriptor.
    #[must_use]
    pub fn has_vision(&self) -> bool {
        self.vision_projector.is_some()
            || self.cached_vision_projector.get().is_some()
            || self
                .deferred_checkpoint_towers
                .as_ref()
                .is_some_and(|d| d.has_vision)
            || self
                .deferred_mmproj
                .as_ref()
                .is_some_and(|d| d.metadata().has_vision_encoder)
    }

    /// Returns `true` when this model exposes audio capability via an eagerly attached encoder,
    /// cached encoder, validated deferred `SafeTensors` audio tower, or companion `mmproj-*.gguf`
    /// carrying `clip.has_audio_encoder = true`.
    #[must_use]
    pub fn has_audio(&self) -> bool {
        self.audio_encoder.is_some()
            || self.cached_audio_encoder.get().is_some()
            || self
                .deferred_checkpoint_towers
                .as_ref()
                .is_some_and(|d| d.has_audio)
            || self
                .deferred_mmproj
                .as_ref()
                .is_some_and(|d| d.metadata().has_audio_encoder)
            || self.vision_projector.as_ref().is_some_and(|proj| {
                crate::vision::native_registry::lookup_eager_mmproj_native_audio(proj).is_some()
            })
    }

    /// Returns `true` when a deferred checkpoint or `mmproj` vision tower has already been
    /// materialized into host memory (useful to verify zero-RAM lazy loading on text-only calls).
    #[must_use]
    pub fn is_vision_tower_materialized(&self) -> bool {
        self.vision_projector.is_some()
            || self.cached_vision_projector.get().is_some()
            || self
                .deferred_mmproj
                .as_ref()
                .is_some_and(crate::vision::DeferredMmproj::is_materialized)
            || self.deferred_checkpoint_towers.as_ref().is_some_and(|d| {
                crate::vision::native_registry::is_native_safetensors_vision_materialized(
                    &d.safetensors,
                )
            })
    }

    /// Returns `true` when a deferred checkpoint or `mmproj` audio tower has already been
    /// materialized into host memory.
    #[must_use]
    pub fn is_audio_tower_materialized(&self) -> bool {
        self.audio_encoder.is_some()
            || self.cached_audio_encoder.get().is_some()
            || self
                .deferred_mmproj
                .as_ref()
                .is_some_and(crate::vision::DeferredMmproj::is_materialized)
            || self.deferred_checkpoint_towers.as_ref().is_some_and(|d| {
                crate::vision::native_registry::is_native_safetensors_audio_materialized(
                    &d.safetensors,
                )
            })
    }

    /// Lazily materialize (on first call) and return the authentic [`crate::vision::NativeVisionEncoder`]
    /// (`Qwen3.5-VL`, `Gemma-4 Vision`, or `LFM3-VL`) if this model carries one.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if weight materialization fails.
    pub fn ensure_native_vision_encoder(
        &self,
    ) -> flm_common::Result<Option<crate::vision::NativeVisionEncoder>> {
        if let Some(ref proj) = self.vision_projector
            && let Some(enc) =
                crate::vision::native_registry::lookup_eager_mmproj_native_vision(proj)
        {
            return Ok(Some((*enc).clone()));
        }
        if let Some(ref deferred_mm) = self.deferred_mmproj {
            let loaded = deferred_mm.get_or_load()?;
            if let Some(ref enc) = loaded.native_vision {
                return Ok(Some((**enc).clone()));
            }
            return Ok(None);
        }
        if let Some(ref deferred) = self.deferred_checkpoint_towers
            && deferred.has_vision
        {
            return crate::vision::native_registry::get_or_load_native_safetensors_vision(
                &deferred.safetensors,
                self.config.hidden_size,
                deferred.quant_group_size,
            );
        }
        Ok(None)
    }

    /// Lazily materialize (on first call) and return the authentic [`crate::vision::NativeAudioEncoder`]
    /// (`Gemma-4 Audio` or `LFM3-Audio`) if this model carries one.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if weight materialization fails.
    pub fn ensure_native_audio_encoder(
        &self,
    ) -> flm_common::Result<Option<crate::vision::NativeAudioEncoder>> {
        if let Some(ref proj) = self.vision_projector
            && let Some(enc) =
                crate::vision::native_registry::lookup_eager_mmproj_native_audio(proj)
        {
            return Ok(Some((*enc).clone()));
        }
        if let Some(ref deferred_mm) = self.deferred_mmproj
            && deferred_mm.metadata().has_audio_encoder
        {
            let loaded = deferred_mm.get_or_load()?;
            if let Some(ref enc) = loaded.native_audio {
                return Ok(Some((**enc).clone()));
            }
            return Ok(None);
        }
        if let Some(ref deferred) = self.deferred_checkpoint_towers
            && deferred.has_audio
        {
            return crate::vision::native_registry::get_or_load_native_safetensors_audio(
                &deferred.safetensors,
                self.config.hidden_size,
                deferred.quant_group_size,
            );
        }
        Ok(None)
    }

    /// Returns validated `mmproj-*.gguf` metadata when a lazy `mmproj` companion is registered.
    #[must_use]
    pub fn deferred_mmproj_metadata(&self) -> Option<&crate::vision::MmprojMetadata> {
        self.deferred_mmproj
            .as_ref()
            .map(crate::vision::DeferredMmproj::metadata)
    }

    /// Returns `true` if a registered lazy `mmproj-*.gguf` has already been materialized in memory.
    #[must_use]
    pub fn is_mmproj_materialized(&self) -> bool {
        self.vision_projector.is_some()
            || self
                .deferred_mmproj
                .as_ref()
                .is_some_and(crate::vision::DeferredMmproj::is_materialized)
    }

    /// Materializes (if deferred) and returns the [`crate::vision::GenericVisionTower`] associated
    /// with a registered lazy `mmproj-*.gguf`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if no lazy `mmproj` is registered or materialization fails.
    pub fn ensure_vision_tower(
        &self,
    ) -> flm_common::Result<Arc<crate::vision::GenericVisionTower>> {
        if let Some(ref deferred) = self.deferred_mmproj {
            let loaded = deferred.get_or_load()?;
            let _cached = self
                .cached_vision_projector
                .get_or_init(|| Arc::clone(&loaded.projector));
            return Ok(Arc::clone(&loaded.tower));
        }
        if let Some(proj) = self
            .vision_projector
            .as_deref()
            .or_else(|| self.cached_vision_projector.get().map(Arc::as_ref))
            && let Some(crate::loader::multimodal_loader::VisionTowerExecution::Generic(tower)) =
                crate::loader::multimodal_loader::lookup_vision_tower_execution(proj)
        {
            return Ok(tower);
        }
        Err(flm_common::Error::Config(format!(
            "{ERR_VISION_PROJECTOR_INIT}: model has no mmproj vision tower registered"
        )))
    }

    /// Return the model's [`VisionPatchProjector`] loaded from checkpoint `vision_tower` + `embed_vision`
    /// weights or a validated lazy `mmproj-*.gguf` (`L105.C.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if the model has no vision projector weights attached.
    pub fn ensure_vision_projector(&self) -> flm_common::Result<Arc<VisionPatchProjector>> {
        if let Some(ref proj) = self.vision_projector {
            return Ok(Arc::clone(proj));
        }
        if let Some(cached) = self.cached_vision_projector.get() {
            return Ok(Arc::clone(cached));
        }
        if let Some(ref deferred_mm) = self.deferred_mmproj {
            let loaded = deferred_mm.get_or_load()?;
            return Ok(Arc::clone(
                self.cached_vision_projector
                    .get_or_init(|| Arc::clone(&loaded.projector)),
            ));
        }
        if let Some(ref deferred) = self.deferred_checkpoint_towers
            && deferred.has_vision
            && let Some(loaded) =
                crate::loader::layers::load_checkpoint_vision_projector_if_present(
                    &deferred.safetensors,
                    self.config.hidden_size,
                    deferred.quant_group_size,
                )?
        {
            let arc = Arc::new(loaded);
            return Ok(Arc::clone(self.cached_vision_projector.get_or_init(|| arc)));
        }
        Err(flm_common::Error::Config(format!(
            "{ERR_VISION_PROJECTOR_INIT}: model has no vision_tower / embed_vision weights loaded"
        )))
    }

    /// Return the model's [`AudioEncoder`] loaded from checkpoint `audio_tower` + `embed_audio` weights (`L105.C.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if the model has no audio encoder weights attached.
    pub fn ensure_audio_encoder(&self) -> flm_common::Result<Arc<AudioEncoder>> {
        if let Some(ref enc) = self.audio_encoder {
            return Ok(Arc::clone(enc));
        }
        if let Some(cached) = self.cached_audio_encoder.get() {
            return Ok(Arc::clone(cached));
        }
        if let Some(ref deferred) = self.deferred_checkpoint_towers
            && deferred.has_audio
            && let Some(loaded) = crate::loader::layers::load_checkpoint_audio_encoder_if_present(
                &deferred.safetensors,
                self.config.hidden_size,
                deferred.quant_group_size,
            )?
        {
            let arc = Arc::new(loaded);
            return Ok(Arc::clone(self.cached_audio_encoder.get_or_init(|| arc)));
        }
        Err(flm_common::Error::Config(format!(
            "{ERR_AUDIO_ENCODER_INIT}: model has no audio_tower / embed_audio weights loaded"
        )))
    }

    /// Return the model's [`AudioMelFrontend`] for converting 16kHz PCM audio into 80-bin log-Mel frames.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if frontend initialization fails.
    pub fn ensure_audio_mel_frontend(&self) -> flm_common::Result<Arc<AudioMelFrontend>> {
        if let Some(cached) = self.cached_audio_mel_frontend.get() {
            return Ok(Arc::clone(cached));
        }
        let freq_bins = (DEFAULT_AUDIO_N_FFT >> 1) + 1;
        let mut mel_filters = vec![0.0_f32; DEFAULT_AUDIO_N_MELS * freq_bins];
        for m in 0..DEFAULT_AUDIO_N_MELS {
            let center = ((m + 1) * freq_bins)
                .checked_div(DEFAULT_AUDIO_N_MELS + 2)
                .ok_or_else(|| flm_common::Error::Config(ERR_AUDIO_FRONTEND_INIT.to_owned()))?;
            let half_mels = (DEFAULT_AUDIO_N_MELS >> 1).max(1);
            let width = freq_bins
                .checked_div(half_mels)
                .ok_or_else(|| flm_common::Error::Config(ERR_AUDIO_FRONTEND_INIT.to_owned()))?
                .max(2);
            for k in 0..freq_bins {
                let dist = k.abs_diff(center);
                if dist < width {
                    let num_u16 = u16::try_from(width - dist).map_err(|e| {
                        flm_common::Error::Config(format!("{ERR_AUDIO_FRONTEND_INIT}: {e}"))
                    })?;
                    let den_u16 = u16::try_from(width).map_err(|e| {
                        flm_common::Error::Config(format!("{ERR_AUDIO_FRONTEND_INIT}: {e}"))
                    })?;
                    let slot = mel_filters.get_mut(m * freq_bins + k).ok_or_else(|| {
                        flm_common::Error::Config(ERR_AUDIO_FRONTEND_INIT.to_owned())
                    })?;
                    *slot = f32::from(num_u16) / f32::from(den_u16);
                }
            }
        }
        let frontend = AudioMelFrontend::new(
            DEFAULT_AUDIO_N_MELS,
            DEFAULT_AUDIO_HOP_LENGTH,
            DEFAULT_AUDIO_WINDOW_SIZE,
            DEFAULT_AUDIO_N_FFT,
            mel_filters,
        )
        .map_err(|e| flm_common::Error::Config(format!("{ERR_AUDIO_FRONTEND_INIT}: {e}")))?;
        let arc = Arc::new(frontend);
        Ok(Arc::clone(
            self.cached_audio_mel_frontend.get_or_init(|| arc),
        ))
    }

    /// On `wasm32` WebGPU, non-native `VisionPatchProjector`/`VisionTower`/`AudioEncoder` GPU
    /// paths perform synchronous `out_gpu.read_f32()` readbacks that panic on browser `WgpuDevice`;
    /// always keep those encoders on CPU on `wasm32` (`P0-7`).
    fn use_cpu_multimodal_encoder(&self) -> bool {
        cfg!(target_arch = "wasm32") || self.context.name() == DEV_NAME_CPU
    }

    /// Project a raw RGB float image (`[height, width, 3]`) to `[grid_h * grid_w, hidden_size]`
    /// continuous `<|image_pad|>` embeddings via [`VisionPatchProjector`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `grid_h` or `grid_w` is zero or projection fails.
    pub fn encode_image_rgb(
        &self,
        rgb_pixels: &[f32],
        width: usize,
        height: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> flm_common::Result<Vec<f32>> {
        if grid_h == 0 || grid_w == 0 {
            return Err(flm_common::Error::Config(ERR_ZERO_GRID_DIMS.to_owned()));
        }
        let projector = self.ensure_vision_projector()?;
        let patch_size = projector.patch_size;
        let target_w = grid_w.saturating_mul(patch_size);
        let target_h = grid_h.saturating_mul(patch_size);
        let target_max = target_w.max(target_h);

        let (padded, pw, ph) = projector
            .resize_and_pad(rgb_pixels, width, height, target_max)
            .map_err(|e| flm_common::Error::Config(format!("{ERR_VISION_RESIZE_PAD}: {e}")))?;

        let reg = if self.use_cpu_multimodal_encoder() {
            None
        } else {
            Some(self.ensure_kernels()?)
        };

        if let Some(crate::loader::multimodal_loader::VisionTowerExecution::Generic(
            generic_tower,
        )) = crate::loader::multimodal_loader::lookup_vision_tower_execution(&projector)
        {
            return layers::encode_rgb_with_generic_vision_tower(
                &generic_tower,
                reg.as_deref(),
                &padded,
                (pw, ph),
                (grid_h, grid_w),
                self.config.hidden_size,
            );
        }

        let exact_rgb = layers::resample_rgb_canvas(&padded, pw, ph, target_w, target_h);
        crate::modules::vision_transformer::checkpoint_tower_gpu::encode_rgb_with_optional_registry(
            &projector,
            reg.as_deref(),
            &exact_rgb,
            target_w,
            target_h,
        )
        .map_err(|e| flm_common::Error::Config(format!("{ERR_VISION_PROJECT}: {e}")))
    }

    /// Execute a standalone [`crate::vision::tower::VisionTower`] over `[grid_h * grid_w, patch_dim]`
    /// patches on the model's active GPU or CPU context (`L172.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimensions mismatch or GPU dispatch fails.
    pub fn encode_vision_tower_patches(
        &self,
        tower: &crate::vision::tower::VisionTower,
        raw_patches: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> flm_common::Result<Vec<f32>> {
        if self.use_cpu_multimodal_encoder() {
            tower.forward_cpu(raw_patches, grid_h, grid_w)
        } else {
            let kernels = self.ensure_kernels()?;
            tower.forward_gpu(&kernels, raw_patches, grid_h, grid_w)
        }
    }

    /// Decode raw image bytes (PNG/JPEG/WebP/GIF/BMP/PNM) with bounded `image::Limits` and encode
    /// using the model's authentic native vision tower (`Qwen3.5-VL`, `Gemma-4 Vision`, `LFM3-VL`)
    /// at its dynamic aspect-preserving resolution, returning full token/grid metadata.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if no native vision tower is attached or decoding fails.
    pub fn encode_image_bytes_dynamic(
        &self,
        raw_bytes: &[u8],
    ) -> flm_common::Result<crate::vision::EncodedVisionTokens> {
        let Some(native) = self.ensure_native_vision_encoder()? else {
            return Err(flm_common::Error::Config(format!(
                "{ERR_VISION_PROJECTOR_INIT}: model has no native dynamic-resolution vision tower"
            )));
        };
        native.encode_image_bytes(raw_bytes, 0, 0)
    }

    /// Decode/extract RGB patches from raw image bytes (JPEG, PNG, WebP, PPM, or raw RGB bytes)
    /// and encode them into continuous visual embeddings (`[num_tokens * hidden_size]`).
    ///
    /// Dispatches through authentic native vision towers (`Qwen3.5-VL`, `Gemma-4 Vision`, `LFM3-VL`)
    /// when present; when `grid_h > 0 && grid_w > 0`, targets `grid_h * grid_w` merged/pooled tokens,
    /// and when either hint is `0` on a native tower, selects dynamic aspect-preserving resolution.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimensions are invalid or encoding fails.
    pub fn encode_image_bytes(
        &self,
        raw_bytes: &[u8],
        grid_h: usize,
        grid_w: usize,
    ) -> flm_common::Result<Vec<f32>> {
        if let Some(native) = self.ensure_native_vision_encoder()? {
            let encoded = native.encode_image_bytes(raw_bytes, grid_h, grid_w)?;
            return Ok(encoded.embeddings);
        }
        if grid_h == 0 || grid_w == 0 {
            return Err(flm_common::Error::Config(ERR_ZERO_GRID_DIMS.to_owned()));
        }
        let projector = self.ensure_vision_projector()?;
        let target_w = grid_w.saturating_mul(projector.patch_size);
        let target_h = grid_h.saturating_mul(projector.patch_size);
        let rgb_canvas = layers::extract_rgb_canvas_from_bytes(raw_bytes, target_w, target_h)?;
        self.encode_image_rgb(&rgb_canvas, target_w, target_h, grid_h, grid_w)
    }

    /// Encode 80-bin log-Mel spectrogram frames `[num_mel_frames, 80]` through [`AudioEncoder`]
    /// into `[target_audio_tokens, hidden_size]` continuous `<|audio_pad|>` embeddings.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `target_audio_tokens == 0` or [`AudioEncoder::forward_mel`] fails.
    pub fn encode_audio_mel(
        &self,
        mel_frames: &[f32],
        num_mel_frames: usize,
        target_audio_tokens: usize,
    ) -> flm_common::Result<Vec<f32>> {
        if target_audio_tokens == 0 {
            return Err(flm_common::Error::Config(ERR_ZERO_GRID_DIMS.to_owned()));
        }
        let audio_encoder = self.ensure_audio_encoder()?;
        let reg = if self.use_cpu_multimodal_encoder() {
            None
        } else {
            Some(self.ensure_kernels()?)
        };
        let (encoded, out_tokens) =
            crate::modules::audio::encoder_gpu::encode_mel_with_optional_registry(
                &audio_encoder,
                reg.as_deref(),
                mel_frames,
                num_mel_frames,
            )
            .map_err(|e| flm_common::Error::Config(format!("{ERR_AUDIO_FORWARD_MEL}: {e}")))?;
        Ok(layers::align_temporal_embeddings(
            &encoded,
            out_tokens,
            target_audio_tokens,
            self.config.hidden_size,
        ))
    }

    /// Decode WAV/FLAC/OGG/MP3/PCM audio bytes and encode through the model's authentic native audio
    /// encoder (`Gemma-4` USM Conformer or `LFM3-Audio`) at its natural frame rate without temporal
    /// resampling.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if no native audio encoder is attached or decoding fails.
    pub fn encode_audio_bytes_native(
        &self,
        raw_bytes: &[u8],
    ) -> flm_common::Result<crate::vision::EncodedAudioTokens> {
        let Some(native) = self.ensure_native_audio_encoder()? else {
            return Err(flm_common::Error::Config(format!(
                "{ERR_AUDIO_ENCODER_INIT}: model has no native audio encoder weights loaded"
            )));
        };
        native.encode_audio_bytes(raw_bytes)
    }

    /// Decode WAV/PCM audio bytes and encode them into continuous audio soft-token embeddings.
    ///
    /// Dispatches through authentic native audio towers (`Gemma-4` USM Conformer or `LFM3-Audio`)
    /// when present (returning natural length when `target_audio_tokens == 0` or exact
    /// `target_audio_tokens` otherwise), falling back to legacy [`AudioEncoder`] when explicitly
    /// attached.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if audio processing fails or no audio encoder is attached.
    pub fn encode_audio_bytes(
        &self,
        raw_bytes: &[u8],
        target_audio_tokens: usize,
    ) -> flm_common::Result<Vec<f32>> {
        if let Some(native) = self.ensure_native_audio_encoder()? {
            let encoded = native.encode_audio_bytes(raw_bytes)?;
            if target_audio_tokens == 0 || target_audio_tokens == encoded.num_tokens {
                return Ok(encoded.embeddings);
            }
            return Ok(layers::align_temporal_embeddings(
                &encoded.embeddings,
                encoded.num_tokens,
                target_audio_tokens,
                encoded.hidden_size,
            ));
        }
        if target_audio_tokens == 0 {
            return Err(flm_common::Error::Config(ERR_ZERO_GRID_DIMS.to_owned()));
        }
        let pcm = layers::decode_pcm_f32_from_audio_bytes(raw_bytes, target_audio_tokens)?;
        let mel_frontend = self.ensure_audio_mel_frontend()?;
        let audio_encoder = self.ensure_audio_encoder()?;

        if self.use_cpu_multimodal_encoder() {
            let mut mel = mel_frontend
                .process(&pcm)
                .map_err(|e| flm_common::Error::Config(format!("{ERR_AUDIO_MEL_PROCESS}: {e}")))?;
            gpu_bridges::normalize_mel_frames_cpu(&mut mel, DEFAULT_AUDIO_N_MELS)?;
            let num_frames = mel
                .len()
                .checked_div(DEFAULT_AUDIO_N_MELS)
                .ok_or_else(|| flm_common::Error::Config(ERR_AUDIO_MEL_PROCESS.to_owned()))?;
            return self.encode_audio_mel(&mel, num_frames, target_audio_tokens);
        }

        let kernels = self.ensure_kernels()?;
        let (encoded, out_tokens) = if let Some(tower) =
            crate::loader::multimodal_loader::lookup_audio_tower(&audio_encoder)
            && !tower.layers.is_empty()
        {
            let raw_mel = mel_frontend
                .process_gpu(&kernels, &pcm)
                .map_err(|e| flm_common::Error::Config(format!("{ERR_AUDIO_MEL_PROCESS}: {e}")))?;
            let num_frames = raw_mel
                .len()
                .checked_div(DEFAULT_AUDIO_N_MELS)
                .ok_or_else(|| flm_common::Error::Config(ERR_AUDIO_MEL_PROCESS.to_owned()))?;
            let normed_mel = gpu_bridges::normalize_mel_frames_gpu(
                &kernels,
                &raw_mel,
                num_frames,
                DEFAULT_AUDIO_N_MELS,
            )?;
            tower.forward_gpu(&kernels, &normed_mel, num_frames)?
        } else {
            let pcm16: Vec<i16> = pcm.iter().map(|&s| quantize_pcm16_sample(s)).collect();
            audio_encoder
                .encode_pcm16_gpu(&kernels, &mel_frontend, &pcm16)
                .map_err(|e| flm_common::Error::Config(format!("{ERR_AUDIO_FORWARD_MEL}: {e}")))?
        };

        Ok(layers::align_temporal_embeddings(
            &encoded,
            out_tokens,
            target_audio_tokens,
            self.config.hidden_size,
        ))
    }

    /// Project a sequence of video RGB frames `[num_frames, frame_height, frame_width, 3]`
    /// through [`VisionPatchProjector`] and apply 2x2 temporal-spatial pooling via
    /// [`VisionPatchProjector::pool_video_patches_2x2`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimensions are zero or projection/pooling fails.
    pub fn encode_video_rgb_frames(
        &self,
        frames_rgb: &[Vec<f32>],
        frame_width: usize,
        frame_height: usize,
        grid_t: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> flm_common::Result<Vec<f32>> {
        if grid_t == 0 || grid_h == 0 || grid_w == 0 || frames_rgb.is_empty() {
            return Err(flm_common::Error::Config(ERR_ZERO_GRID_DIMS.to_owned()));
        }
        let projector = self.ensure_vision_projector()?;
        let raw_t = grid_t.saturating_mul(VIDEO_POOL_FACTOR_2X2);
        let raw_h = grid_h.saturating_mul(VIDEO_POOL_FACTOR_2X2);
        let raw_w = grid_w.saturating_mul(VIDEO_POOL_FACTOR_2X2);
        let frame_embed_len = raw_h * raw_w * self.config.hidden_size;
        let mut unpooled = Vec::with_capacity(raw_t * frame_embed_len);

        for t_idx in 0..raw_t {
            let src_idx = (t_idx * frames_rgb.len())
                .checked_div(raw_t)
                .ok_or_else(|| flm_common::Error::Config(ERR_ZERO_GRID_DIMS.to_owned()))?;
            let next_raw = match ((t_idx + 1) * frames_rgb.len()).checked_div(raw_t) {
                Some(idx) => idx,
                None => src_idx,
            };
            let next_idx = next_raw.min(frames_rgb.len().saturating_sub(1));
            let frame_curr = frames_rgb
                .get(src_idx)
                .ok_or_else(|| flm_common::Error::Config(ERR_ZERO_GRID_DIMS.to_owned()))?;
            let frame_next = match frames_rgb.get(next_idx) {
                Some(frame) => frame,
                None => frame_curr,
            };
            let tubelet_frame: Vec<f32> = if t_idx % 2 == 0 {
                frame_curr
                    .iter()
                    .zip(frame_next.iter())
                    .map(|(&c, &n)| TUBELET_BASE_WEIGHT * c + TUBELET_DIFF_WEIGHT * (n - c))
                    .collect()
            } else {
                frame_curr
                    .iter()
                    .zip(frame_next.iter())
                    .map(|(&c, &n)| TUBELET_BASE_WEIGHT * n + TUBELET_DIFF_WEIGHT * (n - c))
                    .collect()
            };
            let frame_emb =
                self.encode_image_rgb(&tubelet_frame, frame_width, frame_height, raw_h, raw_w)?;
            unpooled.extend_from_slice(&frame_emb);
        }

        let (pooled, _t_out, _h_out, _w_out) = projector
            .pool_video_patches_2x2(&unpooled, raw_t, raw_h, raw_w)
            .map_err(|e| flm_common::Error::Config(format!("{ERR_VIDEO_POOL_2X2}: {e}")))?;
        Ok(pooled)
    }

    /// Extract temporal video frames from container bytes via [`flm_ops::image::decode_video_frames_rgb8`]
    /// and pool into `[grid_t * grid_h * grid_w, hidden_size]` `<|video_pad|>` embeddings (`L115.B.4`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `grid_t`, `grid_h`, or `grid_w` is zero or if `raw_bytes` cannot be decoded.
    pub fn encode_video_bytes(
        &self,
        raw_bytes: &[u8],
        grid_t: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> flm_common::Result<Vec<f32>> {
        if grid_t == 0 || grid_h == 0 || grid_w == 0 {
            return Err(flm_common::Error::Config(ERR_ZERO_GRID_DIMS.to_owned()));
        }
        let projector = self.ensure_vision_projector()?;
        let raw_h = grid_h.saturating_mul(VIDEO_POOL_FACTOR_2X2);
        let raw_w = grid_w.saturating_mul(VIDEO_POOL_FACTOR_2X2);
        let frame_w = raw_w.saturating_mul(projector.patch_size);
        let frame_h = raw_h.saturating_mul(projector.patch_size);

        let decoded_frames = flm_ops::image::decode_video_frames_rgb8(raw_bytes)?;
        let mut frames_rgb = Vec::with_capacity(decoded_frames.len());
        for frame in decoded_frames {
            let rgb_f32: Vec<f32> = frame
                .data
                .iter()
                .map(|&b| (f32::from(b) * PIXEL_U8_NORM_SCALE) * 2.0 - 1.0)
                .collect();
            frames_rgb.push(layers::resample_rgb_canvas(
                &rgb_f32,
                frame.width as usize,
                frame.height as usize,
                frame_w,
                frame_h,
            ));
        }
        self.encode_video_rgb_frames(&frames_rgb, frame_w, frame_h, grid_t, grid_h, grid_w)
    }

    /// Advance a boxed or trait-object [`RecurrentLayerState`] by one token on the model's active
    /// GPU or CPU compute device (`L172.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if state dimensions mismatch or GPU kernel dispatch fails.
    pub fn step_recurrent_layer_token(
        &self,
        layer_state: &mut dyn RecurrentLayerState,
        x: &[f32],
        out: &mut [f32],
    ) -> flm_common::Result<()> {
        if self.context.name() == DEV_NAME_CPU {
            layer_state.step_token(x, out)
        } else {
            let kernels = self.ensure_kernels()?;
            layer_state.step_token_gpu(&kernels, x, out)
        }
    }

    /// Advance a [`RecurrentLayerState`] across a contiguous `seq_len` token chunk on the model's
    /// active GPU or CPU compute device (`L172.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `seq_len == 0`, dimensions mismatch, or GPU dispatch fails.
    pub fn step_recurrent_layer_chunk(
        &self,
        layer_state: &mut dyn RecurrentLayerState,
        x_chunk: &[f32],
        seq_len: usize,
        out_chunk: &mut [f32],
    ) -> flm_common::Result<()> {
        if self.context.name() == DEV_NAME_CPU {
            layer_state.step_chunk(x_chunk, seq_len, out_chunk)
        } else {
            let kernels = self.ensure_kernels()?;
            layer_state.step_chunk_gpu(&kernels, x_chunk, seq_len, out_chunk)
        }
    }

    /// Advance a [`Mamba2SsdState`] recurrent layer by one token on the model's active device (`L172.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimensions mismatch or GPU dispatch fails.
    pub fn step_mamba2_layer_token(
        &self,
        state: &mut Mamba2SsdState,
        x: &[f32],
        out: &mut [f32],
    ) -> flm_common::Result<()> {
        if self.context.name() == DEV_NAME_CPU {
            state.step_token(x, out)
        } else {
            let kernels = self.ensure_kernels()?;
            state.step_token_gpu(&kernels, x, out)
        }
    }

    /// Advance an [`Rwkv7State`] recurrent layer by one token on the model's active device (`L172.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimensions mismatch or GPU dispatch fails.
    pub fn step_rwkv7_layer_token(
        &self,
        state: &mut Rwkv7State,
        x: &[f32],
        out: &mut [f32],
    ) -> flm_common::Result<()> {
        if self.context.name() == DEV_NAME_CPU {
            state.step_token(x, out)
        } else {
            let kernels = self.ensure_kernels()?;
            state.step_token_gpu(&kernels, x, out)
        }
    }
}

/// Extract 16 kHz mono normalized `f32` PCM samples from WAV/FLAC/OGG/MP3 audio bytes.
///
/// # Errors
/// Returns [`crate::modules::audio::AudioError`] if the audio container is malformed or unsupported.
pub fn extract_wav_pcm_f32(
    raw_bytes: &[u8],
) -> Result<Vec<f32>, crate::modules::audio::AudioError> {
    crate::modules::audio::extract_wav_pcm_f32(raw_bytes)
}

pub(crate) fn decode_ogg_to_16khz_mono(
    raw_bytes: &[u8],
) -> Result<Vec<f32>, crate::modules::audio::AudioError> {
    crate::modules::audio_resampler::decode_ogg_to_16khz_mono(raw_bytes)
}

pub(crate) fn decode_mp3_to_16khz_mono(
    raw_bytes: &[u8],
) -> Result<Vec<f32>, crate::modules::audio::AudioError> {
    crate::modules::audio_resampler::decode_mp3_to_16khz_mono(raw_bytes)
}

#[cfg(test)]
mod tests {
    use super::layers::decode_pcm_f32_from_audio_bytes;

    fn build_wav_16khz_samples(num_samples: usize) -> Vec<u8> {
        let data_bytes = num_samples * 2;
        let riff_size = u32::try_from(36 + data_bytes).expect("riff_size fits u32");
        let data_u32 = u32::try_from(data_bytes).expect("data_bytes fits u32");
        let mut wav = Vec::with_capacity(44 + data_bytes);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&riff_size.to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&16_000_u32.to_le_bytes());
        wav.extend_from_slice(&32_000_u32.to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_u32.to_le_bytes());
        for i in 0..num_samples {
            let sample = i16::try_from((i % 200) * 50).expect("sample fits i16");
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        wav
    }

    #[test]
    fn test_decode_pcm_f32_from_audio_bytes_rejects_sub_window_clips() {
        let short_wav = build_wav_16khz_samples(200);
        let err = decode_pcm_f32_from_audio_bytes(&short_wav, 4)
            .expect_err("sub-window audio clip must be rejected instead of repeat-padded");
        assert!(matches!(err, flm_common::Error::InvalidArgument(_)));
        assert!(err.to_string().contains("InvalidInput"));

        let valid_wav = build_wav_16khz_samples(1_600);
        let samples = decode_pcm_f32_from_audio_bytes(&valid_wav, 4)
            .expect("1600-sample audio clip must decode without repeat-padding");
        assert_eq!(samples.len(), 1_600);
    }

    #[test]
    fn test_model_gpu_recurrent_and_generic_vision_tower_parity() -> flm_common::Result<()> {
        let _guard = flm_testkit::gpu::serial_guard();
        let cfg_str = flm_testkit::TinyModelSpec::default().config_json_string();
        let cfg = crate::ModelConfig::from_json_str(&cfg_str)?;
        let cpu_dev: std::sync::Arc<dyn gpu_compute::ComputeDevice> =
            std::sync::Arc::new(flm_ops::CpuDevice::new());
        let cpu_model = crate::loader::make_dummy_model(cpu_dev, &cfg);

        let x_tok = vec![0.25_f32; 16];
        let mut cpu_mamba = super::Mamba2SsdState::new(2, 8, 8);
        let mut cpu_rwkv = super::Rwkv7State::new(2, 8);
        let mut cpu_kda = crate::modules::kda::KdaRecurrentState::with_dim(2, 8);
        let mut mamba_ref = vec![0.0_f32; 16];
        let mut rwkv_ref = vec![0.0_f32; 16];
        let mut kda_ref = vec![0.0_f32; 32];
        cpu_model.step_mamba2_layer_token(&mut cpu_mamba, &x_tok, &mut mamba_ref)?;
        cpu_model.step_rwkv7_layer_token(&mut cpu_rwkv, &x_tok, &mut rwkv_ref)?;
        cpu_model.step_recurrent_layer_chunk(
            &mut cpu_kda,
            &[x_tok.as_slice(), x_tok.as_slice()].concat(),
            2,
            &mut kda_ref,
        )?;

        let vis_cfg = crate::vision::VisionConfig {
            patch_size: 2,
            spatial_merge_size: 2,
            temporal_patch_size: 1,
            in_channels: 3,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            head_dim: 8,
            window_size: Some(4),
            act_fn: crate::vision::VisionActFn::GeluTanh,
            merger_reduce: flm_ops::kernels::pixel_unshuffle::PixelUnshuffleReduce::None,
            out_hidden_size: 16,
        };
        let spec = crate::vision::VisionTowerSpec::from_kind_and_config(
            crate::vision::ProjectorKind::Qwen2_5Vl,
            vis_cfg,
        )?;
        let tower = spec.build_deterministic_tower(42)?;
        let patches = vec![0.2_f32; 16 * spec.patch_embedding.patch_dim()];
        let cpu_vis = tower.forward_cpu(&patches, 4, 4)?;

        for dev in flm_testkit::devices_under_test() {
            if dev.name == flm_testkit::DEVICE_NAME_CPU {
                continue;
            }
            let reg = flm_ops::registry::KernelRegistry::new(std::sync::Arc::clone(&dev.device))?;
            let gpu_vis = tower.forward_gpu(&reg, &patches, 4, 4)?;
            assert!(
                flm_testkit::tolerance::max_abs_diff(&cpu_vis, &gpu_vis) < 1e-3,
                "[{}] GenericVisionTower::forward_gpu parity failed",
                dev.name
            );

            let gpu_model = crate::loader::make_dummy_model(dev.device, &cfg);
            let mut gpu_mamba = super::Mamba2SsdState::new(2, 8, 8);
            let mut gpu_rwkv = super::Rwkv7State::new(2, 8);
            let mut gpu_kda = crate::modules::kda::KdaRecurrentState::with_dim(2, 8);
            let mut mamba_dev = vec![0.0_f32; 16];
            let mut rwkv_dev = vec![0.0_f32; 16];
            let mut kda_dev = vec![0.0_f32; 32];
            gpu_model.step_mamba2_layer_token(&mut gpu_mamba, &x_tok, &mut mamba_dev)?;
            gpu_model.step_rwkv7_layer_token(&mut gpu_rwkv, &x_tok, &mut rwkv_dev)?;
            gpu_model.step_recurrent_layer_chunk(
                &mut gpu_kda,
                &[x_tok.as_slice(), x_tok.as_slice()].concat(),
                2,
                &mut kda_dev,
            )?;
            assert!(flm_testkit::tolerance::max_abs_diff(&mamba_ref, &mamba_dev) < 1e-4);
            assert!(flm_testkit::tolerance::max_abs_diff(&rwkv_ref, &rwkv_dev) < 1e-4);
            assert!(flm_testkit::tolerance::max_abs_diff(&kda_ref, &kda_dev) < 1e-4);
        }
        Ok(())
    }
}
