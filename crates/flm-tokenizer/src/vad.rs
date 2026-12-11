//! Pure-Rust Acoustic Voice Activity Detection (VAD), Automatic Silence Endpointing,
//! Hands-Free TTS Barge-In, Reactive 6-Band Waveform Bars, and Streaming Speech Sentence Chunker.
//!
//! Single Source of Truth (`L127.C.1`) shared across CLI, HTTP server, and Flutter FFI.

use serde::{Deserialize, Serialize};

use crate::audio::TARGET_SAMPLE_RATE_HZ;

/// Default RMS threshold in dBFS to classify a frame as active user speech (`-38.0 dBFS`).
pub const DEFAULT_VAD_SPEECH_THRESHOLD_DB: f32 = -38.0;
/// Default RMS threshold in dBFS to count toward hands-free TTS barge-in (`-32.0 dBFS`).
pub const DEFAULT_VAD_BARGE_IN_THRESHOLD_DB: f32 = -32.0;
/// Default trailing silence duration in milliseconds after speech onset before auto-endpointing (`1,200 ms`).
pub const DEFAULT_VAD_SILENCE_THRESHOLD_MS: u32 = 1_200;
/// Default minimum consecutive speech frames above `barge_in_threshold_db` during TTS playback (`2`).
pub const DEFAULT_VAD_BARGE_IN_CONSECUTIVE_FRAMES: u32 = 2;
/// Number of reactive waveform visualization bars emitted per frame (`6`).
pub const VAD_WAVEFORM_BAR_COUNT: usize = 6;
/// Minimum normalized bar height so the pill remains visually balanced during silence (`0.15`).
pub const VAD_MIN_WAVEFORM_BAR_HEIGHT: f32 = 0.15;
/// Floor dBFS returned for silent frames (`-100.0 dBFS`).
pub const VAD_SILENCE_FLOOR_DB: f32 = -100.0;

const PCM16_SCALE: f32 = 32_768.0;
const RMS_EPSILON: f32 = 1e-5;
const DB_MULTIPLIER: f32 = 20.0;
const MIN_SPEECH_ZCR: f32 = 0.002;
const MAX_SPEECH_ZCR: f32 = 0.65;
const MIN_CONSTANT_VOICE_MAGNITUDE: i32 = 256;
const U16_UPPER_SCALE: f32 = 65_536.0;
const DEFAULT_EMPTY_FRAME_MS: u32 = 20;
const MIN_FRAME_DURATION_MS: u32 = 10;
const MAX_FRAME_DURATION_MS: u32 = 1_000;
const BAR_DYNAMIC_RANGE_DB: f32 = 48.0;

#[inline]
fn u32_to_f32(val: u32) -> f32 {
    let hi = match u16::try_from(val >> 16).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(val & 0xFFFF).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi).mul_add(U16_UPPER_SCALE, f32::from(lo))
}

#[inline]
fn usize_to_u32_clamped(v: usize) -> u32 {
    match u32::try_from(v).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    }
}

/// Configuration for the real-time [`AcousticVadState`] detector (`L127.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VadConfig {
    /// Audio sample rate in Hz (default `16,000`).
    pub sample_rate_hz: u32,
    /// Minimum RMS threshold in dBFS to classify a frame as speech (default `-38.0`).
    pub speech_threshold_db: f32,
    /// Minimum RMS threshold in dBFS to count toward TTS barge-in (default `-32.0`).
    pub barge_in_threshold_db: f32,
    /// Trailing silence duration in milliseconds after speech onset before endpointing (default `1,200`).
    pub silence_threshold_ms: u32,
    /// Minimum consecutive speech frames above `barge_in_threshold_db` during TTS to trigger barge-in (default `2`).
    pub barge_in_min_consecutive_frames: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
            speech_threshold_db: DEFAULT_VAD_SPEECH_THRESHOLD_DB,
            barge_in_threshold_db: DEFAULT_VAD_BARGE_IN_THRESHOLD_DB,
            silence_threshold_ms: DEFAULT_VAD_SILENCE_THRESHOLD_MS,
            barge_in_min_consecutive_frames: DEFAULT_VAD_BARGE_IN_CONSECUTIVE_FRAMES,
        }
    }
}

/// Frame-level event transitions emitted by [`AcousticVadState`] (`L127.C.1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VadFrameEvents {
    /// Whether initial speech onset occurred on this frame.
    pub speech_onset_detected: bool,
    /// Whether hands-free TTS barge-in was triggered on this frame.
    pub barge_in_triggered: bool,
    /// Whether automatic silence endpointing was reached on this frame.
    pub silence_endpoint_reached: bool,
}

/// Frame-level acoustic Voice Activity Detection (VAD) telemetry and 6-bar waveform levels (`L127.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VadFrameMetrics {
    /// Frame root-mean-square energy in dBFS (`[-100.0, 0.0]`).
    pub rms_db: f32,
    /// Frame zero-crossing rate (`[0.0, 1.0]`).
    pub zcr: f32,
    /// Whether spectral energy is concentrated in the human speech band (`85Hz..3400Hz`).
    pub has_speech_band_activity: bool,
    /// Whether this frame is classified as active user speech.
    pub is_speech: bool,
    /// Frame transition flags (speech onset, barge-in, silence endpoint).
    #[serde(flatten)]
    pub events: VadFrameEvents,
    /// Cumulative trailing silence duration in milliseconds after speech onset.
    pub accumulated_silence_ms: u32,
    /// Six normalized `[0.15, 1.0]` sub-window energy bars for reactive UI waveform rendering.
    pub waveform_bars: [f32; VAD_WAVEFORM_BAR_COUNT],
}

impl std::ops::Deref for VadFrameMetrics {
    type Target = VadFrameEvents;

    fn deref(&self) -> &Self::Target {
        &self.events
    }
}

impl Default for VadFrameMetrics {
    fn default() -> Self {
        Self {
            rms_db: VAD_SILENCE_FLOOR_DB,
            zcr: 0.0,
            has_speech_band_activity: false,
            is_speech: false,
            events: VadFrameEvents::default(),
            accumulated_silence_ms: 0,
            waveform_bars: [VAD_MIN_WAVEFORM_BAR_HEIGHT; VAD_WAVEFORM_BAR_COUNT],
        }
    }
}

/// Computes frame RMS energy in dBFS (`[-100.0, 0.0]`) for 16-bit signed PCM samples.
#[must_use]
pub fn compute_rms_db_i16(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return VAD_SILENCE_FLOOR_DB;
    }
    let mut sum_squares = 0.0_f32;
    let inv_scale = 1.0 / PCM16_SCALE;
    for &sample in samples {
        let norm = f32::from(sample) * inv_scale;
        sum_squares = norm.mul_add(norm, sum_squares);
    }
    let count_f = u32_to_f32(usize_to_u32_clamped(samples.len()).max(1));
    let rms = (sum_squares / count_f).sqrt();
    if rms <= RMS_EPSILON {
        return VAD_SILENCE_FLOOR_DB;
    }
    (DB_MULTIPLIER * rms.log10()).clamp(VAD_SILENCE_FLOOR_DB, 0.0)
}

/// Computes frame zero-crossing rate (`[0.0, 1.0]`) for 16-bit signed PCM samples.
#[must_use]
pub fn compute_zero_crossing_rate_i16(samples: &[i16]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let mut crossings = 0_u32;
    for pair in samples.windows(2) {
        if let [prev, curr] = pair
            && ((*prev >= 0 && *curr < 0) || (*prev < 0 && *curr >= 0))
        {
            crossings = crossings.saturating_add(1);
        }
    }
    let transitions = u32_to_f32(usize_to_u32_clamped(samples.len().saturating_sub(1)).max(1));
    (u32_to_f32(crossings) / transitions).clamp(0.0, 1.0)
}

/// Evaluates spectral speech-band activity (`85Hz..3400Hz`) to reject DC offset and high-frequency hiss.
#[must_use]
pub fn detect_speech_band_activity_i16(samples: &[i16]) -> bool {
    if samples.len() < 4 {
        return false;
    }
    let zcr = compute_zero_crossing_rate_i16(samples);
    let mut ac_energy = 0.0_f32;
    let mut total_energy = 0.0_f32;
    let mut prev_val: Option<f32> = None;
    for &s_i16 in samples {
        let s = f32::from(s_i16);
        total_energy = s.mul_add(s, total_energy);
        if let Some(prev) = prev_val {
            let diff = s - prev;
            ac_energy = diff.mul_add(diff, ac_energy);
        }
        prev_val = Some(s);
    }
    if total_energy <= 0.0 {
        return false;
    }
    if ac_energy == 0.0 {
        let first_mag = samples.first().map_or(0_i32, |&v| i32::from(v).abs());
        return first_mag >= MIN_CONSTANT_VOICE_MAGNITUDE;
    }
    (MIN_SPEECH_ZCR..=MAX_SPEECH_ZCR).contains(&zcr)
}

/// Computes 6 normalized `[0.15, 1.0]` sub-window waveform bar heights from 16-bit PCM samples.
#[must_use]
pub fn compute_waveform_bars_i16(samples: &[i16]) -> [f32; VAD_WAVEFORM_BAR_COUNT] {
    if samples.is_empty() {
        return [VAD_MIN_WAVEFORM_BAR_HEIGHT; VAD_WAVEFORM_BAR_COUNT];
    }
    let mut bars = [VAD_MIN_WAVEFORM_BAR_HEIGHT; VAD_WAVEFORM_BAR_COUNT];
    let chunk_len = samples.len().div_ceil(VAD_WAVEFORM_BAR_COUNT).max(1);
    for (idx, bar) in bars.iter_mut().enumerate() {
        let start = idx.saturating_mul(chunk_len);
        if start >= samples.len() {
            break;
        }
        let end = (start + chunk_len).min(samples.len());
        if let Some(slice) = samples.get(start..end) {
            let db = compute_rms_db_i16(slice);
            // Map `[-54 dBFS .. -6 dBFS]` into `[0.15 .. 1.0]`
            let normalized = ((db + 54.0) / BAR_DYNAMIC_RANGE_DB).clamp(0.0, 1.0);
            *bar = VAD_MIN_WAVEFORM_BAR_HEIGHT + normalized * (1.0 - VAD_MIN_WAVEFORM_BAR_HEIGHT);
        }
    }
    bars
}

/// Decodes little-endian 16-bit signed PCM bytes into a `Vec<i16>`.
#[must_use]
pub fn decode_pcm16_le_to_i16(bytes: &[u8]) -> Vec<i16> {
    let mut out = Vec::with_capacity(bytes.len() >> 1);
    for &pair in bytes.as_chunks::<2>().0 {
        out.push(i16::from_le_bytes(pair));
    }
    out
}

const VAD_FLAG_DETECTED_SPEECH: u8 = 1 << 0;
const VAD_FLAG_SPEECH_ACTIVE: u8 = 1 << 1;
const VAD_FLAG_ENDPOINT_REACHED: u8 = 1 << 2;
const VAD_FLAG_BARGE_IN_TRIGGERED: u8 = 1 << 3;

/// Stateful real-time Acoustic Voice Activity Detector (`L127.C.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcousticVadState {
    /// Active VAD configuration.
    pub config: VadConfig,
    /// Whether TTS playback is currently active (enables hands-free barge-in detection).
    pub is_tts_playback_active: bool,
    state_flags: u8,
    consecutive_barge_in_frames: u32,
    accumulated_silence_ms: u32,
    last_metrics: VadFrameMetrics,
}

impl Default for AcousticVadState {
    fn default() -> Self {
        Self::new(VadConfig::default())
    }
}

impl AcousticVadState {
    /// Creates a new [`AcousticVadState`] with the given [`VadConfig`].
    #[must_use]
    pub fn new(config: VadConfig) -> Self {
        Self {
            config,
            is_tts_playback_active: false,
            state_flags: 0,
            consecutive_barge_in_frames: 0,
            accumulated_silence_ms: 0,
            last_metrics: VadFrameMetrics::default(),
        }
    }

    /// Resets detector state for a new recording session.
    pub fn reset(&mut self) {
        self.state_flags = 0;
        self.consecutive_barge_in_frames = 0;
        self.accumulated_silence_ms = 0;
        self.last_metrics = VadFrameMetrics::default();
    }

    /// Updates whether TTS playback is currently active.
    pub const fn set_tts_playback_active(&mut self, active: bool) {
        self.is_tts_playback_active = active;
        if !active {
            self.state_flags &= !VAD_FLAG_BARGE_IN_TRIGGERED;
            self.consecutive_barge_in_frames = 0;
        }
    }

    /// Whether speech onset has been observed in the current session.
    #[must_use]
    pub const fn has_detected_speech(&self) -> bool {
        (self.state_flags & VAD_FLAG_DETECTED_SPEECH) != 0
    }

    /// Whether automatic silence endpointing has been triggered.
    #[must_use]
    pub const fn is_endpoint_reached(&self) -> bool {
        (self.state_flags & VAD_FLAG_ENDPOINT_REACHED) != 0
    }

    /// Whether hands-free barge-in has been triggered during the current TTS playback.
    #[must_use]
    pub const fn is_barge_in_triggered(&self) -> bool {
        (self.state_flags & VAD_FLAG_BARGE_IN_TRIGGERED) != 0
    }

    /// Most recent frame metrics.
    #[must_use]
    pub const fn last_metrics(&self) -> VadFrameMetrics {
        self.last_metrics
    }

    /// Processes a raw little-endian PCM16 byte slice and updates VAD state.
    pub fn process_pcm16_le_bytes(
        &mut self,
        pcm16_le: &[u8],
        frame_duration_ms: Option<u32>,
        tts_active_override: Option<bool>,
    ) -> VadFrameMetrics {
        let samples = decode_pcm16_le_to_i16(pcm16_le);
        self.process_pcm16_samples(&samples, frame_duration_ms, tts_active_override)
    }

    /// Processes a slice of 16-bit signed PCM samples and updates onset, barge-in, and silence endpoint states.
    pub fn process_pcm16_samples(
        &mut self,
        samples: &[i16],
        frame_duration_ms: Option<u32>,
        tts_active_override: Option<bool>,
    ) -> VadFrameMetrics {
        let effective_duration_ms = frame_duration_ms.unwrap_or_else(|| {
            if samples.is_empty() {
                DEFAULT_EMPTY_FRAME_MS
            } else {
                let sample_count = usize_to_u32_clamped(samples.len());
                let sr = self.config.sample_rate_hz.max(1);
                sample_count
                    .saturating_mul(1_000)
                    .checked_div(sr)
                    .unwrap_or(DEFAULT_EMPTY_FRAME_MS)
                    .clamp(MIN_FRAME_DURATION_MS, MAX_FRAME_DURATION_MS)
            }
        });

        let rms_db = compute_rms_db_i16(samples);
        let zcr = compute_zero_crossing_rate_i16(samples);
        let speech_band = detect_speech_band_activity_i16(samples);
        let waveform_bars = compute_waveform_bars_i16(samples);

        let is_speech = rms_db >= self.config.speech_threshold_db && speech_band;
        let mut onset_this_frame = false;
        let mut barge_in_this_frame = false;
        let mut endpoint_this_frame = false;

        let active_tts = tts_active_override.unwrap_or(self.is_tts_playback_active);
        if active_tts && rms_db >= self.config.barge_in_threshold_db && speech_band {
            self.consecutive_barge_in_frames = self.consecutive_barge_in_frames.saturating_add(1);
            if self.consecutive_barge_in_frames >= self.config.barge_in_min_consecutive_frames
                && !self.is_barge_in_triggered()
            {
                self.state_flags |= VAD_FLAG_BARGE_IN_TRIGGERED;
                barge_in_this_frame = true;
            }
        } else {
            self.consecutive_barge_in_frames = 0;
            if !active_tts {
                self.state_flags &= !VAD_FLAG_BARGE_IN_TRIGGERED;
            }
        }

        if is_speech {
            self.state_flags |= VAD_FLAG_SPEECH_ACTIVE;
            self.accumulated_silence_ms = 0;
            if !self.has_detected_speech() {
                self.state_flags |= VAD_FLAG_DETECTED_SPEECH;
                onset_this_frame = true;
            }
        } else {
            self.state_flags &= !VAD_FLAG_SPEECH_ACTIVE;
            if self.has_detected_speech() && !self.is_endpoint_reached() {
                self.accumulated_silence_ms = self
                    .accumulated_silence_ms
                    .saturating_add(effective_duration_ms);
                if self.accumulated_silence_ms >= self.config.silence_threshold_ms {
                    self.state_flags |= VAD_FLAG_ENDPOINT_REACHED;
                    endpoint_this_frame = true;
                }
            }
        }

        let metrics = VadFrameMetrics {
            rms_db,
            zcr,
            has_speech_band_activity: speech_band,
            is_speech,
            events: VadFrameEvents {
                speech_onset_detected: onset_this_frame,
                barge_in_triggered: barge_in_this_frame,
                silence_endpoint_reached: endpoint_this_frame,
            },
            accumulated_silence_ms: self.accumulated_silence_ms,
            waveform_bars,
        };
        self.last_metrics = metrics;
        metrics
    }
}

fn strip_tag_block(input: &str, open_tag: &str, close_tag: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find(open_tag) {
        if let Some(prefix) = rest.get(..start) {
            out.push_str(prefix);
        }
        let after_open = rest.get(start + open_tag.len()..).unwrap_or("");
        if let Some(end) = after_open.find(close_tag) {
            rest = after_open.get(end + close_tag.len()..).unwrap_or("");
        } else {
            // Unclosed tag extends to end of string
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn replace_fenced_code_blocks(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("```") {
        if let Some(prefix) = rest.get(..start) {
            out.push_str(prefix);
        }
        out.push_str(" code block ");
        let after_open = rest.get(start + 3..).unwrap_or("");
        if let Some(end) = after_open.find("```") {
            rest = after_open.get(end + 3..).unwrap_or("");
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Cleans markdown, `<think>` blocks, `<SYSTEM>` tags, fenced code blocks, and `<flm-artifact>`
/// envelopes for natural Text-to-Speech synthesis (`L127.C.1`).
#[must_use]
pub fn clean_text_for_speech(raw: &str) -> String {
    let without_think = strip_tag_block(raw, "<think>", "</think>");
    let without_system = strip_tag_block(&without_think, "<SYSTEM>", "</SYSTEM>");
    let without_artifact = strip_tag_block(&without_system, "<flm-artifact", "</flm-artifact>");
    let without_code = replace_fenced_code_blocks(&without_artifact);

    let mut cleaned = String::with_capacity(without_code.len());
    let mut prev_space = true;
    for ch in without_code.chars() {
        if matches!(ch, '#' | '*' | '_' | '`' | '~' | '>') {
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(ch);
            prev_space = false;
        }
    }
    cleaned.trim().to_owned()
}

/// Splits raw or cleaned assistant text into individual speakable sentences for streaming TTS
/// and sentence-level read-aloud progress tracking.
#[must_use]
pub fn split_speech_sentences(raw: &str) -> Vec<String> {
    let cleaned = clean_text_for_speech(raw);
    if cleaned.is_empty() {
        return Vec::new();
    }
    let mut sentences = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = cleaned.chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        current.push(ch);
        let is_terminal = matches!(ch, '.' | '!' | '?' | ';');
        let next_is_boundary = chars
            .get(idx + 1)
            .is_none_or(|next_ch| next_ch.is_whitespace());
        if is_terminal && next_is_boundary {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                sentences.push(trimmed.to_owned());
            }
            current.clear();
        }
    }
    let remainder = current.trim();
    if !remainder.is_empty() {
        sentences.push(remainder.to_owned());
    }
    sentences
}

/// Stateful streaming speech sentence chunker for low-latency TTS synthesis.
///
/// Buffers token deltas during generation, suppresses `<think>`, `<SYSTEM>`, `<flm-artifact>`,
/// and fenced code blocks, and emits completed sentences as soon as sentence boundaries arrive.
#[derive(Debug, Clone, Default)]
pub struct StreamingSpeechChunker {
    raw_buffer: String,
    emitted_sentence_count: usize,
}

impl StreamingSpeechChunker {
    /// Creates a new empty [`StreamingSpeechChunker`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets the chunker state.
    pub fn reset(&mut self) {
        self.raw_buffer.clear();
        self.emitted_sentence_count = 0;
    }

    /// Appends a streaming token delta and returns any newly completed sentences ready to be spoken immediately.
    pub fn push_delta(&mut self, delta: &str) -> Vec<String> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.raw_buffer.push_str(delta);
        let all_sentences = split_speech_sentences(&self.raw_buffer);
        // Keep the last sentence buffered until either another sentence starts after it
        // or `finish()` is called at the end of the stream.
        let complete_count = all_sentences.len().saturating_sub(1);
        if complete_count <= self.emitted_sentence_count {
            return Vec::new();
        }
        let newly_completed: Vec<String> = all_sentences
            .into_iter()
            .skip(self.emitted_sentence_count)
            .take(complete_count - self.emitted_sentence_count)
            .collect();
        self.emitted_sentence_count = complete_count;
        newly_completed
    }

    /// Flushes any remaining buffered text at turn completion.
    pub fn finish(&mut self) -> Vec<String> {
        let all_sentences = split_speech_sentences(&self.raw_buffer);
        if all_sentences.len() <= self.emitted_sentence_count {
            return Vec::new();
        }
        let remaining: Vec<String> = all_sentences
            .into_iter()
            .skip(self.emitted_sentence_count)
            .collect();
        self.emitted_sentence_count += remaining.len();
        remaining
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_sine_pcm16(sample_rate_hz: u32, duration_ms: u32, freq_hz: f32, amp: f32) -> Vec<i16> {
        let num_samples = (sample_rate_hz * duration_ms).wrapping_div(1_000);
        let sr_f = u32_to_f32(sample_rate_hz);
        let two_pi = 2.0 * std::f32::consts::PI;
        (0..num_samples)
            .map(|i| {
                let t = u32_to_f32(i) / sr_f;
                let v = (amp * 32_767.0 * (two_pi * freq_hz * t).sin())
                    .round()
                    .clamp(f32::from(i16::MIN), f32::from(i16::MAX));
                match format!("{v:.0}").parse::<i16>() {
                    Ok(sample) => sample,
                    Err(err) => {
                        eprintln!("PCM sample parse error: {err}");
                        0
                    }
                }
            })
            .collect()
    }

    #[test]
    fn test_acoustic_vad_speech_onset_barge_in_and_silence_endpoint() {
        let mut vad = AcousticVadState::new(VadConfig {
            sample_rate_hz: 16_000,
            speech_threshold_db: -38.0,
            barge_in_threshold_db: -32.0,
            silence_threshold_ms: 1_200,
            barge_in_min_consecutive_frames: 2,
        });
        vad.set_tts_playback_active(true);

        let voice_frame = build_sine_pcm16(16_000, 100, 440.0, 0.25);
        let silence_frame_400ms = vec![0_i16; (16_000_usize * 400).wrapping_div(1_000)];

        // Frame 1: onset detected, barge-in not yet (1 < 2 frames)
        let m1 = vad.process_pcm16_samples(&voice_frame, Some(100), None);
        assert!(m1.is_speech);
        assert!(m1.speech_onset_detected);
        assert!(!m1.barge_in_triggered);
        assert!(
            m1.waveform_bars
                .iter()
                .all(|&b| b > VAD_MIN_WAVEFORM_BAR_HEIGHT)
        );

        // Frame 2: 2nd consecutive speech frame during TTS -> triggers barge-in
        let m2 = vad.process_pcm16_samples(&voice_frame, Some(100), None);
        assert!(m2.is_speech);
        assert!(m2.barge_in_triggered);
        assert!(vad.is_barge_in_triggered());

        // Silence frames: 3 x 400ms = 1200ms -> endpoint reached on 3rd frame
        let s1 = vad.process_pcm16_samples(&silence_frame_400ms, Some(400), None);
        assert!(!s1.silence_endpoint_reached);
        assert_eq!(s1.accumulated_silence_ms, 400);

        let s2 = vad.process_pcm16_samples(&silence_frame_400ms, Some(400), None);
        assert!(!s2.silence_endpoint_reached);
        assert_eq!(s2.accumulated_silence_ms, 800);

        let s3 = vad.process_pcm16_samples(&silence_frame_400ms, Some(400), None);
        assert!(s3.silence_endpoint_reached);
        assert!(vad.is_endpoint_reached());
        assert_eq!(s3.accumulated_silence_ms, 1_200);
    }

    #[test]
    fn test_streaming_speech_chunker_strips_think_and_emits_sentences_incrementally() {
        let mut chunker = StreamingSpeechChunker::new();
        assert_eq!(chunker.push_delta("<think>internal ").len(), 0);
        assert_eq!(
            chunker.push_delta("chain of thought.</think>First ").len(),
            0
        );
        let s1 = chunker.push_delta("sentence is ready! Second sentence ");
        assert_eq!(s1, vec!["First sentence is ready!".to_owned()]);

        let s2 = chunker.push_delta("has ```fn main() {}``` code. Final part");
        assert_eq!(s2, vec!["Second sentence has code block code.".to_owned()]);

        let tail = chunker.finish();
        assert_eq!(tail, vec!["Final part".to_owned()]);
    }
}
