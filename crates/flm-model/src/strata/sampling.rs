//! Sampler, XML `<tool_call>` parser, and Linux `/proc` RSS tracker (`L189.A`).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Sampling configuration for [`StrataSampler`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StrataSamplingParams {
    /// Sampling temperature (`<= 0.0` forces deterministic greedy argmax).
    pub temperature: f32,
    /// Keep only the `top_k` highest-logit tokens before softmax (`0` disables `top_k`).
    pub top_k: usize,
    /// Nucleus probability cutoff in `(0.0, 1.0]` (`>= 1.0` disables `top_p`).
    pub top_p: f32,
    /// Minimum probability relative to the top token in `[0.0, 1.0)` (`0.0` disables `min_p`).
    pub min_p: f32,
    /// Flat logit penalty subtracted once per previously seen token (`0.0` disables).
    pub presence_penalty: f32,
    /// Per-occurrence logit penalty subtracted `count * frequency_penalty` (`0.0` disables).
    pub frequency_penalty: f32,
    /// Multiplicative repetition penalty (`1.0` disables; `> 1.0` discourages repeats).
    pub repetition_penalty: f32,
    /// Deterministic 64-bit PRNG seed.
    pub seed: u64,
}

impl StrataSamplingParams {
    /// Deterministic greedy argmax configuration (`temperature = 0.0`).
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }

    /// Qwen3.8 / `qwen4exp` recommended stochastic sampling (`temp=1.0, top_p=0.95, top_k=20`).
    #[must_use]
    pub const fn qwen_default(seed: u64) -> Self {
        Self {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed,
        }
    }

    /// Returns `true` when sampling reduces to deterministic argmax (aside from optional penalties).
    #[inline]
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }
}

impl Default for StrataSamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

/// Deterministic `SplitMix64` stateful token sampler with reusable candidate scratch.
#[derive(Debug, Clone)]
pub struct StrataSampler {
    params: StrataSamplingParams,
    rng_state: u64,
    seen_counts: HashMap<u32, u32>,
    candidates: Vec<(u32, f32)>,
}

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MUL2: u64 = 0x94D0_49BB_1331_11EB;
/// Scale converting top 53 bits of a `u64` into `[0.0, 1.0)` in `f64` (`2^-53`).
const INV_TWO_POW_53: f64 = 1.0 / 9_007_199_254_740_992.0;

impl StrataSampler {
    /// Construct a new sampler for `params`.
    #[must_use]
    pub fn new(params: StrataSamplingParams) -> Self {
        Self {
            params,
            rng_state: params.seed ^ 0xA5A5_5A5A_C3C3_3C3C,
            seen_counts: HashMap::new(),
            candidates: Vec::new(),
        }
    }

    fn next_unit_f64(&mut self) -> f64 {
        self.rng_state = self.rng_state.wrapping_add(SPLITMIX_GAMMA);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_MUL1);
        z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_MUL2);
        z ^= z >> 31;
        super::num::u64_to_f64(z >> 11) * INV_TWO_POW_53
    }

    /// Record a generated token ID for subsequent repetition/presence/frequency penalties.
    #[inline]
    pub fn record_token(&mut self, token_id: u32) {
        let entry = self.seen_counts.entry(token_id).or_insert(0);
        *entry = entry.saturating_add(1);
    }

    fn apply_penalties(&self, logits: &mut [f32]) {
        let has_pen = self.params.presence_penalty != 0.0
            || self.params.frequency_penalty != 0.0
            || (self.params.repetition_penalty - 1.0).abs() > f32::EPSILON;
        if !has_pen || self.seen_counts.is_empty() {
            return;
        }
        let rep = self.params.repetition_penalty;
        for (&tok, &count) in &self.seen_counts {
            let Some(slot) = logits.get_mut(tok as usize) else {
                continue;
            };
            if !slot.is_finite() {
                continue;
            }
            if (rep - 1.0).abs() > f32::EPSILON && rep > 0.0 {
                if *slot > 0.0 {
                    *slot /= rep;
                } else {
                    *slot *= rep;
                }
            }
            *slot -= self.params.presence_penalty
                + super::num::u32_to_f32(count) * self.params.frequency_penalty;
        }
    }

    /// Sample one token ID from `logits` (applying penalties in place) and record it.
    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        self.apply_penalties(logits);
        if self.params.is_greedy() {
            let chosen = argmax_tie_lowest(logits);
            self.record_token(chosen);
            return chosen;
        }

        self.candidates.clear();
        self.candidates.reserve(logits.len());
        for (idx, &val) in logits.iter().enumerate() {
            if val.is_finite() {
                let id_u32 = super::num::low_u32(idx as u64);
                self.candidates.push((id_u32, val));
            }
        }
        if self.candidates.is_empty() {
            return 0;
        }

        let cmp_desc =
            |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        if self.params.top_k > 0 && self.params.top_k < self.candidates.len() {
            let k = self.params.top_k;
            self.candidates.select_nth_unstable_by(k - 1, cmp_desc);
            self.candidates.truncate(k);
        }
        self.candidates.sort_unstable_by(cmp_desc);

        let Some(&(first_id, first_logit)) = self.candidates.first() else {
            return 0;
        };
        let inv_temp = 1.0 / f64::from(self.params.temperature);
        let max_logit = f64::from(first_logit);
        let mut sum = 0.0f64;
        for cand in &mut self.candidates {
            let p = ((f64::from(cand.1) - max_logit) * inv_temp).exp();
            cand.1 = super::num::f64_to_f32(p);
            sum += p;
        }
        if sum <= 0.0 || !sum.is_finite() {
            self.record_token(first_id);
            return first_id;
        }
        let inv_sum = super::num::f64_to_f32(1.0 / sum);
        for cand in &mut self.candidates {
            cand.1 *= inv_sum;
        }

        // Apply `min_p` relative to the highest probability.
        if self.params.min_p > 0.0
            && self.candidates.len() > 1
            && let Some(top) = self.candidates.first()
        {
            let floor = top.1 * self.params.min_p;
            let keep = self
                .candidates
                .iter()
                .take_while(|c| c.1 >= floor)
                .count()
                .max(1);
            self.candidates.truncate(keep);
        }

        // Apply `top_p` nucleus cutoff.
        if self.params.top_p > 0.0 && self.params.top_p < 1.0 && self.candidates.len() > 1 {
            let mut cum = 0.0f64;
            let mut keep = self.candidates.len();
            for (i, cand) in self.candidates.iter().enumerate() {
                cum += f64::from(cand.1);
                if cum >= f64::from(self.params.top_p) {
                    keep = i + 1;
                    break;
                }
            }
            self.candidates.truncate(keep.max(1));
        }

        let norm_sum: f64 = self.candidates.iter().map(|c| f64::from(c.1)).sum();
        let draw = self.next_unit_f64() * norm_sum;
        let mut acc = 0.0f64;
        let mut chosen = first_id;
        for &(id, p) in &self.candidates {
            acc += f64::from(p);
            if draw <= acc {
                chosen = id;
                break;
            }
        }
        self.record_token(chosen);
        chosen
    }
}

/// Deterministic argmax over `logits`, breaking exact ties toward the lowest token ID.
#[must_use]
pub fn argmax_tie_lowest(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    super::num::low_u32(best_idx as u64)
}

/// Parsed Qwen3.8 / `qwen4exp` XML tool invocation (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrataParsedToolCall {
    /// Function name from `<function=...>`.
    pub name: String,
    /// Ordered `(parameter_name, parameter_value)` pairs.
    pub arguments: Vec<(String, String)>,
}

/// Extract all Qwen3.8 XML `<tool_call>...</tool_call>` invocations from an assistant response (`L189.A`).
#[must_use]
pub fn parse_strata_tool_calls(text: &str) -> Vec<StrataParsedToolCall> {
    const OPEN_CALL: &str = "<tool_call>";
    const CLOSE_CALL: &str = "</tool_call>";
    const OPEN_FN: &str = "<function=";
    const CLOSE_FN: &str = "</function>";
    const OPEN_PARAM: &str = "<parameter=";
    const CLOSE_PARAM: &str = "</parameter>";

    let mut calls = Vec::new();
    let mut cursor = text;
    while let Some(s_idx) = cursor.find(OPEN_CALL) {
        let after_open = &cursor[s_idx + OPEN_CALL.len()..];
        let Some(e_idx) = after_open.find(CLOSE_CALL) else {
            break;
        };
        let block = after_open[..e_idx].trim();
        cursor = &after_open[e_idx + CLOSE_CALL.len()..];

        let Some(fn_pos) = block.find(OPEN_FN) else {
            continue;
        };
        let fn_rest = &block[fn_pos + OPEN_FN.len()..];
        let Some(gt_pos) = fn_rest.find('>') else {
            continue;
        };
        let fn_name = fn_rest[..gt_pos].trim().to_owned();
        let body_full = &fn_rest[gt_pos + 1..];
        let body = match body_full.find(CLOSE_FN) {
            Some(end) => &body_full[..end],
            None => body_full,
        };

        let mut args = Vec::new();
        let mut p_cur = body;
        while let Some(p_pos) = p_cur.find(OPEN_PARAM) {
            let p_rest = &p_cur[p_pos + OPEN_PARAM.len()..];
            let Some(p_gt) = p_rest.find('>') else {
                break;
            };
            let p_name = p_rest[..p_gt].trim().to_owned();
            let val_rest = &p_rest[p_gt + 1..];
            let Some(p_end) = val_rest.find(CLOSE_PARAM) else {
                break;
            };
            let raw_val = &val_rest[..p_end];
            let trimmed_val = raw_val
                .strip_prefix('\n')
                .unwrap_or(raw_val)
                .strip_suffix('\n')
                .unwrap_or(raw_val)
                .to_owned();
            args.push((p_name, trimmed_val));
            p_cur = &val_rest[p_end + CLOSE_PARAM.len()..];
        }
        if !fn_name.is_empty() {
            calls.push(StrataParsedToolCall {
                name: fn_name,
                arguments: args,
            });
        }
    }
    calls
}

/// Snapshot of live process resident memory from `/proc/self/status` on Linux / Android (`L189.A`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrataProcessMemory {
    /// Current resident set size (`VmRSS`) in bytes.
    pub vm_rss_bytes: u64,
    /// Lifetime peak resident set size (`VmHWM`) in bytes.
    pub vm_hwm_bytes: u64,
    /// Anonymous heap resident bytes (`RssAnon`).
    pub rss_anon_bytes: u64,
    /// File-backed page-cache resident bytes (`RssFile`).
    pub rss_file_bytes: u64,
    /// Swapped-out bytes (`VmSwap`).
    pub vm_swap_bytes: u64,
}

/// Sample `/proc/self/status` on Linux/Android (`0` fields on non-Linux targets).
#[must_use]
pub fn sample_process_memory() -> StrataProcessMemory {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let text = match std::fs::read_to_string("/proc/self/status") {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, "unable to read /proc/self/status");
                return StrataProcessMemory::default();
            }
        };
        parse_proc_status_memory(&text)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        StrataProcessMemory::default()
    }
}

/// Parse `VmRSS`, `VmHWM`, `RssAnon`, `RssFile`, and `VmSwap` (in KiB) from `/proc/<pid>/status`.
#[must_use]
pub fn parse_proc_status_memory(status_text: &str) -> StrataProcessMemory {
    const KIB: u64 = 1_024;
    let mut mem = StrataProcessMemory::default();
    for line in status_text.lines() {
        let mut it = line.split_whitespace();
        let (Some(key), Some(val_str)) = (it.next(), it.next()) else {
            continue;
        };
        let Ok(kib) = val_str.parse::<u64>() else {
            continue;
        };
        let bytes = kib.saturating_mul(KIB);
        match key {
            "VmRSS:" => mem.vm_rss_bytes = bytes,
            "VmHWM:" => mem.vm_hwm_bytes = bytes,
            "RssAnon:" => mem.rss_anon_bytes = bytes,
            "RssFile:" => mem.rss_file_bytes = bytes,
            "VmSwap:" => mem.vm_swap_bytes = bytes,
            _ => {}
        }
    }
    mem
}
