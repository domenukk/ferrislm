//! `--pp` / `--tg` / `--pg` sweep resolution, clean templated prompt synthesis, and control-tag
//! output filtering for `flm bench <inkling_dir>`.

#![forbid(unsafe_code)]

use flm_common::{Error, Result};

use super::{
    super::bench::{LlamaBenchFlags, parse_pg_pairs, parse_usize_csv},
    BENCHMARK_DEFAULT_PROMPT, InklingCliStreamFilter, prepare_inkling_run_prompt,
};

const FLAG_PP: &str = "--pp";
const FLAG_TG: &str = "--tg";
const BENCHMARK_SYNTHETIC_LEAD: &str =
    include_str!("../../../prompts/inkling_synthetic_bench_lead.tmpl.md").trim_ascii();
const SYNTHETIC_BENCH_SEGMENT: &str = concat!(
    " Streaming inference overlaps storage bandwidth, cache residency, ",
    "and matrix compute across active experts."
);
const SYNTHETIC_BENCH_WORDS: &[&str] = &[
    "memory", "compute", "cache", "router", "expert", "kernel", "layer", "token",
];

/// Resolved `--pp` / `--tg` / `--pg` / `--output` parameters for an Inkling benchmark run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedInklingBenchSweep {
    /// Optional target prompt-processing token length from the first `--pp` / `--pg` entry.
    pub n_pp: Option<usize>,
    /// Timed decode token count from the first `--tg` / `--pg` entry (or `opts.tokens`).
    pub n_tg: usize,
    /// Whether `--output json` / `jsonl` explicitly requested JSON output.
    pub output_json: bool,
}

/// Resolves `--pp`, `--tg`, `--pg`, and `--output` flags from [`LlamaBenchFlags`] for `Inkling`.
///
/// Forwards the first `--tg` value to `n_tg` and the first `--pp` value to `n_pp`.
///
/// # Errors
/// Returns [`Error::Config`] if any flag list is empty, specifies `0`, or uses an unsupported format.
pub fn resolve_inkling_bench_sweep(
    llama_bench: &LlamaBenchFlags,
    default_tg: usize,
) -> Result<ResolvedInklingBenchSweep> {
    let mut n_pp: Option<usize> = None;
    let mut n_tg: Option<usize> = None;

    if let Some(raw_pg) = llama_bench.pg.as_deref() {
        let pairs = parse_pg_pairs(raw_pg)?;
        if let Some(first) = pairs.first() {
            if first.n_prompt == 0 || first.n_gen == 0 {
                return Err(Error::Config(
                    "--pg prompt and generation counts must be >= 1 for Inkling benchmark"
                        .to_owned(),
                ));
            }
            n_pp = Some(first.n_prompt);
            n_tg = Some(first.n_gen);
        }
    }
    if let Some(raw_pp) = llama_bench.pp.as_deref() {
        let pps = parse_usize_csv(raw_pp, FLAG_PP)?;
        let Some(&first_pp) = pps.first() else {
            return Err(Error::Config("--pp list cannot be empty".to_owned()));
        };
        if first_pp == 0 {
            return Err(Error::Config(
                "--pp must be >= 1 for Inkling benchmark".to_owned(),
            ));
        }
        n_pp = Some(first_pp);
    }
    if let Some(raw_tg) = llama_bench.tg.as_deref() {
        let tgs = parse_usize_csv(raw_tg, FLAG_TG)?;
        let Some(&first_tg) = tgs.first() else {
            return Err(Error::Config("--tg list cannot be empty".to_owned()));
        };
        if first_tg == 0 {
            return Err(Error::Config(
                "--tg must be >= 1 for Inkling benchmark".to_owned(),
            ));
        }
        n_tg = Some(first_tg);
    }
    let output_json = match llama_bench.output.as_deref() {
        Some(fmt) if fmt.eq_ignore_ascii_case("json") || fmt.eq_ignore_ascii_case("jsonl") => true,
        Some(fmt)
            if fmt.eq_ignore_ascii_case("md")
                || fmt.eq_ignore_ascii_case("markdown")
                || fmt.eq_ignore_ascii_case("text") =>
        {
            false
        }
        Some(other) => {
            return Err(Error::Config(format!(
                "unsupported --output format '{other}' for Inkling benchmark (expected 'json' or 'md')"
            )));
        }
        None => false,
    };

    Ok(ResolvedInklingBenchSweep {
        n_pp,
        n_tg: n_tg.unwrap_or_else(|| default_tg.max(1)),
        output_json,
    })
}

/// Synthesizes a clean Inkling-2 chat-templated prompt (thinking off) of approximately
/// `target_tokens` tokens using the real tokenizer callback `count_tokens`.
///
/// # Errors
/// Propagates template rendering or tokenizer errors.
pub fn synthesize_inkling_bench_prompt_with_counter<F>(
    target_tokens: usize,
    mut count_tokens: F,
) -> Result<String>
where
    F: FnMut(&str) -> Result<usize>,
{
    let target = target_tokens.max(1);
    let base_templated = prepare_inkling_run_prompt(BENCHMARK_DEFAULT_PROMPT, false)?;
    let base_count = count_tokens(&base_templated)?;
    if target <= base_count {
        return Ok(base_templated);
    }

    let mut body = String::from(BENCHMARK_SYNTHETIC_LEAD);
    let mut templated = prepare_inkling_run_prompt(&body, false)?;
    let mut cur_tokens = count_tokens(&templated)?;
    if cur_tokens >= target {
        return Ok(templated);
    }

    let mut one_seg_body = body.clone();
    one_seg_body.push_str(SYNTHETIC_BENCH_SEGMENT);
    let one_seg_templated = prepare_inkling_run_prompt(&one_seg_body, false)?;
    let one_seg_tokens = count_tokens(&one_seg_templated)?;
    let seg_delta = one_seg_tokens.saturating_sub(cur_tokens).max(1);

    let remaining = target.saturating_sub(cur_tokens);
    let est_segs = remaining.div_euclid(seg_delta);
    if est_segs > 0 {
        body.reserve(est_segs.saturating_mul(SYNTHETIC_BENCH_SEGMENT.len()));
        for _ in 0..est_segs {
            body.push_str(SYNTHETIC_BENCH_SEGMENT);
        }
        templated = prepare_inkling_run_prompt(&body, false)?;
        cur_tokens = count_tokens(&templated)?;
    }

    while cur_tokens.saturating_add(seg_delta) <= target {
        body.push_str(SYNTHETIC_BENCH_SEGMENT);
        let next_templated = prepare_inkling_run_prompt(&body, false)?;
        let next_tokens = count_tokens(&next_templated)?;
        if next_tokens <= cur_tokens {
            break;
        }
        templated = next_templated;
        cur_tokens = next_tokens;
    }

    let mut word_idx = 0usize;
    while cur_tokens < target {
        let Some(&word) = SYNTHETIC_BENCH_WORDS.get(word_idx % SYNTHETIC_BENCH_WORDS.len()) else {
            break;
        };
        body.push(' ');
        body.push_str(word);
        let next_templated = prepare_inkling_run_prompt(&body, false)?;
        let next_tokens = count_tokens(&next_templated)?;
        if next_tokens <= cur_tokens {
            break;
        }
        templated = next_templated;
        cur_tokens = next_tokens;
        word_idx = word_idx.saturating_add(1);
    }

    Ok(templated)
}

/// Resolves the final Inkling-2 benchmark prompt:
/// - Explicit `-p` / `--prompt` is wrapped via `prepare_inkling_run_prompt(..., false)` (preserving preformatted frames).
/// - Otherwise, when `--pp <N>` is set, synthesizes a clean templated prompt of `~N` tokens.
/// - Otherwise, wraps `BENCHMARK_DEFAULT_PROMPT` via `prepare_inkling_run_prompt(..., false)`.
///
/// # Errors
/// Propagates template rendering or tokenizer counting errors.
pub fn resolve_inkling_bench_prompt_with_counter<F>(
    explicit_prompt: Option<&str>,
    target_pp: Option<usize>,
    count_tokens: F,
) -> Result<String>
where
    F: FnMut(&str) -> Result<usize>,
{
    if let Some(raw_prompt) = explicit_prompt {
        return prepare_inkling_run_prompt(raw_prompt, false);
    }
    if let Some(pp) = target_pp {
        return synthesize_inkling_bench_prompt_with_counter(pp, count_tokens);
    }
    prepare_inkling_run_prompt(BENCHMARK_DEFAULT_PROMPT, false)
}

/// Strips Inkling-2 `<|...|>` control tags and hidden thinking frames from benchmark output text
/// using `InklingCliStreamFilter::new(false)`.
#[must_use]
pub fn filter_inkling_bench_generated_text(raw_generated: &str) -> String {
    let mut filter = InklingCliStreamFilter::new(false);
    let mut cleaned = filter.push_chunk(raw_generated);
    cleaned.push_str(&filter.finish());
    cleaned.trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn whitespace_token_count(text: &str) -> usize {
        text.split_whitespace().count()
    }

    #[test]
    fn resolve_inkling_bench_sweep_forwards_first_pp_tg_pg_and_output() {
        let flags = LlamaBenchFlags {
            pp: Some("512,1024".to_owned()),
            tg: Some("64,128".to_owned()),
            output: Some("json".to_owned()),
            ..LlamaBenchFlags::default()
        };
        let sweep = resolve_inkling_bench_sweep(&flags, 128).expect("resolve --pp --tg");
        assert_eq!(sweep.n_pp, Some(512));
        assert_eq!(sweep.n_tg, 64);
        assert!(sweep.output_json);

        let pg_flags = LlamaBenchFlags {
            pg: Some("256,32;512,64".to_owned()),
            ..LlamaBenchFlags::default()
        };
        let pg_sweep = resolve_inkling_bench_sweep(&pg_flags, 128).expect("resolve --pg");
        assert_eq!(pg_sweep.n_pp, Some(256));
        assert_eq!(pg_sweep.n_tg, 32);
        assert!(!pg_sweep.output_json);

        let bad_pp = LlamaBenchFlags {
            pp: Some("0".to_owned()),
            ..LlamaBenchFlags::default()
        };
        assert!(resolve_inkling_bench_sweep(&bad_pp, 128).is_err());

        let bad_tg = LlamaBenchFlags {
            tg: Some("0".to_owned()),
            ..LlamaBenchFlags::default()
        };
        assert!(resolve_inkling_bench_sweep(&bad_tg, 128).is_err());

        let bad_fmt = LlamaBenchFlags {
            output: Some("sql".to_owned()),
            ..LlamaBenchFlags::default()
        };
        assert!(resolve_inkling_bench_sweep(&bad_fmt, 128).is_err());
    }

    #[test]
    fn resolve_inkling_bench_prompt_wraps_default_and_synthesizes_clean_pp_prompt() {
        let default_prompt = resolve_inkling_bench_prompt_with_counter(None, None, |s| {
            Ok(whitespace_token_count(s))
        })
        .expect("default prompt");
        assert!(default_prompt.contains("<|message_system|>"));
        assert!(default_prompt.contains("Thinking effort level: 0"));
        assert!(default_prompt.contains("<|message_user|>"));
        assert!(default_prompt.contains(BENCHMARK_DEFAULT_PROMPT));

        let target_pp = 64usize;
        let synth = resolve_inkling_bench_prompt_with_counter(None, Some(target_pp), |s| {
            Ok(whitespace_token_count(s))
        })
        .expect("synthetic --pp prompt");
        assert!(synth.contains("<|message_system|>"));
        assert!(synth.contains("Thinking effort level: 0"));
        assert!(synth.contains("<|message_user|>"));
        let counted = whitespace_token_count(&synth);
        assert!(
            counted >= target_pp && counted <= target_pp + 4,
            "synthesized prompt token count {counted} should closely match target {target_pp}"
        );

        // Explicit `-p` takes precedence over `--pp` and is wrapped cleanly.
        let explicit = resolve_inkling_bench_prompt_with_counter(
            Some("List three prime numbers."),
            Some(512),
            |s| Ok(whitespace_token_count(s)),
        )
        .expect("explicit -p prompt");
        assert!(explicit.contains("List three prime numbers."));
        assert!(explicit.contains("<|message_user|>"));
        assert!(!explicit.contains("Streaming inference overlaps"));
    }

    #[test]
    fn filter_inkling_bench_generated_text_strips_control_tags_and_thinking() {
        let raw = concat!(
            "<|message_model|><|content_thinking|>Internal chain of thought.<|end_message|>",
            "<|message_model|><|content_text|>The capital of France is Paris.<|end_message|>",
            "<|content_model_end_sampling|>"
        );
        let cleaned = filter_inkling_bench_generated_text(raw);
        assert_eq!(cleaned, "The capital of France is Paris.");
        assert!(!cleaned.contains("<|"));
        assert!(!cleaned.contains("Internal chain"));

        // Truncated trailing control token at decode budget boundary must never leak `<|`.
        let truncated = "<|message_model|><|content_text|>Paris is the capital.<|end_mes";
        let cleaned_trunc = filter_inkling_bench_generated_text(truncated);
        assert_eq!(cleaned_trunc, "Paris is the capital.");
        assert!(!cleaned_trunc.contains("<|"));
    }
}
