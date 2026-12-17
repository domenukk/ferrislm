#![doc = include_str!("../README.md")]
//! Unified Command-Line Interface & Server Entry Point for ferrisLM.
#![deny(unsafe_code)]

pub mod backend;
pub mod banner;
pub mod cmd;
pub mod mascot;
pub mod rusage;

pub use backend::{BackendKind, init_context, load_engine, load_engine_with_context};
pub use cmd::{
    ALL_STAGES, AdapterSubcommand, BenchTtftArgs, CHUNK_SIZE_256, CHUNK_SIZE_2048, CHUNK_SPAN_NAME,
    ChromeTraceDocument, ChromeTraceEvent, DesktopCliDeviceBridge, EvalCliArgs, ExportCliArgs,
    ExportGgufOptions, HardwareCompatibilityBadge, InitArgs, InitOnboardingReport,
    MAX_TURN2_TO_TURN1_TTFT_RATIO, MAX_WARM_LAUNCH_PIPELINE_COMPILES,
    MIN_CHUNK_2048_TO_256_THROUGHPUT_RATIO, OnboardingPathway, PHASE_FIRST_SAMPLE, PHASE_MOUNT,
    PHASE_PREFILL, PHASE_PREFIX_LOOKUP, PHASE_PREPARE, PHASE_RESTORE, PHASE_WARM_UP,
    PrefillChunkTraceRecord, QuantizeCliArgs, RecordedTraceSpan, RemoteProviderPreset, ReplayArgs,
    ReplayMode, ReplaySummaryReport, TRACE_PHASE_NAMES, TRACE_ROOT_SPAN_NAME,
    TTFT_BENCH_MAX_NEW_TOKENS, TTFT_STAGE_PASTE_16K_TARGET_TOKENS, TTFT_STAGE_TOOL_LOOP_STEPS,
    TTFT_STAGE_TURN5_TURNS, TtftBenchMeasurement, TtftBenchMprRecord, TtftBenchStage,
    TtftRatioTargetKind, TtftRatioTargetSpec, TtftStageResult, TtftTargetCheckReport,
    TtftTargetViolation, breakdown_prefill_tok_per_sec, build_ttft_chrome_trace,
    default_synthetic_ttft_breakdown, evaluate_ttft_ratio_targets, export_model_dir_to_gguf,
    export_model_dir_to_gguf_with_options, export_model_to_gguf, export_ttft_chrome_trace_json,
    new_suffix_tokens, record_ttft_breakdown_tracing_spans, run_adapter_cmd, run_bench_ttft,
    run_export_cmd, run_export_gguf, run_init, run_quantize_cmd, run_replay, run_ttft_bench_check,
    run_ttft_bench_check_from_json_path, run_ttft_bench_check_with_spec,
    run_ttft_scripted_chat_bench, synthesize_chunks_from_breakdown, total_ttft_duration,
    validate_ttft_chrome_trace_nesting, validate_ttft_mpr_record, verify_gguf_import,
    write_ttft_mpr_record,
};
#[cfg(feature = "train")]
pub use cmd::{run_adapter_convert_cmd, run_adapter_merge_cmd, run_eval_cmd};
pub use mascot::{
    ColorMode, FerrisCliMood, render_default_ferris_cli_banner, render_ferris_cli_banner,
    render_ferris_cli_mascot,
};
pub mod output;
pub mod project_context;
pub mod repl_editor;
pub use output::{
    ENV_LOG_FILE, ENV_LOG_LEVEL, LogLevel, init_tracing, resolve_log_file, resolve_log_level,
};
pub use project_context::{
    ProjectContext, collect_project_context, collect_project_instructions,
    discover_project_context, get_git_recent_commits, get_git_status,
};
pub use repl_editor::raw_terminal_io;
pub mod terminal_markdown;
pub use terminal_markdown::{
    BRAILLE_SPINNER_FRAMES, BrailleSpinner, TerminalMarkdownStreamer, resolve_stdout_color,
};
pub mod tui_views;
