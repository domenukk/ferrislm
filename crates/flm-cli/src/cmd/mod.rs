//! Subcommand implementations for the Flm CLI.

pub mod supervise;

pub mod agent;
pub mod agent_approval;
pub mod bench;
pub mod chat;
pub mod config;
pub mod cpu;
pub mod create;
pub mod device;
pub mod device_cmd;
pub mod doctor;
pub mod download;
pub mod eval;
pub mod init;
pub mod inkling_cmd;
pub mod inspect;
pub mod mcp;
pub mod permissions_cmd;
pub mod quantize;
pub mod quantize_eval;
pub mod repack;
pub mod replay;
/// Review subcommand.
pub mod review;
pub mod run;
pub mod serve;
pub mod serve_layer_range;
pub mod serve_speculative;
pub mod serve_strata_shard;
pub mod state_cmd;
pub mod status_cmd;
pub mod strata_cmd;
pub mod strata_remote;
pub mod strip_vision;
pub mod tasks_cmd;
pub mod tool_stream_renderer;
pub mod tool_tracker;
pub mod tui_dashboard;
pub mod turn_driver;
pub mod verify;
pub mod workspace_cmd;

pub use agent::{
    AgentArgs, DEFAULT_HEADLESS_MAX_TURNS, HeadlessAgentReport, TerminalApprovalDecision,
    TerminalApprovalProvider, colorize_unified_diff, format_agent_event, handle_chat_approval,
    map_agent_messages_to_chat, parse_approval_response, parse_terminal_approval_decision,
    render_approval_prompt, render_tool_diff, run_agent, run_agent_with_remote,
    run_agent_with_remote_and_resume, run_headless_agent_with_backend,
    run_headless_agent_with_backend_and_resume,
};
pub use bench::{
    ALL_STAGES, BaselineComparisonTable, BenchKvCacheArgs, BenchKvCacheCliReport, BenchOpsArgs,
    BenchOptions, BenchSchedulerArgs, BenchStreamMoeArgs, BenchTiersArgs, BenchTtftArgs,
    BenchVisionArgs, BenchmarkReport, BrowserBenchOptions, BrowserBenchReport, BrowserProvenance,
    CHUNK_SIZE_256, CHUNK_SIZE_2048, CHUNK_SPAN_NAME, ChromeTraceDocument, ChromeTraceEvent,
    ComparisonRow, DEFAULT_BASELINE_PATH, DEFAULT_BROWSER_ADAPTER, DEFAULT_BROWSER_BENCH_COMMAND,
    DEFAULT_BROWSER_NAME, DEFAULT_BROWSER_SLOT_BUDGET, DEFAULT_BROWSER_WORKLOAD,
    DEFAULT_COMPARISON_PATH, DEFAULT_MOE_PREFETCH_SLOT_BUDGETS,
    DEFAULT_SCHEDULER_SHARED_PREFIX_TOKENS, ExecutionPath, FourTierPerfMatrixReport, HEADER_METRIC,
    HEADER_PYTHON_MLX, HEADER_RUST_FLM, HEADER_SPEEDUP_DIFF, HEADER_UNIT, KEY_ATTENTION,
    KEY_GATHER_QMV_4BIT, KEY_NORM_AND_ELEMENTWISE, KEY_QMV_4BIT, MAX_TURN2_TO_TURN1_TTFT_RATIO,
    MAX_WARM_LAUNCH_PIPELINE_COMPILES, METRIC_DECODE_LATENCY, METRIC_DECODE_THROUGHPUT,
    METRIC_DISK_TRAFFIC, METRIC_EXPERT_CACHE_HIT_RATE, METRIC_KERNEL_ATTENTION,
    METRIC_KERNEL_GATHER_QMV_4BIT, METRIC_KERNEL_NORM_ELEMENTWISE, METRIC_KERNEL_QMV_4BIT,
    METRIC_PEAK_GPU_RAM, METRIC_PEAK_HOST_RSS, METRIC_PREFILL_LATENCY, METRIC_PREFILL_THROUGHPUT,
    METRIC_PREROUTER_HIT_RATE, METRIC_T1_CLIP_FIRES, MIN_CHUNK_2048_TO_256_THROUGHPUT_RATIO,
    MoePrefetchBenchOptions, MoePrefetchBenchReport, PHASE_FIRST_SAMPLE, PHASE_MOUNT,
    PHASE_PREFILL, PHASE_PREFIX_LOOKUP, PHASE_PREPARE, PHASE_RESTORE, PHASE_WARM_UP,
    PairedModelKvReport, PrefillChunkTraceRecord, Provenance, RecordedTraceSpan, STATUS_CLEAN,
    SmartTierSchedulerBenchReport, StreamMoeBudgetEntry, StreamMoeBudgetsReport, TITLE_COMPARISON,
    TRACE_PHASE_NAMES, TRACE_ROOT_SPAN_NAME, TTFT_BENCH_MAX_NEW_TOKENS,
    TTFT_STAGE_PASTE_16K_TARGET_TOKENS, TTFT_STAGE_TOOL_LOOP_STEPS, TTFT_STAGE_TURN5_TURNS,
    TierPerfEntry, TtftBenchMeasurement, TtftBenchMprRecord, TtftBenchStage, TtftRatioTargetKind,
    TtftRatioTargetSpec, TtftStageResult, TtftTargetCheckReport, TtftTargetViolation, UNIT_FIRES,
    UNIT_MB, UNIT_MB_PER_TOK, UNIT_MS, UNIT_PERCENT, UNIT_TOK_PER_SEC, VisionBenchEntry,
    VisionTiersBenchReport, breakdown_prefill_tok_per_sec, build_ttft_chrome_trace,
    compare_with_baseline, default_synthetic_ttft_breakdown, evaluate_ttft_ratio_targets,
    export_ttft_chrome_trace_json, format_moe_prefetch_json, format_moe_prefetch_markdown,
    generate_baseline, load_baseline_report, new_suffix_tokens, print_comparison_table,
    profile_decode_step_timestamps, publish_comparison_markdown, record_decode_step_profile,
    record_ttft_breakdown_tracing_spans, run_bench, run_bench_kv_cache, run_bench_ops,
    run_bench_scheduler, run_bench_scheduler_with_prefix_len, run_bench_stream_moe,
    run_bench_tiers, run_bench_ttft, run_bench_vision, run_bench_with_options,
    run_browser_benchmark, run_direct_io_bench_cli, run_moe_prefetch_benchmark,
    run_moe_prefetch_benchmark_with_backend, run_ttft_bench_check,
    run_ttft_bench_check_from_json_path, run_ttft_bench_check_with_spec,
    run_ttft_scripted_chat_bench, save_baseline_report, synthesize_chunks_from_breakdown,
    total_ttft_duration, validate_ttft_chrome_trace_nesting, validate_ttft_mpr_record,
    verify_against_baseline, write_ttft_mpr_record,
};
pub use chat::{
    ChatArgs, CliSessionResumeOptions, ExtractedPromptMedia, PsModelEntry, PsResponse,
    build_user_input_with_dropped_media, extract_dropped_media_from_prompt, format_ps_table,
    handle_slash_command, is_cli_exit_command, is_dropped_file_start,
    load_resumed_headless_messages, normalize_dropped_file_path, persist_active_cli_session,
    persist_headless_agent_trajectory, query_ps_endpoint_async, query_ps_endpoint_with_auth_async,
    resolve_or_resume_cli_conversation, run_chat, run_chat_with_resume_options,
    stop_model_endpoint_async, stop_model_endpoint_with_auth_async, unwrap_triple_quoted_prompt,
    verify_media_magic_bytes,
};
pub use config::{ConfigSubcommand, run_config_command, run_config_command_with_loader};
pub use create::{CreateCliArgs, execute_create_from_modelfile, run_create_cmd};
pub use device::{DesktopCliDeviceBridge, classify_millicelsius, parse_meminfo_available_bytes};
pub use device_cmd::{DeviceCliArgs, DeviceSubcommand, execute_device_command, run_device_cmd};
pub use doctor::{DoctorCliArgs, run_doctor_cmd};
pub use download::{
    DownloadArgs, cancel_download, format_download_progress_redraw, resolve_cli_shard_filter,
    run_download,
};
pub use init::{
    DEFAULT_AGENT_TOML_FILENAME, DEFAULT_LOCAL_MODEL, HardwareCompatibilityBadge, InitArgs,
    InitOnboardingReport, OnboardingPathway, RemoteProviderPreset,
    evaluate_official_model_compatibility, normalize_huggingface_source, run_init,
    validate_local_checkpoint_dir,
};
pub use inspect::{InspectArgs, run_inspect, run_inspect_with_synthetic_zeros};
pub use mcp::{McpSubcommand, run_mcp_command};
pub use permissions_cmd::{
    PermissionsCliArgs, PermissionsSubcommand, execute_permissions_command, run_permissions_cmd,
};
pub use quantize::{
    QuantizeCliArgs, parse_estimator, parse_gguf_type, parse_scheme, parse_tensor_type_override,
    plan_quantization_dry_run, run_quantize_cmd,
};
pub use quantize_eval::{
    AdapterSubcommand, DistilCliArgs, EvalCliArgs, FinetuneCliArgs, PretrainCliArgs,
    TrainHeadCliArgs, run_adapter_cmd,
};
#[cfg(feature = "train")]
pub use quantize_eval::{
    run_adapter_convert_cmd, run_adapter_merge_cmd, run_distil_cmd, run_eval_cmd, run_finetune_cmd,
    run_pretrain_cmd, run_train_head_cmd,
};
pub use repack::{RepackArgs, run_repack};
pub use replay::{
    RecordedToolCall, RecordedToolOutput, RecordedTrajectory, RecordedTrajectoryTurn, ReplayArgs,
    ReplayMode, ReplaySummaryReport, TurnReplayReport, compute_turn_prng_checksum,
    evaluate_trajectory_replay, run_replay,
};
pub use review::{
    run_changes, run_changes_in_dir, run_diff, run_diff_in_dir, run_revert, run_revert_in_dir,
    run_review, run_review_in_dir,
};
pub use run::{
    RunArgs, clear_run_interrupt, is_run_interrupted, request_run_interrupt, run_generation,
};
pub use serve::{
    ServeArgs, run_serve, run_serve_with_options, spawn_background_scheduled_script_ticker,
};
pub use state_cmd::{
    CliStateImportPolicy, DEFAULT_STORE_SUBDIR, ENV_FLM_STORE_DIR, StateCliArgs, StateSubcommand,
    execute_state_command, open_shared_chat_app, resolve_shared_store_dir, run_state_cmd,
};
pub use status_cmd::{
    DaemonStatusDto, DeviceStatusDto, ModelsStatusDto, StatusCliArgs, StatusReportDto,
    TasksStatusDto, TierSlotStatusDto, WorkspaceStatusDto, execute_status_command,
    probe_daemon_status, probe_device_status, probe_models_status, probe_tasks_status,
    probe_workspace_status, run_status_cmd,
};
pub use strip_vision::{
    StripVisionCliArgs, StripVisionReport, is_vision_tensor_key, run_strip_vision,
};
pub use tasks_cmd::{
    TasksCliArgs, TasksSubcommand, execute_tasks_command, execute_tasks_command_with_store,
    generate_desktop_daemon_service_unit, run_daemon_scheduled_script_tick, run_tasks_cmd,
};
pub use tool_stream_renderer::{
    CliCancelTarget, CliToolStreamRenderer, TOOL_CARD_TAIL_LINES, ToolStreamLine, render_todo_dock,
};
pub use tui_dashboard::{
    TuiActivePane, TuiCliArgs, TuiLoopState, dispatch_repl_parity_slash_command,
    drive_tui_event_sequence, execute_tui_dashboard, render_tui_dashboard_snapshot,
    render_tui_interactive_frame, run_tui_cmd,
};
pub use turn_driver::{
    CancelScope, CliControlMessage, TurnDriveOutcome, apply_cli_control,
    drive_interactive_turn_control, spawn_stdin_reader,
};
pub use verify::{ReferenceSource, run_verify, run_verify_with_synthetic_zeros};
pub use workspace_cmd::{
    WorkspaceCliArgs, WorkspaceSubcommand, execute_workspace_command, run_workspace_cmd,
};
pub mod models_cmd;
pub use models_cmd::{
    ModelsCliArgs, ModelsSubcommand, parse_cli_turn_routing_directive, parse_cloud_preset_cli,
    run_models_cmd,
};
pub mod ngram_cmd;
pub use ngram_cmd::{NgramBuildArgs, NgramSubcommand, run_ngram_build_cmd, run_ngram_command};
pub mod stats_export;
pub use stats_export::{
    ExportCliArgs, StatsCliArgs, WorkspaceUsageStats, compute_workspace_usage_stats,
    execute_export_command, execute_stats_command, run_export_cmd, run_stats_cmd,
    sanitize_exported_trajectory_text,
};
pub mod export;
pub use export::{
    ExportGgufOptions, export_model_dir_to_gguf, export_model_dir_to_gguf_with_options,
    export_model_to_gguf, run_export_gguf, verify_gguf_import,
};
pub mod skills_cmd;
pub use skills_cmd::{
    SkillsCliArgs, SkillsCommandReport, SkillsSubcommand, execute_skills_command, run_skills_cmd,
};
pub mod plugin_cmd;
pub use plugin_cmd::{
    PluginCliArgs, PluginCommandReport, PluginSubcommand, execute_plugin_command, run_plugin_cmd,
};
pub mod assistant_cmd;
pub use assistant_cmd::{
    ChannelGatewaySummary, ChannelsCliArgs, ChannelsCommandReport, ChannelsSubcommand,
    DEFAULT_HEARTBEAT_TICK_HOUR_UTC, DEFAULT_HEARTBEAT_TICK_MINUTE_UTC,
    DEFAULT_MEMORY_SEARCH_CLI_LIMIT, DEFAULT_MESH_NODE_ENDPOINT, DEFAULT_PERSONA_FILE_SELECTOR,
    HeartbeatCliArgs, HeartbeatCommandReport, HeartbeatStageAction, HeartbeatSubcommand,
    MemoryCliArgs, MemoryCommandReport, MemorySubcommand, NodeCliArgs, NodeCommandReport,
    NodeSubcommand, execute_channels_command, execute_heartbeat_command, execute_memory_command,
    execute_node_command, resolve_workdir_or_current, run_channels_cmd, run_heartbeat_cmd,
    run_memory_cmd, run_node_cmd,
};
pub mod cluster;
pub use cluster::{
    ClusterCliArgs, ClusterPeerStatusEntry, ClusterPlanCliArgs, ClusterPlanCommandReport,
    ClusterStatusReport, ClusterSubcommand, PairCliArgs, PairCommandReport, PeerReachability,
    PhoneBootstrapCommand, build_serve_pairing_uri, detect_serve_pair_listen_flags,
    detect_serve_pair_listen_flags_from_iter, execute_cluster_command,
    execute_cluster_command_async, execute_cluster_plan_command, execute_pair_command,
    format_cluster_plan_table, format_cluster_plan_toml_bundle, format_cluster_status_table,
    maybe_print_serve_pairing_banner, probe_all_peers_parallel, run_cluster_cmd,
    run_cluster_plan_cmd, run_pair_cmd, try_dispatch_cluster_or_pair_cli,
};
