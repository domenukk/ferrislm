use super::*;

#[test]
fn test_flm_and_flm_binary_entrypoint_parsing() {
    let flm_parsed = Cli::try_parse_from(["flm", "repack", "/tmp/model_dir"])
        .expect("flm binary invocation should parse");
    assert!(matches!(flm_parsed.command, Commands::Repack { .. }));

    let flm_parsed = Cli::try_parse_from(["flm", "repack", "/tmp/model_dir"])
        .expect("flm binary invocation should parse");
    assert!(matches!(flm_parsed.command, Commands::Repack { .. }));

    let tasks_parsed = Cli::try_parse_from(["flm", "tasks", "list"])
        .expect("flm tasks list invocation should parse");
    assert!(matches!(tasks_parsed.command, Commands::Tasks(_)));

    // Verify FlmConfig clone and equality
    let cfg_a = flm_config::FlmConfig::default();
    let cfg_b: flm_config::FlmConfig = cfg_a.clone();
    assert_eq!(cfg_a, cfg_b);
}

#[test]
fn test_flm_bench_moe_prefetch_cli_parsing() {
    let parsed = Cli::try_parse_from(["flm", "bench", "moe-prefetch", "--cold-cache"])
        .expect("`flm bench moe-prefetch --cold-cache` must parse cleanly");
    match parsed.command {
        Commands::Bench {
            subcommand:
                Some(BenchSubcommand::MoePrefetch {
                    cold_cache,
                    model_dir,
                    ..
                }),
            ..
        } => {
            assert!(cold_cache);
            assert_eq!(model_dir, None);
        }
        other => panic!("unexpected parsed command: {other:?}"),
    }

    let standard_bench = Cli::try_parse_from(["flm", "bench", "/tmp/model_dir", "--tokens", "64"])
        .expect("`flm bench /tmp/model_dir --tokens 64` must parse cleanly");
    match standard_bench.command {
        Commands::Bench {
            subcommand: None,
            model_dir: Some(dir),
            tokens,
            ..
        } => {
            assert_eq!(dir, PathBuf::from("/tmp/model_dir"));
            assert_eq!(tokens, 64);
        }
        other => panic!("unexpected parsed command: {other:?}"),
    }
}

#[test]
fn test_flm_bench_browser_cli_parsing() {
    let parsed = Cli::try_parse_from(["flm", "bench", "browser"])
        .expect("`flm bench browser` must parse cleanly");
    match parsed.command {
        Commands::Bench {
            subcommand:
                Some(BenchSubcommand::Browser {
                    browser,
                    adapter,
                    workload,
                    ..
                }),
            ..
        } => {
            assert_eq!(browser, cmd::DEFAULT_BROWSER_NAME);
            assert_eq!(adapter, cmd::DEFAULT_BROWSER_ADAPTER);
            assert_eq!(workload, cmd::DEFAULT_BROWSER_WORKLOAD);
        }
        other => panic!("unexpected parsed command: {other:?}"),
    }

    let flag_bench = Cli::try_parse_from(["flm", "bench", "--browser"])
        .expect("`flm bench --browser` must parse cleanly");
    match flag_bench.command {
        Commands::Bench { browser, .. } => {
            assert!(browser);
        }
        other => panic!("unexpected parsed command: {other:?}"),
    }
}

#[test]
fn test_raw_cli_clap_debug_assert_and_format_disambiguation() {
    use clap::CommandFactory;
    RawCli::command().debug_assert();

    let export_parsed = Cli::try_parse_from(["flm", "export", "--format", "json"])
        .expect("`flm export --format json` must parse without option collision");
    match export_parsed.command {
        Commands::Export(args) => assert_eq!(args.format, "json"),
        other => panic!("expected Commands::Export, got {other:?}"),
    }

    let run_parsed = Cli::try_parse_from(["flm", "run", "--prompt", "Check", "--format", "ndjson"])
        .expect("`flm run --prompt Check --format ndjson` must hoist --format cleanly");
    assert_eq!(
        run_parsed.output_format,
        Some(cmd::chat::CliOutputFormat::Ndjson)
    );

    let global_store_chat = Cli::try_parse_from(["flm", "--store-dir", "/tmp/shared_s", "chat"])
        .expect("`flm --store-dir /tmp/shared_s chat` must parse cleanly");
    assert_eq!(
        global_store_chat.store_dir,
        Some(PathBuf::from("/tmp/shared_s"))
    );

    let sub_store_tasks =
        Cli::try_parse_from(["flm", "tasks", "--store-dir", "/tmp/shared_t", "list"])
            .expect("`flm tasks --store-dir /tmp/shared_t list` must propagate store_dir");
    assert_eq!(
        sub_store_tasks.store_dir,
        Some(PathBuf::from("/tmp/shared_t"))
    );
    match sub_store_tasks.command {
        Commands::Tasks(args) => {
            assert_eq!(args.store_dir, Some(PathBuf::from("/tmp/shared_t")));
        }
        other => panic!("expected Commands::Tasks, got {other:?}"),
    }
}

#[test]
fn test_flm_box_preserves_dash_c_and_dash_r_without_global_flag_collision() {
    let sanitized_c = sanitize_argv_for_clap(["flm", "box", "-c", "echo hello"]);
    let parsed_c = Cli::from_raw(
        RawCli::try_parse_from(normalize_l131_argv(sanitized_c))
            .expect("`flm box -c \"echo hello\"` must parse without colliding with --continue"),
    );
    assert!(!parsed_c.continue_session);
    match parsed_c.command {
        Commands::Box { args } => {
            assert_eq!(args, vec!["-c".to_owned(), "echo hello".to_owned()]);
        }
        other => panic!("expected Commands::Box, got {other:?}"),
    }

    let parsed_r = Cli::try_parse_from(["flm", "box", "grep", "-r", "foo", "."])
        .expect("`flm box grep -r foo .` must parse without colliding with --resume-id");
    assert!(parsed_r.resume_id.is_none());
    match parsed_r.command {
        Commands::Box { args } => {
            assert_eq!(
                args,
                vec![
                    "grep".to_owned(),
                    "-r".to_owned(),
                    "foo".to_owned(),
                    ".".to_owned()
                ]
            );
        }
        other => panic!("expected Commands::Box, got {other:?}"),
    }
}

#[test]
fn test_headless_pipe_stdin_not_drained_for_subcommands_with_format_flag() {
    let agent_json = Cli::try_parse_from(["flm", "agent", "-p", "summarize", "--format", "json"])
        .expect("`flm agent -p summarize --format json` must parse");
    assert!(
        !should_read_stdin_for_headless_pipe(&agent_json, false),
        "non-run subcommand `flm agent --format json` must NOT consume piped stdin before dispatch"
    );

    let chat_json = Cli::try_parse_from(["flm", "chat", "--format", "ndjson"])
        .expect("`flm chat --format ndjson` must parse");
    assert!(
        !should_read_stdin_for_headless_pipe(&chat_json, false),
        "non-run subcommand `flm chat --format ndjson` must NOT drain piped stdin"
    );

    let zero_arg = Cli::try_parse_from(["flm"]).expect("bare `flm` must parse");
    assert!(
        should_read_stdin_for_headless_pipe(&zero_arg, false),
        "bare non-TTY `flm` must consume piped stdin for headless pipe mode"
    );
    assert!(
        !should_read_stdin_for_headless_pipe(&zero_arg, true),
        "bare TTY `flm` must not block reading stdin"
    );

    let run_with_format = Cli::try_parse_from(["flm", "run", "--format", "json"])
        .expect("`flm run --format json` must parse");
    let expect_run = is_run_without_checkpoint(&run_with_format);
    assert_eq!(
        should_read_stdin_for_headless_pipe(&run_with_format, false),
        expect_run
    );

    let run_plain = Cli::try_parse_from(["flm", "run"]).expect("`flm run` must parse");
    assert_eq!(
        should_read_stdin_for_headless_pipe(&run_plain, false),
        is_run_without_checkpoint(&run_plain),
        "`echo x | flm run` without --format must still read piped stdin when cwd is not a checkpoint"
    );
    assert!(
        !should_read_stdin_for_headless_pipe(&run_plain, true),
        "interactive TTY `flm run` must not block reading stdin"
    );
}

#[test]
fn test_flm_init_parses_custom_api_key_env_flag() {
    let parsed = Cli::try_parse_from([
        "flm",
        "init",
        "--pathway",
        "4",
        "--provider",
        "openai",
        "--model",
        "gpt-4.1",
        "--api-key-env",
        "CUSTOM_OPENAI_TOKEN",
    ])
    .expect("`flm init --api-key-env` must parse cleanly");
    match parsed.command {
        Commands::Init(init) => {
            assert_eq!(init.pathway, 4);
            assert_eq!(init.provider, cmd::RemoteProviderPreset::Openai);
            assert_eq!(init.model.as_deref(), Some("gpt-4.1"));
            assert_eq!(init.api_key_env.as_deref(), Some("CUSTOM_OPENAI_TOKEN"));
        }
        other => panic!("unexpected parsed command: {other:?}"),
    }
}

#[test]
fn test_l188f_cli_parses_prefill_ondemand_strip_vision_and_community_json() {
    let run_parsed = Cli::try_parse_from([
        "flm",
        "run",
        "models/edge0-8b",
        "--prefill-ondemand",
        "-p",
        "hello",
    ])
    .expect("`flm run --prefill-ondemand` must parse");
    assert!(run_parsed.prefill_ondemand);
    assert!(matches!(run_parsed.command, Commands::Run { .. }));

    let serve_parsed =
        Cli::try_parse_from(["flm", "serve", "models/edge0-8b", "--prefill-ondemand"])
            .expect("`flm serve --prefill-ondemand` must parse");
    assert!(serve_parsed.prefill_ondemand);
    assert!(matches!(serve_parsed.command, Commands::Serve { .. }));

    let bench_parsed = Cli::try_parse_from([
        "flm",
        "bench",
        "models/edge0-8b",
        "--prefill-ondemand",
        "--community-json",
        "out/community.json",
    ])
    .expect("`flm bench --prefill-ondemand --community-json` must parse");
    assert!(bench_parsed.prefill_ondemand);
    match bench_parsed.command {
        Commands::Bench { community_json, .. } => {
            assert_eq!(community_json, Some(PathBuf::from("out/community.json")));
        }
        other => panic!("expected Commands::Bench, got {other:?}"),
    }

    let strip_parsed = Cli::try_parse_from([
        "flm",
        "strip-vision",
        "models/qwen3.5-0.8b",
        "--dry-run",
        "--no-backup",
    ])
    .expect("`flm strip-vision` must parse");
    match strip_parsed.command {
        Commands::StripVision(args) => {
            assert_eq!(args.model_dir, PathBuf::from("models/qwen3.5-0.8b"));
            assert!(args.dry_run);
            assert!(args.no_backup);
        }
        other => panic!("expected Commands::StripVision, got {other:?}"),
    }
}

#[test]
fn test_normal_cli_captures_ctx_size_into_active_fit_overrides_and_rejects_invalid() {
    struct FitResetGuard;
    impl Drop for FitResetGuard {
        fn drop(&mut self) {
            flm_cli::backend::set_cli_fit_overrides(None);
        }
    }

    let raw_worker: Vec<std::ffi::OsString> = [
        "flm",
        "serve",
        "models/gigachat4-37b",
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "--layers",
        "12..24",
        "--ctx-size",
        "8192",
        "--pair-listen",
        "--node-name",
        "phone-01",
    ]
    .into_iter()
    .map(std::ffi::OsString::from)
    .collect();

    let stripped =
        extract_stripped_fit_flags_from_os(&raw_worker).expect("extract --ctx-size 8192");
    assert_eq!(stripped.explicit_context, Some(8_192));

    let sanitized = sanitize_argv_for_clap(raw_worker);
    let cli = Cli::from_raw(
        RawCli::try_parse_from(normalize_l131_argv(sanitized))
            .expect("sanitized worker serve args must parse"),
    );
    let _guard = FitResetGuard;
    apply_cli_fit_overrides_from_main(&cli, &stripped).expect("apply fit overrides");
    assert_eq!(
        flm_cli::backend::active_fit_overrides().explicit_context,
        Some(8_192)
    );

    // Equals-form `--ctx-size=4096` works identically.
    let raw_eq: Vec<std::ffi::OsString> = ["flm", "serve", "models/m", "--ctx-size=4096"]
        .into_iter()
        .map(std::ffi::OsString::from)
        .collect();
    let stripped_eq = extract_stripped_fit_flags_from_os(&raw_eq).expect("extract --ctx-size=4096");
    assert_eq!(stripped_eq.explicit_context, Some(4_096));

    // Invalid / zero / missing `--ctx-size` fails loudly rather than silently using 1M context.
    for bad in [
        &["flm", "serve", "m", "--ctx-size", "0"][..],
        &["flm", "serve", "m", "--ctx-size=0"][..],
        &["flm", "serve", "m", "--ctx-size", "not_a_number"][..],
        &["flm", "serve", "m", "--ctx-size"][..],
        &["flm", "serve", "m", "--ctx-size="][..],
    ] {
        let os: Vec<std::ffi::OsString> = bad.iter().map(std::ffi::OsString::from).collect();
        assert!(
            extract_stripped_fit_flags_from_os(&os).is_err(),
            "expected error for malformed ctx-size argv: {bad:?}"
        );
    }

    // Passthrough `box` stops scanning before inner arguments.
    let box_args: Vec<std::ffi::OsString> = ["flm", "box", "echo", "--ctx-size", "bogus"]
        .into_iter()
        .map(std::ffi::OsString::from)
        .collect();
    let box_stripped = extract_stripped_fit_flags_from_os(&box_args).expect("box passthrough");
    assert_eq!(box_stripped.explicit_context, None);
}
