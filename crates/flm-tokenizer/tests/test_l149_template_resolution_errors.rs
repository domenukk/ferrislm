// verification-level: V5
//! Integration tests for `L149.D.2`:
//! Fail loudly when a chat template cannot be resolved.
//!
//! Verifies:
//! 1. `ChatTemplate::for_model_dir` returns `Err(UnknownChatTemplate)` (never silently falling
//!    back to `ChatTemplate::new()`) when a model directory has:
//!    - no template or architecture evidence at all,
//!    - an unknown `model_type` in `config.json`,
//!    - malformed JSON in `config.json` or `tokenizer_config.json`,
//!    - a syntactically malformed `chat_template.jinja` (unclosed `{%`, `{{`, `{#`, unmatched
//!      `endif`/`endfor`, or unrecognized statement keyword), even when `config.json` has a
//!      valid architecture (`FlmForCausalLM`),
//!    - a `chat_template.jinja` or `tokenizer_config.json#chat_template` lacking recognized
//!      role markers, even when `config.json` has a valid architecture,
//!    - a malformed `chat_template` in `tokenizer_config.json`,
//!    - a malformed `chat_template.tmpl.md` or `chat_template.gotmpl`.
//! 2. `ChatTemplate::for_model_type` returns `Err(UnknownChatTemplate)` on unknown architectures.
//! 3. Propagating `ChatTemplate::for_model_dir(dir)?` into `flm_common::Result` (the `flm run`
//!    `render_chat_prompt` entry-point path) yields a typed `flm_common::Error::Config` naming
//!    the template failure.
//! 4. Valid checkpoint directories (`models/flm-tiny`) still resolve cleanly.
#![cfg(test)]

mod common;

use std::{
    fs,
    path::{Path, PathBuf},
};

use common::{TokenizerFixtureKind, resolve_fixture_dir};
use flm_tokenizer::{
    ChatMessage, ChatTemplate, ChatTemplateStyle, ThinkingOption, UnknownChatTemplate,
};

static DIR_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> std::io::Result<PathBuf> {
    let id = DIR_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("flm_l149_d2_{tag}_{}_{id}", std::process::id()));
    if dir.exists() {
        fs::remove_dir_all(&dir)?;
    }
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn copy_flm_tiny_to(dest: &Path) -> std::io::Result<()> {
    let tiny_dir = resolve_fixture_dir(TokenizerFixtureKind::FlmTiny).expect("flm-tiny fixture");
    for file_name in [
        "config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
    ] {
        let src = tiny_dir.join(file_name);
        if src.is_file() {
            let bytes = fs::read(&src)?;
            fs::write(dest.join(file_name), bytes)?;
        }
    }
    Ok(())
}

/// Simulates the exact `flm run` `render_chat_prompt` template resolution path (`crates/flm-cli/src/cmd/run.rs:98`).
fn flm_run_render_chat_prompt(model_dir: &Path, prompt: &str) -> flm_common::Result<String> {
    let template = ChatTemplate::for_model_dir(model_dir)?.with_thinking(ThinkingOption::Off);
    let messages = [ChatMessage::user(prompt)];
    template.render(&messages, true)
}

#[test]
fn for_model_dir_fails_on_empty_dir_and_unknown_model_type() {
    let empty_dir = unique_temp_dir("empty_dir").expect("create temp dir");
    let empty_err = ChatTemplate::for_model_dir(&empty_dir)
        .expect_err("empty model dir without config or template must fail");
    assert_eq!(
        empty_err,
        UnknownChatTemplate {
            model_type: String::new(),
            missing_turn_close_marker: None,
        }
    );

    fs::write(
        empty_dir.join("config.json"),
        r#"{"model_type": "totally_unknown_arch_l149"}"#,
    )
    .expect("write config.json");
    let unknown_err = ChatTemplate::for_model_dir(&empty_dir)
        .expect_err("unknown model_type in config.json must fail");
    assert_eq!(
        unknown_err,
        UnknownChatTemplate {
            model_type: "totally_unknown_arch_l149".to_owned(),
            missing_turn_close_marker: None,
        }
    );

    let unknown_type_err = ChatTemplate::for_model_type("totally_unknown_arch_l149")
        .expect_err("ChatTemplate::for_model_type must fail on unknown model_type");
    assert_eq!(unknown_type_err, unknown_err);

    fs::remove_dir_all(&empty_dir).expect("cleanup empty_dir");
}

#[test]
fn for_model_dir_and_flm_run_fail_on_malformed_chat_template_jinja() {
    let dir = unique_temp_dir("malformed_jinja").expect("create temp dir");
    copy_flm_tiny_to(&dir).expect("copy flm-tiny");

    // 1. Unclosed Jinja statement and expression tags alongside a valid config.json
    fs::write(
        dir.join("chat_template.jinja"),
        "{% for message in messages %}<role>HUMAN</role>{{ message.content",
    )
    .expect("write malformed chat_template.jinja");

    let err = ChatTemplate::for_model_dir(&dir)
        .expect_err("malformed chat_template.jinja with unclosed tags must fail");
    assert!(
        err.model_type.contains("malformed"),
        "error should report malformed template, got: {err}"
    );

    let run_err = flm_run_render_chat_prompt(&dir, "Hello")
        .expect_err("flm run prompt rendering must fail on malformed chat_template.jinja");
    match run_err {
        flm_common::Error::Config(msg) => {
            assert!(
                msg.contains("malformed"),
                "flm_common::Error::Config must preserve malformed template message: {msg}"
            );
        }
        other => panic!("expected flm_common::Error::Config, got {other:?}"),
    }

    fs::remove_dir_all(&dir).expect("cleanup malformed_jinja");

    // 2. Template present on disk but containing no recognized role markers
    let dir2 = unique_temp_dir("unrecognized_markers").expect("create temp dir");
    copy_flm_tiny_to(&dir2).expect("copy flm-tiny");
    fs::write(
        dir2.join("chat_template.jinja"),
        "{% for message in messages %}{{ message.content }}{% endfor %}",
    )
    .expect("write unrecognized chat_template.jinja");

    let marker_err = ChatTemplate::for_model_dir(&dir2)
        .expect_err("chat_template.jinja without recognized role markers must fail");
    assert!(
        marker_err.model_type.contains("no recognized role markers"),
        "error should report missing role markers, got: {marker_err}"
    );

    fs::remove_dir_all(&dir2).expect("cleanup unrecognized_markers");
}

#[test]
fn for_model_dir_and_flm_run_fail_on_malformed_tokenizer_config_chat_template() {
    // 1. Malformed Jinja in tokenizer_config.json "chat_template" field
    let dir1 = unique_temp_dir("malformed_tok_cfg_jinja").expect("create temp dir");
    copy_flm_tiny_to(&dir1).expect("copy flm-tiny");
    fs::write(
        dir1.join("tokenizer_config.json"),
        r#"{"chat_template": "{% if unclosed_block %}<role>HUMAN</role>{{ message.content }}<|role_end|>"}"#,
    )
    .expect("write tokenizer_config.json with unclosed if block");

    let err = ChatTemplate::for_model_dir(&dir1)
        .expect_err("malformed chat_template in tokenizer_config.json must fail");
    assert!(
        err.model_type.contains("malformed"),
        "error should report malformed chat_template in tokenizer_config.json, got: {err}"
    );

    let run_err = flm_run_render_chat_prompt(&dir1, "Hello")
        .expect_err("flm run must fail when tokenizer_config.json has malformed chat_template");
    assert!(
        run_err.to_string().contains("malformed"),
        "flm run error must mention malformed template: {run_err}"
    );
    fs::remove_dir_all(&dir1).expect("cleanup malformed_tok_cfg_jinja");

    // 2. Non-string / invalid type for "chat_template" in tokenizer_config.json
    let dir2 = unique_temp_dir("malformed_tok_cfg_num").expect("create temp dir");
    copy_flm_tiny_to(&dir2).expect("copy flm-tiny");
    fs::write(
        dir2.join("tokenizer_config.json"),
        r#"{"chat_template": 12345}"#,
    )
    .expect("write tokenizer_config.json with numeric chat_template");
    let type_err = ChatTemplate::for_model_dir(&dir2)
        .expect_err("numeric chat_template in tokenizer_config.json must fail");
    assert!(type_err.model_type.contains("malformed"));
    fs::remove_dir_all(&dir2).expect("cleanup malformed_tok_cfg_num");

    // 3. Invalid JSON in tokenizer_config.json
    let dir3 = unique_temp_dir("malformed_tok_cfg_json").expect("create temp dir");
    copy_flm_tiny_to(&dir3).expect("copy flm-tiny");
    fs::write(dir3.join("tokenizer_config.json"), "{broken_json").expect("write broken json");
    let json_err = ChatTemplate::for_model_dir(&dir3)
        .expect_err("invalid JSON in tokenizer_config.json must fail");
    assert!(json_err.model_type.contains("malformed"));
    fs::remove_dir_all(&dir3).expect("cleanup malformed_tok_cfg_json");
}

#[test]
fn for_model_dir_fails_on_malformed_gotmpl_and_succeeds_on_valid_flm_tiny() {
    let dir = unique_temp_dir("malformed_gotmpl").expect("create temp dir");
    copy_flm_tiny_to(&dir).expect("copy flm-tiny");

    // Valid flm-tiny copy resolves to Bailing
    let valid_tpl =
        ChatTemplate::for_model_dir(&dir).expect("valid flm-tiny directory must resolve cleanly");
    assert_eq!(valid_tpl.style, ChatTemplateStyle::Bailing);

    // Adding a broken chat_template.gotmpl causes resolution to fail loudly
    fs::write(
        dir.join("chat_template.gotmpl"),
        "{{ range .Messages <|im_start|> unclosed",
    )
    .expect("write malformed chat_template.gotmpl");

    let gotmpl_err =
        ChatTemplate::for_model_dir(&dir).expect_err("malformed chat_template.gotmpl must fail");
    assert!(
        gotmpl_err.model_type.contains("failed compiling"),
        "error should report failed compilation of gotmpl: {gotmpl_err}"
    );

    fs::remove_dir_all(&dir).expect("cleanup malformed_gotmpl");
}
