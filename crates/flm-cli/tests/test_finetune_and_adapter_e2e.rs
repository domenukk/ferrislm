// verification-level: V5
//! End-to-end integration tests for `flm finetune` (`sft`, `orpo`, `dpo`, `--param-filter`,
//! `--from-conversations`, `--plan-only`, `--resume`, directory `--base`, `--json`),
//! `flm adapter {list,activate,deactivate,convert,merge}`, and live `flm serve`
//! `/v1/lora/{load,list,unload}` + `/v1/chat/completions` hot-swap (`L74.D.3`, `L74.D.4`, `L119.B.3`).
#![cfg(test)]

use std::{
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command},
    time::Duration,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn flm_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flm"))
}

fn run_flm_json(args: &[&str]) -> serde_json::Value {
    let mut full_args = vec!["--json"];
    full_args.extend_from_slice(args);
    let out = Command::new(flm_bin())
        .current_dir(workspace_root())
        .args(&full_args)
        .output()
        .expect("spawn flm --json");
    assert!(
        out.status.success(),
        "flm {:?} failed (exit {:?}):\nstdout: {}\nstderr: {}",
        full_args,
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let json_lines: String = stdout
        .lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            !trimmed.starts_with("202")
                && !trimmed.contains(" INFO ")
                && !trimmed.contains(" WARN ")
        })
        .collect::<Vec<_>>()
        .join("\n");
    serde_json::from_str(json_lines.trim())
        .unwrap_or_else(|e| panic!("parse JSON from flm {full_args:?}: {e}\nraw:\n{json_lines}"))
}

fn write_sample_sft_jsonl(path: &Path) {
    let content = concat!(
        r#"{"messages":[{"role":"system","content":"You are a coding assistant."},{"role":"user","content":"Fix borrow checker error in Rust."},{"role":"assistant","content":"Clone or borrow the slice before mutating the container."}]}"#,
        "\n",
        r#"{"messages":[{"role":"user","content":"How do I inspect tensor shapes?"},{"role":"assistant","content":"Use SafeTensors::open and inspect desc.shape."}]}"#,
        "\n"
    );
    fs::write(path, content).expect("write sample sft.jsonl");
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Err(err) = self.0.kill() {
            eprintln!("kill child process: {err}");
        }
        if let Err(err) = self.0.wait() {
            eprintln!("wait child process: {err}");
        }
    }
}

fn http_json_request(port: u16, method: &str, path: &str, body: Option<&str>) -> serde_json::Value {
    let mut stream =
        TcpStream::connect(("127.0.0.1", port)).expect("connect to flm serve loopback");
    stream
        .set_read_timeout(Some(Duration::from_secs(15)))
        .expect("set_read_timeout");
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream
        .write_all(req.as_bytes())
        .expect("write HTTP request");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read HTTP response");
    let (headers, body_str) = raw.split_once("\r\n\r\n").expect("HTTP header/body split");
    assert!(
        headers.starts_with("HTTP/1.1 200") || headers.starts_with("HTTP/1.0 200"),
        "HTTP {method} {path} returned non-200:\n{headers}\n{body_str}"
    );
    serde_json::from_str(body_str.trim())
        .unwrap_or_else(|e| panic!("parse HTTP JSON body for {method} {path}: {e}\n{body_str}"))
}

fn exercise_finetune_modes(root: &Path, base_dir_str: &str, sft_jsonl_str: &str) -> PathBuf {
    // 1. SFT + attn-router-lora with directory --base (`models/flm-tiny`)
    let ft_sft_dir = root.join("ft_sft");
    let ft_sft_str = ft_sft_dir.to_str().expect("utf8 ft_sft");
    let sft_receipt = run_flm_json(&[
        "finetune",
        "--base",
        base_dir_str,
        "--data",
        sft_jsonl_str,
        "--out",
        ft_sft_str,
        "--mode",
        "sft",
        "--param-filter",
        "attn-router-lora",
        "--rank",
        "8",
        "--alpha",
        "16",
        "--steps",
        "6",
    ]);
    assert_eq!(sft_receipt["completed_steps"], 6);
    assert_eq!(sft_receipt["mode"], "sft");
    assert_eq!(sft_receipt["param_filter"], "attn-router-lora");
    let init_loss = sft_receipt["initial_loss"].as_f64().expect("initial_loss");
    let final_loss = sft_receipt["final_loss"].as_f64().expect("final_loss");
    assert!(final_loss < init_loss, "final_loss < initial_loss");
    assert!(ft_sft_dir.join("adapter_model.safetensors").is_file());
    assert!(ft_sft_dir.join("adapter_config.json").is_file());
    assert!(ft_sft_dir.join(".job/param_filter_report.json").is_file());

    // 2. ORPO + sparse-expert-lora
    let ft_orpo_dir = root.join("ft_orpo");
    let orpo_receipt = run_flm_json(&[
        "finetune",
        "--base",
        base_dir_str,
        "--data",
        sft_jsonl_str,
        "--out",
        ft_orpo_dir.to_str().expect("utf8 ft_orpo"),
        "--mode",
        "orpo",
        "--param-filter",
        "sparse-expert-lora",
        "--rank",
        "8",
        "--steps",
        "6",
    ]);
    assert_eq!(orpo_receipt["completed_steps"], 6);
    assert_eq!(orpo_receipt["mode"], "orpo");
    assert_eq!(orpo_receipt["param_filter"], "sparse-expert-lora");
    assert!(
        ft_orpo_dir
            .join(".job/preference_training_report.json")
            .is_file()
    );

    // 3. DPO + lomo-full
    let ft_dpo_dir = root.join("ft_dpo");
    let dpo_receipt = run_flm_json(&[
        "finetune",
        "--base",
        base_dir_str,
        "--data",
        sft_jsonl_str,
        "--out",
        ft_dpo_dir.to_str().expect("utf8 ft_dpo"),
        "--mode",
        "dpo",
        "--param-filter",
        "lomo-full",
        "--steps",
        "6",
    ]);
    assert_eq!(dpo_receipt["completed_steps"], 6);
    assert_eq!(dpo_receipt["mode"], "dpo");
    assert_eq!(dpo_receipt["param_filter"], "lomo-full");
    assert!(
        ft_dpo_dir
            .join(".job/preference_training_report.json")
            .is_file()
    );

    // 4. Trajectory post-training (`--from-conversations`)
    let traj_store = root.join("trajectories.jsonl");
    let ft_conv_dir = root.join("ft_conv");
    let conv_receipt = run_flm_json(&[
        "finetune",
        "--base",
        base_dir_str,
        "--from-conversations",
        "--conversations-store",
        traj_store.to_str().expect("utf8 traj_store"),
        "--out",
        ft_conv_dir.to_str().expect("utf8 ft_conv"),
        "--steps",
        "4",
    ]);
    assert_eq!(conv_receipt["completed_steps"], 4);
    assert!(
        ft_conv_dir
            .join(".job/curated_trajectories_sft.jsonl")
            .is_file()
    );

    // 5. Plan-only & Resume
    let ft_plan_dir = root.join("ft_plan");
    let plan_receipt = run_flm_json(&[
        "finetune",
        "--base",
        base_dir_str,
        "--out",
        ft_plan_dir.to_str().expect("utf8 ft_plan"),
        "--plan-only",
    ]);
    assert_eq!(plan_receipt["completed_steps"], 0);
    assert_eq!(plan_receipt["plan_only"], true);
    assert!(!ft_plan_dir.join("adapter_model.safetensors").exists());

    let resume_receipt = run_flm_json(&[
        "finetune",
        "--base",
        base_dir_str,
        "--data",
        sft_jsonl_str,
        "--out",
        ft_sft_str,
        "--rank",
        "8",
        "--alpha",
        "16",
        "--steps",
        "8",
        "--resume",
        ft_sft_dir.join(".job").to_str().expect("utf8 ft_sft .job"),
    ]);
    assert_eq!(resume_receipt["completed_steps"], 8);
    assert_eq!(resume_receipt["resumed_from_step"], 6);

    ft_sft_dir
}

fn exercise_adapter_lifecycle_and_serve(
    root: &Path,
    base_dir_str: &str,
    ft_sft_dir: &Path,
    ft_sft_str: &str,
) {
    // 6. `flm adapter {list,activate,deactivate,convert,merge}`
    let list_json = run_flm_json(&["adapter", "list", "--dir", root.to_str().expect("root")]);
    assert!(list_json.as_array().expect("adapter list array").len() >= 4);

    let store_dir = root.join("flm_store");
    let store_str = store_dir.to_str().expect("utf8 store_dir");
    let act_json = run_flm_json(&[
        "adapter",
        "activate",
        "--conversation",
        "conv-test",
        ft_sft_str,
        "--store-dir",
        store_str,
    ]);
    assert_eq!(act_json["status"], "activated");

    let deact_json = run_flm_json(&[
        "adapter",
        "deactivate",
        "--conversation",
        "conv-test",
        "--store-dir",
        store_str,
    ]);
    assert_eq!(deact_json["status"], "deactivated");
    assert_eq!(deact_json["removed"], true);

    let src_weights = ft_sft_dir.join("adapter_model.safetensors");
    let converted_dir = root.join("peft_converted");
    let conv_adapter_json = run_flm_json(&[
        "adapter",
        "convert",
        src_weights.to_str().expect("utf8 src_weights"),
        converted_dir.to_str().expect("utf8 converted_dir"),
        "--alpha",
        "16",
    ]);
    assert_eq!(conv_adapter_json["status"], "converted");
    assert_eq!(conv_adapter_json["rank"], 8);

    let merged_out = root.join("merged.safetensors");
    let merge_json = run_flm_json(&[
        "adapter",
        "merge",
        "--base",
        base_dir_str,
        "--adapter",
        ft_sft_str,
        "--out",
        merged_out.to_str().expect("utf8 merged_out"),
        "--max-kl",
        "0.25",
    ]);
    assert_eq!(merge_json["status"], "merged");
    assert!(
        merge_json["merged_projection_count"]
            .as_u64()
            .expect("count")
            > 0
    );
    assert!(merge_json["mean_kl"].as_f64().expect("mean_kl") <= 0.25);

    // 7. Live `flm serve` `/v1/lora/{load,list,unload}` & `/v1/chat/completions` hot-swap
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = listener.local_addr().expect("local_addr").port();
    drop(listener);

    let child = Command::new(flm_bin())
        .current_dir(root)
        .env("FLM_LORA_DIR", root)
        .args([
            "serve",
            base_dir_str,
            "--port",
            &port.to_string(),
            "--backend",
            "cpu",
        ])
        .spawn()
        .expect("spawn flm serve");
    let _guard = ChildGuard(child);

    let mut ready = false;
    for _ in 0..300 {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(ready, "flm serve did not bind port {port} within timeout");

    let load_body = serde_json::json!({
        "name": "ft_sft",
        "path": src_weights,
    })
    .to_string();
    let load_resp = http_json_request(port, "POST", "/v1/lora/load", Some(&load_body));
    assert_eq!(load_resp["success"], true);
    assert_eq!(load_resp["adapter"]["name"], "ft_sft");
    assert_eq!(load_resp["adapter"]["rank"], 8);

    let list_resp = http_json_request(port, "GET", "/v1/lora/list", None);
    assert_eq!(list_resp["total"], 1);
    assert_eq!(list_resp["adapters"][0]["name"], "ft_sft");
    assert_eq!(list_resp["adapters"][0]["rank"], 8);
    let targets = list_resp["adapters"][0]["targets"]
        .as_array()
        .expect("targets array");
    assert!(!targets.is_empty(), "targets must be non-empty");

    let chat_body = r#"{"model":"flm-tiny","messages":[{"role":"user","content":"Hello adapter"}],"max_tokens":4}"#;
    let chat_resp = http_json_request(port, "POST", "/v1/chat/completions", Some(chat_body));
    assert_eq!(chat_resp["object"], "chat.completion");
    assert!(
        chat_resp["usage"]["completion_tokens"]
            .as_u64()
            .expect("tokens")
            >= 1
    );

    let unload_body = r#"{"name":"ft_sft"}"#;
    let unload_resp = http_json_request(port, "POST", "/v1/lora/unload", Some(unload_body));
    assert_eq!(unload_resp["success"], true);
    let list_after = http_json_request(port, "GET", "/v1/lora/list", None);
    assert_eq!(list_after["total"], 0);
}

#[test]
fn test_finetune_modes_param_filters_plan_resume_and_adapter_lifecycle() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let root = tmp.path();
    let base_dir = workspace_root().join("models/flm-tiny");
    assert!(base_dir.is_dir(), "models/flm-tiny must exist");
    let base_dir_str = base_dir.to_str().expect("utf8 base_dir");

    let sft_jsonl = root.join("sft.jsonl");
    write_sample_sft_jsonl(&sft_jsonl);
    let sft_jsonl_str = sft_jsonl.to_str().expect("utf8 sft_jsonl");

    let ft_sft_dir = exercise_finetune_modes(root, base_dir_str, sft_jsonl_str);
    let ft_sft_str = ft_sft_dir.to_str().expect("utf8 ft_sft");
    exercise_adapter_lifecycle_and_serve(root, base_dir_str, &ft_sft_dir, ft_sft_str);
}
