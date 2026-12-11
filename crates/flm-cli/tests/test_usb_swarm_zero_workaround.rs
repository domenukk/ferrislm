// verification-level: V5
//! Zero-workaround USB-ADB swarm bootstrap tests:
//! - Head reverse tunnels to all worker ports (`HIGH-4`)
//! - `--gpu-prewake`, `DEFAULT_MAX_PARALLEL_ADB_PUSHES == 4`, `pkill -x flm` + `pidof`/`kill -9`
//! - Self-healing gateway tunnel restoration on `ConnectionRefusedError`
//! - `--android-bin` SHA-256 skip & atomic `.new` install
//! - `--push-model-dir` selective shard push & size-match skip
//! - `--launch` reverse worker-then-head detached `setsid` + `/health` polling & log tail
#![cfg(test)]
#![forbid(unsafe_code)]

use std::process::Command;

use flm_cli::cmd::cluster::{
    ClusterPlanCliArgs, execute_cluster_plan_command, format_cluster_bootstrap_python,
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const ZERO_WORKAROUND_SCRIPT_NAME: &str = "bootstrap_zero_workaround.py";
const PLAN_PHONE_SPECS: &str = "4x12G,10x16G,6x24G";
const PLAN_MODEL_PRESET: &str = "deepseek-v3-671b";
const PLAN_BITS: &str = "3.4";
const PLAN_CONTEXT: usize = 32_768;
const PLAN_ACTIVATION_DTYPE: &str = "auto";
const PLAN_TOPOLOGY: &str = "ring";
const PLAN_HEAD_MODE: &str = "hybrid";
const PLAN_MICROBATCH: usize = 256;
const PLAN_DRAFT_K: usize = 4;
const PLAN_PROMPT_TOKENS: usize = 4096;

const PYTHON_ZERO_WORKAROUND_ASSERTIONS: &str = r##"
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import threading

script_path = Path(sys.argv[1])
tmp_dir = Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("flm_boot_zw", script_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["flm_boot_zw"] = mod
spec.loader.exec_module(mod)

# 1. Self-healing USB-ADB tunnel restoration + gateway ConnectionRefusedError retry.
sample_nodes = [
    {"name": "phone-00", "url": "http://10.0.0.10:8080", "is_head": True, "layers": "0..16", "shard_files": ["model-00001-of-00003.safetensors"], "serve_command": "flm serve m --host 0.0.0.0 --port 8080 --layers 0..16"},
    {"name": "phone-01", "url": "http://10.0.0.11:8080", "is_head": False, "layers": "16..32", "shard_files": ["model-00002-of-00003.safetensors"], "serve_command": "flm serve m --host 0.0.0.0 --port 8080 --layers 16..32"},
    {"name": "phone-02", "url": "http://10.0.0.12:8080", "is_head": False, "layers": "32..48", "shard_files": ["model-00003-of-00003.safetensors"], "serve_command": "flm serve m --host 0.0.0.0 --port 8080 --layers 32..48"},
]
ring = mod.build_usb_adb_ring_plan(sample_nodes, ["S0", "S1", "S2"])
assert len(ring.nodes[0].reverse_cmds) == 2
assert ("-s", "S0", "reverse", "tcp:18081", "tcp:18081") in ring.nodes[0].reverse_cmds
assert ("-s", "S0", "reverse", "tcp:18082", "tcp:18082") in ring.nodes[0].reverse_cmds

heal_cmds = []
def fake_heal_adb(args):
    heal_cmds.append(args)
    if args == ["forward", "--list"]:
        return "S0 tcp:18080 tcp:18080\nS2 tcp:18082 tcp:18082\n"
    if args == ["-s", "S0", "reverse", "--list"]:
        return "(reverse) tcp:18081 tcp:18081\n"
    return ""
restored = mod.heal_missing_usb_adb_tunnels(ring, run_adb_fn=fake_heal_adb)
assert "S1:forward:tcp:18081" in restored
assert "S0:reverse:tcp:18082" in restored
assert "S0:forward:tcp:18080" not in restored
assert all("forward --remove-all" not in " ".join(c) for c in heal_cmds)

# Reserve a free port, leave it closed initially so attempt 0 gets ConnectionRefusedError,
# then start upstream inside heal_fn so attempt 1 succeeds seamlessly!
probe_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
probe_sock.bind(("127.0.0.1", 0))
closed_port = probe_sock.getsockname()[1]
probe_sock.close()

started_upstream = []
class ReadyHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args): return
    def do_GET(self):
        body = b'{"healed":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

def start_upstream_on_heal(_plan):
    srv = HTTPServer(("127.0.0.1", closed_port), ReadyHandler)
    started_upstream.append(srv)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return ["S0:forward:tcp:18080"]

gw = mod.create_authenticated_gateway_server(
    "127.0.0.1",
    0,
    "127.0.0.1",
    closed_port,
    "heal-tok",
    ring_plan=ring,
    heal_fn=start_upstream_on_heal,
    heal_cooldown_secs=0.0,
)
threading.Thread(target=gw.serve_forever, daemon=True).start()
try:
    conn = http.client.HTTPConnection("127.0.0.1", gw.server_address[1], timeout=5)
    conn.request("GET", "/v1/models", headers={"Authorization": "Bearer heal-tok"})
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    assert resp.status == 200 and body == b'{"healed":true}' and len(started_upstream) == 1
finally:
    gw.shutdown()
    gw.server_close()
    for srv in started_upstream:
        srv.shutdown()
        srv.server_close()

# 2. --android-bin SHA-256 skip + atomic .new swap.
local_bin = tmp_dir / "flm_android_bin"
local_bin.write_bytes(b"ELF-ANDROID-TEST-BINARY-BYTES")
bin_sha = hashlib.sha256(local_bin.read_bytes()).hexdigest()
bin_adb_calls, bin_push_calls = [], []
def fake_bin_adb(args):
    bin_adb_calls.append(args)
    if args[:4] == ["-s", "S0", "shell", "sha256sum"]:
        return f"{bin_sha}  /data/local/tmp/flm/flm\n"
    if args[:4] == ["-s", "S1", "shell", "sha256sum"]:
        return "0" * 64 + "  /data/local/tmp/flm/flm\n"
    return ""
def fake_bin_push(args):
    bin_push_calls.append(args)
    return "ok"
remote_bin, installed = mod.deploy_android_binary(
    local_bin, ["S0", "S1"], "/data/local/tmp/flm",
    max_parallel_pushes=2, run_adb_fn=fake_bin_adb, push_fn=fake_bin_push,
)
assert remote_bin == "/data/local/tmp/flm/flm" and installed == ["S1"]
assert len(bin_push_calls) == 1 and bin_push_calls[0][-1] == "/data/local/tmp/flm/flm.new"
assert any(c[:3] == ["-s", "S1", "shell"] and "chmod 0755" in c[3] and "mv -f" in c[3] for c in bin_adb_calls)

# 3. --push-model-dir selective per-node shard push + size-match skip.
model_dir = tmp_dir / "local_model"
model_dir.mkdir()
(model_dir / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
(model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
(model_dir / "model-00001-of-00003.safetensors").write_bytes(b"A" * 100)
(model_dir / "model-00002-of-00003.safetensors").write_bytes(b"B" * 200)
(model_dir / "model-00003-of-00003.safetensors").write_bytes(b"C" * 300)
model_push_calls = []
def fake_model_adb(args):
    if args[:3] == ["-s", "S0", "shell"] and "wc -c" in args[3]:
        return "/data/local/tmp/flm/model/model-00001-of-00003.safetensors 100\n"
    return ""
def fake_model_push(args):
    model_push_calls.append(args)
    return "ok"
remote_model, pushed_cnt, skipped_cnt = mod.push_model_dir_selective(
    model_dir, sample_nodes, ["S0", "S1", "S2"], "/data/local/tmp/flm",
    max_parallel_pushes=3, run_adb_fn=fake_model_adb, push_fn=fake_model_push,
)
assert remote_model == "/data/local/tmp/flm/model" and skipped_cnt == 1 and pushed_cnt == 8
s0_pushed = [Path(c[-1]).name for c in model_push_calls if c[1] == "S0"]
s1_pushed = [Path(c[-1]).name for c in model_push_calls if c[1] == "S1"]
assert "model-00001-of-00003.safetensors" not in s0_pushed
assert "model-00002-of-00003.safetensors" not in s0_pushed
assert "model-00002-of-00003.safetensors" in s1_pushed and "model-00001-of-00003.safetensors" not in s1_pushed
assert all(c[2:5] == ["push", "-z", "none"] for c in model_push_calls)

# 4. --launch reverse worker order (phone-02, phone-01, phone-00), setsid env separation, /health & failure log tail.
launched_cmds = []
def fake_launch(serial, shell_cmd):
    launched_cmds.append((serial, shell_cmd))
order = mod.launch_adb_swarm(
    ring,
    remote_dir="/data/local/tmp/flm",
    remote_bin="/data/local/tmp/flm/flm",
    launch_fn=fake_launch,
    health_fn=lambda _h, _p: True,
    run_adb_fn=lambda _a: "",
)
assert order == ["phone-02", "phone-01", "phone-00"]
assert [s for s, _ in launched_cmds] == ["S2", "S1", "S0"]
for _s, cmd in launched_cmds:
    assert "FLM_STORE_DIR=/data/local/tmp/flm/state setsid /data/local/tmp/flm/flm " in cmd, cmd
    assert "--gpu-prewake" in cmd and "</dev/null >" in cmd and "2>&1 &" in cmd

# Failure path includes remote log tail.
try:
    mod.launch_adb_swarm(
        ring,
        remote_dir="/data/local/tmp/flm",
        remote_bin="/data/local/tmp/flm/flm",
        health_timeout_secs=0.05,
        launch_fn=lambda _s, _c: None,
        health_fn=lambda _h, _p: False,
        run_adb_fn=lambda args: "FATAL: OOM test marker\n" if "tail" in args else "",
    )
    raise AssertionError("expected RuntimeError on health timeout")
except RuntimeError as exc:
    assert "FATAL: OOM test marker" in str(exc)

# 5. CLI dry-run for --android-bin + --push-model-dir + --launch, plus fail-closed --launch on LAN.
index_dir = tmp_dir / "index_model"
index_dir.mkdir()
(index_dir / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
(index_dir / "model.safetensors").write_bytes(b"Z" * 16)
dry = subprocess.run(
    [
        sys.executable, str(script_path),
        "--transport", "usb-adb",
        "--android-bin", str(local_bin),
        "--push-model-dir", str(index_dir),
        "--launch", "--dry-run",
    ],
    capture_output=True, text=True,
)
assert dry.returncode == 0, dry.stderr
for needle in ("sha256sum /data/local/tmp/flm/flm", "chmod 0755", "setsid /data/local/tmp/flm/flm", "/data/local/tmp/flm/model", "/health == 200"):
    assert needle in dry.stdout, f"missing {needle}:\n{dry.stdout}"

bad_lan = subprocess.run(
    [sys.executable, str(script_path), "--transport", "lan", "--launch", "--dry-run"],
    capture_output=True, text=True,
)
assert bad_lan.returncode != 0

# 6. --stop lingering PID kill -9 strictly on non-excluded serials.
if os.name == "posix":
    fake_bin, log_file = tmp_dir / "fake_stop_bin", tmp_dir / "stop2.log"
    fake_bin.mkdir(exist_ok=True)
    fake_adb = fake_bin / "adb"
    fake_adb.write_text(
        f"#!/usr/bin/env python3\nimport pathlib, sys\na = sys.argv[1:]\n"
        f"pathlib.Path({str(log_file)!r}).open('a').write(' '.join(a) + '\\n')\n"
        f"if a == ['devices']:\n"
        f"    print('List of devices attached\\nSWARM_A\\tdevice\\nEXCL_KEEP\\tdevice')\n"
        f"elif a == ['forward', '--list']:\n"
        f"    print('SWARM_A tcp:18080 tcp:18080\\nEXCL_KEEP tcp:19999 tcp:19999')\n"
        f"elif a == ['-s', 'SWARM_A', 'shell', 'pidof', 'flm']:\n"
        f"    print('4242 4243')\n",
        encoding="utf-8",
    )
    fake_adb.chmod(fake_adb.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '/usr/bin:/bin')}"
    res = subprocess.run([sys.executable, str(script_path), "--stop", "--exclude-serial", "EXCL_KEEP"], capture_output=True, text=True, env=env)
    assert res.returncode == 0, res.stderr
    logged = log_file.read_text(encoding="utf-8")
    assert "-s SWARM_A shell pkill -x flm" in logged
    assert "-s SWARM_A shell kill -9 4242 4243" in logged
    assert "EXCL_KEEP" not in logged
"##;

#[test]
fn test_usb_swarm_zero_workaround_bootstrap_deploy_launch_and_self_heal() -> TestResult {
    let args = ClusterPlanCliArgs {
        model: PLAN_MODEL_PRESET.to_owned(),
        phones: Some(PLAN_PHONE_SPECS.to_owned()),
        from_peers: false,
        adb_probe: false,
        serials: Vec::new(),
        exclude_serial: Vec::new(),
        arch: None,
        bits: Some(PLAN_BITS.to_owned()),
        context: PLAN_CONTEXT,
        activation_dtype: PLAN_ACTIVATION_DTYPE.to_owned(),
        topology: PLAN_TOPOLOGY.to_owned(),
        head_mode: PLAN_HEAD_MODE.to_owned(),
        microbatch: PLAN_MICROBATCH,
        draft_k: PLAN_DRAFT_K,
        prompt_tokens: PLAN_PROMPT_TOKENS,
        no_standby: false,
        sort_by_ram: true,
        emit_toml: false,
        emit_bootstrap: true,
        workdir: None,
    };
    let report = execute_cluster_plan_command(&args)?;
    let tmp = tempfile::tempdir()?;
    let script_path = tmp.path().join(ZERO_WORKAROUND_SCRIPT_NAME);
    std::fs::write(&script_path, format_cluster_bootstrap_python(&report)?)?;

    let py_check = Command::new("python3")
        .args(["-c", PYTHON_ZERO_WORKAROUND_ASSERTIONS])
        .arg(&script_path)
        .arg(tmp.path())
        .output()?;
    assert!(
        py_check.status.success(),
        "zero-workaround USB bootstrap python assertions failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&py_check.stdout),
        String::from_utf8_lossy(&py_check.stderr),
    );
    Ok(())
}
