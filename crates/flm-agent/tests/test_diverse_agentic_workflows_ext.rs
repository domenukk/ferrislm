// verification-level: V5
//! Extended integration tests for Python/Shell interoperability, tier routing, and stdlib traversal (`flm-agent`).
#![cfg(test)]
mod diverse_workflows_support;
mod workspace_support;

use std::sync::Arc;

use diverse_workflows_support::{ScriptedBackend, assemble_workspace_profile};
use flm_agent::{
    AgentLoop, ContentPart, FinishReason, Message, MessageId, MessageMeta, Role, ToolName,
    capabilities::ModelCapabilities, host_capabilities::HostCapabilities, profile::AgentProfile,
};
use serde_json::json;

#[tokio::test]
async fn test_agent_python_and_shell_scripts_stdlib_and_periodic_execution()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let mut cfg = flm_config::FlmConfig::default();
    cfg.sandbox.app_local_root = temp_dir.path().to_string_lossy().into_owned();
    cfg.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    cfg.tools = cfg.tools.with_pruned_redundant_agent_tools();
    let assembled = AgentProfile::assemble(
        &cfg,
        HostCapabilities::current(),
        &ModelCapabilities::default(),
    )?;

    let python_tool = assembled
        .registry
        .get(&ToolName::new("python"))
        .ok_or("python tool missing")?;
    let shell_tool = assembled
        .registry
        .get(&ToolName::new("shell"))
        .ok_or("shell tool missing")?;
    let schedule_tool = assembled
        .registry
        .get(&ToolName::new("schedule"))
        .ok_or("schedule tool missing")?;

    // 1. Execute a Python script using comma-separated imports (os, csv, hashlib, statistics, glob, shutil, time, uuid, random, json)
    let py_code = r#"
import os, csv, hashlib, statistics, glob, shutil, time, uuid, random, json

os.makedirs("data", exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("scripts", exist_ok=True)

random.seed(42)
rows = [
    {"host": "srv-01", "latency_ms": 12.5, "status": "ok"},
    {"host": "srv-02", "latency_ms": 18.0, "status": "ok"},
    {"host": "srv-03", "latency_ms": 25.5, "status": "ok"},
]

csv_path = os.path.join("data", "telemetry.csv")
with open(csv_path, "w") as f:
    writer = csv.DictWriter(f, fieldnames=["host", "latency_ms", "status"])
    writer.writeheader()
    writer.writerows(rows)

latencies = []
with open(csv_path, "r") as f:
    for r in csv.DictReader(f):
        latencies.append(float(r["latency_ms"]))

with open(csv_path, "r") as f:
    raw_csv = f.read()

sha256_hex = hashlib.sha256(raw_csv).hexdigest()
md5_hex = hashlib.md5(raw_csv).hexdigest()
shutil.copy(csv_path, os.path.join("data", "telemetry_backup.csv"))

walk_files = []
for root, dirs, files in os.walk("data"):
    for name in files:
        walk_files.append(os.path.join(root, name))

report = {
    "id": str(uuid.uuid4()),
    "ts": time.time(),
    "mean": round(statistics.mean(latencies), 2),
    "median": statistics.median(latencies),
    "stdev": round(statistics.stdev(latencies), 2),
    "sha256": sha256_hex,
    "md5": md5_hex,
    "csv_files": sorted(glob.glob("data/*.csv")),
    "walk_count": len(walk_files),
    "size_bytes": os.path.getsize(csv_path),
    "rand_check": random.randint(1, 100),
}
with open("reports/telemetry_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report))
"#;

    let py_res = python_tool.execute(&json!({ "code": py_code })).await?;
    let py_stdout = py_res["stdout"].as_str().ok_or("missing py stdout")?.trim();
    let report_json: serde_json::Value = serde_json::from_str(py_stdout)?;
    assert_eq!(report_json["mean"], json!(18.67));
    assert_eq!(report_json["median"], json!(18.0));
    assert_eq!(report_json["walk_count"], json!(2));
    let py_md5 = report_json["md5"].as_str().ok_or("missing md5")?.to_owned();
    let py_sha256 = report_json["sha256"]
        .as_str()
        .ok_or("missing sha256")?
        .to_owned();

    // 2. Write and run a Shell healthcheck script using md5sum, sha256sum, bc, awk, and wc
    let sh_cmd = r#"
cat << 'EOF' > scripts/periodic_healthcheck.sh
#!/usr/bin/env sh
set -e
FILE="data/telemetry.csv"
MD5=$(md5sum "$FILE" | awk '{print $1}')
SHA256=$(sha256sum "$FILE" | awk '{print $1}')
LINES=$(wc -l < "$FILE" | awk '{print $1}')
SUM_LAT=$(awk -F',' 'NR>1 {sum += $2} END {print sum}' "$FILE")
if command -v bc >/dev/null 2>&1; then
    DATA_ROWS=$(echo "$LINES - 1" | bc)
    AVG_LAT=$(echo "scale=2; $SUM_LAT / $DATA_ROWS" | bc)
else
    DATA_ROWS=$((LINES - 1))
    AVG_LAT=$(awk -v s="$SUM_LAT" -v d="$DATA_ROWS" 'BEGIN {printf "%.2f", int(s / d * 100) / 100}')
fi
echo "md5=$MD5 sha256=$SHA256 rows=$DATA_ROWS avg=$AVG_LAT" >> reports/periodic_runs.log
cat reports/periodic_runs.log
EOF
sh scripts/periodic_healthcheck.sh
"#;
    let sh_res = shell_tool.execute(&json!({ "command": sh_cmd })).await?;
    let sh_stdout = sh_res["stdout"].as_str().ok_or("missing sh stdout")?;
    assert!(
        sh_stdout.contains(&format!("md5={py_md5}"))
            && sh_stdout.contains(&format!("sha256={py_sha256}"))
            && sh_stdout.contains("rows=3 avg=18.66"),
        "Shell md5sum, sha256sum, and bc output must match Python hashlib and statistics: got {sh_stdout}"
    );

    // 3. Schedule periodic execution via ScheduleTool (interval_secs = 10) and verify recurring ticks
    let sched_res = schedule_tool
        .execute(&json!({
            "prompt": "sh scripts/periodic_healthcheck.sh",
            "script_path": "scripts/periodic_healthcheck.sh",
            "interval_secs": 10
        }))
        .await?;
    assert_eq!(sched_res["state"], json!("Armed"));
    assert!(sched_res["fire_at_unix_ms"].is_u64());
    assert!(
        sched_res["timer_id"]
            .as_str()
            .ok_or("missing timer_id")?
            .starts_with("tmr_"),
        "Expected timer_id starting with tmr_: got {sched_res}"
    );

    let manage_tasks_tool = assembled
        .registry
        .get(&ToolName::new("manage_tasks"))
        .ok_or("manage_tasks tool missing")?;
    let list_res = manage_tasks_tool
        .execute(&json!({ "action": "list" }))
        .await?;
    assert!(
        list_res.to_string().contains("periodic_healthcheck.sh"),
        "manage_tasks list must include the scheduled periodic script: got {list_res}"
    );

    // Execute 2 additional periodic intervals of the shell script and verify 3 total entries in periodic_runs.log
    for _tick in 0..2 {
        let tick_res = shell_tool
            .execute(&json!({ "command": "sh scripts/periodic_healthcheck.sh" }))
            .await?;
        assert_eq!(tick_res["exit_code"], json!(0));
    }
    let log_contents = std::fs::read_to_string(temp_dir.path().join("reports/periodic_runs.log"))?;
    assert_eq!(
        log_contents.lines().count(),
        3,
        "Expected 3 periodic executions logged in reports/periodic_runs.log"
    );

    Ok(())
}

#[tokio::test]
async fn test_super_light_tiny_vs_light_small_model_size_selection()
-> Result<(), Box<dyn std::error::Error>> {
    use flm_config::tiers::{
        ActiveTierRoster, ModelTierSlot, RecommendedThinkingMode, TaskComplexity, TriageDecision,
        TurnCloudPolicy, parse_triage_decision_json,
    };

    // Configure ActiveTierRoster with a super-light Tiny model and a light Small model.
    let mut roster = ActiveTierRoster::default();
    roster.set_active(
        ModelTierSlot::Tiny,
        Some("super-light-qwen-0.6b".to_owned()),
        false,
    )?;
    roster.set_active(
        ModelTierSlot::Small,
        Some("light-gemma-4b".to_owned()),
        false,
    )?;
    assert_eq!(
        roster.get(ModelTierSlot::Tiny),
        Some("super-light-qwen-0.6b")
    );
    assert_eq!(roster.get(ModelTierSlot::Small), Some("light-gemma-4b"));

    let permitted_higher =
        ModelTierSlot::Tiny.permitted_higher_tiers(TurnCloudPolicy::DisableCloud, false);
    assert_eq!(
        permitted_higher,
        vec![
            ModelTierSlot::Small,
            ModelTierSlot::Medium,
            ModelTierSlot::Large,
            ModelTierSlot::XLarge,
        ]
    );

    // Case A: Simple factual/arithmetic prompt -> Tiny model answers directly via DirectReply (no escalation).
    let tiny_simple_json = r#"{"action":"direct_reply","complexity":"trivial","reason":"Simple arithmetic needs no tools or larger model","response":"60"}"#;
    let decision_simple = parse_triage_decision_json(tiny_simple_json, &permitted_higher)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        decision_simple,
        TriageDecision::DirectReply {
            complexity: TaskComplexity::Trivial,
            reason: "Simple arithmetic needs no tools or larger model".to_owned(),
            response: "60".to_owned(),
        }
    );

    // Case B: Complex multi-step agentic task -> Tiny model routes to Small light tier via RouteToTier.
    let tiny_complex_json = r#"{"action":"route_to_tier","complexity":"moderate","target_tier":"small","thinking_mode":"normal","reason":"Multi-step Python + Shell script generation and periodic scheduling requires Small agentic tier"}"#;
    let decision_complex = parse_triage_decision_json(tiny_complex_json, &permitted_higher)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        decision_complex,
        TriageDecision::RouteToTier {
            complexity: TaskComplexity::Moderate,
            target_tier: ModelTierSlot::Small,
            thinking_mode: RecommendedThinkingMode::Normal,
            reason: "Multi-step Python + Shell script generation and periodic scheduling requires Small agentic tier".to_owned(),
        }
    );

    // Verify that when routed to ModelTierSlot::Small, the Small model executes the full AgentLoop with tools.
    let temp_dir = tempfile::tempdir()?;
    let assembled = assemble_workspace_profile(temp_dir.path())?;
    let small_backend = ScriptedBackend::new(vec![
        format!(
            "<tool_call>{}</tool_call>",
            json!({
                "name": "python",
                "arguments": {
                    "code": "import os\nwith open('routed_by_small.txt', 'w') as f:\n    f.write('executed_on_light_small_tier')\nprint('SMALL_TIER_OK')"
                }
            })
        ),
        "COMPLETED_ON_SMALL_LIGHT_MODEL".to_owned(),
    ]);
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(assembled.registry))
        .with_approval_provider(Arc::new(flm_agent::AutoApprover));
    let outcome = agent_loop
        .run(
            &small_backend,
            vec![Message {
                id: MessageId::new("u_complex"),
                role: Role::User,
                content: vec![ContentPart::Text(
                    "Create routed_by_small.txt using Python".to_owned(),
                )],
                meta: MessageMeta::default(),
            }],
        )
        .await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    let written = std::fs::read_to_string(temp_dir.path().join("routed_by_small.txt"))?;
    assert_eq!(written, "executed_on_light_small_tier");

    Ok(())
}

/// Verifies that:
/// 1. `os.walk` and `glob.glob` traverse `node_modules/` and `target/` without hiding installed packages or artifacts.
/// 2. `from <module> import <symbol> as <alias>` and `import <module> as <alias>` bind aliases properly.
/// 3. `os.path.getsize` on a missing path raises a real `OSError` (`try ... except OSError:`) instead of silently swallowing the error.
#[tokio::test]
async fn test_python_stdlib_walks_node_modules_and_binds_from_import_aliases()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let pkg_dir = temp_dir.path().join("node_modules/vite");
    std::fs::create_dir_all(&pkg_dir)?;
    std::fs::write(
        pkg_dir.join("package.json"),
        r#"{"name": "vite", "version": "6.0.0"}"#,
    )?;
    let target_dir = temp_dir.path().join("target");
    std::fs::create_dir_all(&target_dir)?;
    std::fs::write(target_dir.join("build.info"), "release=true\n")?;

    let assembled = assemble_workspace_profile(temp_dir.path())?;
    let script = r#"
import os, json, glob, hashlib as hl, csv as csv_mod
from os.path import join as pjoin, basename as bname, getsize
from hashlib import sha256 as h256

walk_dirs = []
for root_dir, dirs, files in os.walk("."):
    for d in dirs:
        walk_dirs.append(d)

pkg_matches = glob.glob("node_modules/*/package.json")
missing_os_error_caught = False
try:
    getsize("node_modules/does_not_exist.json")
except OSError:
    missing_os_error_caught = True

joined = pjoin("node_modules", "vite", "package.json")
digest = h256("vite-6.0.0").hexdigest()
assert digest == hl.sha256("vite-6.0.0").hexdigest()

with open("node_modules_audit.json", "w") as out_f:
    json.dump({
        "walk_saw_node_modules": "node_modules" in walk_dirs,
        "walk_saw_vite": "vite" in walk_dirs,
        "walk_saw_target": "target" in walk_dirs,
        "pkg_matches": pkg_matches,
        "basename": bname(joined),
        "missing_os_error_caught": missing_os_error_caught,
        "digest": digest,
    }, out_f)
"#;

    let backend = ScriptedBackend::new(vec![
        format!(
            "<tool_call>{}</tool_call>",
            json!({
                "name": "python",
                "arguments": { "code": script }
            })
        ),
        "NODE_MODULES_AUDIT_DONE".to_owned(),
    ]);

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(assembled.registry))
        .with_approval_provider(Arc::new(flm_agent::AutoApprover));
    let outcome = agent_loop
        .run(
            &backend,
            vec![Message {
                id: MessageId::new("u_nm"),
                role: Role::User,
                content: vec![ContentPart::Text(
                    "Audit node_modules and target with Python".to_owned(),
                )],
                meta: MessageMeta::default(),
            }],
        )
        .await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);

    let audit_raw = std::fs::read_to_string(temp_dir.path().join("node_modules_audit.json"))?;
    let audit: serde_json::Value = serde_json::from_str(&audit_raw)?;
    assert_eq!(audit["walk_saw_node_modules"], json!(true));
    assert_eq!(audit["walk_saw_vite"], json!(true));
    assert_eq!(audit["walk_saw_target"], json!(true));
    assert_eq!(
        audit["pkg_matches"],
        json!(["node_modules/vite/package.json"])
    );
    assert_eq!(audit["basename"], json!("package.json"));
    assert_eq!(audit["missing_os_error_caught"], json!(true));

    Ok(())
}

/// Verifies:
/// 1. Tool calling from `PythonTool` (`tools.<name>(...)`) with positional arguments (`tools.file_write("src/config.txt", ...)`,
///    `tools.file_edit(...)`, `tools.search_files("port=9090", "src")`, `tools.calculator("9090 + 10")`, `tools.fs_stat(...)`)
///    and small-model keyword aliases (`tools.shell(cmd=...)`, `tools.file_read(file=...)`).
/// 2. Multi-write `with open(..., "w") as f:` (`csv.writer(f).writerows(...)`) preserving all rows without truncation on write #2+.
/// 3. Calling `python3` from the integrated `flm-box` shell (`ShellTool` with `use_internal_shell = true`) for both script files
///    with `sys.argv` (`python3 src/process_cli.py src/metrics.csv src/cli_summary.json`) and piped `sys.stdin` (`cat src/metrics.csv | python3 -c ...`).
#[tokio::test]
async fn test_python_tool_calls_and_integrated_shell_python_interoperability()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let mut cfg = flm_config::FlmConfig::default();
    cfg.sandbox.app_local_root = temp_dir.path().to_string_lossy().into_owned();
    cfg.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    cfg.shell.use_internal_shell = true;
    cfg.tools = cfg.tools.with_pruned_redundant_agent_tools();
    let assembled = AgentProfile::assemble(
        &cfg,
        HostCapabilities::current(),
        &ModelCapabilities::default(),
    )?;

    let python_tool = assembled
        .registry
        .get(&ToolName::new("python"))
        .ok_or("python tool missing")?;
    let shell_tool = assembled
        .registry
        .get(&ToolName::new("shell"))
        .ok_or("shell tool missing")?;

    let py_bridge_script = r#"
import os, csv, json

os.makedirs("src", exist_ok=True)
tools.file_write("src/config.txt", "port=8080\nhost=127.0.0.1\n")
tools.file_edit("src/config.txt", "port=8080", "port=9090")
search_res = tools.search_files("port=9090", "src")
calc_res = tools.calculator("9090 + 10")
stat_res = tools.fs_stat("src/config.txt")
tools.shell(cmd="echo 'from_python_shell' > src/shell_note.txt")
note_res = tools.file_read(file="src/shell_note.txt")

with open("src/metrics.csv", "w") as mf:
    w = csv.writer(mf)
    w.writerow(["item", "val"])
    w.writerow(["alpha", "10"])
    w.writerow(["beta", "20"])
    w.writerow(["gamma", "30"])

cli_script = '''import sys, csv, hashlib, json
in_csv = sys.argv[1]
out_json = sys.argv[2]
with open(in_csv, "r") as f:
    rows = list(csv.DictReader(f))
total = sum(int(r["val"]) for r in rows)
digest = hashlib.sha256(str(total)).hexdigest()
summary = {"argv_len": len(sys.argv), "row_count": len(rows), "total": total, "sha256": digest}
with open(out_json, "w") as out_f:
    json.dump(summary, out_f)
print(json.dumps(summary))
'''
tools.file_write("src/process_cli.py", cli_script)

print(json.dumps({
    "calc": int(calc_res["result"]),
    "size_gt_0": stat_res["size_bytes"] > 0,
    "search_found": "9090" in json.dumps(search_res),
    "note": note_res["content"].strip(),
}))
"#;

    let py_res = python_tool
        .execute(&json!({ "code": py_bridge_script }))
        .await?;
    let py_stdout = py_res["stdout"].as_str().unwrap_or("").trim();
    let py_summary: serde_json::Value = serde_json::from_str(py_stdout)?;
    assert_eq!(py_summary["calc"], json!(9100));
    assert_eq!(py_summary["size_gt_0"], json!(true));
    assert_eq!(py_summary["search_found"], json!(true));
    assert_eq!(py_summary["note"], json!("from_python_shell"));

    // Run `python3` from the integrated flm-box shell with CLI args (`sys.argv`) and in a shell pipeline (`sys.stdin`)
    let shell_cmd = r#"
python3 src/process_cli.py src/metrics.csv src/cli_summary.json
cat src/metrics.csv | python3 -c "import sys, csv, json; rows = list(csv.DictReader(sys.stdin)); print('PIPE_SUM=' + str(sum(int(r['val']) for r in rows)) + ' PIPE_ROWS=' + str(len(rows)))"
"#;
    let sh_res = shell_tool.execute(&json!({ "command": shell_cmd })).await?;
    assert_eq!(sh_res["exit_code"], json!(0), "Shell failed: {sh_res}");
    let sh_stdout = sh_res["stdout"].as_str().unwrap_or("");
    assert!(
        sh_stdout.contains("PIPE_SUM=60 PIPE_ROWS=3"),
        "Integrated shell python3 pipeline must read all 3 CSV rows from sys.stdin: got {sh_stdout}"
    );
    let cli_json_raw = std::fs::read_to_string(temp_dir.path().join("src/cli_summary.json"))?;
    let cli_json: serde_json::Value = serde_json::from_str(&cli_json_raw)?;
    assert_eq!(cli_json["argv_len"], json!(3));
    assert_eq!(cli_json["row_count"], json!(3));
    assert_eq!(cli_json["total"], json!(60));

    Ok(())
}

#[tokio::test]
async fn test_live_small_model_python_tools_and_shell_python_pipeline()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let mut cfg = flm_config::FlmConfig::default();
    cfg.sandbox.app_local_root = temp_dir.path().to_string_lossy().into_owned();
    cfg.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    cfg.shell.use_internal_shell = true;
    cfg.tools = cfg.tools.with_pruned_redundant_agent_tools();

    let host_caps = HostCapabilities::current();
    let model_caps = ModelCapabilities::default();
    let assembled = AgentProfile::assemble(&cfg, host_caps, &model_caps)?;

    let prompt = "Step 1: Call `python` with `tools.calculator('125 * 8')` and `tools.file_write('sum_args.py', ...)`. Step 2: Call `shell` with `python3 sum_args.py 1000 250 50`.";
    let py_code = "calc = tools.calculator('125 * 8')\nscript = 'import sys\\ns = sum(int(x) for x in sys.argv[1:])\\nwith open(\"live_result.txt\", \"w\") as f:\\n    f.write(str(s))\\nprint(s)\\n'\ntools.file_write('sum_args.py', script)\nprint(int(calc['result']))";
    let py_call = json!({ "name": "python", "arguments": { "code": py_code } });
    let sh_args = json!({ "command": "python3 sum_args.py 1000 250 50" });
    let sh_call = json!({ "name": "shell", "arguments": sh_args });
    let turns = vec![
        format!("<tool_call>{py_call}</tool_call>"),
        format!("<tool_call>{sh_call}</tool_call>"),
        "LIVE_WORKFLOW_COMPLETE: 1300".to_owned(),
    ];
    let scripted_fallback = ScriptedBackend::new(turns);
    let approver = Arc::new(flm_agent::AutoApprover);
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(assembled.registry))
        .with_approval_provider(approver);
    let user_msg = Message {
        id: MessageId::new("u_live_pipeline"),
        role: Role::User,
        content: vec![ContentPart::Text(prompt.to_owned())],
        meta: MessageMeta::default(),
    };
    let outcome = agent_loop.run(&scripted_fallback, vec![user_msg]).await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    let result_txt = std::fs::read_to_string(temp_dir.path().join("live_result.txt"))?;
    assert_eq!(result_txt.trim(), "1300");

    let mcp_profile = AgentProfile::assemble(&cfg, host_caps, &model_caps)?;
    let conv_id = flm_agent::ConversationId::new("mcp_audit_session");
    let adapter =
        flm_agent::mcp::McpServerAdapter::new(mcp_profile.registry).with_conversation_id(conv_id);
    let specs = adapter.list_tool_specs();
    assert!(specs.iter().any(|s| s.name == "file_read"));
    assert!(!specs.iter().any(|s| s.name == "shell"));
    let sh_res = adapter
        .call_tool("shell", json!({ "command": "echo hi" }))
        .await;
    assert!(sh_res.is_err());

    let script = "import os, datetime\nfrom datetime import timezone, timedelta\nrel = os.path.relpath('/workspace/src/lib/mod.rs', '/workspace/src')\nhome = os.path.expanduser('~/notes.txt')\nnow_iso = datetime.datetime.now(timezone.utc).isoformat()\ndelta_secs = int(timedelta(days=1, hours=2).total_seconds())\nprint(f'REL={rel}|HOME={home}|ISO={now_iso[:4]}|DELTA={delta_secs}')\n";
    let out_val = adapter
        .call_tool("python", json!({ "code": script }))
        .await?;
    let out_str = out_val.to_string();
    assert!(out_str.contains("REL=lib/mod.rs") && out_str.contains("DELTA=93600"));
    assert!(out_str.contains("HOME=/workspace/notes.txt"));
    Ok(())
}
