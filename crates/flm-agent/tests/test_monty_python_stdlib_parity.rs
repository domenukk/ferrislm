// verification-level: V5
#![forbid(unsafe_code)]
//! `CPython` behavioral parity and robustness tests for the embedded `monty` Python runtime,
//! `python_stdlib` shims, dynamic `http.server` replay, `dir([obj])`, and CWD reporting.
#![cfg(test)]

use flm_agent::{
    Policy, Tool, ToolRegistry,
    sandbox::{SharedWorkspaceContext, WorkspaceContext},
    tools::{
        fs::{FileWriteTool, FsDeleteTool, FsSandbox},
        python::PythonTool,
    },
};
use serde_json::json;

fn make_python_and_fs(
    root: &std::path::Path,
) -> (
    SharedWorkspaceContext,
    PythonTool,
    FileWriteTool,
    FsDeleteTool,
) {
    let ctx = WorkspaceContext::new(root).expect("workspace context");
    let workspace = SharedWorkspaceContext::new(ctx);
    let sandbox = FsSandbox::new(root)
        .expect("fs sandbox")
        .with_workspace_context(workspace.clone());
    let fs_write = FileWriteTool::new(sandbox.clone());
    let fs_delete = FsDeleteTool::new(sandbox.clone());
    let mut registry = ToolRegistry::new(Policy::permissive());
    registry
        .register(FileWriteTool::new(sandbox.clone()))
        .expect("register file_write");
    registry
        .register(FsDeleteTool::new(sandbox))
        .expect("register file_delete");
    let mut python = PythonTool::new()
        .with_session_store(flm_agent::tools::python::PythonSessionStore::new_isolated())
        .with_workspace_context(workspace.clone());
    python.sync_from_registry(&registry);
    (workspace, python, fs_write, fs_delete)
}

#[tokio::test]
async fn hashlib_sha1_sha256_md5_binary_bytes_and_raw_digest_match_cpython() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (_ws, python, _fw, _fd) = make_python_and_fs(temp.path());
    let out = python
        .execute(&json!({
            "code": r#"
import hashlib

assert hashlib.sha1(b"").hexdigest() == "da39a3ee5e6b4b0d3255bfef95601890afd80709"  # FIXTURE-DIGEST: FIPS 180-4 empty-input SHA-1 vector
assert hashlib.sha1(b"abc").hexdigest() == "a9993e364706816aba3e25717850c26c9cd0d89d"
assert hashlib.sha256(b"abc").hexdigest() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
assert hashlib.md5(b"abc").hexdigest() == "900150983cd24fb0d6963f7d28e17f72"

# Raw digest() must return binary bytes (16/20/32), not ASCII hex bytes (32/40/64).
d_md5 = hashlib.md5(b"abc").digest()
d_sha1 = hashlib.sha1(b"abc").digest()
d_sha256 = hashlib.sha256(b"abc").digest()
assert len(d_md5) == 16 and d_md5 == bytes.fromhex(hashlib.md5(b"abc").hexdigest())
assert len(d_sha1) == 20 and d_sha1 == bytes.fromhex(hashlib.sha1(b"abc").hexdigest())
assert len(d_sha256) == 32 and d_sha256 == bytes.fromhex(hashlib.sha256(b"abc").hexdigest())

# Arbitrary non-UTF-8 bytes must hash identically to raw bytes without U+FFFD lossy corruption.
raw_bin = b"\xff\xfe\x00\x80"
assert hashlib.sha256(raw_bin).hexdigest() == "5a741968f40e57485ed6e1a1af381adeb2714223c35acedf1ad0670e42df2eb5"
assert hashlib.sha1(raw_bin).hexdigest() == "3a851d58caa3965d076d12b3b50700b92fd3de81"
assert hashlib.md5(raw_bin).hexdigest() == "befdd6d5dd41ec321ab57139806edbb1"

# Incremental update + copy() independence + metadata attributes.
h = hashlib.sha1(b"ab")
h_clone = h.copy()
h.update(b"c")
assert h.hexdigest() == "a9993e364706816aba3e25717850c26c9cd0d89d"
assert h_clone.hexdigest() == hashlib.sha1(b"ab").hexdigest()
assert h.name == "sha1" and h.digest_size == 20 and h.block_size == 64
print("HASHLIB_OK")
"#
        }))
        .await
        .expect("hashlib parity");
    assert_eq!(out["stdout"].as_str(), Some("HASHLIB_OK\n"));
}

#[tokio::test]
async fn strftime_fromisoformat_and_uuid4_match_cpython() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (_ws, python, _fw, _fd) = make_python_and_fs(temp.path());
    let out = python
        .execute(&json!({
            "code": r#"
import time, datetime, uuid

# time.strftime honors both format directives and explicit epoch timestamps.
assert time.strftime("%Y-%m-%d %H:%M:%S %a %b %Z %%", 0) == "1970-01-01 00:00:00 Thu Jan UTC %"
assert time.strftime("%F %T %j %u", 1709164800) == "2024-02-29 00:00:00 060 4"

# fromisoformat parses real timestamps (not current wall-clock time) including tz offsets & micros.
dt1 = datetime.datetime.fromisoformat("2024-02-28T12:30:00Z")
dt2 = datetime.datetime.fromisoformat("2024-02-29T12:30:00Z")
assert dt1.strftime("%Y-%m-%d %H:%M") == "2024-02-28 12:30"
assert (dt2 - dt1).total_seconds() == 86400.0
dt_tz = datetime.datetime.fromisoformat("2024-02-28T14:30:00.500000+02:00")
assert abs(dt_tz.timestamp() - (dt1.timestamp() + 0.5)) < 1e-6
d_only = datetime.date.fromisoformat("1970-01-02")
assert d_only.timestamp() == 86400.0

bad_raised = False
try:
    datetime.datetime.fromisoformat("2024-02-30")
except ValueError:
    bad_raised = True
assert bad_raised, "invalid calendar date must raise ValueError"

# Same-millisecond uuid.uuid4() calls must all be distinct valid RFC 4122 v4 UUIDs.
ids = [str(uuid.uuid4()) for _ in range(32)]
assert len(set(ids)) == 32, f"expected 32 unique uuids, got {len(set(ids))}"
for u in ids:
    parts = u.split("-")
    assert len(parts) == 5 and parts[2].startswith("4") and parts[3][0] in "89ab"
print("TIME_UUID_OK")
"#
        }))
        .await
        .expect("time & uuid parity");
    assert_eq!(out["stdout"].as_str(), Some("TIME_UUID_OK\n"));
}

#[tokio::test]
async fn posix_os_path_csv_random_statistics_urllib_parse_and_dir_match_cpython() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(temp.path().join("sub")).expect("mkdir sub");
    std::fs::write(temp.path().join("sub/only_here.txt"), "hi").expect("write sub file");
    std::fs::write(temp.path().join("root.txt"), "root").expect("write root file");
    let (_ws, python, _fw, _fd) = make_python_and_fs(temp.path());

    let out = python
        .execute(&json!({
            "code": r#"
import os, glob, csv, random, statistics, urllib.parse

# CPython posixpath trailing-slash rules & non-doubled /workspace abspath.
assert os.path.basename("/a/b/") == "", f"basename trailing={os.path.basename('/a/b/')!r}"
assert os.path.basename("/a/b") == "b", f"basename={os.path.basename('/a/b')!r}"
assert os.path.dirname("/a/b/") == "/a/b", f"dirname trailing={os.path.dirname('/a/b/')!r}"
assert os.path.dirname("/a/b") == "/a", f"dirname={os.path.dirname('/a/b')!r}"
assert os.path.dirname("/") == "/", f"dirname root={os.path.dirname('/')!r}"
assert os.path.dirname("plain") == "", f"dirname plain={os.path.dirname('plain')!r}"
assert os.path.abspath("/workspace/sub") == "/workspace/sub", f"abspath={os.path.abspath('/workspace/sub')!r}"

os.chdir("sub")
assert os.path.abspath("only_here.txt") == "/workspace/sub/only_here.txt", f"rel abspath={os.path.abspath('only_here.txt')!r}"
assert glob.glob("*.txt") == ["only_here.txt"], f"glob={glob.glob('*.txt')!r}"
os.chdir("/workspace")

# csv.DictReader restval=None default & restkey overflow.
rows = csv.DictReader(["a,b", "1", "2,3,4,5"], restkey="extra")
assert rows[0]["a"] == "1" and rows[0]["b"] is None
assert rows[1]["extra"] == ["4", "5"]

# random.seed distinguishes equal-length strings & validates bounds.
random.seed("alpha")
a_seq = [random.randint(0, 100000) for _ in range(5)]
random.seed("bravo")
b_seq = [random.randint(0, 100000) for _ in range(5)]
assert a_seq != b_seq
random.seed("alpha")
assert [random.randint(0, 100000) for _ in range(5)] == a_seq
assert random.randrange(10, 20, 2) in [10, 12, 14, 16, 18]

for fn in (
    lambda: random.randint(5, 2),
    lambda: random.sample([1, 2], 3),
    lambda: random.sample([1, 2], -1),
):
    raised = False
    try:
        fn()
    except ValueError:
        raised = True
    assert raised

empty_choice = False
try:
    random.choice([])
except IndexError:
    empty_choice = True
assert empty_choice

# statistics validation + pvariance.
assert statistics.pvariance([2, 4, 4, 4, 5, 5, 7, 9]) == 4.0
for fn in (
    lambda: statistics.mean([]),
    lambda: statistics.median([]),
    lambda: statistics.pvariance([]),
    lambda: statistics.variance([42]),
    lambda: statistics.stdev([42]),
):
    raised = False
    try:
        fn()
    except ValueError:
        raised = True
    assert raised

# urllib.parse hostname/port/userinfo/geturl, ordered parse_qsl, quote & urlencode.
parsed = urllib.parse.urlparse("https://user:pw@Example.COM:8443/p?a=1&b=2&a=3#frag")
assert parsed.hostname == "example.com" and parsed.port == 8443
assert parsed.username == "user" and parsed.password == "pw"
assert parsed.geturl() == "https://user:pw@Example.COM:8443/p?a=1&b=2&a=3#frag"
v6 = urllib.parse.urlparse("http://[::1]:8080/api")
assert v6.hostname == "::1" and v6.port == 8080
assert urllib.parse.parse_qsl("a=1&b=2&a=3") == [("a", "1"), ("b", "2"), ("a", "3")]
assert urllib.parse.quote("a b/c+d") == "a%20b/c%2Bd"
assert urllib.parse.quote_plus("a b/c") == "a+b%2Fc"
assert urllib.parse.urlencode([("k", "a b"), ("m", [1, 2])], doseq=True) == "k=a+b&m=1&m=2"

# Builtin dir() with 0 args, custom instance attributes, and builtin types.
class Sample:
    def __init__(self):
        self.zeta = 1
        self.alpha = 2

d_inst = dir(Sample())
assert d_inst == ["alpha", "zeta"], f"d_inst={d_inst}"
assert "keys" in dir({}) and "append" in dir([]) and "split" in dir("x") and "fromhex" in dir(b"x"), f"builtins dir={dir({})}"
assert "dir" in dir(), f"global dir={dir()}"

# Also verify subprocess POSIX shell-quoting escapes embedded single quotes & metacharacters.
import subprocess
assert __flm_format_shell_cmd(["echo", "it's", "a;b", ""]) == "echo 'it'\"'\"'s' 'a;b' ''"

too_many = False
try:
    dir(1, 2)
except TypeError:
    too_many = True
assert too_many
print("STDLIB_DIR_OK")
"#
        }))
        .await
        .expect("stdlib & dir parity");
    assert_eq!(out["stdout"].as_str(), Some("STDLIB_DIR_OK\n"));
}

#[tokio::test]
async fn dynamic_http_server_survives_os_chdir_and_inline_urlopen_smoke_test() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(temp.path().join("site")).expect("mkdir site");
    std::fs::write(temp.path().join("site/index.html"), "<h1>Solar</h1>").expect("write html");
    let (_ws, python, _fw, _fd) = make_python_and_fs(temp.path());

    // Previously failed with:
    //   1. FileNotFoundError on double `os.chdir("site")` during bootstrap replay, AND
    //   2. NameError: name '__virtual_requests_get' is not defined on inline `urlopen(...)`.
    let out = python
        .execute(&json!({
            "code": r#"
import os, json, http.server, urllib.request

os.chdir("site")

class AppHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/ping":
            payload = json.dumps({"ok": True, "hdr": self.headers.get("X-Test", "")}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        return super().do_GET()

srv = http.server.HTTPServer(("127.0.0.1", 0), AppHandler)
srv.serve_forever()
req = urllib.request.Request(
    f"http://127.0.0.1:{srv.server_port}/api/ping",
    headers={"X-Test": "parity-hdr"},
    method="GET",
)
with urllib.request.urlopen(req) as resp:
    head = resp.read(5)
    rest = resp.read()
    eof = resp.read()
assert len(head) == 5 and eof == b""
body = json.loads((head + rest).decode("utf-8"))
assert body == {"ok": True, "hdr": "parity-hdr"}, f"unexpected body: {body}"
srv.server_close()
print("DYNAMIC_HTTP_INLINE_OK")
"#
        }))
        .await
        .expect("dynamic HTTPServer with chdir + inline urlopen");
    assert_eq!(out["stdout"].as_str(), Some("DYNAMIC_HTTP_INLINE_OK\n"));
    assert_eq!(out["cwd"].as_str(), Some("/workspace/site"));
}

#[tokio::test]
async fn cwd_mutations_are_explicitly_reported_by_python_file_write_and_fs_delete() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(temp.path().join("v3_app")).expect("mkdir v3_app");
    let (_ws, python, fs_write, fs_delete) = make_python_and_fs(temp.path());

    let py_res = python
        .execute(&json!({ "code": "import os\nos.chdir('v3_app')" }))
        .await
        .expect("chdir v3_app");
    assert_eq!(py_res["cwd"].as_str(), Some("/workspace/v3_app"));

    let write_res = fs_write
        .execute(&json!({ "path": "index.html", "content": "ok" }))
        .await
        .expect("write inside v3_app");
    assert_eq!(
        write_res["path"].as_str(),
        Some("v3_app/index.html"),
        "FileWriteTool must report workspace-relative path when cwd is non-root"
    );

    let del_err = fs_delete
        .execute(&json!({ "path": "v3_app/missing.txt", "confirm": true }))
        .await
        .expect_err("missing nested path must fail");
    let err_msg = del_err.to_string();
    assert!(
        err_msg.contains("v3_app/v3_app/missing.txt") && err_msg.contains("active cwd 'v3_app'"),
        "FsDeleteTool NotFound error must explain active cwd resolution, got: {err_msg}"
    );
}

#[tokio::test]
async fn dynamic_dunder_import_raises_import_or_module_not_found_instead_of_unknown_tool() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (_ws, python, _fw, _fd) = make_python_and_fs(temp.path());

    let out = python
        .execute(&json!({
            "code": r#"
results = []
try:
    __import__("os")
except ImportError as exc:
    results.append(("os", type(exc).__name__, str(exc)))
try:
    __import__("nonexistent_pkg_xyz")
except ModuleNotFoundError as exc:
    results.append(("missing", type(exc).__name__, str(exc)))
print(results)
"#
        }))
        .await
        .expect("dynamic __import__ errors must be catchable ImportError/ModuleNotFoundError");
    let stdout = out["stdout"].as_str().unwrap_or("");
    assert!(
        stdout.contains("ImportError")
            && stdout.contains("import os")
            && stdout.contains("ModuleNotFoundError")
            && !stdout.contains("unknown agent tool"),
        "unexpected __import__ output: {stdout}"
    );
}

#[test]
fn battery_tool_uses_synced_mobile_host_device_status() {
    let bridge = flm_agent::SystemHostDeviceBridge::shared();
    let mut dto = flm_agent::tools::device::DeviceStatusDto::default_nominal();
    dto.battery_percent = Some(83);
    dto.battery_level_percent = Some(83);
    dto.is_charging = true;
    dto.charging_status = flm_agent::tools::device::BatteryChargingStatus::Charging;
    dto.power_source = flm_agent::tools::device::DevicePowerSource::Battery;
    bridge.set_device_status(dto);

    let tool = flm_agent::tools::battery::BatteryTool::new();
    let res = tool.execute_sync(&json!({})).expect("battery tool execute");
    assert_eq!(res["available"], json!(true));
    assert_eq!(res["level_percent"], json!(83));
    assert_eq!(res["charging"], json!(true));
    assert_eq!(res["status"], json!("charging"));
    assert_eq!(res["power_source"], json!("battery"));
}

#[test]
fn context_planner_tail_shrink_preserves_user_anchor_and_tool_call_pairs() {
    use std::sync::Arc;

    use flm_agent::{
        ContentPart, Message, MessageMeta, Role,
        context::{CharTokenEstimator, ContextBudgetConfig, ContextPlanner},
        types::{MessageId, ToolCallId},
    };

    let planner = ContextPlanner::new(
        ContextBudgetConfig {
            max_context_tokens: 180,
            reserved_completion_tokens: 20,
            safety_margin: 10,
        },
        Arc::new(CharTokenEstimator),
    );
    let mut msgs = vec![
        Message {
            id: MessageId::new("sys"),
            role: Role::System,
            content: vec![ContentPart::Text("You are helpful.".to_owned())],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("u1"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "Build the webpage and verify it.".to_owned(),
            )],
            meta: MessageMeta::default(),
        },
    ];
    for step in 0..6 {
        let cid = ToolCallId::new(format!("call_{step}"));
        msgs.push(Message {
            id: MessageId::new(format!("a_{step}")),
            role: Role::Assistant,
            content: vec![ContentPart::ToolCall {
                id: cid.clone(),
                name: "python".to_owned(),
                arguments: format!(
                    r#"{{"code":"print('step {step} payload {}')"}}"#,
                    "x".repeat(60)
                ),
            }],
            meta: MessageMeta::default(),
        });
        msgs.push(Message {
            id: MessageId::new(format!("t_{step}")),
            role: Role::Tool,
            content: vec![ContentPart::ToolResult {
                id: cid,
                output: format!("result {step}: {}", "y".repeat(90)),
                is_error: false,
            }],
            meta: MessageMeta::default(),
        });
    }

    let (compacted, _ev) = planner
        .plan_and_compact(&msgs, &[])
        .expect("compaction succeeds");
    let non_sys: Vec<&Message> = compacted
        .iter()
        .filter(|m| m.role != Role::System)
        .collect();
    assert!(
        non_sys.first().is_some_and(|m| m.role == Role::User),
        "first non-system message after tail shrink must remain Role::User (got: {:?})",
        non_sys.iter().map(|m| m.role).collect::<Vec<_>>()
    );
    for (idx, msg) in non_sys.iter().enumerate() {
        if msg.role == Role::Tool {
            assert!(
                idx > 0
                    && matches!(
                        non_sys.get(idx - 1).map(|m| m.role),
                        Some(Role::Assistant | Role::Tool)
                    ),
                "orphaned Role::Tool at index {idx}: {:?}",
                non_sys.iter().map(|m| m.role).collect::<Vec<_>>()
            );
        }
    }
}

#[tokio::test]
async fn io_stringio_bytesio_and_csv_writer_match_cpython() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (_ws, python, _fw, _fd) = make_python_and_fs(temp.path());

    let out = python
        .execute(&json!({
            "code": r#"
import io
import csv
from io import StringIO, BytesIO

buf = io.StringIO()
writer = csv.writer(buf)
writer.writerow(["station", "aqi"])
writer.writerow(["Alpha-7", 28])
assert buf.tell() == len(buf.getvalue())
buf.seek(0)
first_line = buf.readline().strip()
assert first_line == "station,aqi", first_line

s2 = StringIO("hello")
s2.seek(5)
s2.write(" world")
assert s2.getvalue() == "hello world"

b = BytesIO(b"\x01\x02")
b.seek(2)
b.write(b"\xff")
b.seek(0)
assert b.read() == b"\x01\x02\xff"
print("IO_OK")
"#
        }))
        .await
        .expect("io StringIO/BytesIO roundtrip");
    assert_eq!(out["stdout"].as_str(), Some("IO_OK\n"));
}

#[tokio::test]
async fn import_mobile_exposes_namespace_and_dir_mobile() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (_ws, python, _fw, _fd) = make_python_and_fs(temp.path());

    let out = python
        .execute(&json!({
            "code": r#"
import mobile
names = dir(mobile)
assert "device_info" in names
assert "device_status" in names
assert "query_handlers" in names
assert "subscribe_broadcast" in names
assert mobile is not None
print("MOBILE_NS_OK", len(names))
"#
        }))
        .await
        .expect("import mobile + dir(mobile)");
    let stdout = out["stdout"].as_str().unwrap_or("");
    assert!(stdout.starts_with("MOBILE_NS_OK "), "got: {stdout}");
}

#[tokio::test]
async fn typescript_regex_and_single_quoted_strings_do_not_trigger_false_delimiter_errors() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (_ws, _py, fs_write, _fd) = make_python_and_fs(temp.path());

    let ts_code = r#"
export function escapeHtml(str: string): string {
  return str.replace(/[&<>"']/g, (m) => {
    switch (m) {
      case '&': return '&amp;';
      case '<': return '&lt;';
      case '>': return '&gt;';
      case '"': return '&quot;';
      case "'": return '&#39;';
      default: return m;
    }
  });
}
const tpl = `quote " inside template [not a bracket]`;
"#;
    let res = fs_write
        .execute(&json!({ "path": "escape.ts", "content": ts_code }))
        .await
        .expect("write escape.ts");
    let diags = res
        .get("diagnostics")
        .and_then(serde_json::Value::as_array)
        .map_or(0, Vec::len);
    assert_eq!(diags, 0, "unexpected false-positive diagnostics: {res}");
}

#[tokio::test]
async fn file_read_not_found_reports_active_cwd_resolution() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(temp.path().join("v4_web")).expect("mkdir v4_web");
    let (ws, python, _fw, _fd) = make_python_and_fs(temp.path());
    let sandbox = FsSandbox::new(temp.path())
        .expect("sandbox")
        .with_workspace_context(ws);
    let fs_read = flm_agent::tools::fs::FileReadTool::new(sandbox);

    python
        .execute(&json!({ "code": "import os\nos.chdir('v4_web')" }))
        .await
        .expect("chdir v4_web");

    let err = fs_read
        .execute(&json!({ "path": "v4_web/index.html" }))
        .await
        .expect_err("nested missing path must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("v4_web/v4_web/index.html") && msg.contains("active cwd 'v4_web'"),
        "FileReadTool NotFound must include active cwd resolution, got: {msg}"
    );
}

#[test]
fn tsx_jsx_cpp_go_syntax_diagnostics_avoid_false_positives_and_catch_real_errors() {
    use flm_agent::post_edit_hook::analyze_file_syntax_diagnostics;

    let temp = tempfile::tempdir().expect("tempdir");

    let cases = [
        (
            "App.tsx",
            r#"
export function App({ label }: { label: string }) {
  const clean = label.replace(/[&<>"']/g, "");
  return (
    <>
      <div>Don't panic: {clean}</div>
    </>
  );
}
"#,
        ),
        (
            "Card.jsx",
            r"
export const Card = () => (
  <>
    <p>It's working properly</p>
  </>
);
",
        ),
        (
            "util.js",
            r"
const pat = /foo\/bar/g;
export const matches = (s) => pat.test(s);
",
        ),
        (
            "digits.cpp",
            r#"
int main() {
    int count = 10'000;
    unsigned mask = 0xFF'AA;
    char8_t ch = u8'a';
    const char* raw = R"delim(unbalanced )}" inside C++ raw string)delim";
    return (count > 0 && mask != 0 && ch != 0 && raw != nullptr) ? 0 : 1;
}
"#,
        ),
        (
            "header.hpp",
            r"
inline int calc() {
    int n = 1'024;
    return (n + 1);
}
",
        ),
        (
            "widget.dart",
            r#"
String render(Map<String, String> m) {
  /* outer /* nested block comment with ( { [ */ still outer */
  final rawSingle = r'C:\foo\bar\';
  final rawTriple = r'''raw ) ] } \''';
  final fourQuotes = """quoted "end"""";
  final interp = "val=${m["key"]}";
  return "$rawSingle$rawTriple$fourQuotes$interp";
}
"#,
        ),
        (
            "module.mts",
            r"
export const answer: number = 42;
",
        ),
        (
            "raw.go",
            "package main\nfunc path() string {\n\tp := `C:\\foo\\`\n\treturn p\n}\n",
        ),
    ];

    for (name, source) in cases {
        let path = temp.path().join(name);
        std::fs::write(&path, source).expect("write fixture");
        let diags = analyze_file_syntax_diagnostics(name, &path);
        assert!(
            diags.is_empty(),
            "expected zero false-positive diagnostics for {name}, got: {diags:?}"
        );
    }

    let broken_path = temp.path().join("broken.ts");
    std::fs::write(
        &broken_path,
        "const ok = 1;\nconst fine = 2;\nexport function broken( { return ok + fine;\n",
    )
    .expect("write broken.ts");
    let broken_diags = analyze_file_syntax_diagnostics("broken.ts", &broken_path);
    assert!(
        !broken_diags.is_empty(),
        "expected syntax diagnostic for broken.ts"
    );
    assert_eq!(
        broken_diags[0].line, 3,
        "expected accurate 1-based line 3 on broken.ts, got: {broken_diags:?}"
    );

    let broken_hpp = temp.path().join("broken.hpp");
    std::fs::write(&broken_hpp, "inline int f() { return (1 + 2; }\n").expect("write broken.hpp");
    assert!(
        !analyze_file_syntax_diagnostics("broken.hpp", &broken_hpp).is_empty(),
        "expected delimiter diagnostic on broken.hpp"
    );
}

#[tokio::test]
async fn bytearray_builtin_matches_cpython_basics() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (_ws, python, _fw, _fd) = make_python_and_fs(temp.path());

    let out = python
        .execute(&json!({
            "code": r#"
import hashlib, io

empty = bytearray()
assert len(empty) == 0
assert bool(empty) is False
zeros = bytearray(3)
assert list(zeros) == [0, 0, 0]
assert bool(zeros) is True
ba = bytearray(b"abc")
assert ba[0] == 97
assert ba[-1] == 99
ba[1] = 66
ba.append(33)
ba.extend([63, 64])
assert ba.decode("utf-8") == "aBc!?@"
assert ba.hex() == "614263213f40"
assert bytes(ba) == b"aBc!?@"
assert b"Bc!" in ba
assert bytearray(b"Bc") in ba
assert 66 in ba
assert (bytearray(b"ab") + b"cd") == bytearray(b"abcd")
assert (b"ab" + bytearray(b"cd")) == b"abcd"
acc = bytearray(b"x")
acc += b"y"
assert acc == bytearray(b"xy")
assert (acc * 2) == bytearray(b"xyxy")
assert bytearray.fromhex("6162") == bytearray(b"ab")
assert hashlib.sha256(bytearray(b"abc")).hexdigest() == hashlib.sha256(b"abc").hexdigest()
bio = io.BytesIO(bytearray(b"hi"))
bio.seek(2)
bio.write(bytearray(b"!"))
assert bio.getvalue() == b"hi!"

class CustomSized:
    def __len__(self):
        return 7

    def bool(self):
        return "method-named-bool"

class CallableObj:
    def __call__(self, x):
        return x + 1

cs = CustomSized()
cs.tag = "seven"
assert len(cs) == 7
assert bool(cs) is True
assert cs.bool() == "method-named-bool"
assert isinstance(True, bool) is True
assert type(True) is bool
assert vars(cs) == {"tag": "seven"}
assert callable(CustomSized) is True
assert callable(cs.bool) is True
assert callable(lambda x: x) is True
assert callable(cs) is False
assert callable(42) is False
assert callable(CallableObj()) is True
assert "ba" in globals()
exec("DYN_EXEC_VAL = 123")
assert DYN_EXEC_VAL == 123

cloned = ba.copy()
assert cloned == ba
ba.clear()
assert len(ba) == 0
from_str = bytearray("hi", "utf-8")
assert from_str.decode() == "hi"
assert len("abc") == 3
assert len(b"xy") == 2
assert len([1, 2, 3]) == 3
print("BYTEARRAY_OK")
"#
        }))
        .await
        .expect("bytearray parity script");
    assert_eq!(out["stdout"].as_str(), Some("BYTEARRAY_OK\n"));

    // Verify a second call in the exact same session does not corrupt `len` via `assert len(...) == ...`.
    let out2 = python
        .execute(&json!({
            "code": r#"
import hashlib
d = hashlib.sha256(b"abc").digest()
assert len(d) == 32
assert len(bytearray(b"ok")) == 2
print("SESSION_LEN_OK")
"#
        }))
        .await
        .expect("second session call after assert len(...) == ...");
    assert_eq!(out2["stdout"].as_str(), Some("SESSION_LEN_OK\n"));
}

#[tokio::test]
async fn session_store_evicts_deleted_and_unserializable_globals_and_preserves_cwd_ledger() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(temp.path().join("sub")).expect("mkdir sub");
    let (ws, python, fs_write, _fd) = make_python_and_fs(temp.path());
    let sandbox = FsSandbox::new(temp.path())
        .expect("sandbox")
        .with_workspace_context(ws);
    let fs_read = flm_agent::tools::fs::FileReadTool::new(sandbox);

    // 1. Chained assignment, annotated assignment, semicolon assignment, walrus, and `print("k=v", end="")`
    python
        .execute(&json!({
            "code": r#"
a = b = 10
typed_val: int = 25
semi_x = 1; semi_y = 2
if (wal := 7) > 0:
    pass
print("not_var=1", end="\n")
"#
        }))
        .await
        .expect("initial assignments");

    // 2. Rebind `a` and `b` to non-serializable instances (custom class and bytearray)
    let step2 = python
        .execute(&json!({
            "code": r#"
assert a == 10 and b == 10 and typed_val == 25 and semi_x == 1 and semi_y == 2 and wal == 7
a = bytearray(b"ephemeral")
class Ephemeral:
    pass
b = Ephemeral()
print("MUTATED_OK")
"#
        }))
        .await
        .expect("rebind a and b to non-serializable objects");
    assert_eq!(step2["stdout"].as_str(), Some("MUTATED_OK\n"));

    // 3. Confirm `a` and `b` are NOT resurrected on step 3 while `typed_val` persists
    let step3 = python
        .execute(&json!({
            "code": r#"
missing = []
try:
    _ = a
except NameError:
    missing.append("a")
try:
    _ = b
except NameError:
    missing.append("b")
assert missing == ["a", "b"], f"expected ['a', 'b'] evicted, got {missing}"
assert typed_val == 25
print("EVICTION_OK")
"#
        }))
        .await
        .expect("verify eviction");
    assert_eq!(step3["stdout"].as_str(), Some("EVICTION_OK\n"));

    // 4. Verify VFS open() FileNotFoundError includes active cwd AND cross-CWD FileWrite/FileRead ledger matches
    python
        .execute(&json!({ "code": "import os\nos.chdir('sub')" }))
        .await
        .expect("chdir sub");

    let open_err = python
        .execute(&json!({ "code": "open('sub/missing.py').read()" }))
        .await
        .expect_err("nested open in sub must fail");
    assert!(
        open_err.to_string().contains("sub/sub/missing.py")
            && open_err.to_string().contains("active cwd"),
        "expected active cwd hint in VFS open error, got: {open_err}"
    );

    fs_write
        .execute(&json!({ "path": "note.txt", "content": "v1" }))
        .await
        .expect("create sub/note.txt while in sub");
    python
        .execute(&json!({ "code": "import os\nos.chdir('/workspace')" }))
        .await
        .expect("chdir back to root");

    // Overwriting `sub/note.txt` from `/workspace` without re-reading must succeed via unmodified session write ledger!
    fs_write
        .execute(&json!({ "path": "sub/note.txt", "content": "v2", "overwrite": true }))
        .await
        .expect("overwrite sub/note.txt across cwd change using canonical ledger key");
    let read_back = fs_read
        .execute(&json!({ "path": "sub/note.txt", "numbered": false }))
        .await
        .expect("read sub/note.txt");
    assert_eq!(read_back["content"].as_str(), Some("v2"));

    // 5. Verify bare `mobile` without `import mobile`, `g = globals()` snapshot safety, and `os.chdir('sub')` + local module import!
    std::fs::write(
        temp.path().join("sub/local_helper.py"),
        "HELPER_CONST = 9001\ndef compute_tag():\n    return 'SUB_MOD_OK'\n",
    )
    .expect("write sub/local_helper.py");
    let step5 = python
        .execute(&json!({
            "code": r#"
g = globals()
assert "mobile" in g and hasattr(mobile, "__class__")
class PairCls:
    pass
mixed_pair = [PairCls, PairCls()]
import os
if os.path.exists("sub"):
    os.chdir("sub")
from local_helper import HELPER_CONST, compute_tag
assert HELPER_CONST == 9001 and compute_tag() == "SUB_MOD_OK"
print("CHDIR_LOCAL_IMPORT_AND_MOBILE_OK")
"#
        }))
        .await
        .expect("bare mobile, g=globals(), and chdir+local import");
    assert_eq!(
        step5["stdout"].as_str(),
        Some("CHDIR_LOCAL_IMPORT_AND_MOBILE_OK\n")
    );
}

#[tokio::test]
async fn fstring_os_http_client_requests_getattr_super_end_headers_and_root_hint_parity() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(temp.path().join("Kanban")).expect("mkdir Kanban");
    std::fs::write(
        temp.path().join("Kanban/index.html"),
        "<!DOCTYPE html><title>Kanban</title>",
    )
    .expect("write Kanban/index.html");
    let (_ws, python, _fw, _fd) = make_python_and_fs(temp.path());

    // 1. Starting HTTPServer from workspace root when `Kanban/index.html` exists emits a clear `root_hint`,
    //    `super().__init__` + `super().end_headers()` do not recurse or raise `NameError: super`,
    //    `{os.getcwd()}` works inside f-strings, `socket` + `functools.partial` work,
    //    `getattr(requests, verb)` works for all HTTP verbs including `delete` and `options`,
    //    and `http.client.HTTPConnection` handles `DELETE` cleanly!
    let out = python
        .execute(&json!({
            "code": r#"
import os
import json
import socket
import functools
import http.server
import http.client
import requests

assert socket.SO_REUSEADDR == 2
add_ten = functools.partial(lambda a, b: a + b, 10)
assert add_ten(5) == 15

class CorsHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def end_headers(self):
        self.send_header("X-Cors", "enabled")
        super().end_headers()

    def do_GET(self):
        if self.path == "/api/check":
            body = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        return super().do_GET()

    def do_DELETE(self):
        body = json.dumps({"deleted": self.path}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

srv = http.server.HTTPServer(("127.0.0.1", 0), CorsHandler)
port = srv.server_port
print(f"cwd={os.getcwd()}")

r_get = getattr(requests, "get")(f"http://127.0.0.1:{port}/api/check")
assert r_get.status_code == 200 and r_get.headers.get("x-cors") == "enabled" or r_get.headers.get("X-Cors") == "enabled"

r_opt = getattr(requests, "options")(f"http://127.0.0.1:{port}/api/check")
assert r_opt.status_code == 204

r_del = getattr(requests, "delete")(f"http://127.0.0.1:{port}/api/items/7")
assert r_del.status_code == 200 and r_del.json()["deleted"] == "/api/items/7"

conn = http.client.HTTPConnection("127.0.0.1", port)
conn.request("DELETE", "/api/items/9")
resp = conn.getresponse()
assert resp.status == 200
assert json.loads(resp.read().decode("utf-8"))["deleted"] == "/api/items/9"
conn.close()
srv.server_close()
print("HTTP_PARITY_V6_OK")
"#
        }))
        .await
        .expect("f-string os + requests getattr + http.client + super().end_headers()");
    let stdout = out["stdout"].as_str().unwrap_or("");
    assert!(
        stdout.contains("Kanban/index.html"),
        "expected root_hint naming Kanban/index.html in stdout, got: {stdout}"
    );
    assert!(stdout.contains("cwd=/workspace\n"), "got: {stdout}");
    assert!(stdout.ends_with("HTTP_PARITY_V6_OK\n"), "got: {stdout}");

    // 2. Unbundled C-extension import raises `ModuleNotFoundError` (`ExecutionFailed`) naming the module,
    //    not a misleading `PermissionDenied (write_local)`.
    let import_err = python
        .execute(&json!({ "code": "import nonexistent_native_ext_xyz\n" }))
        .await
        .expect_err("unbundled import must fail");
    assert!(
        matches!(import_err, flm_agent::ToolError::ExecutionFailed { .. }),
        "expected ExecutionFailed (ModuleNotFoundError), got: {import_err:?}"
    );
    assert!(
        import_err
            .to_string()
            .contains("nonexistent_native_ext_xyz"),
        "expected module name in error, got: {import_err}"
    );
}
