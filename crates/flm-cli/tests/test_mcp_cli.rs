// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `flm mcp list` and `flm mcp serve --stdio` JSON-RPC 2.0 transport.
#![cfg(test)]

use std::{
    error::Error,
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
};

const fn flm_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flm")
}

#[test]
fn test_mcp_list_command() -> Result<(), Box<dyn Error>> {
    let output = Command::new(flm_bin()).args(["mcp", "list"]).output()?;

    assert!(
        output.status.success(),
        "flm mcp list must exit with code 0"
    );
    let stdout = String::from_utf8(output.stdout)?;
    assert!(
        stdout.contains("Registered Native Tools Exposed via MCP"),
        "stdout must contain header banner, got: {stdout}"
    );
    assert!(stdout.contains("file_read"), "stdout must list file_read");
    assert!(stdout.contains("edit_file"), "stdout must list edit_file");
    assert!(stdout.contains("calculator"), "stdout must list calculator");
    assert!(stdout.contains("clock"), "stdout must list clock");

    Ok(())
}

#[test]
fn test_mcp_serve_stdio_jsonrpc_lifecycle() -> Result<(), Box<dyn Error>> {
    let mut child = Command::new(flm_bin())
        .args(["mcp", "serve", "--stdio"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;

    let mut stdin = child.stdin.take().ok_or("missing stdin")?;
    let stdout = child.stdout.take().ok_or("missing stdout")?;
    let mut reader = BufReader::new(stdout);

    // 1. Send initialize
    writeln!(
        stdin,
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{{\"protocolVersion\":\"2024-11-05\"}}}}"
    )?;
    stdin.flush()?;

    let mut line = String::new();
    reader.read_line(&mut line)?;
    let init_resp: serde_json::Value = serde_json::from_str(&line)?;
    assert_eq!(init_resp["jsonrpc"], "2.0");
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "flm");

    // 2. Send ping
    writeln!(
        stdin,
        "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}}"
    )?;
    stdin.flush()?;

    line.clear();
    reader.read_line(&mut line)?;
    let ping_resp: serde_json::Value = serde_json::from_str(&line)?;
    assert_eq!(ping_resp["jsonrpc"], "2.0");
    assert_eq!(ping_resp["id"], 2);
    assert!(ping_resp["result"].is_object());

    // 3. Send tools/list
    writeln!(
        stdin,
        "{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}}"
    )?;
    stdin.flush()?;

    line.clear();
    reader.read_line(&mut line)?;
    let list_resp: serde_json::Value = serde_json::from_str(&line)?;
    assert_eq!(list_resp["jsonrpc"], "2.0");
    assert_eq!(list_resp["id"], 3);
    let tools = list_resp["result"]["tools"]
        .as_array()
        .ok_or("missing tools array")?;
    assert!(!tools.is_empty(), "tools list must not be empty");
    let has_calculator = tools.iter().any(|t| t["name"] == "calculator");
    assert!(has_calculator, "tools list must contain calculator");

    // 4. Send tools/call for calculator
    writeln!(
        stdin,
        "{{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{{\"name\":\"calculator\",\"arguments\":{{\"expression\":\"40 + 2\"}}}}}}"
    )?;
    stdin.flush()?;

    line.clear();
    reader.read_line(&mut line)?;
    let call_resp: serde_json::Value = serde_json::from_str(&line)?;
    assert_eq!(call_resp["jsonrpc"], "2.0");
    assert_eq!(call_resp["id"], 4);
    assert_eq!(call_resp["result"]["isError"], false);
    let content_text = call_resp["result"]["content"][0]["text"]
        .as_str()
        .ok_or("missing text")?;
    assert!(
        content_text.contains("42"),
        "calculator output must contain 42, got: {content_text}"
    );

    // 5. Close stdin and verify child exits with status 0 on EOF
    drop(stdin);
    let status = child.wait()?;
    assert!(
        status.success(),
        "flm mcp serve must exit with status 0 on EOF"
    );

    Ok(())
}

#[test]
fn test_mcp_serve_stdio_auth_token_enforcement() -> Result<(), Box<dyn Error>> {
    let mut child = Command::new(flm_bin())
        .args(["mcp", "serve", "--stdio", "--auth-token", "stdio_tok_77"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;

    let mut stdin = child.stdin.take().ok_or("missing stdin")?;
    let stdout = child.stdout.take().ok_or("missing stdout")?;
    let mut reader = BufReader::new(stdout);

    writeln!(
        stdin,
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}}"
    )?;
    stdin.flush()?;
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let unauth_resp: serde_json::Value = serde_json::from_str(&line)?;
    assert_eq!(unauth_resp["id"], 1);
    assert_eq!(unauth_resp["error"]["code"], -32001);

    writeln!(
        stdin,
        "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\",\"params\":{{\"_meta\":{{\"authToken\":\"stdio_tok_77\"}}}}}}"
    )?;
    stdin.flush()?;
    line.clear();
    reader.read_line(&mut line)?;
    let auth_resp: serde_json::Value = serde_json::from_str(&line)?;
    assert_eq!(auth_resp["id"], 2);
    assert!(auth_resp["result"].is_object());

    drop(stdin);
    let status = child.wait()?;
    assert!(status.success());
    Ok(())
}

#[test]
fn test_mcp_logs_command() -> Result<(), Box<dyn Error>> {
    let output = Command::new(flm_bin()).args(["mcp", "logs"]).output()?;

    assert!(
        output.status.success(),
        "flm mcp logs must exit with code 0"
    );
    let stdout = String::from_utf8(output.stdout)?;
    assert!(
        stdout.contains("No MCP JSON-RPC traffic logged yet.")
            || stdout.contains("MCP JSON-RPC Traffic Logs"),
        "stdout must report MCP logs status, got: {stdout}"
    );

    let output_filtered = Command::new(flm_bin())
        .args(["mcp", "logs", "--server", "test_srv"])
        .output()?;
    assert!(output_filtered.status.success());
    let stdout_filtered = String::from_utf8(output_filtered.stdout)?;
    assert!(
        stdout_filtered.contains("No MCP JSON-RPC traffic logged for server 'test_srv'."),
        "stdout must report empty filtered logs, got: {stdout_filtered}"
    );

    Ok(())
}
