// verification-level: V5
//! End-to-end verification for Track P3:
//! 1. Strict Ethernet-first (`eth*`/`enx*`) -> USB-LAN (`usb*`/`rndis*`/`ncm*`) -> Wi-Fi (`wlan*`/`en*`)
//!    interface ranking in both `flm-serve` and `flm-cli` (skipping `lo`, link-local, and cellular `rmnet*`/`pdp_ip*`).
//! 2. Live `/v1/flm/capabilities` `device_power` telemetry (`battery_percent`, `is_charging`,
//!    `thermal_status_level`, `thermal_throttling`, `preferred_transport`) wired into `ServeConfig`
//!    and surfaced with `⚡` / unplugged + `[THERMAL THROTTLE]` in `flm cluster status`.
//! 3. Generated `bootstrap.py` Ethernet-first `adb shell ip -4 -o addr show` interface selection,
//!    non-fatal OEM-safe display-off power safety (`svc power stayon false`,
//!    `stay_on_while_plugged_in 0`, `screen_off_timeout 30000`, `KEYCODE_SLEEP`) +
//!    `cmd wifi set-low-latency-mode enabled` tuning, `--no-power-tune` opt-out, and `--restore-power`
//!    fleet teardown.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::Arc,
};
#[cfg(unix)]
use std::{path::Path, process::Command};

use flm_cli::cmd::cluster::{
    ClusterCliArgs, ClusterSubcommand, PeerReachability, execute_cluster_command,
    format_cluster_status_table, select_preferred_lan_host,
};
#[cfg(unix)]
use flm_cli::cmd::cluster::{
    ClusterPlanCliArgs, execute_cluster_plan_command, format_cluster_bootstrap_python,
};
use flm_common::GenerationConfig;
use flm_config::{
    CONFIG_FILE_NAME, FlmConfig,
    placement::{
        ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, LayerRangeSpec, PlacementConfig,
    },
};
use flm_serve::{
    AppState, DevicePowerTelemetryDto, ServeConfig,
    backend::{ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    build_router,
    config::new_device_power_handle,
    embedded::{
        IFACE_PRIORITY_CELLULAR_OR_TUNNEL, IFACE_PRIORITY_ETHERNET, IFACE_PRIORITY_SKIP,
        IFACE_PRIORITY_USB_LAN, IFACE_PRIORITY_WIFI, build_advertised_urls_for_interfaces,
        network_interface_priority,
    },
    names::MOCK_ADAPTER_NAME,
};
use flm_tokenizer::ChatTemplateStyle;
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Debug)]
struct StubClusterBackend(String);

impl InferenceBackend for StubClusterBackend {
    fn model_name(&self) -> &str {
        &self.0
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4096)
    }

    fn adapter_name(&self) -> String {
        MOCK_ADAPTER_NAME.to_owned()
    }

    fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1])
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok(String::new())
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        _callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        Ok(String::new())
    }
}

struct LiveTestServer {
    addr: SocketAddr,
    stop_tx: Option<oneshot::Sender<()>>,
    handle: Option<JoinHandle<()>>,
}

impl LiveTestServer {
    async fn spawn(config: ServeConfig, model_name: &str) -> TestResult<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let state = Arc::new(AppState::new(
            Arc::new(StubClusterBackend(model_name.to_owned())),
            config,
        ));
        let router = build_router(state);
        let (tx, rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let fut = axum::serve(
                listener,
                router.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .with_graceful_shutdown(async move {
                if let Err(err) = rx.await {
                    tracing::trace!(error = %err, "test server shutdown channel dropped");
                }
            });
            if let Err(err) = fut.await {
                tracing::debug!(error = %err, "test server exited with error");
            }
        });
        Ok(Self {
            addr,
            stop_tx: Some(tx),
            handle: Some(handle),
        })
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    async fn shutdown(&mut self) {
        if let Some(tx) = self.stop_tx.take()
            && tx.send(()).is_err()
        {
            tracing::trace!("test server already stopped");
        }
        if let Some(h) = self.handle.take()
            && let Err(err) = h.await
        {
            tracing::debug!(error = %err, "test server join failed");
        }
    }
}

#[cfg(unix)]
fn default_plan_args(phones: &str) -> ClusterPlanCliArgs {
    ClusterPlanCliArgs {
        model: "qwen3-next-80b-a3b".to_owned(),
        phones: Some(phones.to_owned()),
        from_peers: false,
        adb_probe: false,
        serials: Vec::new(),
        exclude_serial: Vec::new(),
        arch: None,
        bits: Some("3.4".to_owned()),
        context: 8192,
        activation_dtype: "auto".to_owned(),
        topology: "ring".to_owned(),
        head_mode: "hybrid".to_owned(),
        microbatch: 256,
        draft_k: 4,
        prompt_tokens: 2048,
        no_standby: false,
        sort_by_ram: true,
        emit_toml: false,
        emit_bootstrap: true,
        workdir: None,
    }
}

#[cfg(unix)]
fn write_fake_adb_script(bin_dir: &Path, log_path: &Path) -> TestResult {
    use std::os::unix::fs::PermissionsExt as _;

    let adb_path = bin_dir.join("adb");
    let log_literal = format!("{:?}", log_path.display().to_string());
    let script = format!(
        r#"#!/usr/bin/env python3
from __future__ import annotations
import pathlib
import shutil
import sys

LOG_PATH = pathlib.Path({log_literal})
args = sys.argv[1:]
with LOG_PATH.open("a", encoding="utf-8") as fh:
    fh.write(" ".join(args) + "\n")

if args == ["devices"]:
    print("List of devices attached")
    print("SER_ETH_24G\tdevice")
    print("SER_USB_16G\tdevice")
    print("SER_WIFI_12G\tdevice")
    raise SystemExit(0)

if len(args) >= 3 and args[0] == "-s":
    serial = args[1]
    rest = args[2:]
    if rest == ["shell", "cat", "/proc/meminfo"]:
        mem_kib = {{
            "SER_ETH_24G": 24 * 1024 * 1024,
            "SER_USB_16G": 16 * 1024 * 1024,
            "SER_WIFI_12G": 12 * 1024 * 1024,
        }}[serial]
        avail_kib = int(mem_kib * 0.85)
        print(f"MemTotal:       {{mem_kib}} kB")
        print(f"MemAvailable:   {{avail_kib}} kB")
        raise SystemExit(0)
    if rest == ["shell", "dumpsys", "battery"]:
        print("Current Battery Service state:")
        print("  level: 88")
        print("  temperature: 315")
        raise SystemExit(0)
    if rest == ["shell", "ip", "-4", "-o", "addr", "show"]:
        if serial == "SER_ETH_24G":
            print("1: lo    inet 127.0.0.1/8 scope host lo")
            print("4: rmnet_data0    inet 10.44.1.9/24 scope global rmnet_data0")
            print("6: wlan0    inet 192.168.1.50/24 brd 192.168.1.255 scope global wlan0")
            print("9: eth0    inet 192.168.50.10/24 brd 192.168.50.255 scope global eth0")
        elif serial == "SER_USB_16G":
            print("1: lo    inet 127.0.0.1/8 scope host lo")
            print("5: ccmni0    inet 10.55.2.8/24 scope global ccmni0")
            print("6: wlan0    inet 192.168.1.51/24 brd 192.168.1.255 scope global wlan0")
            print("8: rndis0    inet 192.168.42.11/24 brd 192.168.42.255 scope global rndis0")
        else:
            print("1: lo    inet 127.0.0.1/8 scope host lo")
            print("3: tun0    inet 100.80.1.7/32 scope global tun0")
            print("6: wlan0    inet 192.168.1.52/24 brd 192.168.1.255 scope global wlan0")
        raise SystemExit(0)
    if rest == ["shell", "cmd", "wifi", "set-low-latency-mode", "enabled"] and serial == "SER_WIFI_12G":
        print("Unknown command: set-low-latency-mode", file=sys.stderr)
        raise SystemExit(1)
    if rest == ["shell", "dumpsys", "power"]:
        print("POWER MANAGER (dumpsys power)")
        print("  mWakefulness=Awake")
        raise SystemExit(0)
    if (
        rest[:2] == ["shell", "svc"]
        or rest[:2] == ["shell", "cmd"]
        or rest[:2] == ["shell", "settings"]
        or rest[:2] == ["shell", "input"]
    ):
        raise SystemExit(0)
    if rest[:3] == ["shell", "mkdir", "-p"]:
        raise SystemExit(0)
    if len(rest) == 3 and rest[0] == "push":
        src = pathlib.Path(rest[1])
        assert src.is_file(), f"missing source config {{src}}"
        pushed_copy = LOG_PATH.parent / f"pushed_{{serial}}.toml"
        shutil.copyfile(src, pushed_copy)
        raise SystemExit(0)

print(f"unexpected fake adb invocation: {{args}}", file=sys.stderr)
raise SystemExit(2)
"#,
    );
    std::fs::write(&adb_path, script)?;
    let mut perms = std::fs::metadata(&adb_path)?.permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&adb_path, perms)?;
    Ok(())
}

#[test]
fn test_cli_and_serve_ethernet_first_lan_selection() {
    assert_eq!(
        network_interface_priority("enx00e04c680102"),
        IFACE_PRIORITY_ETHERNET
    );
    assert_eq!(network_interface_priority("ncm0"), IFACE_PRIORITY_USB_LAN);
    assert_eq!(network_interface_priority("wlan0"), IFACE_PRIORITY_WIFI);
    assert_eq!(
        network_interface_priority("rmnet_data1"),
        IFACE_PRIORITY_CELLULAR_OR_TUNNEL
    );
    assert_eq!(network_interface_priority("lo"), IFACE_PRIORITY_SKIP);

    let mixed_with_eth = vec![
        ("lo".to_owned(), IpAddr::V4(Ipv4Addr::LOCALHOST)),
        (
            "rmnet_data0".to_owned(),
            IpAddr::V4(Ipv4Addr::new(10, 12, 0, 4)),
        ),
        ("tun0".to_owned(), IpAddr::V4(Ipv4Addr::new(100, 70, 0, 2))),
        (
            "wlan0".to_owned(),
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 33)),
        ),
        (
            "usb0".to_owned(),
            IpAddr::V4(Ipv4Addr::new(192, 168, 42, 33)),
        ),
        (
            "enx00e04c680102".to_owned(),
            IpAddr::V6(Ipv6Addr::new(0xfd10, 0, 0, 0, 0, 0, 0, 9)),
        ),
        (
            "eth0".to_owned(),
            IpAddr::V4(Ipv4Addr::new(192, 168, 50, 33)),
        ),
    ];
    assert_eq!(
        select_preferred_lan_host(&mixed_with_eth).as_deref(),
        Some("192.168.50.33")
    );

    let usb_over_wifi = vec![
        (
            "wlan0".to_owned(),
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 33)),
        ),
        (
            "rndis0".to_owned(),
            IpAddr::V4(Ipv4Addr::new(192, 168, 42, 9)),
        ),
    ];
    assert_eq!(
        select_preferred_lan_host(&usb_over_wifi).as_deref(),
        Some("192.168.42.9")
    );

    let cellular_only = vec![
        (
            "rmnet_data0".to_owned(),
            IpAddr::V4(Ipv4Addr::new(10, 12, 0, 4)),
        ),
        (
            "pdp_ip0".to_owned(),
            IpAddr::V4(Ipv4Addr::new(10, 13, 0, 8)),
        ),
        ("tun0".to_owned(), IpAddr::V4(Ipv4Addr::new(100, 70, 0, 2))),
    ];
    assert_eq!(select_preferred_lan_host(&cellular_only), None);

    let advertised = build_advertised_urls_for_interfaces("0.0.0.0", 8080, &mixed_with_eth);
    assert_eq!(
        advertised.get(1).map(String::as_str),
        Some("http://192.168.50.33:8080")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_cluster_status_surfaces_live_mobile_battery_charging_and_thermal_throttle()
-> TestResult {
    let power_phone0 = new_device_power_handle();
    let cfg0 = ServeConfig::default().with_device_power_handle(Arc::clone(&power_phone0));
    cfg0.set_device_power(Some(DevicePowerTelemetryDto {
        battery_percent: 94,
        is_charging: true,
        thermal_status_level: 1,
        thermal_throttling: false,
        preferred_transport: Some("ethernet".to_owned()),
    }));

    let power_phone1 = new_device_power_handle();
    let cfg1 = ServeConfig::default().with_device_power_handle(Arc::clone(&power_phone1));
    cfg1.set_device_power(Some(DevicePowerTelemetryDto {
        battery_percent: 27,
        is_charging: false,
        thermal_status_level: 4,
        thermal_throttling: true,
        preferred_transport: Some("wifi_24ghz".to_owned()),
    }));

    let cfg_desktop = ServeConfig::default();

    let mut srv0 = LiveTestServer::spawn(cfg0.clone(), "qwen3.5-397b-a17b").await?;
    let mut srv1 = LiveTestServer::spawn(cfg1.clone(), "qwen3.5-397b-a17b").await?;
    let mut srv2 = LiveTestServer::spawn(cfg_desktop, "qwen3.5-397b-a17b").await?;

    let tmp = tempfile::tempdir()?;
    let flm_cfg = FlmConfig {
        placement: PlacementConfig {
            routing_mode: ClusterRoutingMode::LayerRangePipeline,
            peers: vec![
                ClusterPeerConfig {
                    name: "phone-00".to_owned(),
                    url: srv0.base_url(),
                    token_ref: None,
                    tls_cert_fp: None,
                    roles: ClusterPeerRoles::pipeline_only(),
                    layer_range: Some(LayerRangeSpec { start: 0, end: 20 }),
                },
                ClusterPeerConfig {
                    name: "phone-01".to_owned(),
                    url: srv1.base_url(),
                    token_ref: None,
                    tls_cert_fp: None,
                    roles: ClusterPeerRoles::pipeline_only(),
                    layer_range: Some(LayerRangeSpec { start: 20, end: 40 }),
                },
                ClusterPeerConfig {
                    name: "desktop-02".to_owned(),
                    url: srv2.base_url(),
                    token_ref: None,
                    tls_cert_fp: None,
                    roles: ClusterPeerRoles::pipeline_only(),
                    layer_range: Some(LayerRangeSpec { start: 40, end: 60 }),
                },
            ],
            ..PlacementConfig::default()
        },
        ..FlmConfig::default()
    };
    std::fs::write(tmp.path().join(CONFIG_FILE_NAME), flm_cfg.to_toml()?)?;

    let workdir = tmp.path().to_path_buf();
    let report = tokio::task::spawn_blocking(move || {
        execute_cluster_command(&ClusterCliArgs {
            command: Some(ClusterSubcommand::Status),
            workdir: Some(workdir),
        })
    })
    .await??;

    assert_eq!(report.healthy_peers, 3);
    let p0 = report.peers.first().ok_or("missing phone-00")?;
    let p1 = report.peers.get(1).ok_or("missing phone-01")?;
    let p2 = report.peers.get(2).ok_or("missing desktop-02")?;
    assert_eq!(p0.reachability, PeerReachability::Healthy);
    assert_eq!(
        p0.device_power,
        Some(DevicePowerTelemetryDto {
            battery_percent: 94,
            is_charging: true,
            thermal_status_level: 1,
            thermal_throttling: false,
            preferred_transport: Some("ethernet".to_owned()),
        })
    );
    assert_eq!(
        p1.device_power,
        Some(DevicePowerTelemetryDto {
            battery_percent: 27,
            is_charging: false,
            thermal_status_level: 4,
            thermal_throttling: true,
            preferred_transport: Some("wifi_24ghz".to_owned()),
        })
    );
    assert_eq!(p2.device_power, None);

    let table = format_cluster_status_table(&report);
    assert!(table.contains("POWER"), "missing POWER column:\n{table}");
    assert!(
        table.contains("94%⚡ ethernet"),
        "missing charging + ethernet telemetry:\n{table}"
    );
    assert!(
        table.contains("27% unplugged wifi_24ghz [THERMAL THROTTLE]"),
        "missing unplugged + thermal throttle warning:\n{table}"
    );
    assert!(
        table.contains("Throttled: 1 [THERMAL THROTTLE]"),
        "missing header throttle summary:\n{table}"
    );

    // Live cooldown update propagates without restarting the worker server.
    cfg1.set_device_power(Some(DevicePowerTelemetryDto {
        battery_percent: 55,
        is_charging: true,
        thermal_status_level: 0,
        thermal_throttling: false,
        preferred_transport: Some("wifi_6ghz".to_owned()),
    }));
    let workdir2 = tmp.path().to_path_buf();
    let cooled = tokio::task::spawn_blocking(move || {
        execute_cluster_command(&ClusterCliArgs {
            command: Some(ClusterSubcommand::Status),
            workdir: Some(workdir2),
        })
    })
    .await??;
    let cooled_table = format_cluster_status_table(&cooled);
    assert!(
        cooled_table.contains("55%⚡ wifi_6ghz") && !cooled_table.contains("[THERMAL THROTTLE]"),
        "expected thermal throttle cleared after cooldown:\n{cooled_table}"
    );

    srv0.shutdown().await;
    srv1.shutdown().await;
    srv2.shutdown().await;
    Ok(())
}

#[cfg(unix)]
#[test]
fn test_bootstrap_python_adb_ethernet_first_ip_power_tune_and_restore() -> TestResult {
    let plan_report = execute_cluster_plan_command(&default_plan_args("1x24G,1x16G,1x12G"))?;
    let bootstrap_py = format_cluster_bootstrap_python(&plan_report)?;

    let tmp = tempfile::tempdir()?;
    let script_path = tmp.path().join("bootstrap.py");
    std::fs::write(&script_path, &bootstrap_py)?;

    let compile_out = Command::new("python3")
        .args(["-m", "py_compile"])
        .arg(&script_path)
        .output()?;
    assert!(
        compile_out.status.success(),
        "py_compile failed: {}",
        String::from_utf8_lossy(&compile_out.stderr)
    );

    let fake_bin = tmp.path().join("bin");
    std::fs::create_dir_all(&fake_bin)?;
    let adb_log = tmp.path().join("adb_calls.log");
    write_fake_adb_script(&fake_bin, &adb_log)?;
    let existing_path = std::env::var("PATH").unwrap_or_else(|_err| "/usr/bin:/bin".to_owned());
    let merged_path = format!("{}:{existing_path}", fake_bin.display());

    // 1. Full `--adb` run: Ethernet-first IP discovery + power/Wi-Fi tuning + OEM ROM fallback.
    let bundle_dir = tmp.path().join("bundle_tuned");
    let adb_out = Command::new("python3")
        .arg(&script_path)
        .arg("--output-dir")
        .arg(&bundle_dir)
        .arg("--adb")
        .env("PATH", &merged_path)
        .output()?;
    let stdout = String::from_utf8_lossy(&adb_out.stdout);
    let stderr = String::from_utf8_lossy(&adb_out.stderr);
    assert!(
        adb_out.status.success(),
        "bootstrap.py --adb failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("net=eth0 (192.168.50.10)"),
        "expected eth0 preferred over wlan0 & rmnet_data0:\n{stdout}"
    );
    assert!(
        stdout.contains("net=rndis0 (192.168.42.11)"),
        "expected rndis0 preferred over wlan0 & ccmni0:\n{stdout}"
    );
    assert!(
        stdout.contains("net=wlan0 (192.168.1.52)"),
        "expected wlan0 preferred over tun0 & lo:\n{stdout}"
    );
    assert!(
        stdout.contains("unsupported on ROM"),
        "expected non-fatal OEM ROM log when cmd wifi fails on SER_WIFI_12G:\n{stdout}"
    );

    let script_source = std::fs::read_to_string(&script_path)?;
    assert!(
        !script_source.contains("svc power stayon usb")
            && !script_source.contains("svc power stayon true")
            && !script_source.contains("KEYCODE_WAKEUP"),
        "generated bootstrap.py must never leave phone OLED screens awake"
    );

    let logged_calls = std::fs::read_to_string(&adb_log)?;
    assert!(
        !logged_calls.contains("svc power stayon usb")
            && !logged_calls.contains("svc power stayon true")
            && !logged_calls.contains("KEYCODE_WAKEUP"),
        "headless bootstrap must never enable stayon usb/true or KEYCODE_WAKEUP:\n{logged_calls}"
    );
    for serial in ["SER_ETH_24G", "SER_USB_16G", "SER_WIFI_12G"] {
        assert!(
            logged_calls.contains(&format!("-s {serial} shell svc power stayon false")),
            "missing display-off stayon false for {serial}:\n{logged_calls}"
        );
        assert!(
            logged_calls.contains(&format!(
                "-s {serial} shell settings put global stay_on_while_plugged_in 0"
            )),
            "missing stay_on_while_plugged_in 0 for {serial}:\n{logged_calls}"
        );
        assert!(
            logged_calls.contains(&format!(
                "-s {serial} shell settings put system screen_off_timeout 30000"
            )),
            "missing screen_off_timeout 30000 for {serial}:\n{logged_calls}"
        );
        assert!(
            logged_calls.contains(&format!("-s {serial} shell input keyevent KEYCODE_SLEEP")),
            "missing KEYCODE_SLEEP for awake phone {serial}:\n{logged_calls}"
        );
        assert!(
            logged_calls.contains(&format!(
                "-s {serial} shell cmd wifi set-low-latency-mode enabled"
            )),
            "missing wifi low-latency enable for {serial}:\n{logged_calls}"
        );
    }

    // Verify rewritten head and worker TOMLs use the Ethernet/USB/Wi-Fi IPs and pass validation.
    let head_toml = std::fs::read_to_string(bundle_dir.join("head").join(CONFIG_FILE_NAME))?;
    assert!(
        head_toml.contains("http://192.168.42.11:8080"),
        "{head_toml}"
    );
    assert!(
        head_toml.contains("http://192.168.1.52:8080"),
        "{head_toml}"
    );
    assert!(!head_toml.contains("10.44.1.9") && !head_toml.contains("10.55.2.8"));
    let parsed_head = FlmConfig::from_toml(&head_toml)?;
    parsed_head.placement.validate()?;

    let pushed_worker = std::fs::read_to_string(tmp.path().join("pushed_SER_USB_16G.toml"))?;
    assert!(
        pushed_worker.contains("http://192.168.1.52:8080"),
        "worker ring hop must rewrite to discovered IP:\n{pushed_worker}"
    );
    let parsed_worker = FlmConfig::from_toml(&pushed_worker)?;
    parsed_worker.placement.validate()?;

    // 2. `--adb --no-power-tune`: zero power/wifi shell calls.
    std::fs::write(&adb_log, "")?;
    let no_tune_dir = tmp.path().join("bundle_notune");
    let no_tune_out = Command::new("python3")
        .arg(&script_path)
        .arg("--output-dir")
        .arg(&no_tune_dir)
        .args(["--adb", "--no-power-tune"])
        .env("PATH", &merged_path)
        .output()?;
    assert!(no_tune_out.status.success());
    let no_tune_calls = std::fs::read_to_string(&adb_log)?;
    assert!(
        !no_tune_calls.contains("svc power stayon"),
        "{no_tune_calls}"
    );
    assert!(
        !no_tune_calls.contains("set-low-latency-mode"),
        "{no_tune_calls}"
    );

    // 3. `--restore-power`: reverts stayon + low-latency Wi-Fi on every phone and exits 0.
    std::fs::write(&adb_log, "")?;
    let restore_out = Command::new("python3")
        .arg(&script_path)
        .arg("--restore-power")
        .env("PATH", &merged_path)
        .output()?;
    let restore_stdout = String::from_utf8_lossy(&restore_out.stdout);
    assert!(
        restore_out.status.success(),
        "restore-power failed: {}",
        String::from_utf8_lossy(&restore_out.stderr)
    );
    assert!(restore_stdout.contains("Restoring default power and Wi-Fi settings"));
    let restore_calls = std::fs::read_to_string(&adb_log)?;
    for serial in ["SER_ETH_24G", "SER_USB_16G", "SER_WIFI_12G"] {
        assert!(
            restore_calls.contains(&format!("-s {serial} shell svc power stayon false")),
            "missing stayon false for {serial}:\n{restore_calls}"
        );
        assert!(
            restore_calls.contains(&format!(
                "-s {serial} shell settings put global stay_on_while_plugged_in 0"
            )),
            "missing stay_on_while_plugged_in 0 for {serial}:\n{restore_calls}"
        );
        assert!(
            restore_calls.contains(&format!(
                "-s {serial} shell settings put system screen_off_timeout 30000"
            )),
            "missing screen_off_timeout 30000 for {serial}:\n{restore_calls}"
        );
        assert!(
            restore_calls.contains(&format!("-s {serial} shell input keyevent KEYCODE_SLEEP")),
            "missing KEYCODE_SLEEP for {serial}:\n{restore_calls}"
        );
        assert!(
            restore_calls.contains(&format!(
                "-s {serial} shell cmd wifi set-low-latency-mode disabled"
            )),
            "missing low-latency disable for {serial}:\n{restore_calls}"
        );
    }
    assert!(!restore_calls.contains(" push "), "{restore_calls}");

    Ok(())
}
