//! Emitted Python 3 bootstrap core helpers: RFC 7335 464XLAT filtering, serial resolution,
//! validation helpers, URL rewriting, and ADB health/power primitives.

#![forbid(unsafe_code)]

pub(super) const PYTHON_BOOTSTRAP_CORE: &str = r##"


@dataclass(frozen=True)
class AdbDeviceHealth:
    serial: str
    mem_total_bytes: int
    mem_avail_bytes: int
    battery_celsius: float | None
    preferred_iface: str | None
    preferred_ipv4: str | None


def validate_tcp_port(port: int, label: str, allow_ephemeral: bool = False) -> int:
    if isinstance(port, bool) or not isinstance(port, int):
        raise ValueError(f"{label} must be an integer TCP port, got {port!r}")
    min_port = EPHEMERAL_TCP_PORT if allow_ephemeral else MIN_TCP_PORT
    if port < min_port or port > MAX_TCP_PORT:
        raise ValueError(f"{label} must be in {min_port}..={MAX_TCP_PORT}, got {port}")
    return port


def validate_max_parallel_pushes(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{FLAG_MAX_PARALLEL_PUSHES} must be an integer, got {value!r}")
    if value < MIN_PARALLEL_ADB_PUSHES or value > MAX_PARALLEL_ADB_PUSHES:
        raise ValueError(
            f"{FLAG_MAX_PARALLEL_PUSHES} must be in "
            f"{MIN_PARALLEL_ADB_PUSHES}..={MAX_PARALLEL_ADB_PUSHES}, got {value}"
        )
    return value


def validate_max_parallel_per_bus(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{FLAG_MAX_PARALLEL_PER_BUS} must be an integer, got {value!r}")
    if value < MIN_PARALLEL_ADB_PUSHES or value > MAX_PARALLEL_ADB_PUSHES:
        raise ValueError(
            f"{FLAG_MAX_PARALLEL_PER_BUS} must be in "
            f"{MIN_PARALLEL_ADB_PUSHES}..={MAX_PARALLEL_ADB_PUSHES}, got {value}"
        )
    return value


def extract_usb_bus_from_port(usb_port: str) -> str | None:
    cleaned = usb_port.strip()
    if cleaned.startswith(USB_PORT_TOKEN_PREFIX):
        cleaned = cleaned[len(USB_PORT_TOKEN_PREFIX) :]
    bus = cleaned.split("-", 1)[0].strip()
    return bus if bus and bus.isdigit() else None


def parse_adb_serial_usb_buses(devices_long_output: str) -> dict[str, str]:
    buses: dict[str, str] = {}
    for line in devices_long_output.splitlines():
        parts = line.strip().split()
        if len(parts) < 2 or parts[1] != ADB_DEVICE_STATE_ONLINE:
            continue
        serial = parts[0]
        for tok in parts[2:]:
            if tok.startswith(USB_PORT_TOKEN_PREFIX):
                bus = extract_usb_bus_from_port(tok)
                if bus is not None:
                    buses[serial] = bus
                break
    return buses


def discover_adb_serial_usb_buses(
    run_adb_fn: Callable[[list[str]], str] | None = None,
) -> dict[str, str]:
    runner = run_adb_fn if run_adb_fn is not None else run_adb
    try:
        output = runner([ADB_SUBCMD_DEVICES, ADB_FLAG_LONG])
    except (subprocess.SubprocessError, OSError):
        return {}
    return parse_adb_serial_usb_buses(output)


def normalize_serial_list(
    raw_values: list[str],
    flag_name: str,
    reject_duplicates: bool,
) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw_entry in raw_values:
        parts = raw_entry.split(",")
        for part in parts:
            serial = part.strip()
            if not serial:
                raise ValueError(f"{flag_name} must not contain empty serial values")
            if serial in seen:
                if reject_duplicates:
                    raise ValueError(f"{flag_name} contains duplicate serial '{serial}'")
                continue
            seen.add(serial)
            cleaned.append(serial)
    return cleaned


def resolve_target_serials(
    discovered_serials: list[str],
    explicit_serials: list[str],
    excluded_serials: list[str],
    require_discovered: bool = False,
) -> list[str]:
    excluded_set = set(excluded_serials)
    if explicit_serials:
        conflicts = [s for s in explicit_serials if s in excluded_set]
        if conflicts:
            joined = ", ".join(conflicts)
            raise ValueError(
                f"explicitly requested {FLAG_SERIALS} conflict with "
                f"{FLAG_EXCLUDE_SERIAL}: {joined}"
            )
        if require_discovered:
            discovered_set = set(discovered_serials)
            missing = [s for s in explicit_serials if s not in discovered_set]
            if missing:
                joined_missing = ", ".join(missing)
                raise RuntimeError(
                    f"requested ADB serial(s) not connected: {joined_missing}"
                )
        return list(explicit_serials)
    return [s for s in discovered_serials if s not in excluded_set]


def is_464xlat_ipv4(ipv4: str) -> bool:
    """Return True when `ipv4` falls inside RFC 7335 464XLAT `192.0.0.0/29` (`192.0.0.0..=192.0.0.7`)."""
    if not ipv4.startswith(IPV4_464XLAT_NET_PREFIX):
        return False
    octets = ipv4.split(".")
    if len(octets) != IPV4_OCTET_COUNT or not octets[3].isdigit():
        return False
    host_octet = int(octets[3])
    return IPV4_464XLAT_MIN_HOST_OCTET <= host_octet <= IPV4_464XLAT_MAX_HOST_OCTET


def rank_interface_priority(iface_name: str) -> int:
    lower = iface_name.strip().lower()
    if (
        not lower
        or lower in LOOPBACK_IFACE_NAMES
        or lower.startswith(CLAT_IFACE_PREFIXES)
        or lower.startswith(SKIPPED_IFACE_PREFIXES)
    ):
        return IFACE_PRIORITY_SKIP
    if lower.startswith(ETHERNET_PREFIXES):
        return IFACE_PRIORITY_ETHERNET
    if lower.startswith(USB_LAN_PREFIXES):
        return IFACE_PRIORITY_USB_LAN
    if lower.startswith(WIFI_PREFIXES):
        return IFACE_PRIORITY_WIFI
    return IFACE_PRIORITY_OTHER


def parse_adb_ipv4_candidates(ip_addr_output: str) -> list[tuple[int, str, str]]:
    candidates: list[tuple[int, str, str]] = []
    seen_ips: set[str] = set()
    for raw_line in ip_addr_output.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < MIN_IP_ADDR_LINE_PARTS or IP_ADDR_INET_TOKEN not in parts:
            continue
        iface = parts[1].rstrip(":").split("@", 1)[0]
        if iface.strip().lower().startswith(CLAT_IFACE_PREFIXES):
            continue
        priority = rank_interface_priority(iface)
        if priority >= IFACE_PRIORITY_SKIP:
            continue
        inet_idx = parts.index(IP_ADDR_INET_TOKEN)
        if inet_idx + 1 >= len(parts):
            continue
        ipv4 = parts[inet_idx + 1].split("/", 1)[0].strip()
        if (
            not ipv4
            or ipv4.startswith(IPV4_LOOPBACK_PREFIX)
            or ipv4.startswith(IPV4_LINK_LOCAL_PREFIX)
            or is_464xlat_ipv4(ipv4)
        ):
            continue
        if ipv4 not in seen_ips:
            seen_ips.add(ipv4)
            candidates.append((priority, iface, ipv4))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates


def select_adb_preferred_ip(ip_addr_output: str) -> tuple[str, str] | None:
    ranked = parse_adb_ipv4_candidates(ip_addr_output)
    if not ranked:
        return None
    _prio, iface, ipv4 = ranked[0]
    return (iface, ipv4)


def replace_url_host(url: str, new_ipv4: str) -> str:
    parsed = urlsplit(url)
    netloc = f"{new_ipv4}:{parsed.port}" if parsed.port is not None else new_ipv4
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)).rstrip("/")


def format_gib(num_bytes: int) -> str:
    return f"{num_bytes / BYTES_PER_GIB:.2f} GiB"


def apply_url_overrides(text: str, url_map: dict[str, str]) -> str:
    updated = text
    for old_url, new_url in sorted(url_map.items(), key=lambda pair: len(pair[0]), reverse=True):
        updated = updated.replace(old_url, new_url)
    return updated


def apply_model_override(command: str, default_model: str, model_url: str | None) -> str:
    if not model_url:
        return command
    target = f" {default_model} "
    replacement = f" {model_url} "
    return command.replace(target, replacement, 1)


def is_http_model_url(model_ref: str) -> bool:
    lowered = model_ref.strip().lower()
    return lowered.startswith(HTTP_SCHEME_PREFIX) or lowered.startswith(HTTPS_SCHEME_PREFIX)


def resolve_remote_state_dir(remote_dir: str) -> str:
    cleaned = remote_dir.rstrip("/")
    if not cleaned:
        raise ValueError("remote ADB directory must not be empty")
    return f"{cleaned}/{DEFAULT_STATE_SUBDIR}"


def load_host_map(path: Path, nodes: list[dict[str, Any]]) -> dict[str, str]:
    raw_map = json.loads(path.read_text(encoding=UTF8_ENCODING))
    if not isinstance(raw_map, dict):
        raise ValueError(f"host map '{path}' must be a JSON object mapping node name -> URL")
    replacements: dict[str, str] = {}
    by_name = {str(node["name"]): str(node["url"]) for node in nodes}
    for name, new_url in raw_map.items():
        if name not in by_name:
            raise ValueError(f"unknown phone '{name}' in host map '{path}'")
        clean_url = str(new_url).strip().rstrip("/")
        if not (
            clean_url.startswith(HTTP_SCHEME_PREFIX) or clean_url.startswith(HTTPS_SCHEME_PREFIX)
        ):
            raise ValueError(f"invalid URL '{new_url}' for '{name}'; expected http(s)://host:port")
        replacements[by_name[name]] = clean_url
    return replacements


def run_adb(args: list[str], timeout_secs: float = ADB_CMD_TIMEOUT_SECS) -> str:
    proc = subprocess.run(
        [ADB_BIN, *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
    )
    return proc.stdout


def list_adb_serials() -> list[str]:
    output = run_adb([ADB_SUBCMD_DEVICES])
    serials: list[str] = []
    for line in output.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == ADB_DEVICE_STATE_ONLINE:
            serials.append(parts[0])
    return serials


def run_adb_nonfatal(serial: str, cmd_args: tuple[str, ...], label: str) -> str:
    try:
        proc = subprocess.run(
            [ADB_BIN, ADB_FLAG_SERIAL, serial, *cmd_args],
            check=False,
            capture_output=True,
            text=True,
            timeout=ADB_CMD_TIMEOUT_SECS,
        )
    except subprocess.SubprocessError as exc:
        print(f"  note [{serial}]: '{label}' skipped ({exc})")
        return f"{label}=skipped"

    combined = f"{proc.stdout}\n{proc.stderr}".strip()
    lowered = combined.lower()
    if proc.returncode != 0 or any(marker in lowered for marker in UNSUPPORTED_CMD_MARKERS):
        first_line = combined.splitlines()[0] if combined else f"exit {proc.returncode}"
        print(f"  note [{serial}]: '{label}' unsupported on ROM ({first_line})")
        return f"{label}=unsupported"
    return f"{label}=ok"


def is_android_display_awake(dumpsys_power_output: str) -> bool:
    lowered = dumpsys_power_output.lower()
    return any(marker in lowered for marker in AWAKE_DISPLAY_MARKERS)


def sleep_adb_display_if_awake(serial: str) -> str:
    try:
        proc = subprocess.run(
            [ADB_BIN, ADB_FLAG_SERIAL, serial, ADB_SUBCMD_SHELL, "dumpsys", "power"],
            check=False,
            capture_output=True,
            text=True,
            timeout=ADB_CMD_TIMEOUT_SECS,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return f"display_sleep=skipped({exc})"
    if proc.returncode != 0:
        return "display_sleep=unknown"
    if not is_android_display_awake(proc.stdout):
        return "display_sleep=already_off"
    return run_adb_nonfatal(
        serial,
        (ADB_SUBCMD_SHELL, "input", "keyevent", KEYCODE_SLEEP),
        f"input keyevent {KEYCODE_SLEEP}",
    )


def apply_adb_power_commands(
    serial: str,
    commands: tuple[tuple[tuple[str, ...], str], ...],
    sleep_display: bool = True,
) -> list[str]:
    outcomes = [run_adb_nonfatal(serial, cmd_args, label) for cmd_args, label in commands]
    if sleep_display:
        outcomes.append(sleep_adb_display_if_awake(serial))
    return outcomes


def restore_adb_power_fleet(
    dry_run: bool,
    explicit_serials: list[str] | None = None,
    excluded_serials: list[str] | None = None,
) -> int:
    req_serials = list(explicit_serials) if explicit_serials else []
    excl_serials = list(excluded_serials) if excluded_serials else []
    if dry_run:
        targets = resolve_target_serials(req_serials, req_serials, excl_serials)
        labels = targets if targets else ["<serial>"]
        print("ADB power/Wi-Fi restore dry-run:")
        if excl_serials:
            print(f"  excluding serial(s): {', '.join(excl_serials)}")
        for serial_label in labels:
            for _cmd_args, label in ADB_POWER_RESTORE_CMDS:
                print(f"  adb -s {serial_label} shell {label}")
            print(
                f"  adb -s {serial_label} shell dumpsys power  "
                f"# if awake: input keyevent {KEYCODE_SLEEP}"
            )
        return 0

    discovered = list_adb_serials()
    serials = resolve_target_serials(
        discovered,
        req_serials,
        excl_serials,
        require_discovered=bool(req_serials),
    )
    if not serials:
        print("No eligible connected ADB devices found; nothing to restore.")
        return 0

    print(f"Restoring default power and Wi-Fi settings across {len(serials)} ADB phone(s):")
    for serial in serials:
        outcomes = apply_adb_power_commands(serial, ADB_POWER_RESTORE_CMDS, sleep_display=True)
        print(f"  restored {serial}: {', '.join(outcomes)}")
    return 0


def discover_adb_device_ip(serial: str) -> tuple[str, str] | None:
    try:
        proc = subprocess.run(
            [ADB_BIN, ADB_FLAG_SERIAL, serial, ADB_SUBCMD_SHELL, "ip", "-4", "-o", "addr", "show"],
            check=False,
            capture_output=True,
            text=True,
            timeout=ADB_CMD_TIMEOUT_SECS,
        )
    except subprocess.SubprocessError as exc:
        print(f"  note [{serial}]: IP discovery skipped ({exc})")
        return None
    if proc.returncode != 0:
        return None
    return select_adb_preferred_ip(proc.stdout)


def probe_adb_device(serial: str) -> AdbDeviceHealth:
    meminfo = run_adb([ADB_FLAG_SERIAL, serial, ADB_SUBCMD_SHELL, "cat", "/proc/meminfo"])
    mem_total = 0
    mem_avail = 0
    for line in meminfo.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] == "MemTotal:":
            mem_total = int(fields[1]) * BYTES_PER_KIB
        elif len(fields) >= 2 and fields[0] == "MemAvailable:":
            mem_avail = int(fields[1]) * BYTES_PER_KIB

    battery_out = run_adb([ADB_FLAG_SERIAL, serial, ADB_SUBCMD_SHELL, "dumpsys", "battery"])
    temp_c: float | None = None
    for line in battery_out.splitlines():
        stripped = line.strip()
        if stripped.startswith("temperature:"):
            raw_val = stripped.split(":", 1)[1].strip()
            temp_c = int(raw_val) / BATTERY_TEMP_TENTHS_C
            break

    ip_selection = discover_adb_device_ip(serial)
    pref_iface = ip_selection[0] if ip_selection is not None else None
    pref_ipv4 = ip_selection[1] if ip_selection is not None else None

    return AdbDeviceHealth(
        serial=serial,
        mem_total_bytes=mem_total,
        mem_avail_bytes=mem_avail,
        battery_celsius=temp_c,
        preferred_iface=pref_iface,
        preferred_ipv4=pref_ipv4,
    )
"##;
