//! Emitted Python 3 USB 3.20 ADB loopback ring planner, bounded parallel `adb push -z none`,
//! `--stop` swarm teardown, and bearer-authenticated stdlib HTTP reverse-proxy gateway.

#![forbid(unsafe_code)]

pub(super) const PYTHON_BOOTSTRAP_USB_GATEWAY: &str = r#"


@dataclass(frozen=True)
class AdbPushTask:
    serial: str
    local_path: str
    remote_path: str
    disable_compression: bool = True
    usb_bus: str | None = None


@dataclass(frozen=True)
class AdbForwardEntry:
    serial: str
    local_spec: str
    remote_spec: str


@dataclass(frozen=True)
class UsbAdbNodeTunnel:
    node_name: str
    serial: str
    is_head: bool
    port: int
    next_port: int
    head_port: int
    pack_http_port: int | None
    old_url: str
    loopback_url: str
    state_dir: str
    forward_cmd: tuple[str, ...]
    reverse_cmds: tuple[tuple[str, ...], ...]
    serve_command: str


@dataclass(frozen=True)
class UsbAdbRingPlan:
    base_port: int
    head_port: int
    pack_http_port: int | None
    state_dir: str
    url_map: dict[str, str]
    nodes: tuple[UsbAdbNodeTunnel, ...]


@dataclass(frozen=True)
class GatewayAuthConfig:
    bind_host: str
    bind_port: int
    is_loopback: bool
    bearer_token: str
    auth_source: str


def _upsert_cli_flag(tokens: list[str], flag: str, value: str) -> list[str]:
    updated: list[str] = []
    idx = 0
    replaced = False
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == flag and idx + 1 < len(tokens):
            if not replaced:
                updated.extend([flag, value])
                replaced = True
            idx += 2
            continue
        if tok.startswith(f"{flag}="):
            if not replaced:
                updated.extend([flag, value])
                replaced = True
            idx += 1
            continue
        updated.append(tok)
        idx += 1
    if not replaced:
        updated.extend([flag, value])
    return updated


def rewrite_usb_serve_command(
    serve_command: str,
    port: int,
    state_dir: str = DEFAULT_ADB_STATE_DIR,
    default_model: str | None = None,
    model_override: str | None = None,
) -> str:
    validate_tcp_port(port, FLAG_PORT)
    if not state_dir.strip():
        raise ValueError("LoadCrashGuard state_dir must not be empty")
    effective_cmd = (
        apply_model_override(serve_command, default_model, model_override)
        if default_model is not None
        else serve_command
    )
    tokens = shlex.split(effective_cmd)
    tokens = _upsert_cli_flag(tokens, FLAG_HOST, LOOPBACK_IPV4)
    tokens = _upsert_cli_flag(tokens, FLAG_PORT, str(port))
    tokens = _upsert_cli_flag(tokens, FLAG_BACKEND, DEFAULT_USB_SERVE_BACKEND)
    tokens = _upsert_cli_flag(tokens, FLAG_KV_PRECISION, DEFAULT_USB_KV_PRECISION)
    tokens = _upsert_cli_flag(tokens, FLAG_STORE_DIR, state_dir)
    if FLAG_GPU_PREWAKE not in tokens:
        tokens.append(FLAG_GPU_PREWAKE)
    env_prefix = f"{FLM_STORE_DIR_ENV}={shlex.quote(state_dir)}"
    return f"{env_prefix} {shlex.join(tokens)}"


def build_usb_adb_ring_plan(
    nodes: list[dict[str, Any]],
    serials: list[str],
    base_port: int = DEFAULT_USB_RING_BASE_PORT,
    remote_dir: str = DEFAULT_ADB_REMOTE_DIR,
    state_dir: str | None = None,
    pack_http_port: int | None = None,
    default_model: str | None = None,
    model_override: str | None = None,
) -> UsbAdbRingPlan:
    if not nodes:
        raise ValueError("USB-ADB ring plan requires at least one active node")
    validate_tcp_port(base_port, FLAG_USB_BASE_PORT)
    node_count = len(nodes)
    max_assigned_port = base_port + node_count - 1
    if max_assigned_port > MAX_TCP_PORT:
        raise ValueError(
            f"USB-ADB ring port range {base_port}..={max_assigned_port} exceeds {MAX_TCP_PORT}"
        )
    if len(serials) < node_count:
        raise ValueError(
            f"USB-ADB ring plan requires {node_count} serial(s), got {len(serials)}"
        )
    if pack_http_port is not None:
        validate_tcp_port(pack_http_port, FLAG_PACK_HTTP_PORT)
        if base_port <= pack_http_port <= max_assigned_port:
            raise ValueError(
                f"{FLAG_PACK_HTTP_PORT} ({pack_http_port}) collides with USB-ADB ring port "
                f"range {base_port}..={max_assigned_port}"
            )

    resolved_state_dir = state_dir if state_dir is not None else resolve_remote_state_dir(remote_dir)
    if not resolved_state_dir.strip():
        raise ValueError("LoadCrashGuard state_dir must not be empty")

    head_index = 0
    for idx, node in enumerate(nodes):
        if bool(node.get("is_head", False)):
            head_index = idx
            break
    head_port = base_port + head_index

    url_map: dict[str, str] = {}
    url_to_port: dict[str, int] = {}
    clean_serials: list[str] = []
    for idx, node in enumerate(nodes):
        serial_i = serials[idx].strip()
        if not serial_i:
            raise ValueError(f"serial at ring index {idx} must not be empty")
        clean_serials.append(serial_i)
        port_i = base_port + idx
        old_url = str(node["url"])
        url_map[old_url] = f"{HTTP_SCHEME_PREFIX}{LOOPBACK_IPV4}:{port_i}"
        url_to_port[old_url] = port_i

    tunnels: list[UsbAdbNodeTunnel] = []
    for idx, node in enumerate(nodes):
        serial_i = clean_serials[idx]
        port_i = base_port + idx
        old_url = str(node["url"])
        loopback_url = url_map[old_url]
        hop_url = node.get("next_ring_hop_url")
        if isinstance(hop_url, str) and hop_url in url_to_port:
            next_port = url_to_port[hop_url]
        else:
            next_port = base_port + ((idx + 1) % node_count)

        port_spec = f"{TCP_PORT_SPEC_PREFIX}{port_i}"
        forward_cmd = (ADB_FLAG_SERIAL, serial_i, ADB_SUBCMD_FORWARD, port_spec, port_spec)

        reverse_ports: list[int] = []
        if idx == head_index:
            for other_idx in range(node_count):
                if other_idx != head_index:
                    reverse_ports.append(base_port + other_idx)
        else:
            agent_toml_text = str(node.get("agent_toml", ""))
            peer_ports = [
                mapped_port
                for orig_url, mapped_port in url_to_port.items()
                if orig_url != old_url and orig_url in agent_toml_text
            ]
            for candidate_port in (next_port, head_port, *peer_ports):
                if candidate_port != port_i and candidate_port not in reverse_ports:
                    reverse_ports.append(candidate_port)
        if pack_http_port is not None and pack_http_port not in reverse_ports:
            reverse_ports.append(pack_http_port)

        reverse_cmds = tuple(
            (
                ADB_FLAG_SERIAL,
                serial_i,
                ADB_SUBCMD_REVERSE,
                f"{TCP_PORT_SPEC_PREFIX}{rev_port}",
                f"{TCP_PORT_SPEC_PREFIX}{rev_port}",
            )
            for rev_port in reverse_ports
        )
        rewritten_serve = rewrite_usb_serve_command(
            str(node["serve_command"]),
            port=port_i,
            state_dir=resolved_state_dir,
            default_model=default_model,
            model_override=model_override,
        )
        tunnels.append(
            UsbAdbNodeTunnel(
                node_name=str(node["name"]),
                serial=serial_i,
                is_head=bool(node.get("is_head", False)),
                port=port_i,
                next_port=next_port,
                head_port=head_port,
                pack_http_port=pack_http_port,
                old_url=old_url,
                loopback_url=loopback_url,
                state_dir=resolved_state_dir,
                forward_cmd=forward_cmd,
                reverse_cmds=reverse_cmds,
                serve_command=rewritten_serve,
            )
        )

    return UsbAdbRingPlan(
        base_port=base_port,
        head_port=head_port,
        pack_http_port=pack_http_port,
        state_dir=resolved_state_dir,
        url_map=url_map,
        nodes=tuple(tunnels),
    )


def build_adb_push_args(
    serial: str,
    local_path: str | Path,
    remote_path: str,
    disable_compression: bool = True,
) -> list[str]:
    if disable_compression:
        return [
            ADB_FLAG_SERIAL,
            serial,
            ADB_SUBCMD_PUSH,
            *ADB_PUSH_NO_COMPRESS_ARGS,
            str(local_path),
            remote_path,
        ]
    return [ADB_FLAG_SERIAL, serial, ADB_SUBCMD_PUSH, str(local_path), remote_path]


def _default_adb_push_runner(args: list[str]) -> str:
    return run_adb(args, timeout_secs=ADB_PUSH_TIMEOUT_SECS)


def _interleave_tasks_by_bus(
    tasks: list[AdbPushTask],
    serial_usb_buses: Mapping[str, str] | None,
) -> list[tuple[AdbPushTask, str]]:
    buckets: dict[str, list[AdbPushTask]] = {}
    bus_order: list[str] = []
    for task in tasks:
        resolved_bus = task.usb_bus
        if resolved_bus is None and serial_usb_buses is not None:
            resolved_bus = serial_usb_buses.get(task.serial)
        bus_key = resolved_bus if resolved_bus else f"serial:{task.serial}"
        if bus_key not in buckets:
            buckets[bus_key] = []
            bus_order.append(bus_key)
        buckets[bus_key].append(task)
    interleaved: list[tuple[AdbPushTask, str]] = []
    while True:
        progressed = False
        for bus_key in bus_order:
            q = buckets[bus_key]
            if q:
                interleaved.append((q.pop(0), bus_key))
                progressed = True
        if not progressed:
            break
    return interleaved


def push_files_bounded_parallel(
    tasks: list[AdbPushTask],
    max_parallel_pushes: int = DEFAULT_MAX_PARALLEL_ADB_PUSHES,
    push_fn: Callable[[list[str]], str] = _default_adb_push_runner,
    max_parallel_per_bus: int = DEFAULT_MAX_PARALLEL_PUSHES_PER_USB_BUS,
    serial_usb_buses: Mapping[str, str] | None = None,
) -> list[str]:
    bounded = validate_max_parallel_pushes(max_parallel_pushes)
    bounded_per_bus = min(bounded, validate_max_parallel_per_bus(max_parallel_per_bus))
    if not tasks:
        return []
    scheduled = _interleave_tasks_by_bus(tasks, serial_usb_buses)
    bus_semaphores: dict[str, threading.Semaphore] = {}
    for _task, bus_key in scheduled:
        if bus_key not in bus_semaphores:
            bus_semaphores[bus_key] = threading.Semaphore(bounded_per_bus)

    def _run_with_bus_gate(task: AdbPushTask, bus_key: str) -> str:
        cmd = build_adb_push_args(
            task.serial, task.local_path, task.remote_path, task.disable_compression
        )
        sem = bus_semaphores[bus_key]
        sem.acquire()
        try:
            return push_fn(cmd)
        finally:
            sem.release()

    with ThreadPoolExecutor(max_workers=bounded) as pool:
        futures = [pool.submit(_run_with_bus_gate, task, bus_key) for task, bus_key in scheduled]
        return [fut.result() for fut in futures]


def parse_adb_forward_entries(forward_list_output: str) -> list[AdbForwardEntry]:
    entries: list[AdbForwardEntry] = []
    for raw_line in forward_list_output.splitlines():
        parts = raw_line.strip().split()
        if len(parts) >= ADB_FORWARD_LIST_MIN_PARTS:
            entries.append(
                AdbForwardEntry(
                    serial=parts[0],
                    local_spec=parts[1],
                    remote_spec=parts[2],
                )
            )
    return entries


def parse_tcp_port_from_spec(spec: str) -> int | None:
    cleaned = spec.strip()
    if not cleaned.startswith(TCP_PORT_SPEC_PREFIX):
        return None
    port_str = cleaned[len(TCP_PORT_SPEC_PREFIX) :]
    if not port_str.isdigit():
        return None
    port = int(port_str)
    return port if MIN_TCP_PORT <= port <= MAX_TCP_PORT else None


def detect_usb_ring_port_conflicts(
    ring_plan: UsbAdbRingPlan,
    existing_forwards: list[AdbForwardEntry],
) -> list[str]:
    conflicts: list[str] = []
    by_local: dict[str, list[AdbForwardEntry]] = {}
    for entry in existing_forwards:
        by_local.setdefault(entry.local_spec, []).append(entry)
    for node in ring_plan.nodes:
        port_spec = f"{TCP_PORT_SPEC_PREFIX}{node.port}"
        for entry in by_local.get(port_spec, []):
            if entry.serial != node.serial or entry.remote_spec != port_spec:
                conflicts.append(
                    f"{port_spec} (needed by {node.node_name}/{node.serial}) is already bound on "
                    f"{entry.serial} -> {entry.remote_spec}"
                )
    return conflicts


def _is_local_tcp_port_free(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((LOOPBACK_IPV4, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def find_free_usb_base_port(
    node_count: int,
    existing_forwards: list[AdbForwardEntry],
    start_port: int = DEFAULT_USB_RING_BASE_PORT,
    pack_http_port: int | None = None,
    check_host_bind: bool = True,
) -> int:
    if node_count <= 0:
        raise ValueError("node_count must be positive")
    validate_tcp_port(start_port, FLAG_USB_BASE_PORT)
    occupied: set[int] = set()
    for entry in existing_forwards:
        port = parse_tcp_port_from_spec(entry.local_spec)
        if port is not None:
            occupied.add(port)
    if pack_http_port is not None:
        occupied.add(pack_http_port)

    stride = max(node_count, AUTO_PORT_SCAN_STRIDE)
    candidate = start_port
    while candidate + node_count - 1 <= MAX_TCP_PORT:
        block = range(candidate, candidate + node_count)
        if all(p not in occupied for p in block):
            if not check_host_bind or all(_is_local_tcp_port_free(p) for p in block):
                return candidate
        candidate += stride
    raise RuntimeError(
        f"unable to locate {node_count} contiguous free loopback TCP ports starting at {start_port}"
    )


def apply_usb_adb_ring_tunnels(
    ring_plan: UsbAdbRingPlan,
    dry_run: bool,
    run_adb_fn: Callable[[list[str]], str] = run_adb,
) -> None:
    if not dry_run:
        try:
            fwd_out = run_adb_fn([ADB_SUBCMD_FORWARD, ADB_FLAG_LIST])
        except (subprocess.SubprocessError, OSError):
            fwd_out = ""
        conflicts = detect_usb_ring_port_conflicts(
            ring_plan,
            parse_adb_forward_entries(fwd_out),
        )
        if conflicts:
            joined = "; ".join(conflicts)
            raise RuntimeError(
                f"USB-ADB port collision detected (refusing to clobber existing forwards): {joined}. "
                f"Pass {FLAG_AUTO_PORT} or a non-overlapping {FLAG_USB_BASE_PORT}."
            )
    for node in ring_plan.nodes:
        if dry_run:
            print(f"  {ADB_BIN} {' '.join(node.forward_cmd)}")
            for rev in node.reverse_cmds:
                print(f"  {ADB_BIN} {' '.join(rev)}")
            continue
        run_adb_fn(list(node.forward_cmd))
        for rev in node.reverse_cmds:
            run_adb_fn(list(rev))


def parse_adb_forwards_for_serial(forward_list_output: str, serial: str) -> list[str]:
    locals_for_serial: list[str] = []
    for entry in parse_adb_forward_entries(forward_list_output):
        if entry.serial == serial and entry.local_spec not in locals_for_serial:
            locals_for_serial.append(entry.local_spec)
    return locals_for_serial


def parse_adb_reverses_list(reverse_list_output: str) -> list[str]:
    specs: list[str] = []
    for raw_line in reverse_list_output.splitlines():
        parts = raw_line.strip().split()
        if len(parts) >= ADB_FORWARD_LIST_MIN_PARTS:
            spec = parts[1]
            if spec not in specs:
                specs.append(spec)
    return specs


def heal_missing_usb_adb_tunnels(
    ring_plan: UsbAdbRingPlan,
    run_adb_fn: Callable[[list[str]], str] = run_adb,
) -> list[str]:
    restored: list[str] = []
    forward_list_output = run_adb_fn([ADB_SUBCMD_FORWARD, ADB_FLAG_LIST])
    for node in ring_plan.nodes:
        active_forwards = parse_adb_forwards_for_serial(forward_list_output, node.serial)
        port_spec = f"{TCP_PORT_SPEC_PREFIX}{node.port}"
        if port_spec not in active_forwards:
            run_adb_fn(list(node.forward_cmd))
            restored.append(f"{node.serial}:forward:{port_spec}")
        try:
            rev_output = run_adb_fn(
                [ADB_FLAG_SERIAL, node.serial, ADB_SUBCMD_REVERSE, ADB_FLAG_LIST]
            )
        except (subprocess.SubprocessError, OSError) as exc:
            print(
                f"warning: adb reverse --list failed for {node.serial}: {exc}",
                file=sys.stderr,
            )
            rev_output = ""
        active_reverses = parse_adb_reverses_list(rev_output)
        for rev_cmd in node.reverse_cmds:
            rev_spec = rev_cmd[3]
            if rev_spec not in active_reverses:
                run_adb_fn(list(rev_cmd))
                restored.append(f"{node.serial}:reverse:{rev_spec}")
    return restored


def _kill_lingering_flm_pids(serial: str) -> str:
    time.sleep(STOP_GRACEFUL_WAIT_SECS)
    try:
        proc = subprocess.run(
            [ADB_BIN, ADB_FLAG_SERIAL, serial, ADB_SUBCMD_SHELL, "pidof", REMOTE_FLM_BIN_NAME],
            check=False,
            capture_output=True,
            text=True,
            timeout=ADB_CMD_TIMEOUT_SECS,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return f"pidof=skipped({exc})"
    pids = [tok for tok in proc.stdout.strip().split() if tok.isdigit()]
    if not pids:
        return "lingering_flm=0"
    return run_adb_nonfatal(
        serial,
        (ADB_SUBCMD_SHELL, "kill", "-9", *pids),
        f"kill -9 {' '.join(pids)}",
    )


def _args_match_port_range(args_text: str, port_strings: set[str], port_eq_set: set[str]) -> bool:
    try:
        tokens = shlex.split(args_text)
    except ValueError:
        tokens = args_text.split()
    for idx, tok in enumerate(tokens):
        if tok in port_eq_set:
            return True
        if tok == FLAG_PORT and idx + 1 < len(tokens) and tokens[idx + 1] in port_strings:
            return True
    return False


def _kill_port_scoped_flm_pids(serial: str, port_lo: int, port_hi: int) -> str:
    try:
        proc = subprocess.run(
            [ADB_BIN, ADB_FLAG_SERIAL, serial, ADB_SUBCMD_SHELL, "ps", "-A", "-o", "PID,ARGS"],
            check=False,
            capture_output=True,
            text=True,
            timeout=ADB_CMD_TIMEOUT_SECS,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return f"ps_scoped=skipped({exc})"
    matching_pids: list[str] = []
    port_strings = {str(p) for p in range(port_lo, port_hi + 1)}
    port_eq_set = {f"{FLAG_PORT}={p}" for p in port_strings}
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        parts = stripped.split(None, 1)
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        pid, args_text = parts[0], parts[1]
        if FLM_SERVE_PROCESS_PATTERN not in args_text and f"/{REMOTE_FLM_BIN_NAME} " not in args_text:
            continue
        if _args_match_port_range(args_text, port_strings, port_eq_set):
            matching_pids.append(pid)
    if not matching_pids:
        return f"scoped_flm({port_lo}..={port_hi})=0"
    term_res = run_adb_nonfatal(
        serial,
        (ADB_SUBCMD_SHELL, "kill", *matching_pids),
        f"kill {' '.join(matching_pids)}",
    )
    time.sleep(STOP_GRACEFUL_WAIT_SECS)
    kill9_res = run_adb_nonfatal(
        serial,
        (ADB_SUBCMD_SHELL, "kill", "-9", *matching_pids),
        f"kill -9 {' '.join(matching_pids)}",
    )
    return f"{term_res}, {kill9_res}"


def stop_adb_swarm(
    explicit_serials: list[str],
    excluded_serials: list[str],
    dry_run: bool,
    port_range: tuple[int, int] | None = None,
) -> int:
    if dry_run:
        targets = resolve_target_serials(explicit_serials, explicit_serials, excluded_serials)
        labels = targets if targets else ["<non-excluded-serial>"]
        scope_note = (
            f" (port-scoped tcp:{port_range[0]}..={port_range[1]}, foreign forwards preserved)"
            if port_range is not None
            else " (foreign forwards local!=remote preserved)"
        )
        print(f"ADB swarm teardown dry-run{scope_note}:")
        if excluded_serials:
            print(f"  excluded (untouched): {', '.join(excluded_serials)}")
        print(f"  {ADB_BIN} {ADB_SUBCMD_FORWARD} {ADB_FLAG_LIST}  # remove only matching loopback forwards")
        for serial_label in labels:
            print(
                f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial_label} "
                f"{ADB_SUBCMD_FORWARD} {ADB_FLAG_REMOVE} <matching-tcp-spec>"
            )
            if port_range is not None:
                print(
                    f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial_label} "
                    f"{ADB_SUBCMD_REVERSE} {ADB_FLAG_REMOVE} tcp:<{port_range[0]}..={port_range[1]}>"
                )
                print(
                    f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial_label} {ADB_SUBCMD_SHELL} "
                    f"ps -A -o PID,ARGS  # stop only flm serve on ports {port_range[0]}..={port_range[1]}"
                )
            else:
                for cmd_args, _label in ADB_STOP_SWARM_CMDS:
                    print(f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial_label} {shlex.join(cmd_args)}")
                print(
                    f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial_label} {ADB_SUBCMD_SHELL} "
                    f"pidof {REMOTE_FLM_BIN_NAME}  # if lingering, kill -9 <pids>"
                )
            for _cmd_args, label in ADB_DISPLAY_OFF_CMDS:
                print(f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial_label} {ADB_SUBCMD_SHELL} {label}")
            print(
                f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial_label} {ADB_SUBCMD_SHELL} "
                f"dumpsys power  # if awake: input keyevent {KEYCODE_SLEEP}"
            )
        return 0

    discovered = list_adb_serials()
    targets = resolve_target_serials(
        discovered,
        explicit_serials,
        excluded_serials,
        require_discovered=bool(explicit_serials),
    )
    skipped_count = len([s for s in discovered if s in set(excluded_serials)])
    if not targets:
        print(
            f"No eligible connected ADB devices to stop (excluded={skipped_count})."
        )
        return 0

    forward_list_output = run_adb([ADB_SUBCMD_FORWARD, ADB_FLAG_LIST])
    all_forwards = parse_adb_forward_entries(forward_list_output)
    print(
        f"Stopping ferrisLM swarm across {len(targets)} ADB phone(s) "
        f"(excluded untouched={skipped_count}):"
    )
    for serial in targets:
        outcomes: list[str] = []
        for entry in all_forwards:
            if entry.serial != serial:
                continue
            # Never remove foreign forwards (e.g. tcp:19998 -> localabstract:chrome_devtools_remote).
            if entry.local_spec != entry.remote_spec:
                outcomes.append(f"preserved_foreign({entry.local_spec}->{entry.remote_spec})")
                continue
            if port_range is not None:
                fwd_port = parse_tcp_port_from_spec(entry.local_spec)
                if fwd_port is None or not (port_range[0] <= fwd_port <= port_range[1]):
                    continue
            outcomes.append(
                run_adb_nonfatal(
                    serial,
                    (ADB_SUBCMD_FORWARD, ADB_FLAG_REMOVE, entry.local_spec),
                    f"forward --remove {entry.local_spec}",
                )
            )
        if port_range is not None:
            try:
                rev_out = run_adb([ADB_FLAG_SERIAL, serial, ADB_SUBCMD_REVERSE, ADB_FLAG_LIST])
            except (subprocess.SubprocessError, OSError):
                rev_out = ""
            for rev_spec in parse_adb_reverses_list(rev_out):
                rev_port = parse_tcp_port_from_spec(rev_spec)
                if rev_port is not None and port_range[0] <= rev_port <= port_range[1]:
                    outcomes.append(
                        run_adb_nonfatal(
                            serial,
                            (ADB_SUBCMD_REVERSE, ADB_FLAG_REMOVE, rev_spec),
                            f"reverse --remove {rev_spec}",
                        )
                    )
            outcomes.append(_kill_port_scoped_flm_pids(serial, port_range[0], port_range[1]))
        else:
            outcomes.extend(
                run_adb_nonfatal(serial, cmd_args, label) for cmd_args, label in ADB_STOP_SWARM_CMDS
            )
            outcomes.append(_kill_lingering_flm_pids(serial))
        outcomes.extend(apply_adb_power_commands(serial, ADB_DISPLAY_OFF_CMDS, sleep_display=True))
        print(f"  stopped {serial}: {', '.join(outcomes)}")
    return 0


def parse_gateway_bind(raw_bind: str) -> tuple[str, int]:
    cleaned = raw_bind.strip()
    if not cleaned:
        raise ValueError(f"{FLAG_EXPOSE_GATEWAY} must be '<bind_host:port>', got empty string")
    if cleaned.startswith("["):
        closing = cleaned.find("]")
        if closing < 0 or closing + 1 >= len(cleaned) or cleaned[closing + 1] != ":":
            raise ValueError(
                f"{FLAG_EXPOSE_GATEWAY} IPv6 bind must use '[host]:port', got '{raw_bind}'"
            )
        host = cleaned[1:closing].strip()
        port_raw = cleaned[closing + 2 :].strip()
    else:
        if ":" not in cleaned:
            raise ValueError(
                f"{FLAG_EXPOSE_GATEWAY} must be '<bind_host:port>', got '{raw_bind}'"
            )
        host, port_raw = cleaned.rsplit(":", 1)
        host = host.strip()
        port_raw = port_raw.strip()
    if not host:
        raise ValueError(f"{FLAG_EXPOSE_GATEWAY} missing bind host in '{raw_bind}'")
    if not port_raw.isdigit():
        raise ValueError(
            f"{FLAG_EXPOSE_GATEWAY} port must be a positive integer, got '{port_raw}'"
        )
    port = validate_tcp_port(int(port_raw), FLAG_EXPOSE_GATEWAY)
    return (host, port)


def is_loopback_host(host: str) -> bool:
    normalized = host.strip().strip("[]").lower()
    if not normalized:
        return False
    if normalized in LOOPBACK_HOST_NAMES:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def resolve_gateway_auth_config(
    bind_spec: str,
    api_key: str | None = None,
    allow_generate: bool = True,
    env: Mapping[str, str] | None = None,
) -> GatewayAuthConfig:
    bind_host, bind_port = parse_gateway_bind(bind_spec)
    loopback = is_loopback_host(bind_host)
    if api_key is not None:
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise ValueError(
                f"{FLAG_EXPOSE_GATEWAY} explicit bearer token must not be empty"
            )
        return GatewayAuthConfig(
            bind_host=bind_host,
            bind_port=bind_port,
            is_loopback=loopback,
            bearer_token=cleaned_key,
            auth_source=GATEWAY_AUTH_SOURCE_EXPLICIT,
        )

    source_env = os.environ if env is None else env
    if FLM_SWARM_API_KEY_ENV in source_env:
        env_key = source_env[FLM_SWARM_API_KEY_ENV].strip()
        if not env_key:
            raise ValueError(
                f"{FLM_SWARM_API_KEY_ENV} is set but empty; refusing to start gateway without bearer auth"
            )
        return GatewayAuthConfig(
            bind_host=bind_host,
            bind_port=bind_port,
            is_loopback=loopback,
            bearer_token=env_key,
            auth_source=GATEWAY_AUTH_SOURCE_ENV,
        )

    if allow_generate:
        generated = secrets.token_hex(SWARM_API_KEY_BYTES)
        return GatewayAuthConfig(
            bind_host=bind_host,
            bind_port=bind_port,
            is_loopback=loopback,
            bearer_token=generated,
            auth_source=GATEWAY_AUTH_SOURCE_GENERATED,
        )

    if not loopback:
        raise ValueError(
            f"refusing to bind non-loopback gateway '{bind_host}:{bind_port}' without bearer auth "
            f"(set {FLM_SWARM_API_KEY_ENV})"
        )
    return GatewayAuthConfig(
        bind_host=bind_host,
        bind_port=bind_port,
        is_loopback=True,
        bearer_token="",
        auth_source=GATEWAY_AUTH_SOURCE_EXPLICIT,
    )


def validate_bearer_authorization(auth_header: str | None, expected_token: str) -> bool:
    if not expected_token or not auth_header or not auth_header.startswith(BEARER_AUTH_PREFIX):
        return False
    supplied = auth_header[len(BEARER_AUTH_PREFIX) :]
    return hmac.compare_digest(supplied, expected_token)


def _json_error_bytes(message: str, err_type: str) -> bytes:
    payload = {"error": {"message": message, "type": err_type}}
    return json.dumps(payload).encode(UTF8_ENCODING)


def create_authenticated_gateway_server(
    bind_host: str,
    bind_port: int,
    upstream_host: str,
    upstream_port: int,
    bearer_token: str,
    ring_plan: UsbAdbRingPlan | None = None,
    heal_fn: Callable[[UsbAdbRingPlan], list[str]] | None = None,
    heal_cooldown_secs: float = GATEWAY_SELF_HEAL_COOLDOWN_SECS,
) -> ThreadingHTTPServer:
    cleaned_host = bind_host.strip().strip("[]")
    if not cleaned_host:
        raise ValueError(f"{FLAG_EXPOSE_GATEWAY} bind_host must not be empty")
    validate_tcp_port(bind_port, FLAG_EXPOSE_GATEWAY, allow_ephemeral=True)
    validate_tcp_port(upstream_port, "upstream_port")
    cleaned_token = bearer_token.strip()
    if not is_loopback_host(cleaned_host) and not cleaned_token:
        raise ValueError(
            f"refusing to bind non-loopback gateway '{cleaned_host}:{bind_port}' without bearer auth "
            f"(set {FLM_SWARM_API_KEY_ENV})"
        )

    heal_lock = threading.Lock()
    last_heal_monotonic: list[float | None] = [None]
    healer = heal_fn if heal_fn is not None else heal_missing_usb_adb_tunnels

    def _maybe_heal_tunnels() -> None:
        if ring_plan is None:
            return
        with heal_lock:
            now = time.monotonic()
            prev = last_heal_monotonic[0]
            if prev is not None and now - prev < heal_cooldown_secs:
                return
            last_heal_monotonic[0] = now
            try:
                healer(ring_plan)
            except (subprocess.SubprocessError, OSError) as exc:
                print(
                    f"warning: gateway USB-ADB tunnel self-heal failed: {exc}",
                    file=sys.stderr,
                )
                return

    class AuthenticatedProxyHandler(BaseHTTPRequestHandler):
        protocol_version = HTTP_PROTOCOL_VERSION_1_1

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json_error(
            self,
            status_code: int,
            message: str,
            err_type: str,
            include_www_auth: bool = False,
        ) -> None:
            body = _json_error_bytes(message, err_type)
            self.send_response(status_code)
            self.send_header(HEADER_CONTENT_TYPE, CONTENT_TYPE_JSON)
            self.send_header(HEADER_CONTENT_LENGTH, str(len(body)))
            if include_www_auth:
                self.send_header(HEADER_WWW_AUTHENTICATE, WWW_AUTHENTICATE_BEARER_VALUE)
            self.end_headers()
            self.wfile.write(body)

        def _forward_request(self) -> None:
            if cleaned_token and not validate_bearer_authorization(
                self.headers.get(HEADER_AUTHORIZATION), cleaned_token
            ):
                self._send_json_error(
                    HTTP_STATUS_UNAUTHORIZED,
                    "missing or invalid bearer token",
                    "authentication_error",
                    include_www_auth=True,
                )
                return

            raw_length = self.headers.get(HEADER_CONTENT_LENGTH)
            body: bytes | None = None
            if raw_length is not None:
                try:
                    content_length = int(raw_length)
                except ValueError:
                    self._send_json_error(
                        HTTP_STATUS_BAD_REQUEST,
                        "invalid Content-Length header",
                        "invalid_request_error",
                    )
                    return
                if content_length < 0:
                    self._send_json_error(
                        HTTP_STATUS_BAD_REQUEST,
                        "negative Content-Length header",
                        "invalid_request_error",
                    )
                    return
                body = self.rfile.read(content_length) if content_length > 0 else b""

            forward_headers: dict[str, str] = {}
            for key, val in self.headers.items():
                lower_key = key.lower()
                if lower_key in HOP_BY_HOP_HEADERS or lower_key in (
                    HEADER_AUTHORIZATION.lower(),
                    HEADER_HOST.lower(),
                ):
                    continue
                forward_headers[key] = val
            forward_headers[HEADER_HOST] = f"{upstream_host}:{upstream_port}"

            max_attempts = 2 if ring_plan is not None else 1
            for attempt in range(max_attempts):
                response_started = False
                conn = http.client.HTTPConnection(
                    upstream_host,
                    upstream_port,
                    timeout=GATEWAY_UPSTREAM_TIMEOUT_SECS,
                )
                try:
                    conn.request(self.command, self.path, body=body, headers=forward_headers)
                    upstream_resp = conn.getresponse()
                    response_started = True
                    self.send_response(upstream_resp.status, upstream_resp.reason)
                    has_content_length = False
                    for resp_key, resp_val in upstream_resp.getheaders():
                        lower_resp_key = resp_key.lower()
                        if lower_resp_key in HOP_BY_HOP_HEADERS:
                            continue
                        if lower_resp_key == HEADER_CONTENT_LENGTH.lower():
                            has_content_length = True
                        self.send_header(resp_key, resp_val)
                    if not has_content_length:
                        self.close_connection = True
                        self.send_header(HEADER_CONNECTION, HEADER_VALUE_CLOSE)
                    self.end_headers()
                    while True:
                        chunk = upstream_resp.read(GATEWAY_STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    return
                except (
                    ConnectionRefusedError,
                    ConnectionResetError,
                    http.client.RemoteDisconnected,
                ) as exc:
                    if not response_started and attempt + 1 < max_attempts:
                        _maybe_heal_tunnels()
                        continue
                    if not response_started:
                        self._send_json_error(
                            HTTP_STATUS_BAD_GATEWAY,
                            f"upstream gateway request failed: {exc}",
                            "upstream_error",
                        )
                    return
                except (OSError, http.client.HTTPException) as exc:
                    if not response_started:
                        self._send_json_error(
                            HTTP_STATUS_BAD_GATEWAY,
                            f"upstream gateway request failed: {exc}",
                            "upstream_error",
                        )
                    return
                finally:
                    conn.close()

        do_GET = _forward_request
        do_POST = _forward_request
        do_PUT = _forward_request
        do_DELETE = _forward_request
        do_PATCH = _forward_request
        do_HEAD = _forward_request
        do_OPTIONS = _forward_request

    class DualStackThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True
        address_family = socket.AF_INET6 if ":" in cleaned_host else socket.AF_INET

    return DualStackThreadingHTTPServer((cleaned_host, bind_port), AuthenticatedProxyHandler)
"#;
