//! Emitted Python 3 zero-workaround USB swarm deployment primitives:
//! `--android-bin` SHA-256 atomic install, `--push-model-dir` selective shard push, and
//! `--launch` SDK-37-safe detached reverse-order daemon launch with `/health` polling.

#![forbid(unsafe_code)]

pub(super) const PYTHON_BOOTSTRAP_DEPLOY: &str = r##"


def compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(SHA256_READ_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_sha256sum_output(output: str) -> str | None:
    for line in output.splitlines():
        parts = line.strip().split()
        if parts and len(parts[0]) == SHA256_HEX_LEN:
            token = parts[0].lower()
            if all(ch in "0123456789abcdef" for ch in token):
                return token
    return None


def probe_remote_file_sha256(
    serial: str,
    remote_path: str,
    run_adb_fn: Callable[[list[str]], str] = run_adb,
) -> str | None:
    try:
        out = run_adb_fn(
            [ADB_FLAG_SERIAL, serial, ADB_SUBCMD_SHELL, "sha256sum", remote_path]
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return parse_sha256sum_output(out)


def deploy_android_binary(
    android_bin: Path,
    serials: list[str],
    remote_dir: str,
    max_parallel_pushes: int = DEFAULT_MAX_PARALLEL_ADB_PUSHES,
    dry_run: bool = False,
    run_adb_fn: Callable[[list[str]], str] = run_adb,
    push_fn: Callable[[list[str]], str] = _default_adb_push_runner,
    max_parallel_per_bus: int = DEFAULT_MAX_PARALLEL_PUSHES_PER_USB_BUS,
    serial_usb_buses: Mapping[str, str] | None = None,
) -> tuple[str, list[str]]:
    if not android_bin.is_file():
        raise ValueError(f"{FLAG_ANDROID_BIN} path does not exist or is not a file: '{android_bin}'")
    remote_bin = f"{remote_dir.rstrip('/')}/{REMOTE_FLM_BIN_NAME}"
    remote_staging = f"{remote_bin}{REMOTE_STAGING_SUFFIX}"
    if dry_run:
        for serial in serials:
            print(
                f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial} {ADB_SUBCMD_SHELL} sha256sum {remote_bin}  "
                f"# skip push when SHA-256 matches"
            )
            push_cmd = build_adb_push_args(serial, android_bin, remote_staging, disable_compression=True)
            print(f"  {ADB_BIN} {' '.join(push_cmd)}")
            print(
                f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial} {ADB_SUBCMD_SHELL} "
                f"chmod 0755 {shlex.quote(remote_staging)} && mv -f {shlex.quote(remote_staging)} {shlex.quote(remote_bin)}"
            )
        return (remote_bin, [])

    local_sha = compute_file_sha256(android_bin)
    tasks: list[AdbPushTask] = []
    need_install: list[str] = []
    skipped: list[str] = []
    for serial in serials:
        remote_sha = probe_remote_file_sha256(serial, remote_bin, run_adb_fn=run_adb_fn)
        if remote_sha == local_sha:
            skipped.append(serial)
            continue
        tasks.append(
            AdbPushTask(
                serial=serial,
                local_path=str(android_bin),
                remote_path=remote_staging,
                disable_compression=True,
                usb_bus=serial_usb_buses.get(serial) if serial_usb_buses is not None else None,
            )
        )
        need_install.append(serial)

    if tasks:
        push_files_bounded_parallel(
            tasks,
            max_parallel_pushes=max_parallel_pushes,
            push_fn=push_fn,
            max_parallel_per_bus=max_parallel_per_bus,
            serial_usb_buses=serial_usb_buses,
        )
        for serial in need_install:
            install_cmd = (
                f"chmod 0755 {shlex.quote(remote_staging)} && "
                f"mv -f {shlex.quote(remote_staging)} {shlex.quote(remote_bin)}"
            )
            run_adb_fn([ADB_FLAG_SERIAL, serial, ADB_SUBCMD_SHELL, install_cmd])

    print(
        f"Android binary {remote_bin}: installed={len(need_install)} "
        f"skipped_matching_sha256={len(skipped)} (sha256={local_sha[:12]}...)"
    )
    return (remote_bin, need_install)


def parse_df_k_available_bytes(df_output: str) -> int | None:
    last_avail_kib: int | None = None
    for raw_line in df_output.splitlines():
        cols = raw_line.strip().split()
        if len(cols) >= 4 and cols[3].isdigit():
            last_avail_kib = int(cols[3])
    return last_avail_kib * BYTES_PER_KIB if last_avail_kib is not None else None


def probe_remote_free_disk_bytes(
    serial: str,
    remote_dir: str,
    run_adb_fn: Callable[[list[str]], str] = run_adb,
) -> int | None:
    try:
        out = run_adb_fn([ADB_FLAG_SERIAL, serial, ADB_SUBCMD_SHELL, "df", "-k", remote_dir])
    except (subprocess.SubprocessError, OSError):
        return None
    return parse_df_k_available_bytes(out)


def parse_remote_size_listing(output: str) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for raw_line in output.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 2:
            continue
        size_token = parts[-1]
        if not size_token.isdigit():
            continue
        name = os.path.basename(" ".join(parts[:-1]).strip())
        if name:
            sizes[name] = int(size_token)
    return sizes


def probe_remote_dir_sizes(
    serial: str,
    remote_model_dir: str,
    run_adb_fn: Callable[[list[str]], str] = run_adb,
) -> dict[str, int]:
    cmd = (
        f"for f in {shlex.quote(remote_model_dir)}/*; do "
        f"[ -f \"$f\" ] && printf '%s %s\\n' \"$f\" \"$(wc -c < \"$f\")\"; done; true"
    )
    try:
        out = run_adb_fn([ADB_FLAG_SERIAL, serial, ADB_SUBCMD_SHELL, cmd])
    except (subprocess.SubprocessError, OSError) as exc:
        print(
            f"warning: remote size probe failed for {serial} ({remote_model_dir}): {exc}",
            file=sys.stderr,
        )
        return {}
    return parse_remote_size_listing(out)


def _derive_shards_from_safetensors_index(
    local_model_dir: Path,
    node: dict[str, Any],
) -> list[str]:
    index_path = local_model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        single = local_model_dir / "model.safetensors"
        if single.is_file():
            return ["model.safetensors"]
        ggufs = sorted(
            p.name
            for p in local_model_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() == ".gguf"
            and "mmproj" not in p.name.lower()
        )
        return ggufs
    payload = json.loads(index_path.read_text(encoding=UTF8_ENCODING))
    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, dict):
        return []
    is_head = bool(node.get("is_head", False))
    layer_range = str(node.get("layers") or "").strip()
    start_layer, end_layer = 0, 0
    if ".." in layer_range:
        lo_s, hi_s = layer_range.split("..", 1)
        if lo_s.isdigit() and hi_s.isdigit():
            start_layer, end_layer = int(lo_s), int(hi_s)
    selected: list[str] = []
    for tensor_name, shard_file in weight_map.items():
        name_s = str(tensor_name)
        shard_s = str(shard_file).strip()
        if not shard_s:
            continue
        include = False
        if ".layers." in name_s:
            after = name_s.split(".layers.", 1)[1]
            layer_tok = after.split(".", 1)[0]
            if layer_tok.isdigit() and start_layer <= int(layer_tok) < end_layer:
                include = True
        elif is_head:
            include = True
        if include and shard_s not in selected:
            selected.append(shard_s)
    return selected


def collect_node_model_files(local_model_dir: Path, node: dict[str, Any]) -> list[Path]:
    required_names: list[str] = []
    for meta_name in MODEL_SHARED_METADATA_FILENAMES:
        candidate = local_model_dir / meta_name
        if candidate.is_file() and meta_name not in required_names:
            required_names.append(meta_name)
    raw_shards = [str(s).strip() for s in node.get("shard_files", []) if str(s).strip()]
    if not raw_shards:
        raw_shards = _derive_shards_from_safetensors_index(local_model_dir, node)
    if not raw_shards:
        raise ValueError(
            f"{FLAG_PUSH_MODEL_DIR} found zero weight shard files for node '{node['name']}' "
            f"in '{local_model_dir}'"
        )
    for shard_name in raw_shards:
        if shard_name not in required_names:
            required_names.append(shard_name)
    resolved: list[Path] = []
    for rel_name in required_names:
        local_path = local_model_dir / rel_name
        if not local_path.is_file():
            raise ValueError(
                f"{FLAG_PUSH_MODEL_DIR} missing required file '{rel_name}' for node "
                f"'{node['name']}' in '{local_model_dir}'"
            )
        resolved.append(local_path)
    return resolved


def push_model_dir_selective(
    local_model_dir: Path,
    nodes: list[dict[str, Any]],
    serials: list[str],
    remote_dir: str,
    max_parallel_pushes: int = DEFAULT_MAX_PARALLEL_ADB_PUSHES,
    dry_run: bool = False,
    run_adb_fn: Callable[[list[str]], str] = run_adb,
    push_fn: Callable[[list[str]], str] = _default_adb_push_runner,
    max_parallel_per_bus: int = DEFAULT_MAX_PARALLEL_PUSHES_PER_USB_BUS,
    serial_usb_buses: Mapping[str, str] | None = None,
) -> tuple[str, int, int]:
    if not local_model_dir.is_dir():
        raise ValueError(
            f"{FLAG_PUSH_MODEL_DIR} path does not exist or is not a directory: '{local_model_dir}'"
        )
    remote_model_dir = f"{remote_dir.rstrip('/')}/{REMOTE_MODEL_SUBDIR}"
    if dry_run:
        planned = 0
        for node, serial in zip(nodes, serials):
            files = collect_node_model_files(local_model_dir, node)
            print(
                f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial} {ADB_SUBCMD_SHELL} "
                f"mkdir -p {shlex.quote(remote_model_dir)}  # {len(files)} file(s) for {node['name']}"
            )
            for local_file in files:
                planned += 1
                push_cmd = build_adb_push_args(
                    serial,
                    local_file,
                    f"{remote_model_dir}/{local_file.name}",
                    disable_compression=True,
                )
                print(f"  {ADB_BIN} {' '.join(push_cmd)}")
        return (remote_model_dir, planned, 0)

    tasks: list[AdbPushTask] = []
    skipped = 0
    for node, serial in zip(nodes, serials):
        files = collect_node_model_files(local_model_dir, node)
        run_adb_fn([ADB_FLAG_SERIAL, serial, ADB_SUBCMD_SHELL, "mkdir", "-p", remote_model_dir])
        remote_sizes = probe_remote_dir_sizes(serial, remote_model_dir, run_adb_fn=run_adb_fn)
        node_pending_tasks: list[AdbPushTask] = []
        pending_bytes = 0
        node_bus = (
            serial_usb_buses.get(serial)
            if serial_usb_buses is not None
            else (str(node["usb_bus"]) if isinstance(node.get("usb_bus"), str) else None)
        )
        for local_file in files:
            local_size = local_file.stat().st_size
            if remote_sizes.get(local_file.name) == local_size:
                skipped += 1
                continue
            pending_bytes += local_size
            node_pending_tasks.append(
                AdbPushTask(
                    serial=serial,
                    local_path=str(local_file),
                    remote_path=f"{remote_model_dir}/{local_file.name}",
                    disable_compression=True,
                    usb_bus=node_bus,
                )
            )
        if pending_bytes > 0:
            free_bytes = probe_remote_free_disk_bytes(serial, remote_model_dir, run_adb_fn=run_adb_fn)
            required_bytes = pending_bytes + DISK_SAFETY_MARGIN_BYTES
            if free_bytes is not None and free_bytes < required_bytes:
                raise RuntimeError(
                    f"insufficient free disk space on '{serial}' ({remote_model_dir}) for "
                    f"node '{node['name']}': need {format_gib(required_bytes)} "
                    f"(including safety margin), only {format_gib(free_bytes)} available"
                )
            tasks.extend(node_pending_tasks)
    if tasks:
        push_files_bounded_parallel(
            tasks,
            max_parallel_pushes=max_parallel_pushes,
            push_fn=push_fn,
            max_parallel_per_bus=max_parallel_per_bus,
            serial_usb_buses=serial_usb_buses,
        )
    print(
        f"Selective model push -> {remote_model_dir}: pushed={len(tasks)} "
        f"skipped_matching_size={skipped} "
        f"(max_parallel={validate_max_parallel_pushes(max_parallel_pushes)}, "
        f"per_bus={validate_max_parallel_per_bus(max_parallel_per_bus)})"
    )
    return (remote_model_dir, len(tasks), skipped)


def _split_serve_env_and_cmd(
    serve_command: str,
    remote_bin: str | None = None,
) -> tuple[list[str], list[str]]:
    tokens = shlex.split(serve_command)
    env_tokens: list[str] = []
    cmd_start = 0
    while cmd_start < len(tokens):
        tok = tokens[cmd_start]
        if "=" in tok and not tok.startswith("-") and tok.split("=", 1)[0].isidentifier():
            key, val = tok.split("=", 1)
            env_tokens.append(f"{key}={shlex.quote(val)}")
            cmd_start += 1
        else:
            break
    cmd_tokens = tokens[cmd_start:]
    if not cmd_tokens:
        raise ValueError(f"serve command has no executable: '{serve_command}'")
    if remote_bin is not None and cmd_tokens[0] == REMOTE_FLM_BIN_NAME:
        cmd_tokens[0] = remote_bin
    return (env_tokens, cmd_tokens)


def build_detached_launch_shell_cmd(
    serve_command: str,
    remote_dir: str,
    remote_log_path: str,
    remote_bin: str | None = None,
) -> str:
    env_tokens, cmd_tokens = _split_serve_env_and_cmd(serve_command, remote_bin=remote_bin)
    env_prefix = f"{' '.join(env_tokens)} " if env_tokens else ""
    return (
        f"(cd {shlex.quote(remote_dir)} && "
        f"{env_prefix}setsid {shlex.join(cmd_tokens)} "
        f"</dev/null >{shlex.quote(remote_log_path)} 2>&1 &) >/dev/null 2>&1"
    )


def _probe_http_health(host: str, port: int, timeout_secs: float = 2.0) -> bool:
    conn = http.client.HTTPConnection(host, port, timeout=timeout_secs)
    try:
        conn.request("GET", HEALTH_ENDPOINT_PATH)
        resp = conn.getresponse()
        resp.read()
        return resp.status == HTTP_STATUS_OK
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def _wait_for_node_health(
    serial: str,
    node_name: str,
    host: str,
    port: int,
    remote_log_path: str,
    timeout_secs: float = LAUNCH_HEALTH_TIMEOUT_SECS,
    health_fn: Callable[[str, int], bool] | None = None,
    run_adb_fn: Callable[[list[str]], str] = run_adb,
) -> None:
    checker = health_fn if health_fn is not None else _probe_http_health
    deadline = time.monotonic() + timeout_secs
    while time.monotonic() < deadline:
        if checker(host, port):
            return
        time.sleep(LAUNCH_HEALTH_POLL_INTERVAL_SECS)
    log_tail = ""
    try:
        log_tail = run_adb_fn(
            [
                ADB_FLAG_SERIAL,
                serial,
                ADB_SUBCMD_SHELL,
                "tail",
                "-n",
                str(LAUNCH_LOG_TAIL_LINES),
                remote_log_path,
            ]
        ).strip()
    except (subprocess.SubprocessError, OSError) as exc:
        log_tail = f"<failed fetching remote log: {exc}>"
    raise RuntimeError(
        f"node '{node_name}' ({serial}) failed {HEALTH_ENDPOINT_PATH} check on "
        f"http://{host}:{port}{HEALTH_ENDPOINT_PATH} within {timeout_secs:.0f}s.\n"
        f"Remote log tail ({remote_log_path}):\n{log_tail}"
    )


def _launch_detached_adb_shell(serial: str, shell_cmd: str) -> None:
    proc = subprocess.Popen(
        [ADB_BIN, ADB_FLAG_SERIAL, serial, ADB_SUBCMD_SHELL, "-n", shell_cmd],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        proc.wait(timeout=ADB_DETACHED_LAUNCH_WAIT_SECS)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def launch_adb_swarm(
    ring_plan: UsbAdbRingPlan,
    remote_dir: str,
    remote_bin: str | None = None,
    dry_run: bool = False,
    health_timeout_secs: float = LAUNCH_HEALTH_TIMEOUT_SECS,
    launch_fn: Callable[[str, str], None] = _launch_detached_adb_shell,
    health_fn: Callable[[str, int], bool] | None = None,
    run_adb_fn: Callable[[list[str]], str] = run_adb,
) -> list[str]:
    workers = [n for n in ring_plan.nodes if not n.is_head]
    heads = [n for n in ring_plan.nodes if n.is_head]
    ordered_workers = list(reversed(workers))
    remote_logs_dir = f"{remote_dir.rstrip('/')}/{REMOTE_LOG_SUBDIR}"
    launched_order: list[str] = []

    def _wait_and_report(node: UsbAdbRingNode, remote_log_path: str) -> None:
        _wait_for_node_health(
            serial=node.serial,
            node_name=node.node_name,
            host=LOOPBACK_IPV4,
            port=node.port,
            remote_log_path=remote_log_path,
            timeout_secs=health_timeout_secs,
            health_fn=health_fn,
            run_adb_fn=run_adb_fn,
        )
        print(
            f"  healthy {node.node_name} ({node.serial}) -> "
            f"http://{LOOPBACK_IPV4}:{node.port}{HEALTH_ENDPOINT_PATH}"
        )

    for phase_nodes in (ordered_workers, heads):
        if not phase_nodes:
            continue
        pending_health: list[tuple[UsbAdbRingNode, str]] = []
        for node in phase_nodes:
            remote_log_path = f"{remote_logs_dir}/{node.node_name}.log"
            shell_cmd = build_detached_launch_shell_cmd(
                node.serve_command,
                remote_dir=remote_dir,
                remote_log_path=remote_log_path,
                remote_bin=remote_bin,
            )
            launched_order.append(node.node_name)
            if dry_run:
                print(
                    f"  {ADB_BIN} {ADB_FLAG_SERIAL} {node.serial} {ADB_SUBCMD_SHELL} "
                    f"mkdir -p {shlex.quote(remote_logs_dir)}"
                )
                print(
                    f"  {ADB_BIN} {ADB_FLAG_SERIAL} {node.serial} {ADB_SUBCMD_SHELL} -n "
                    f"{shlex.quote(shell_cmd)}"
                )
                print(f"  # wait http://{LOOPBACK_IPV4}:{node.port}{HEALTH_ENDPOINT_PATH} == 200")
                continue

            run_adb_fn([ADB_FLAG_SERIAL, node.serial, ADB_SUBCMD_SHELL, "mkdir", "-p", remote_logs_dir])
            launch_fn(node.serial, shell_cmd)
            pending_health.append((node, remote_log_path))

        if len(pending_health) == 1:
            _wait_and_report(*pending_health[0])
        elif len(pending_health) > 1:
            with ThreadPoolExecutor(max_workers=len(pending_health)) as pool:
                futures = [
                    pool.submit(_wait_and_report, node, log_path)
                    for node, log_path in pending_health
                ]
                for fut in futures:
                    fut.result()

    return launched_order
"##;
