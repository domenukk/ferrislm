//! Emitted Python 3 summary printer, bundle writer, ADB deployment driver, and CLI entrypoint.

#![forbid(unsafe_code)]

pub(super) const PYTHON_BOOTSTRAP_CLI: &str = r##"


def format_transport_summary(
    transport: str,
    active_node_count: int,
    usb_base_port: int,
    pack_http_port: int | None,
) -> str:
    if transport == TRANSPORT_USB_ADB:
        end_port = usb_base_port + max(active_node_count, 1) - 1
        pack_note = (
            f", pack_http_port={pack_http_port}"
            if pack_http_port is not None
            else ""
        )
        mode_desc = (
            f"{TRANSPORT_USB_ADB} (loopback {LOOPBACK_IPV4}:{usb_base_port}..={end_port}{pack_note})"
        )
    else:
        mode_desc = f"{TRANSPORT_LAN} (Ethernet-first, RFC 7335 464XLAT filtered)"
    softap_note = (
        f"Android SoftAP default limit={SOFTAP_DEFAULT_MAX_CLIENTS} clients/AP "
        f"(future dual {SOFTAP_DUAL_ISLAND_COUNT}x{SOFTAP_DEFAULT_MAX_CLIENTS}="
        f"{SOFTAP_DUAL_ISLAND_MAX_CLIENTS} ADB-bridged SoftAP islands)"
    )
    if active_node_count > SOFTAP_DEFAULT_MAX_CLIENTS:
        return (
            f"Transport: {mode_desc} | {softap_note}; "
            f"{active_node_count} active phones exceed single SoftAP capacity"
        )
    return f"Transport: {mode_desc} | {softap_note}"


def _resolve_gateway_upstream_port(
    manifest: dict[str, Any],
    ring_plan: UsbAdbRingPlan | None,
    usb_base_port: int,
) -> int:
    if ring_plan is not None:
        return ring_plan.head_port
    for node in manifest["nodes"]:
        if bool(node.get("is_head", False)):
            parsed = urlsplit(str(node["url"]))
            if parsed.port is not None:
                return parsed.port
    return usb_base_port


ROLE_SPARE = "spare"
ROLE_STANDBY_PREFIX = "standby("


def _is_spare_node(node: dict[str, Any]) -> bool:
    return str(node.get("role", "")).strip().lower() == ROLE_SPARE


def _is_standby_node(node: dict[str, Any]) -> bool:
    return str(node.get("role", "")).strip().lower().startswith(ROLE_STANDBY_PREFIX)


def _is_primary_ring_node(node: dict[str, Any]) -> bool:
    return (
        int(node.get("total_used_bytes", 0)) > 0
        and not _is_spare_node(node)
        and not _is_standby_node(node)
    )


def _active_nodes_head_first(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    primary = [n for n in manifest["nodes"] if _is_primary_ring_node(n)]
    head_nodes = [n for n in primary if bool(n.get("is_head", False))]
    if not head_nodes:
        return primary
    by_url = {str(n["url"]): n for n in primary}
    ordered: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    cur: dict[str, Any] | None = head_nodes[0]
    while cur is not None and str(cur["name"]) not in seen_names:
        ordered.append(cur)
        seen_names.add(str(cur["name"]))
        hop = cur.get("next_ring_hop_url")
        cur = by_url.get(str(hop)) if isinstance(hop, str) and hop else None
    for node in primary:
        name = str(node["name"])
        if name not in seen_names:
            ordered.append(node)
            seen_names.add(name)
    return ordered


def _probed_serials_for_nodes(nodes: list[dict[str, Any]]) -> list[str]:
    serials: list[str] = []
    for node in nodes:
        raw = node.get("adb_serial")
        if isinstance(raw, str) and raw.strip():
            serials.append(raw.strip())
    if len(serials) == len(nodes) and len(set(serials)) == len(nodes):
        return serials
    return []


def print_summary(
    manifest: dict[str, Any],
    url_map: dict[str, str],
    model_override: str | None,
    transport: str = TRANSPORT_LAN,
    usb_base_port: int = DEFAULT_USB_RING_BASE_PORT,
    pack_http_port: int | None = None,
    usb_serve_overrides: dict[str, str] | None = None,
) -> None:
    plan = manifest["plan"]
    perf = plan["perf"]
    model_name = str(plan["model_name"])
    effective_model = model_override if model_override else model_name
    nodes: list[dict[str, Any]] = [
        n for n in manifest["nodes"] if not _is_spare_node(n)
    ]
    active_count = sum(1 for n in nodes if int(n["total_used_bytes"]) > 0)

    print(
        f"ferrisLM Cluster Bootstrap: {effective_model} ({plan['architecture']}) | "
        f"{plan['num_layers']} layers @ {plan['bits_per_weight']:.2f} bpw | "
        f"nodes={len(nodes)} (head={manifest['head_node_name']}) | "
        f"wire={perf['resolved_activation_dtype']} | "
        f"est_decode={perf['estimated_decode_tok_per_s']:.2f} tok/s "
        f"(spec={perf['estimated_speculative_tok_per_s']:.2f} tok/s)"
    )
    print(
        f"  {format_transport_summary(transport, active_count, usb_base_port, pack_http_port)}"
    )
    for note in plan.get("advisories", []):
        print(f"  note: {note}")
    print(
        f"{'NODE':<10} {'ROLE':<18} {'LAYERS':<10} {'USED / RAM':<22} {'NEXT RING HOP':<28}"
    )
    for node in nodes:
        layers_txt = str(node["layers"]) if node["layers"] is not None else "0..0"
        next_hop = node.get("next_ring_hop_url")
        next_txt = apply_url_overrides(str(next_hop), url_map) if next_hop else "-"
        used_ram = f"{format_gib(int(node['total_used_bytes']))} / {format_gib(int(node['usable_ram_bytes']))}"
        print(
            f"{node['name']:<10} {node['role']:<18} {layers_txt:<10} {used_ram:<22} {next_txt:<28}"
        )

    print("\nPer-phone commands:")
    skip_pull = is_http_model_url(effective_model)
    for node in nodes:
        node_name = str(node["name"])
        pull_cmd = apply_model_override(str(node["pull_command"]), model_name, model_override)
        if usb_serve_overrides is not None and node_name in usb_serve_overrides:
            serve_cmd = usb_serve_overrides[node_name]
        else:
            serve_cmd = apply_model_override(str(node["serve_command"]), model_name, model_override)
        serial_note = (
            f" | adb={node['adb_serial']}"
            if isinstance(node.get("adb_serial"), str) and node["adb_serial"].strip()
            else ""
        )
        print(f"  [{node_name} | {node['role']}{serial_note}]")
        if skip_pull:
            print(f"    pull:  (skipped — streaming zero-copy HTTP Range from {effective_model})")
        else:
            print(f"    pull:  {pull_cmd}")
        print(f"    serve: {serve_cmd}")


def _strip_unmapped_standby_peer_blocks(
    toml_text: str,
    manifest: dict[str, Any],
    url_map: dict[str, str],
) -> str:
    unmapped_standby_urls = {
        str(n["url"])
        for n in manifest.get("nodes", [])
        if _is_standby_node(n) and str(n.get("url", "")) not in url_map
    }
    if not unmapped_standby_urls:
        return toml_text
    lines = toml_text.splitlines(keepends=True)
    out: list[str] = []
    block: list[str] = []
    in_peer = False

    def _flush_peer() -> None:
        if not block:
            return
        joined = "".join(block)
        if not any(u in joined for u in unmapped_standby_urls):
            out.extend(block)
        block.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[[") or (stripped.startswith("[") and stripped.endswith("]")):
            if in_peer:
                _flush_peer()
            in_peer = stripped == "[[placement.peers]]"
            if in_peer:
                block.append(line)
            else:
                out.append(line)
        elif in_peer:
            block.append(line)
        else:
            out.append(line)
    if in_peer:
        _flush_peer()
    return "".join(out)


def write_bundle_files(
    out_dir: Path,
    manifest: dict[str, Any],
    url_map: dict[str, str],
    usb_ring_plan: UsbAdbRingPlan | None = None,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / CLUSTER_PLAN_FILENAME
    plan_path.write_text(json.dumps(manifest["plan"], indent=2) + "\n", encoding=UTF8_ENCODING)

    if usb_ring_plan is not None:
        usb_plan_path = out_dir / USB_RING_PLAN_FILENAME
        usb_plan_path.write_text(
            json.dumps(asdict(usb_ring_plan), indent=2) + "\n",
            encoding=UTF8_ENCODING,
        )

    head_dir = out_dir / HEAD_SUBDIR_NAME
    head_dir.mkdir(parents=True, exist_ok=True)
    head_raw = _strip_unmapped_standby_peer_blocks(str(manifest["head_agent_toml"]), manifest, url_map)
    head_toml = apply_url_overrides(head_raw, url_map)
    head_path = head_dir / AGENT_TOML_FILENAME
    head_path.write_text(head_toml, encoding=UTF8_ENCODING)

    written: dict[str, Path] = {str(manifest["head_node_name"]): head_path}
    workers_root = out_dir / WORKERS_SUBDIR_NAME
    for node in manifest["nodes"]:
        if bool(node["is_head"]) or not _is_primary_ring_node(node):
            continue
        node_name = str(node["name"])
        node_dir = workers_root / node_name
        node_dir.mkdir(parents=True, exist_ok=True)
        worker_raw = _strip_unmapped_standby_peer_blocks(str(node["agent_toml"]), manifest, url_map)
        worker_toml = apply_url_overrides(worker_raw, url_map)
        cfg_path = node_dir / AGENT_TOML_FILENAME
        cfg_path.write_text(worker_toml, encoding=UTF8_ENCODING)
        written[node_name] = cfg_path
    return written


def _embedded_serial_usb_buses(manifest: dict[str, Any]) -> dict[str, str]:
    buses: dict[str, str] = {}
    for node in manifest.get("nodes", []):
        ser = node.get("adb_serial")
        bus = node.get("usb_bus")
        if isinstance(ser, str) and ser.strip() and isinstance(bus, str) and bus.strip():
            buses[ser.strip()] = bus.strip()
    return buses


def probe_and_select_healthy_serials(
    discovered_serials: list[str],
    nodes: list[dict[str, Any]],
    preferred_serials: list[str],
    excluded_serials: list[str],
    probe_fn: Callable[[str], AdbDeviceHealth] = probe_adb_device,
    strict_explicit_serials: bool = False,
) -> tuple[list[AdbDeviceHealth], list[str]]:
    excluded_set = set(excluded_serials)
    eligible_discovered = [s for s in discovered_serials if s not in excluded_set]
    selected: list[AdbDeviceHealth] = []
    warnings: list[str] = []

    if preferred_serials:
        conflicts = [s for s in preferred_serials if s in excluded_set]
        if conflicts:
            raise ValueError(
                f"explicitly requested {FLAG_SERIALS} conflict with "
                f"{FLAG_EXCLUDE_SERIAL}: {', '.join(conflicts)}"
            )
        discovered_set = set(eligible_discovered)
        used: set[str] = set()
        fallback_pool = [s for s in eligible_discovered if s not in set(preferred_serials)]
        fallback_health: list[AdbDeviceHealth] = []
        probed_fallbacks = False

        def _take_standby_replacement(node: dict[str, Any], failed_serial: str, reason: str) -> AdbDeviceHealth | None:
            nonlocal probed_fallbacks
            if strict_explicit_serials:
                return None
            if not probed_fallbacks:
                probed_fallbacks = True
                for cand in fallback_pool:
                    try:
                        fallback_health.append(probe_fn(cand))
                    except (subprocess.SubprocessError, OSError, ValueError) as exc:
                        warnings.append(f"standby candidate '{cand}' skipped during failover probe: {exc}")
                fallback_health.sort(
                    key=lambda d: (d.mem_avail_bytes, d.mem_total_bytes),
                    reverse=True,
                )
            needed = int(node.get("total_used_bytes", 0))
            for idx, cand_dev in enumerate(fallback_health):
                if cand_dev.serial in used:
                    continue
                if cand_dev.mem_avail_bytes == 0 or cand_dev.mem_avail_bytes >= needed:
                    used.add(cand_dev.serial)
                    fallback_health.pop(idx)
                    warnings.append(
                        f"FAILOVER: replaced dropped primary '{failed_serial}' for '{node['name']}' "
                        f"({reason}) with standby/spare '{cand_dev.serial}'"
                    )
                    return cand_dev
            for idx, cand_dev in enumerate(fallback_health):
                if cand_dev.serial not in used:
                    used.add(cand_dev.serial)
                    fallback_health.pop(idx)
                    warnings.append(
                        f"FAILOVER: replaced dropped primary '{failed_serial}' for '{node['name']}' "
                        f"({reason}) with fallback '{cand_dev.serial}'"
                    )
                    return cand_dev
            return None

        for idx, node in enumerate(nodes):
            ser = preferred_serials[idx]
            if ser not in discovered_set:
                replacement = _take_standby_replacement(node, ser, "disconnected")
                if replacement is not None:
                    selected.append(replacement)
                    continue
                raise RuntimeError(f"requested ADB serial(s) not connected: {ser}")
            try:
                dev = probe_fn(ser)
                used.add(ser)
                selected.append(dev)
            except (subprocess.SubprocessError, OSError, ValueError) as exc:
                replacement = _take_standby_replacement(node, ser, str(exc))
                if replacement is not None:
                    selected.append(replacement)
                    continue
                raise RuntimeError(
                    f"primary ADB device '{ser}' for '{node['name']}' failed probe ({exc}) "
                    f"and no healthy standby/spare replacement is available"
                ) from exc
        return (selected, warnings)

    probed_all: list[AdbDeviceHealth] = []
    for ser in eligible_discovered:
        try:
            probed_all.append(probe_fn(ser))
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            warnings.append(f"Skipping dropped ADB device '{ser}' during bootstrap probe: {exc}")
    if len(probed_all) < len(nodes):
        raise RuntimeError(
            f"connected healthy ADB devices ({len(probed_all)}) fewer than active planned phones ({len(nodes)})"
        )
    probed_all.sort(
        key=lambda d: (d.mem_avail_bytes, d.mem_total_bytes),
        reverse=True,
    )
    return (probed_all[: len(nodes)], warnings)


def deploy_via_adb(
    manifest: dict[str, Any],
    out_dir: Path | None,
    url_map: dict[str, str],
    config_paths: dict[str, Path],
    remote_dir: str,
    dry_run: bool,
    no_power_tune: bool,
    transport: str = TRANSPORT_LAN,
    explicit_serials: list[str] | None = None,
    excluded_serials: list[str] | None = None,
    max_parallel_pushes: int = DEFAULT_MAX_PARALLEL_ADB_PUSHES,
    max_parallel_per_bus: int = DEFAULT_MAX_PARALLEL_PUSHES_PER_USB_BUS,
    usb_base_port: int = DEFAULT_USB_RING_BASE_PORT,
    auto_port: bool = False,
    pack_http_port: int | None = None,
    model_override: str | None = None,
    android_bin: Path | None = None,
    push_model_dir: Path | None = None,
    launch: bool = False,
) -> UsbAdbRingPlan | None:
    if launch and transport != TRANSPORT_USB_ADB:
        raise ValueError(f"{FLAG_LAUNCH} requires --transport {TRANSPORT_USB_ADB}")
    bounded_pushes = validate_max_parallel_pushes(max_parallel_pushes)
    bounded_per_bus = validate_max_parallel_per_bus(max_parallel_per_bus)
    req_serials = list(explicit_serials) if explicit_serials else []
    excl_serials = list(excluded_serials) if excluded_serials else []
    nodes = _active_nodes_head_first(manifest)
    probed_serials = _probed_serials_for_nodes(nodes)
    effective_req_serials = req_serials if req_serials else probed_serials
    default_model = str(manifest["plan"]["model_name"])
    remote_state_dir = resolve_remote_state_dir(remote_dir)

    if dry_run:
        validated_serials = resolve_target_serials(
            effective_req_serials,
            effective_req_serials,
            excl_serials,
        )
        placeholder_serials = (
            validated_serials
            if len(validated_serials) >= len(nodes)
            else [f"<serial-{idx:02d}>" for idx in range(len(nodes))]
        )
        print(
            f"\nADB dry-run plan ({len(nodes)} active phones -> {remote_dir}/{AGENT_TOML_FILENAME}, "
            f"transport={transport}, max_parallel_pushes={bounded_pushes}, "
            f"max_parallel_per_bus={bounded_per_bus}):"
        )
        if excl_serials:
            print(f"  excluded serial(s): {', '.join(excl_serials)}")
        if transport == TRANSPORT_USB_ADB:
            ring_plan = build_usb_adb_ring_plan(
                nodes,
                placeholder_serials,
                base_port=usb_base_port,
                remote_dir=remote_dir,
                state_dir=remote_state_dir,
                pack_http_port=pack_http_port,
                default_model=default_model,
                model_override=model_override,
            )
            apply_usb_adb_ring_tunnels(ring_plan, dry_run=True)
            for item in ring_plan.nodes:
                if not no_power_tune:
                    for _cmd_args, label in ADB_POWER_ENABLE_CMDS:
                        print(f"  {ADB_BIN} {ADB_FLAG_SERIAL} {item.serial} {ADB_SUBCMD_SHELL} {label}")
                    print(
                        f"  {ADB_BIN} {ADB_FLAG_SERIAL} {item.serial} {ADB_SUBCMD_SHELL} "
                        f"dumpsys power  # if awake: input keyevent {KEYCODE_SLEEP}"
                    )
                print(
                    f"  {ADB_BIN} {ADB_FLAG_SERIAL} {item.serial} {ADB_SUBCMD_SHELL} "
                    f"mkdir -p {remote_dir} {remote_state_dir}"
                )
                push_args = build_adb_push_args(
                    item.serial,
                    f"<out>/{item.node_name}/{AGENT_TOML_FILENAME}",
                    f"{remote_dir.rstrip('/')}/{AGENT_TOML_FILENAME}",
                    disable_compression=True,
                )
                print(f"  {ADB_BIN} {' '.join(push_args)}")
                print(f"  # serve [{item.node_name}]: {item.serve_command}")
            installed_bin: str | None = None
            if android_bin is not None:
                installed_bin, _ = deploy_android_binary(
                    android_bin,
                    placeholder_serials,
                    remote_dir,
                    max_parallel_pushes=bounded_pushes,
                    max_parallel_per_bus=bounded_per_bus,
                    dry_run=True,
                )
            if push_model_dir is not None:
                push_model_dir_selective(
                    push_model_dir,
                    nodes,
                    placeholder_serials,
                    remote_dir,
                    max_parallel_pushes=bounded_pushes,
                    max_parallel_per_bus=bounded_per_bus,
                    dry_run=True,
                )
            if launch:
                launch_bin = (
                    installed_bin
                    if installed_bin is not None
                    else f"{remote_dir.rstrip('/')}/{REMOTE_FLM_BIN_NAME}"
                )
                launch_adb_swarm(
                    ring_plan,
                    remote_dir=remote_dir,
                    remote_bin=launch_bin,
                    dry_run=True,
                )
            return ring_plan

        for idx, node in enumerate(nodes):
            serial_label = placeholder_serials[idx]
            print(
                f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial_label} {ADB_SUBCMD_SHELL} "
                f"ip -4 -o addr show  "
                f"# Ethernet-first (eth*/enx* -> usb*/rndis*/ncm* -> wlan*, skips 464XLAT)"
            )
            if not no_power_tune:
                for _cmd_args, label in ADB_POWER_ENABLE_CMDS:
                    print(f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial_label} {ADB_SUBCMD_SHELL} {label}")
                print(
                    f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial_label} {ADB_SUBCMD_SHELL} "
                    f"dumpsys power  # if awake: input keyevent {KEYCODE_SLEEP}"
                )
            print(
                f"  {ADB_BIN} {ADB_FLAG_SERIAL} {serial_label} {ADB_SUBCMD_PUSH} "
                f"<out>/{node['name']}/{AGENT_TOML_FILENAME} {remote_dir}/{AGENT_TOML_FILENAME}"
            )
        if android_bin is not None:
            deploy_android_binary(
                android_bin,
                placeholder_serials,
                remote_dir,
                max_parallel_pushes=bounded_pushes,
                max_parallel_per_bus=bounded_per_bus,
                dry_run=True,
            )
        if push_model_dir is not None:
            push_model_dir_selective(
                push_model_dir,
                nodes,
                placeholder_serials,
                remote_dir,
                max_parallel_pushes=bounded_pushes,
                max_parallel_per_bus=bounded_per_bus,
                dry_run=True,
            )
        return None

    discovered = list_adb_serials()
    selected_health, failover_warnings = probe_and_select_healthy_serials(
        discovered,
        nodes,
        effective_req_serials,
        excl_serials,
        probe_fn=probe_adb_device,
        strict_explicit_serials=bool(req_serials),
    )
    for warn_msg in failover_warnings:
        print(f"warning: {warn_msg}", file=sys.stderr)
    ordered_serials = [dev.serial for dev in selected_health]

    serial_usb_buses = _embedded_serial_usb_buses(manifest)
    discovered_buses = discover_adb_serial_usb_buses()
    serial_usb_buses.update(discovered_buses)

    effective_base_port = usb_base_port
    if transport == TRANSPORT_USB_ADB and auto_port:
        try:
            fwd_out = run_adb([ADB_SUBCMD_FORWARD, ADB_FLAG_LIST])
        except (subprocess.SubprocessError, OSError):
            fwd_out = ""
        effective_base_port = find_free_usb_base_port(
            len(nodes),
            parse_adb_forward_entries(fwd_out),
            start_port=usb_base_port,
            pack_http_port=pack_http_port,
            check_host_bind=True,
        )
        if effective_base_port != usb_base_port:
            print(
                f"Auto-selected non-overlapping USB-ADB base port {effective_base_port} "
                f"(requested {usb_base_port} had existing forwards/listeners)."
            )

    display_off_applied: set[str] = set()
    try:
        merged_url_map = dict(url_map)
        ring_plan: UsbAdbRingPlan | None = None
        if transport == TRANSPORT_USB_ADB:
            ring_plan = build_usb_adb_ring_plan(
                nodes,
                ordered_serials,
                base_port=effective_base_port,
                remote_dir=remote_dir,
                state_dir=remote_state_dir,
                pack_http_port=pack_http_port,
                default_model=default_model,
                model_override=model_override,
            )
            merged_url_map.update(ring_plan.url_map)
            if out_dir is not None:
                config_paths = write_bundle_files(
                    out_dir, manifest, merged_url_map, usb_ring_plan=ring_plan
                )
            apply_usb_adb_ring_tunnels(ring_plan, dry_run=False)
        else:
            discovered_any_url = False
            for dev, node in zip(selected_health, nodes):
                old_url = str(node["url"])
                if old_url not in merged_url_map and dev.preferred_ipv4 is not None:
                    merged_url_map[old_url] = replace_url_host(old_url, dev.preferred_ipv4)
                    discovered_any_url = True
            if discovered_any_url and out_dir is not None:
                config_paths = write_bundle_files(out_dir, manifest, merged_url_map)

        push_tasks: list[AdbPushTask] = []
        summaries: list[str] = []
        disable_compression = transport == TRANSPORT_USB_ADB
        remote_cfg = f"{remote_dir.rstrip('/')}/{AGENT_TOML_FILENAME}"
        for idx, (dev, node) in enumerate(zip(selected_health, nodes)):
            node_name = str(node["name"])
            needed = int(node["total_used_bytes"])
            temp_str = f"{dev.battery_celsius:.1f}C" if dev.battery_celsius is not None else "n/a"
            if ring_plan is not None:
                net_str = f"{TRANSPORT_USB_ADB} ({ring_plan.nodes[idx].loopback_url})"
            elif dev.preferred_iface is not None and dev.preferred_ipv4 is not None:
                net_str = f"{dev.preferred_iface} ({dev.preferred_ipv4})"
            else:
                net_str = "n/a"
            warn = ""
            if dev.mem_avail_bytes > 0 and dev.mem_avail_bytes < needed:
                warn += f" [LOW AVAIL RAM: {format_gib(dev.mem_avail_bytes)} < {format_gib(needed)}]"
            if dev.battery_celsius is not None and dev.battery_celsius >= THERMAL_WARN_CELSIUS:
                warn += f" [THERMAL HIGH >= {THERMAL_WARN_CELSIUS:.1f}C]"
            power_note = "tune=off"
            if not no_power_tune:
                tune_outcomes = apply_adb_power_commands(
                    dev.serial, ADB_POWER_ENABLE_CMDS, sleep_display=True
                )
                display_off_applied.add(dev.serial)
                power_note = ", ".join(tune_outcomes)
            mkdir_targets = [remote_dir, remote_state_dir] if transport == TRANSPORT_USB_ADB else [remote_dir]
            run_adb([ADB_FLAG_SERIAL, dev.serial, ADB_SUBCMD_SHELL, "mkdir", "-p", *mkdir_targets])
            local_cfg = config_paths[node_name]
            dev_bus = serial_usb_buses.get(dev.serial)
            push_tasks.append(
                AdbPushTask(
                    serial=dev.serial,
                    local_path=str(local_cfg),
                    remote_path=remote_cfg,
                    disable_compression=disable_compression,
                    usb_bus=dev_bus,
                )
            )
            if transport == TRANSPORT_USB_ADB:
                remote_state_cfg = f"{remote_state_dir.rstrip('/')}/{AGENT_TOML_FILENAME}"
                if remote_state_cfg != remote_cfg:
                    push_tasks.append(
                        AdbPushTask(
                            serial=dev.serial,
                            local_path=str(local_cfg),
                            remote_path=remote_state_cfg,
                            disable_compression=disable_compression,
                            usb_bus=dev_bus,
                        )
                    )
            summaries.append(
                f"  pushed {node_name} -> {dev.serial} ({remote_cfg}) | "
                f"net={net_str} | "
                f"total={format_gib(dev.mem_total_bytes)} avail={format_gib(dev.mem_avail_bytes)} "
                f"temp={temp_str} | {power_note}{warn}"
            )

        push_files_bounded_parallel(
            push_tasks,
            max_parallel_pushes=bounded_pushes,
            max_parallel_per_bus=bounded_per_bus,
            serial_usb_buses=serial_usb_buses,
        )
        for line in summaries:
            print(line)

        installed_bin: str | None = None
        if android_bin is not None:
            installed_bin, _ = deploy_android_binary(
                android_bin,
                ordered_serials,
                remote_dir,
                max_parallel_pushes=bounded_pushes,
                max_parallel_per_bus=bounded_per_bus,
                serial_usb_buses=serial_usb_buses,
                dry_run=False,
            )
        if push_model_dir is not None:
            push_model_dir_selective(
                push_model_dir,
                nodes,
                ordered_serials,
                remote_dir,
                max_parallel_pushes=bounded_pushes,
                max_parallel_per_bus=bounded_per_bus,
                serial_usb_buses=serial_usb_buses,
                dry_run=False,
            )
        if launch and ring_plan is not None:
            launch_bin = (
                installed_bin
                if installed_bin is not None
                else f"{remote_dir.rstrip('/')}/{REMOTE_FLM_BIN_NAME}"
            )
            launch_adb_swarm(
                ring_plan,
                remote_dir=remote_dir,
                remote_bin=launch_bin,
                dry_run=False,
            )
        return ring_plan
    finally:
        if not no_power_tune:
            for serial in ordered_serials:
                if serial not in display_off_applied:
                    apply_adb_power_commands(serial, ADB_DISPLAY_OFF_CMDS, sleep_display=True)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate O(1) ring configs and bootstrap a multi-phone ferrisLM cluster."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(DEFAULT_OUTPUT_DIR),
        help="Directory to receive cluster_plan.json, head/agent.toml, and workers/*/agent.toml.",
    )
    parser.add_argument(
        "--model-url",
        type=str,
        default=None,
        help="Override model directory or zero-copy HTTP Range URL (e.g. http://laptop:8000/model).",
    )
    parser.add_argument(
        "--host-map",
        type=Path,
        default=None,
        help="Optional JSON file mapping phone slug (phone-00) to live http(s)://ip:port URL.",
    )
    parser.add_argument(
        "--transport",
        type=str,
        choices=VALID_TRANSPORTS,
        default=TRANSPORT_LAN,
        help="Inter-phone transport mode: Ethernet/Wi-Fi 'lan' or USB 3.20 loopback 'usb-adb'.",
    )
    parser.add_argument(
        FLAG_USB_BASE_PORT,
        type=int,
        default=None,
        help=f"Base loopback TCP port for --transport {TRANSPORT_USB_ADB} (default: {DEFAULT_USB_RING_BASE_PORT}; also scopes --stop when supplied).",
    )
    parser.add_argument(
        FLAG_AUTO_PORT,
        action="store_true",
        help="Automatically select a free non-overlapping --usb-base-port range avoiding existing adb forwards and listeners.",
    )
    parser.add_argument(
        FLAG_PACK_HTTP_PORT,
        type=int,
        default=None,
        help="Optional workstation HTTP Range pack server port to reverse-tunnel onto every phone.",
    )
    parser.add_argument(
        FLAG_SERIALS,
        action="append",
        default=[],
        help="Explicit ADB device serial(s) (repeatable or comma-separated).",
    )
    parser.add_argument(
        FLAG_EXCLUDE_SERIAL,
        action="append",
        default=[],
        help="ADB device serial(s) to exclude from discovery/teardown (repeatable; hard-fails if also in --serials).",
    )
    parser.add_argument(
        FLAG_MAX_PARALLEL_PUSHES,
        type=int,
        default=DEFAULT_MAX_PARALLEL_ADB_PUSHES,
        help=(
            f"Maximum total concurrent adb push transfers ({MIN_PARALLEL_ADB_PUSHES}..="
            f"{MAX_PARALLEL_ADB_PUSHES}, default: {DEFAULT_MAX_PARALLEL_ADB_PUSHES})."
        ),
    )
    parser.add_argument(
        FLAG_MAX_PARALLEL_PER_BUS,
        type=int,
        default=DEFAULT_MAX_PARALLEL_PUSHES_PER_USB_BUS,
        help=(
            f"Maximum concurrent adb push transfers per USB root-hub bus ({MIN_PARALLEL_ADB_PUSHES}..="
            f"{MAX_PARALLEL_ADB_PUSHES}, default: {DEFAULT_MAX_PARALLEL_PUSHES_PER_USB_BUS})."
        ),
    )
    parser.add_argument(
        FLAG_EXPOSE_GATEWAY,
        type=str,
        default=None,
        help=(
            f"Run authenticated HTTP reverse proxy on <bind_host:port> -> {LOOPBACK_IPV4}:<head_port> "
            f"(uses {FLM_SWARM_API_KEY_ENV} or CSPRNG token; non-loopback requires bearer auth)."
        ),
    )
    parser.add_argument(
        "--stop",
        action="store_true",
        help="Remove adb forward/reverse tunnels and stop 'flm serve' on non-excluded swarm serials.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate embedded manifest and print all phone configs/commands without writing files.",
    )
    parser.add_argument(
        "--adb",
        action="store_true",
        help="Verify connected Android phone RAM/thermals/IPs via adb and push worker agent.toml files.",
    )
    parser.add_argument(
        FLAG_ANDROID_BIN,
        type=Path,
        default=None,
        help=(
            f"Push local Android '{REMOTE_FLM_BIN_NAME}' binary to <adb-remote-dir>/{REMOTE_FLM_BIN_NAME} "
            f"via SHA-256 skip + atomic '{REMOTE_STAGING_SUFFIX}' swap."
        ),
    )
    parser.add_argument(
        FLAG_PUSH_MODEL_DIR,
        type=Path,
        default=None,
        help=(
            f"Selectively push shared model metadata and each phone's assigned weight shards to "
            f"<adb-remote-dir>/{REMOTE_MODEL_SUBDIR} (size-match skip, adb push -z none)."
        ),
    )
    parser.add_argument(
        FLAG_LAUNCH,
        action="store_true",
        help=(
            f"Detached reverse-order worker-then-head daemon launch via setsid + {HEALTH_ENDPOINT_PATH} "
            f"readiness polling (requires --transport {TRANSPORT_USB_ADB})."
        ),
    )
    parser.add_argument(
        "--adb-remote-dir",
        type=str,
        default=DEFAULT_ADB_REMOTE_DIR,
        help="Target directory on each Android device for pushed agent.toml.",
    )
    parser.add_argument(
        "--no-power-tune",
        action="store_true",
        help="Skip Android display-off safety and low-latency Wi-Fi tuning during --adb deployment.",
    )
    parser.add_argument(
        "--restore-power",
        action="store_true",
        help="Enforce display-off power safety (stayon false, screen timeout 30s, sleep display) and disable low-latency Wi-Fi mode across all eligible connected ADB phones and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    explicit_serials = normalize_serial_list(args.serials, FLAG_SERIALS, reject_duplicates=True)
    excluded_serials = normalize_serial_list(
        args.exclude_serial, FLAG_EXCLUDE_SERIAL, reject_duplicates=False
    )
    bounded_pushes = validate_max_parallel_pushes(args.max_parallel_pushes)
    bounded_per_bus = validate_max_parallel_per_bus(args.max_parallel_per_bus)
    explicit_base_port = args.usb_base_port
    effective_usb_base_port = (
        explicit_base_port if explicit_base_port is not None else DEFAULT_USB_RING_BASE_PORT
    )
    validate_tcp_port(effective_usb_base_port, FLAG_USB_BASE_PORT)
    if args.pack_http_port is not None:
        validate_tcp_port(args.pack_http_port, FLAG_PACK_HTTP_PORT)

    manifest: dict[str, Any] = json.loads(MANIFEST_JSON)
    nodes: list[dict[str, Any]] = list(manifest["nodes"])
    active_nodes = _active_nodes_head_first(manifest)

    if args.stop:
        stop_port_range = (
            (explicit_base_port, explicit_base_port + max(len(active_nodes), 1) - 1)
            if explicit_base_port is not None
            else None
        )
        return stop_adb_swarm(
            explicit_serials,
            excluded_serials,
            dry_run=args.dry_run,
            port_range=stop_port_range,
        )
    if args.restore_power:
        return restore_adb_power_fleet(
            dry_run=args.dry_run,
            explicit_serials=explicit_serials,
            excluded_serials=excluded_serials,
        )

    resolve_target_serials(explicit_serials, explicit_serials, excluded_serials)
    if args.launch and args.transport != TRANSPORT_USB_ADB:
        raise ValueError(f"{FLAG_LAUNCH} requires --transport {TRANSPORT_USB_ADB}")
    adb_mode = (
        args.adb
        or args.android_bin is not None
        or args.push_model_dir is not None
        or args.launch
    )
    effective_model_override = args.model_url
    if effective_model_override is None and args.push_model_dir is not None:
        effective_model_override = f"{args.adb_remote_dir.rstrip('/')}/{REMOTE_MODEL_SUBDIR}"
    gateway_cfg: GatewayAuthConfig | None = None
    if args.expose_gateway is not None:
        gateway_cfg = resolve_gateway_auth_config(args.expose_gateway)

    if not nodes:
        raise RuntimeError("embedded cluster plan contains zero phone assignments")

    url_map: dict[str, str] = {}
    if args.host_map is not None:
        url_map = load_host_map(args.host_map, nodes)

    probed_serials = _probed_serials_for_nodes(active_nodes)
    preview_usb_plan: UsbAdbRingPlan | None = None
    usb_serve_overrides: dict[str, str] | None = None
    if args.transport == TRANSPORT_USB_ADB:
        preview_serials = (
            explicit_serials
            if len(explicit_serials) >= len(active_nodes)
            else (
                probed_serials
                if len(probed_serials) >= len(active_nodes)
                else [f"<serial-{idx:02d}>" for idx in range(len(active_nodes))]
            )
        )
        preview_usb_plan = build_usb_adb_ring_plan(
            active_nodes,
            preview_serials,
            base_port=effective_usb_base_port,
            remote_dir=args.adb_remote_dir,
            pack_http_port=args.pack_http_port,
            default_model=str(manifest["plan"]["model_name"]),
            model_override=effective_model_override,
        )
        for old_url, new_url in preview_usb_plan.url_map.items():
            url_map.setdefault(old_url, new_url)
        usb_serve_overrides = {
            item.node_name: item.serve_command for item in preview_usb_plan.nodes
        }

    print_summary(
        manifest,
        url_map,
        effective_model_override,
        transport=args.transport,
        usb_base_port=effective_usb_base_port,
        pack_http_port=args.pack_http_port,
        usb_serve_overrides=usb_serve_overrides,
    )
    if args.dry_run:
        if adb_mode:
            deploy_via_adb(
                manifest,
                None,
                url_map,
                {},
                args.adb_remote_dir,
                dry_run=True,
                no_power_tune=args.no_power_tune,
                transport=args.transport,
                explicit_serials=explicit_serials,
                excluded_serials=excluded_serials,
                max_parallel_pushes=bounded_pushes,
                max_parallel_per_bus=bounded_per_bus,
                usb_base_port=effective_usb_base_port,
                auto_port=args.auto_port,
                pack_http_port=args.pack_http_port,
                model_override=effective_model_override,
                android_bin=args.android_bin,
                push_model_dir=args.push_model_dir,
                launch=args.launch,
            )
        if gateway_cfg is not None:
            head_port = _resolve_gateway_upstream_port(
                manifest, preview_usb_plan, effective_usb_base_port
            )
            print(
                f"\nGateway dry-run: {gateway_cfg.bind_host}:{gateway_cfg.bind_port} -> "
                f"{LOOPBACK_IPV4}:{head_port} (auth={gateway_cfg.auth_source})"
            )
        active_dry_nodes = [n for n in nodes if _is_primary_ring_node(n)]
        print(
            f"\nDry-run verified: 1 head config + {sum(1 for n in active_dry_nodes if not n['is_head'])} "
            f"worker O(1) ring configs ready."
        )
        return 0

    written = write_bundle_files(
        args.output_dir,
        manifest,
        url_map,
        usb_ring_plan=preview_usb_plan if not adb_mode else None,
    )
    print(
        f"\nWrote {len(written)} node configuration(s) + {CLUSTER_PLAN_FILENAME} to '{args.output_dir}'."
    )
    live_ring_plan = preview_usb_plan
    if adb_mode:
        live_ring_plan = deploy_via_adb(
            manifest,
            args.output_dir,
            url_map,
            written,
            args.adb_remote_dir,
            dry_run=False,
            no_power_tune=args.no_power_tune,
            transport=args.transport,
            explicit_serials=explicit_serials,
            excluded_serials=excluded_serials,
            max_parallel_pushes=bounded_pushes,
            max_parallel_per_bus=bounded_per_bus,
            usb_base_port=effective_usb_base_port,
            auto_port=args.auto_port,
            pack_http_port=args.pack_http_port,
            model_override=effective_model_override,
            android_bin=args.android_bin,
            push_model_dir=args.push_model_dir,
            launch=args.launch,
        )

    if gateway_cfg is not None:
        upstream_port = _resolve_gateway_upstream_port(
            manifest, live_ring_plan, effective_usb_base_port
        )
        gateway_ring_plan = (
            live_ring_plan
            if live_ring_plan is not None
            and all(not n.serial.startswith("<") for n in live_ring_plan.nodes)
            else None
        )
        server = create_authenticated_gateway_server(
            gateway_cfg.bind_host,
            gateway_cfg.bind_port,
            LOOPBACK_IPV4,
            upstream_port,
            gateway_cfg.bearer_token,
            ring_plan=gateway_ring_plan,
        )
        print(
            f"\nAuthenticated gateway listening on http://{gateway_cfg.bind_host}:{gateway_cfg.bind_port} "
            f"-> http://{LOOPBACK_IPV4}:{upstream_port} (auth={gateway_cfg.auth_source})"
        )
        if gateway_cfg.auth_source == GATEWAY_AUTH_SOURCE_GENERATED:
            print(f"Generated bearer token ({FLM_SWARM_API_KEY_ENV}): {gateway_cfg.bearer_token}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nGateway stopped.")
        finally:
            server.server_close()
            if gateway_ring_plan is not None and not args.no_power_tune:
                for node in gateway_ring_plan.nodes:
                    apply_adb_power_commands(node.serial, ADB_DISPLAY_OFF_CMDS, sleep_display=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
"##;
