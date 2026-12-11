// verification-level: V5
//! Integration tests for:
//! 1. Zero-disk 64-bit HTTP `Range` (`206 Partial Content`) MoE & weight streaming
//!    (`HttpRangeByteSource` + `StrataByteSourceStore` expert LRU cache + CLI `strata_remote`).
//! 2. Multi-phone GPU/UMA-resident `qwen4exp` (`Qwen 3.8 Flash Next` / `Edge0-145B`) layer-range
//!    pipeline sharding (`StrataShardActivationPacket` `f32`/`bf16` wire framing & cluster solver).

use std::{
    collections::BTreeMap,
    io::{Read, Write},
    net::TcpListener,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_cli::{
    BackendKind,
    cmd::{RunArgs, strata_cmd, strata_remote},
};
use flm_model::strata::{
    StrataExpertFormat, StrataModel, StrataModelOpenOptions, StrataShardActivationPacket,
    SyntheticStrataOptions, build_synthetic_strata_pack_files,
    session::probe_strata_device_profile, write_synthetic_strata_pack,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const GIB_BYTES: u64 = 1_024 * 1_024 * 1_024;

struct InMemoryRangeServer {
    base_url: String,
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl InMemoryRangeServer {
    fn start(files: BTreeMap<String, Vec<u8>>) -> Result<Self, std::io::Error> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let shared = Arc::new(files);
        let join = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _peer)) => {
                        let files_ref = Arc::clone(&shared);
                        std::thread::spawn(move || handle_http_conn(&mut stream, &files_ref));
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    Err(_err) => break,
                }
            }
        });
        Ok(Self {
            base_url: format!("http://127.0.0.1:{}", addr.port()),
            stop,
            join: Some(join),
        })
    }
}

impl Drop for InMemoryRangeServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            let _joined = j.join();
        }
    }
}

fn handle_http_conn(stream: &mut std::net::TcpStream, files: &BTreeMap<String, Vec<u8>>) {
    let _timeout_ok = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
    let mut req_buf = [0u8; 4096];
    loop {
        let n = match stream.read(&mut req_buf) {
            Ok(0) => return,
            Ok(n) => n,
            Err(_read_err) => return,
        };
        let Some(req_bytes) = req_buf.get(..n) else {
            return;
        };
        let req_str = String::from_utf8_lossy(req_bytes);
        let mut lines = req_str.lines();
        let Some(first) = lines.next() else {
            return;
        };
        let mut parts = first.split_whitespace();
        let _method = parts.next().unwrap_or("GET");
        let raw_path = parts.next().unwrap_or("/").trim_start_matches('/');
        let mut range_hdr: Option<(u64, u64)> = None;
        for line in lines {
            if line.is_empty() {
                break;
            }
            if let Some((k, v)) = line.split_once(':')
                && k.trim().eq_ignore_ascii_case("range")
                && let Some(spec) = v.trim().strip_prefix("bytes=")
                && let Some((s_str, e_str)) = spec.split_once('-')
                && let (Ok(s), Ok(e)) = (s_str.trim().parse::<u64>(), e_str.trim().parse::<u64>())
            {
                range_hdr = Some((s, e));
            }
        }

        let Some(data) = files.get(raw_path) else {
            let resp =
                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n";
            if stream.write_all(resp.as_bytes()).is_err() {
                return;
            }
            continue;
        };

        let total = data.len() as u64;
        if let Some((start, end_req)) = range_hdr {
            let end_inc = end_req.min(total.saturating_sub(1));
            let (Ok(s_idx), Ok(e_idx)) = (usize::try_from(start), usize::try_from(end_inc)) else {
                return;
            };
            let Some(slice) = data.get(s_idx..=e_idx) else {
                let resp = format!(
                    "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{total}\r\nContent-Length: 0\r\n\r\n"
                );
                let _wrote = stream.write_all(resp.as_bytes());
                return;
            };
            let hdr = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Type: application/octet-stream\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{end_inc}/{total}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                slice.len()
            );
            if stream.write_all(hdr.as_bytes()).is_err() || stream.write_all(slice).is_err() {
                return;
            }
        } else {
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nAccept-Ranges: bytes\r\nContent-Length: {total}\r\nConnection: keep-alive\r\n\r\n"
            );
            if stream.write_all(hdr.as_bytes()).is_err() || stream.write_all(data).is_err() {
                return;
            }
        }
    }
}

#[test]
fn remote_http_range_strata_streams_zero_disk_with_bit_exact_parity_and_cli_run() -> TestResult {
    let opts = SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: 42,
        nvfp4_ple: false,
    };
    let local_dir = tempfile::tempdir()?;
    write_synthetic_strata_pack(local_dir.path(), opts)?;
    let local_model = StrataModel::open(
        local_dir.path(),
        StrataModelOpenOptions {
            device_profile: probe_strata_device_profile(None),
            residency_mode: flm_common::memory_budget::StrataResidencyMode::LowRamStream,
            du_choice: flm_common::memory_budget::StrataDuChoice::Q4,
            ..StrataModelOpenOptions::default()
        },
    )?;

    let mem_files = build_synthetic_strata_pack_files(opts)?;
    let server = InMemoryRangeServer::start(mem_files)?;

    let (remote_engine, handles) = strata_remote::load_remote_strata_engine(
        &server.base_url,
        flm_model::strata::session::StrataLoadOptions {
            du_choice: flm_common::memory_budget::StrataDuChoice::Q4,
            ..flm_model::strata::session::StrataLoadOptions::default()
        },
    )?;
    let remote_model = remote_engine.model();

    let vocab = local_model.geometry().n_vocab;
    let mut s_local = local_model.new_session_state()?;
    let mut s_remote = remote_model.new_session_state()?;
    let mut logits_local = vec![0.0f32; vocab];
    let mut logits_remote = vec![0.0f32; vocab];

    let prompt = [3u32, 7, 11, 5];
    local_model.prefill_tokens(&mut s_local, &prompt, &mut logits_local, None)?;
    remote_model.prefill_tokens(&mut s_remote, &prompt, &mut logits_remote, None)?;
    assert_eq!(
        logits_local, logits_remote,
        "HTTP Range streamed prefill must be bit-identical to local pack"
    );

    for tok in [9u32, 9, 4, 9] {
        local_model.decode_token(&mut s_local, tok, &mut logits_local, None)?;
        remote_model.decode_token(&mut s_remote, tok, &mut logits_remote, None)?;
        assert_eq!(
            logits_local, logits_remote,
            "HTTP Range streamed decode must be bit-identical to local pack"
        );
    }

    let (reqs, bytes, hits) = handles.aggregate_stats();
    assert!(reqs > 0 && bytes > 0);
    assert!(
        hits > 0,
        "expected 256 KiB page cache hits on PLE/header reads"
    );

    let url_path = Path::new(&server.base_url);
    assert!(strata_cmd::is_strata_pack(url_path));
    let mut run_args = RunArgs::new(url_path, "hello");
    run_args.max_tokens = 3;
    run_args.greedy = true;
    run_args.no_thinking = true;
    run_args.backend = BackendKind::Cpu;
    strata_cmd::run_strata_generation(&run_args)?;
    Ok(())
}

#[test]
fn multi_phone_strata_layer_range_sharding_matches_monolithic_and_solves_145b_cluster() -> TestResult
{
    let opts = SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: 19,
        nvfp4_ple: false,
    };
    let dir = tempfile::tempdir()?;
    write_synthetic_strata_pack(dir.path(), opts)?;
    let model = StrataModel::open(
        dir.path(),
        StrataModelOpenOptions {
            device_profile: probe_strata_device_profile(None),
            residency_mode: flm_common::memory_budget::StrataResidencyMode::ResidentFast,
            du_choice: flm_common::memory_budget::StrataDuChoice::Q4,
            ..StrataModelOpenOptions::default()
        },
    )?;

    let n_layers = model.geometry().n_layers;
    assert!(n_layers >= 2);
    let mid = n_layers.div_euclid(2);
    let vocab = model.geometry().n_vocab;

    let mut mono_state = model.new_session_state()?;
    let mut phone0_state = model.new_session_state()?;
    let mut phone1_state = model.new_session_state()?;

    let mut mono_logits = vec![0.0f32; vocab];
    let mut shard_f32_logits = vec![0.0f32; vocab];

    for &tok in &[2u32, 6, 10, 4, 8] {
        model.decode_token(&mut mono_state, tok, &mut mono_logits, None)?;

        let mut pkt0 = model.begin_shard_step(&mut phone0_state, tok, None)?;
        model.forward_layer_range_step(&mut phone0_state, 0..mid, &mut pkt0, None)?;

        let wire_bytes = pkt0.encode_wire_f32()?;
        let mut pkt1 = StrataShardActivationPacket::decode_wire(&wire_bytes)?;
        model.forward_layer_range_step(&mut phone1_state, mid..n_layers, &mut pkt1, None)?;
        model.finish_shard_step_lm_head(&mut phone1_state, &pkt1, &mut shard_f32_logits, None)?;

        assert_eq!(
            mono_logits, shard_f32_logits,
            "2-phone layer-sharded pipeline must match monolithic decode bit-for-bit"
        );

        let bf16_wire = pkt1.encode_wire_bf16()?;
        assert!(bf16_wire.len() < wire_bytes.len());
        let decoded_bf16 = StrataShardActivationPacket::decode_wire(&bf16_wire)?;
        assert_eq!(decoded_bf16.pos, pkt1.pos);
        assert_eq!(decoded_bf16.residual_hc.len(), pkt1.residual_hc.len());
    }

    let real_145b = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-145b");
    if real_145b.join("model-skeleton.gguf").is_file() {
        let model_145b = StrataModel::open(
            &real_145b,
            StrataModelOpenOptions {
                device_profile: probe_strata_device_profile(None),
                residency_mode: flm_common::memory_budget::StrataResidencyMode::LowRamStream,
                du_choice: flm_common::memory_budget::StrataDuChoice::Q4,
                ..StrataModelOpenOptions::default()
            },
        )?;

        let six_16gb_phones = vec![8_500 * 1_024 * 1_024_u64; 6];
        let plan_6x16 = model_145b.solve_phone_resident_shard_plan(&six_16gb_phones)?;
        assert_eq!(plan_6x16.shards.len(), 6);
        assert_eq!(plan_6x16.shards.last().map(|s| s.layers.end), Some(48));

        let eight_12gb_phones = vec![(62 * GIB_BYTES).div_euclid(10); 8];
        let plan_8x12 = model_145b.solve_phone_resident_shard_plan(&eight_12gb_phones)?;
        assert_eq!(plan_8x12.shards.len(), 8);
        assert_eq!(plan_8x12.shards.last().map(|s| s.layers.end), Some(48));
        println!(
            "EDGE0_145B_PHONE_SHARD_PLANS: 6x16GB={:?} (bf16_hop={} B, ple_read={} B) | 8x12GB={:?}",
            plan_6x16
                .shards
                .iter()
                .map(|s| (
                    s.layers.clone(),
                    s.resident_weight_bytes.div_euclid(1024 * 1024)
                ))
                .collect::<Vec<_>>(),
            plan_6x16.bf16_wire_bytes_per_hop,
            plan_6x16.head_ple_flash_read_bytes_per_token,
            plan_8x12
                .shards
                .iter()
                .map(|s| (
                    s.layers.clone(),
                    s.resident_weight_bytes.div_euclid(1024 * 1024)
                ))
                .collect::<Vec<_>>(),
        );
    }
    Ok(())
}
