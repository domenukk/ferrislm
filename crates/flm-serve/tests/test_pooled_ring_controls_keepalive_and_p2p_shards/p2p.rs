//! Flow-controlled LAN P2P shard range download, SSRF/cleartext-bearer refusal, and integrity tests.

use std::sync::Arc;

use flm_engine::device::{LayerRange, LayerRangeExecutor, LocalLayerRangeExecutor};
use flm_runtime::p2p_shard::{
    P2P_SHARD_MAX_WINDOW_BYTES, P2pPeerEndpoint, P2pShardDownloader, P2pShardError,
    SHARD_INVENTORY_PATH, SHARD_RANGE_PATH, ShardFileDescriptor, ShardInventoryResponse,
};
use reqwest::StatusCode;
use sha2::{Digest as _, Sha256};
use tokio::net::TcpListener;

use super::{
    LiveWorker, MODEL_SUBDIR, SHARD_1_BYTES, SHARD_1_NAME, SHARD_2_BYTES, SHARD_2_NAME,
    SHARD_API_KEY, TestResult, WorkerOptions, build_test_model, install_rustls, power_dto,
};

fn deterministic_bytes(len: usize, mut seed: u64) -> Vec<u8> {
    let mut out = vec![0_u8; len];
    for chunk in out.chunks_mut(8) {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        if let Some(src) = seed.to_le_bytes().get(..chunk.len()) {
            chunk.copy_from_slice(src);
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_flow_controlled_p2p_lan_shard_range_download_security_and_fallback() -> TestResult {
    install_rustls();
    let tmp = tempfile::tempdir()?;
    let (root_a, root_b) = (tmp.path().join("peer_a"), tmp.path().join("peer_b"));
    let (dir_a, dir_b) = (root_a.join(MODEL_SUBDIR), root_b.join(MODEL_SUBDIR));
    std::fs::create_dir_all(&dir_a)?;
    std::fs::create_dir_all(&dir_b)?;

    let shard1 = Arc::new(deterministic_bytes(SHARD_1_BYTES, 0x51A2_D001));
    let shard2 = Arc::new(deterministic_bytes(SHARD_2_BYTES, 0x51A2_D002));
    let (sha1, sha2) = (
        Sha256::digest(shard1.as_slice()),
        Sha256::digest(shard2.as_slice()),
    );
    for d in [&dir_a, &dir_b] {
        std::fs::write(d.join(SHARD_1_NAME), shard1.as_slice())?;
        std::fs::write(d.join(SHARD_2_NAME), shard2.as_slice())?;
        std::fs::write(d.join("agent.toml"), b"secret = true\n")?;
    }
    let outside = tmp.path().join("outside.safetensors");
    std::fs::write(&outside, b"OUTSIDE_SECRET")?;
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, dir_a.join("escape.safetensors"))?;

    let (m, eng) = build_test_model(2, 2, 64, 64, 0x77)?;
    let r0 = LayerRange {
        start: 0,
        end: 1,
        device: 0,
    };
    let mk_exec = || -> TestResult<Arc<dyn LayerRangeExecutor>> {
        Ok(Arc::new(
            LocalLayerRangeExecutor::new(Arc::clone(&m), r0, eng.policy.clone())?.with_cpu_only(),
        ))
    };
    let peer_a = LiveWorker::spawn(
        "shard-a",
        mk_exec()?,
        WorkerOptions {
            models_dir: Some(root_a),
            api_key: Some(SHARD_API_KEY.to_owned()),
            ..WorkerOptions::default()
        },
    )
    .await?;
    let peer_b = LiveWorker::spawn(
        "shard-b",
        mk_exec()?,
        WorkerOptions {
            models_dir: Some(root_b),
            api_key: Some(SHARD_API_KEY.to_owned()),
            ..WorkerOptions::default()
        },
    )
    .await?;

    let http = reqwest::Client::new();
    assert_shard_security_and_inventory(&http, &peer_a.url()).await?;

    // 20 MiB download (17 MiB across 3 x <= 8 MiB windows + 3 MiB) with WAN/TURN refusal:
    let dl_dir = tmp.path().join("dl");
    let (ua, ub, out_dir) = (peer_a.url(), peer_b.url(), dl_dir.clone());
    let key = || Some(SHARD_API_KEY.to_owned());
    let (s1, s2) = tokio::task::spawn_blocking(move || -> TestResult<_> {
        let dl = P2pShardDownloader::new(vec![
            P2pPeerEndpoint::new("http://8.8.8.8:9", key()),
            P2pPeerEndpoint::new("http://100.64.1.2:9", key()),
            P2pPeerEndpoint::new(ua, key()),
            P2pPeerEndpoint::new(ub, key()),
        ])?;
        let no_fb = |_, _, _: &mut dyn std::io::Write| {
            Err(P2pShardError::Fallback("unexpected fallback".to_owned()))
        };
        let a = dl.download_file_with_fallback(
            MODEL_SUBDIR,
            SHARD_1_NAME,
            Some(SHARD_1_BYTES as u64),
            &out_dir.join(SHARD_1_NAME),
            no_fb,
        )?;
        let b = dl.download_file_with_fallback(
            MODEL_SUBDIR,
            SHARD_2_NAME,
            None,
            &out_dir.join(SHARD_2_NAME),
            no_fb,
        )?;
        Ok((a, b))
    })
    .await??;
    assert_eq!(
        (s1.windows_fetched, s1.bytes_from_peers, s1.fallback_ranges),
        (3, SHARD_1_BYTES as u64, 0)
    );
    assert_eq!(
        (s2.windows_fetched, s2.bytes_from_peers, s2.fallback_ranges),
        (1, SHARD_2_BYTES as u64, 0)
    );
    assert!(!dl_dir.join(format!("{SHARD_1_NAME}.part")).exists());
    assert_eq!(
        Sha256::digest(std::fs::read(dl_dir.join(SHARD_1_NAME))?).as_slice(),
        sha1.as_slice()
    );
    assert_eq!(
        Sha256::digest(std::fs::read(dl_dir.join(SHARD_2_NAME))?).as_slice(),
        sha2.as_slice()
    );

    // Unplugged low-battery Peer A pauses serving -> seamless failover to healthy Peer B:
    peer_a.set_power(Some(power_dto(15, false, false)));
    let paused_inv: ShardInventoryResponse = http
        .get(format!(
            "{}{SHARD_INVENTORY_PATH}?model={MODEL_SUBDIR}",
            peer_a.url()
        ))
        .bearer_auth(SHARD_API_KEY)
        .send()
        .await?
        .json()
        .await?;
    assert!(!paused_inv.serving_enabled && paused_inv.files.is_empty());
    let paused_rng = http
        .get(format!(
            "{}{SHARD_RANGE_PATH}?model={MODEL_SUBDIR}&file={SHARD_2_NAME}&start=0&end=64",
            peer_a.url()
        ))
        .bearer_auth(SHARD_API_KEY)
        .send()
        .await?;
    assert_eq!(paused_rng.status(), StatusCode::FORBIDDEN);

    let (ua2, ub2, out_b) = (
        peer_a.url(),
        peer_b.url(),
        dl_dir.join("peer_b.safetensors"),
    );
    let out_bc = out_b.clone();
    let sb = tokio::task::spawn_blocking(move || -> TestResult<_> {
        let dl = P2pShardDownloader::new(vec![
            P2pPeerEndpoint::new(ua2, key()),
            P2pPeerEndpoint::new(ub2, key()),
        ])?;
        Ok(dl.download_file_with_fallback(
            MODEL_SUBDIR,
            SHARD_2_NAME,
            Some(SHARD_2_BYTES as u64),
            &out_bc,
            |_, _, _| Err(P2pShardError::Fallback("Peer B must serve".to_owned())),
        )?)
    })
    .await??;
    assert_eq!(
        (sb.bytes_from_peers, sb.fallback_ranges),
        (SHARD_2_BYTES as u64, 0)
    );
    assert_eq!(
        Sha256::digest(std::fs::read(&out_b)?).as_slice(),
        sha2.as_slice()
    );

    // Both peers paused -> seamless fallback to caller's upstream origin across 3 windows:
    peer_b.set_power(Some(power_dto(80, true, true)));
    let (ua3, ub3, out_orig) = (
        peer_a.url(),
        peer_b.url(),
        dl_dir.join("origin.safetensors"),
    );
    let (origin_dest, origin_data) = (out_orig.clone(), Arc::clone(&shard1));
    let sf = tokio::task::spawn_blocking(move || -> TestResult<_> {
        let dl = P2pShardDownloader::new(vec![
            P2pPeerEndpoint::new(ua3, key()),
            P2pPeerEndpoint::new(ub3, key()),
        ])?;
        Ok(dl.download_file_with_fallback(
            MODEL_SUBDIR,
            SHARD_1_NAME,
            Some(SHARD_1_BYTES as u64),
            &origin_dest,
            |off, len, w| {
                let st =
                    usize::try_from(off).map_err(|e| P2pShardError::Fallback(e.to_string()))?;
                let n = usize::try_from(len).map_err(|e| P2pShardError::Fallback(e.to_string()))?;
                let src = origin_data
                    .get(st..st + n)
                    .ok_or_else(|| P2pShardError::Fallback("oob".to_owned()))?;
                w.write_all(src)?;
                Ok(())
            },
        )?)
    })
    .await??;
    assert_eq!((sf.bytes_from_peers, sf.fallback_ranges), (0, 3));
    assert_eq!(
        Sha256::digest(std::fs::read(&out_orig)?).as_slice(),
        sha1.as_slice()
    );
    assert_rejects_cleartext_imds_tamper_and_missing_sha(&dl_dir).await
}

async fn assert_rejects_cleartext_imds_tamper_and_missing_sha(
    dl_dir: &std::path::Path,
) -> TestResult {
    // Reject cleartext non-loopback bearer, link-local/IMDS, tampered SHA-256, and missing header.
    let rogue_payload = b"legit-shard-bytes".to_vec();
    let rogue_inv = serde_json::to_string(&ShardInventoryResponse {
        serving_enabled: true,
        files: vec![ShardFileDescriptor {
            name: SHARD_2_NAME.to_owned(),
            size_bytes: rogue_payload.len() as u64,
        }],
    })?;
    let rogue_listener = TcpListener::bind("127.0.0.1:0").await?;
    let rogue_addr = rogue_listener.local_addr()?;
    let rogue_task = tokio::spawn(async move {
        let mut req_idx = 0_u32;
        while let Ok((mut stream, _)) = rogue_listener.accept().await {
            let mut buf = [0_u8; 2048];
            let n = match tokio::io::AsyncReadExt::read(&mut stream, &mut buf).await {
                Ok(v) => v,
                Err(err) => {
                    tracing::trace!(error = %err, "rogue shard test socket read closed");
                    continue;
                }
            };
            let req_txt = String::from_utf8_lossy(buf.get(..n).unwrap_or(&[]));
            let resp = if req_txt.contains(SHARD_INVENTORY_PATH) {
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rogue_inv}",
                    rogue_inv.len()
                )
            } else {
                req_idx = req_idx.saturating_add(1);
                let bad_body = "CORRUPT-BYTES!!!!";
                if req_idx == 1 {
                    format!(
                        "HTTP/1.1 200 OK\r\nx-flm-range-sha256: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bad_body}",
                        "0".repeat(64),
                        bad_body.len()
                    )
                } else {
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bad_body}",
                        bad_body.len()
                    )
                }
            };
            if let Err(err) =
                tokio::io::AsyncWriteExt::write_all(&mut stream, resp.as_bytes()).await
            {
                tracing::trace!(error = %err, "rogue shard test write closed");
            }
        }
    });
    let rogue_url = format!("http://{rogue_addr}");
    let out_tamper = dl_dir.join("tamper.safetensors");
    let out_tamper_c = out_tamper.clone();
    let expected_rogue = rogue_payload.clone();
    let (st_tamper, st_missing, range_buf) =
        tokio::task::spawn_blocking(move || -> TestResult<_> {
            let dl = P2pShardDownloader::new(vec![
                P2pPeerEndpoint::new("http://192.168.1.50:8080", Some(SHARD_API_KEY.to_owned())),
                P2pPeerEndpoint::new("http://169.254.169.254:8080", None),
                P2pPeerEndpoint::new("http://[::ffff:169.254.169.254]:8080", None),
                P2pPeerEndpoint::new(rogue_url, None),
            ])?;
            for ok_ep in [
                P2pPeerEndpoint::new("https://192.168.1.50:8080", Some(SHARD_API_KEY.to_owned())),
                P2pPeerEndpoint::new("http://127.0.0.1:8080", Some(SHARD_API_KEY.to_owned())),
            ] {
                assert!(matches!(dl.validate_peer_endpoint(&ok_ep), Ok(())));
            }
            for bad_ep in [
                P2pPeerEndpoint::new("http://192.168.1.50:8080", Some(SHARD_API_KEY.to_owned())),
                P2pPeerEndpoint::new("http://169.254.169.254:8080", None),
                P2pPeerEndpoint::new("http://[::ffff:169.254.169.254]:8080", None),
            ] {
                assert!(matches!(
                    dl.validate_peer_endpoint(&bad_ep),
                    Err(P2pShardError::InvalidPeerUrl { .. })
                ));
            }
            let fb = |_o: u64, _l: u64, w: &mut dyn std::io::Write| -> Result<(), P2pShardError> {
                w.write_all(&expected_rogue)?;
                Ok(())
            };
            let a = dl.download_file_with_fallback(
                MODEL_SUBDIR,
                SHARD_2_NAME,
                Some(expected_rogue.len() as u64),
                &out_tamper_c,
                fb,
            )?;
            let mut range_out = Vec::new();
            let b = dl.download_range_with_fallback(
                MODEL_SUBDIR,
                SHARD_2_NAME,
                0,
                expected_rogue.len() as u64,
                &mut range_out,
                fb,
            )?;
            Ok((a, b, range_out))
        })
        .await??;
    rogue_task.abort();
    assert_eq!(
        (st_tamper.bytes_from_peers, st_tamper.fallback_ranges),
        (0, 1)
    );
    assert_eq!(
        (st_missing.bytes_from_peers, st_missing.fallback_ranges),
        (0, 1)
    );
    assert_eq!(std::fs::read(&out_tamper)?, rogue_payload);
    assert_eq!(range_buf, rogue_payload);
    Ok(())
}

async fn assert_shard_security_and_inventory(http: &reqwest::Client, base: &str) -> TestResult {
    let unauth = http
        .get(format!("{base}{SHARD_INVENTORY_PATH}?model={MODEL_SUBDIR}"))
        .send()
        .await?;
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    let over_win = P2P_SHARD_MAX_WINDOW_BYTES + 1;
    for bad in [
        format!("{SHARD_INVENTORY_PATH}?model=../etc"),
        format!("{SHARD_RANGE_PATH}?model=../etc/passwd&file={SHARD_1_NAME}&start=0&end=8"),
        format!("{SHARD_RANGE_PATH}?model={MODEL_SUBDIR}&file=../etc/passwd&start=0&end=8"),
        format!("{SHARD_RANGE_PATH}?model={MODEL_SUBDIR}&file=agent.toml&start=0&end=8"),
        format!(
            "{SHARD_RANGE_PATH}?model={MODEL_SUBDIR}&file={SHARD_1_NAME}&start=0&end={over_win}"
        ),
        format!(
            "{SHARD_RANGE_PATH}?model={MODEL_SUBDIR}&file={SHARD_1_NAME}&start=0&end=64&window={over_win}"
        ),
        format!("{SHARD_RANGE_PATH}?model={MODEL_SUBDIR}&file={SHARD_1_NAME}&start=64&end=64"),
    ] {
        let resp = http
            .get(format!("{base}{bad}"))
            .bearer_auth(SHARD_API_KEY)
            .send()
            .await?;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "case: {bad}");
    }
    #[cfg(unix)]
    {
        let sym = http
            .get(format!(
                "{base}{SHARD_RANGE_PATH}?model={MODEL_SUBDIR}&file=escape.safetensors&start=0&end=8"
            ))
            .bearer_auth(SHARD_API_KEY)
            .send()
            .await?;
        assert_eq!(sym.status(), StatusCode::FORBIDDEN);
    }
    let inv: ShardInventoryResponse = http
        .get(format!("{base}{SHARD_INVENTORY_PATH}?model={MODEL_SUBDIR}"))
        .bearer_auth(SHARD_API_KEY)
        .send()
        .await?
        .json()
        .await?;
    assert!(inv.serving_enabled && inv.files.len() == 2);
    Ok(())
}
