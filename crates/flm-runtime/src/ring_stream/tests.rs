//! Unit tests covering every `FLMR` v1 binary frame kind, truncation/corruption/bounds guards,
//! `DirectReturnRegistry` capability isolation, and live `BinaryRingWsPool` + return streaming.

use std::{sync::Arc, time::Duration};

use flm_engine::device::{ActivationDType, RingHopSpec};
use futures::{SinkExt as _, StreamExt as _};
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message;

use super::{
    BinaryRingTelemetry, BinaryRingWsPool, DirectReturnRegistry, DirectReturnTarget,
    LAYER_RANGE_RETURN_PATH, LAYER_RANGE_STREAM_PATH, LocalDirectReturnListener,
    MAX_WIRE_DOWNSTREAM_HOPS, MAX_WIRE_PAYLOAD_BYTES, MAX_WIRE_SESSION_ID_BYTES,
    MAX_WIRE_URL_BYTES, RING_FRAME_MAGIC, RING_FRAME_VERSION, RingBinaryErrorFrame,
    RingBinaryForwardAckFrame, RingBinaryFrame, RingFrameControl, RingFrameKind,
    RingStageTelemetry, RingStreamError, STRATA_SHARD_STREAM_PATH, StrataBinaryForwardFrame,
    StrataBinaryResultFrame, WsPeerTarget,
    codec::{LayerRangeBinaryForwardFrame, LayerRangeBinaryResultFrame},
    http_to_ws_endpoint, parse_ws_endpoint, peek_return_envelope,
};

fn sample_hops() -> Vec<RingHopSpec> {
    vec![
        RingHopSpec {
            endpoint: "http://127.0.0.1:9101".to_owned(),
            start_layer: 2,
            end_layer: 4,
            dtype: ActivationDType::Bf16,
            bearer_token: Some("hop-secret-1".to_owned()),
        },
        RingHopSpec {
            endpoint: "http://127.0.0.1:9102".to_owned(),
            start_layer: 4,
            end_layer: 6,
            dtype: ActivationDType::Q8_0,
            bearer_token: None,
        },
    ]
}

#[test]
fn roundtrip_all_seven_flmr_frame_kinds() {
    for dtype in [
        ActivationDType::F32,
        ActivationDType::Bf16,
        ActivationDType::F16,
        ActivationDType::Q8_0,
    ] {
        let vals: Vec<f32> = (0_i16..64).map(|i| (f32::from(i) - 16.0) * 0.125).collect();
        let mut payload = Vec::new();
        dtype.encode(&vals, &mut payload);

        let fwd = LayerRangeBinaryForwardFrame {
            request_id: 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10,
            ring_depth: 7,
            dtype,
            origin_start_layer: 0,
            start_layer: 1,
            end_layer: 2,
            seq_pos: 128,
            batch_tokens: 2,
            hidden_size: 32,
            session_id: Some("sess-alpha-01".to_owned()),
            tokens: Some(vec![101, 202]),
            downstream_hops: sample_hops(),
            direct_return: Some(DirectReturnTarget {
                return_ws_url: "ws://127.0.0.1:8080/v1/flm/layer-range/return".to_owned(),
                bearer_token: Some("ret-bearer".to_owned()),
                return_ticket: 0xfeed_face_cafe_babe_1122_3344_5566_7788,
            }),
            control: RingFrameControl::default(),
            stage_telemetry: RingStageTelemetry::default(),
            payload: payload.clone(),
        };
        let encoded = fwd
            .encode()
            .unwrap_or_else(|e| panic!("encode failed: {e}"));
        let view = LayerRangeBinaryForwardFrame::decode_view(&encoded)
            .unwrap_or_else(|e| panic!("decode_view failed: {e}"));
        assert_eq!(view.payload, payload.as_slice());
        assert_eq!(view.into_owned(), fwd);
        assert_eq!(
            RingBinaryFrame::decode(&encoded).unwrap_or_else(|e| panic!("union decode: {e}")),
            RingBinaryFrame::LayerRangeForward(fwd)
        );

        let res = LayerRangeBinaryResultFrame {
            request_id: 0x9988_7766_5544_3322_1100_ffee_ddcc_bbaa,
            return_ticket: 0x1234_5678_9abc_def0_1357_9bdf_2468_ace0,
            dtype,
            start_layer: 0,
            end_layer: 20,
            batch_tokens: 2,
            hidden_size: 32,
            device: 19,
            payload,
        };
        let res_bytes = res.encode().unwrap_or_else(|e| panic!("res encode: {e}"));
        let (kind, rid, ticket) =
            peek_return_envelope(&res_bytes).unwrap_or_else(|e| panic!("peek: {e}"));
        assert_eq!(kind, RingFrameKind::LayerRangeResult);
        assert_eq!(rid, res.request_id);
        assert_eq!(ticket, res.return_ticket);
        assert_eq!(
            LayerRangeBinaryResultFrame::decode(&res_bytes)
                .unwrap_or_else(|e| panic!("res decode: {e}")),
            res
        );
        assert_eq!(
            RingBinaryFrame::decode(&res_bytes).unwrap_or_else(|e| panic!("union res: {e}")),
            RingBinaryFrame::LayerRangeResult(res)
        );
    }

    let ack = RingBinaryForwardAckFrame {
        request_id: 42,
        ring_depth: 19,
    };
    let lr_ack = ack.encode_layer_range();
    assert_eq!(
        RingBinaryForwardAckFrame::decode(&lr_ack).unwrap_or_else(|e| panic!("{e}")),
        (RingFrameKind::LayerRangeForwardAck, ack)
    );
    assert_eq!(
        RingBinaryFrame::decode(&lr_ack).unwrap_or_else(|e| panic!("{e}")),
        RingBinaryFrame::LayerRangeForwardAck(ack)
    );
    let st_ack = ack.encode_strata();
    assert_eq!(
        RingBinaryForwardAckFrame::decode(&st_ack).unwrap_or_else(|e| panic!("{e}")),
        (RingFrameKind::StrataForwardAck, ack)
    );
    assert_eq!(
        RingBinaryFrame::decode(&st_ack).unwrap_or_else(|e| panic!("{e}")),
        RingBinaryFrame::StrataForwardAck(ack)
    );

    let st_fwd = StrataBinaryForwardFrame {
        request_id: 0xabcd_0001,
        ring_depth: 3,
        dtype: ActivationDType::Q8_0,
        origin_start_layer: 0,
        start_layer: 3,
        end_layer: 4,
        session_id: None,
        downstream_hops: sample_hops(),
        direct_return: Some(DirectReturnTarget {
            return_ws_url: "wss://192.168.1.10:8443/v1/flm/layer-range/return".to_owned(),
            bearer_token: None,
            return_ticket: 777,
        }),
        payload: b"STSB-mock-payload-bytes".to_vec(),
    };
    let st_fwd_bytes = st_fwd.encode().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        StrataBinaryForwardFrame::decode(&st_fwd_bytes).unwrap_or_else(|e| panic!("{e}")),
        st_fwd
    );
    assert_eq!(
        RingBinaryFrame::decode(&st_fwd_bytes).unwrap_or_else(|e| panic!("{e}")),
        RingBinaryFrame::StrataForward(st_fwd)
    );

    let st_res = StrataBinaryResultFrame {
        request_id: 0xabcd_0001,
        return_ticket: 777,
        dtype: ActivationDType::Q8_0,
        start_layer: 0,
        end_layer: 20,
        batch_tokens: 5,
        seq_pos: 12,
        payload: b"STSB-result-payload".to_vec(),
    };
    let st_res_bytes = st_res.encode().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        StrataBinaryResultFrame::decode(&st_res_bytes).unwrap_or_else(|e| panic!("{e}")),
        st_res
    );
    assert_eq!(
        RingBinaryFrame::decode(&st_res_bytes).unwrap_or_else(|e| panic!("{e}")),
        RingBinaryFrame::StrataResult(st_res)
    );

    let err_frame = RingBinaryErrorFrame {
        request_id: 0xdead_beef,
        return_ticket: 0x55aa,
        status_code: 403,
        message: "ring hop forbidden".to_owned(),
    };
    let err_bytes = err_frame.encode();
    assert_eq!(
        RingBinaryErrorFrame::decode(&err_bytes).unwrap_or_else(|e| panic!("{e}")),
        err_frame
    );
    assert_eq!(
        RingBinaryFrame::decode(&err_bytes).unwrap_or_else(|e| panic!("{e}")),
        RingBinaryFrame::Error(err_frame)
    );
}

#[test]
fn rejects_truncated_corrupt_trailing_and_oversized_frames() {
    let mut payload = Vec::new();
    ActivationDType::F32.encode(&[1.0_f32, -2.0, 3.5, 4.25], &mut payload);
    let valid = LayerRangeBinaryForwardFrame {
        request_id: 11,
        ring_depth: 0,
        dtype: ActivationDType::F32,
        origin_start_layer: 0,
        start_layer: 0,
        end_layer: 1,
        seq_pos: 0,
        batch_tokens: 1,
        hidden_size: 4,
        session_id: Some("s1".to_owned()),
        tokens: Some(vec![9]),
        downstream_hops: sample_hops(),
        direct_return: Some(DirectReturnTarget {
            return_ws_url: "ws://127.0.0.1:9000/v1/flm/layer-range/return".to_owned(),
            bearer_token: Some("tok".to_owned()),
            return_ticket: 99,
        }),
        control: RingFrameControl::default(),
        stage_telemetry: RingStageTelemetry::default(),
        payload,
    }
    .encode()
    .unwrap_or_else(|e| panic!("{e}"));

    // Every strict prefix of every frame kind must fail cleanly without panicking.
    for cut in 0..valid.len() {
        let prefix = valid.get(..cut).unwrap_or(&[]);
        assert!(
            matches!(
                RingBinaryFrame::decode(prefix),
                Err(RingStreamError::Codec(_))
            ),
            "truncated prefix of len {cut} must fail"
        );
    }

    // Trailing byte rejected.
    let mut with_trailing = valid.clone();
    with_trailing.push(0);
    assert!(matches!(
        RingBinaryFrame::decode(&with_trailing),
        Err(RingStreamError::Codec(_))
    ));

    // Bad magic, bad version, bad kind, bad dtype, unknown flag bits.
    for (offset, bad_byte) in [
        (0usize, b'X'),
        (4, 99),
        (5, 0),
        (5, 8),
        (24, 99),
        (25, 0x80),
    ] {
        let mut mutated = valid.clone();
        if let Some(slot) = mutated.get_mut(offset) {
            *slot = bad_byte;
        }
        assert!(
            matches!(
                RingBinaryFrame::decode(&mutated),
                Err(RingStreamError::Codec(_))
            ),
            "corrupt byte {bad_byte:#x} at offset {offset} must fail"
        );
    }

    // Forward frames must never be accepted on the direct-return channel.
    assert!(matches!(
        peek_return_envelope(&valid),
        Err(RingStreamError::Codec(_))
    ));

    // Oversized hop count, session_id, URL, and declared payload length rejected.
    let too_many_hops = LayerRangeBinaryForwardFrame {
        request_id: 1,
        ring_depth: 0,
        dtype: ActivationDType::F32,
        origin_start_layer: 0,
        start_layer: 0,
        end_layer: 1,
        seq_pos: 0,
        batch_tokens: 1,
        hidden_size: 1,
        session_id: None,
        tokens: None,
        downstream_hops: vec![
            RingHopSpec {
                endpoint: "http://127.0.0.1:9000".to_owned(),
                start_layer: 1,
                end_layer: 2,
                dtype: ActivationDType::F32,
                bearer_token: None,
            };
            MAX_WIRE_DOWNSTREAM_HOPS + 1
        ],
        direct_return: None,
        control: RingFrameControl::default(),
        stage_telemetry: RingStageTelemetry::default(),
        payload: vec![0; 4],
    };
    assert!(matches!(
        too_many_hops.encode(),
        Err(RingStreamError::Codec(_))
    ));

    let huge_sid = LayerRangeBinaryForwardFrame {
        session_id: Some("a".repeat(MAX_WIRE_SESSION_ID_BYTES + 1)),
        downstream_hops: Vec::new(),
        ..too_many_hops
    };
    assert!(matches!(huge_sid.encode(), Err(RingStreamError::Codec(_))));

    let huge_url = StrataBinaryForwardFrame {
        request_id: 1,
        ring_depth: 0,
        dtype: ActivationDType::F32,
        origin_start_layer: 0,
        start_layer: 0,
        end_layer: 1,
        session_id: None,
        downstream_hops: Vec::new(),
        direct_return: Some(DirectReturnTarget {
            return_ws_url: format!("ws://127.0.0.1/{}", "x".repeat(MAX_WIRE_URL_BYTES)),
            bearer_token: None,
            return_ticket: 1,
        }),
        payload: vec![1, 2, 3],
    };
    assert!(matches!(huge_url.encode(), Err(RingStreamError::Codec(_))));

    // Crafted StrataResult declaring payload_len = MAX_WIRE_PAYLOAD_BYTES + 1.
    let mut oversized_hdr = Vec::new();
    oversized_hdr.extend_from_slice(&RING_FRAME_MAGIC);
    oversized_hdr.push(RING_FRAME_VERSION);
    oversized_hdr.push(RingFrameKind::StrataResult.as_tag());
    oversized_hdr.extend_from_slice(&1_u128.to_le_bytes());
    oversized_hdr.extend_from_slice(&1_u128.to_le_bytes());
    oversized_hdr.push(3); // F32
    oversized_hdr.extend_from_slice(&0_u32.to_le_bytes());
    oversized_hdr.extend_from_slice(&1_u32.to_le_bytes());
    oversized_hdr.extend_from_slice(&1_u32.to_le_bytes());
    oversized_hdr.extend_from_slice(&0_u32.to_le_bytes());
    let too_big = u32::try_from(MAX_WIRE_PAYLOAD_BYTES + 1)
        .unwrap_or_else(|e| panic!("test payload cap fits u32: {e}"));
    oversized_hdr.extend_from_slice(&too_big.to_le_bytes());
    assert!(matches!(
        StrataBinaryResultFrame::decode(&oversized_hdr),
        Err(RingStreamError::Codec(_))
    ));
}

#[test]
fn ws_url_parsing_and_telemetry_counters() {
    let ws = http_to_ws_endpoint(
        "http://127.0.0.1:8080/v1/flm/layer-range/forward",
        LAYER_RANGE_STREAM_PATH,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(ws, "ws://127.0.0.1:8080/v1/flm/layer-range/stream");
    let wss = http_to_ws_endpoint("https://[::1]:9443", STRATA_SHARD_STREAM_PATH)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(wss, "wss://[::1]:9443/v1/flm/strata-shard/stream");
    let parsed = parse_ws_endpoint(&wss).unwrap_or_else(|e| panic!("{e}"));
    assert!(parsed.tls);
    assert!(parsed.is_loopback());
    assert_eq!(parsed.port, 9443);
    assert_eq!(parsed.http_origin_url, "https://[::1]:9443");

    for bad in [
        "",
        "http://127.0.0.1:8080",
        "ws://user@127.0.0.1:8080/x",
        "ws://127.0.0.1:0/x",
        "ws://127.0.0.1:8080/v1/flm/layer-range/return?evil=1",
    ] {
        assert!(
            matches!(
                parse_ws_endpoint(bad),
                Err(RingStreamError::InvalidUrl { .. })
            ),
            "expected invalid URL rejection for {bad:?}"
        );
    }

    let tel = BinaryRingTelemetry::new();
    tel.add_ws_forward_frames(3);
    tel.record_direct_return();
    tel.record_ws_chained_result();
    tel.record_http_fallback();
    let snap = tel.snapshot();
    assert_eq!(snap.ws_forward_frames, 3);
    assert_eq!(snap.direct_return_frames, 1);
    assert_eq!(snap.ws_chained_result_frames, 1);
    assert_eq!(snap.http_fallback_requests, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn direct_return_listener_and_multiplexed_pool_e2e() {
    let reg = Arc::new(DirectReturnRegistry::new(2));
    {
        let _drop_guard = reg.register(999).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(reg.pending_len(), 1);
    }
    assert_eq!(
        reg.pending_len(),
        0,
        "RAII drop guard must remove pending entry"
    );

    let listener = LocalDirectReturnListener::bind_loopback().unwrap_or_else(|e| panic!("{e}"));
    assert!(listener.return_ws_url().ends_with(LAYER_RANGE_RETURN_PATH));
    let (target, mut guard) = listener
        .endpoint()
        .issue_target(5001)
        .unwrap_or_else(|e| panic!("{e}"));

    let pool = BinaryRingWsPool::new();
    // Forged ticket must be rejected WITHOUT evicting the legitimate pending request!
    let forged = LayerRangeBinaryResultFrame {
        request_id: 5001,
        return_ticket: target.return_ticket ^ 1,
        dtype: ActivationDType::F32,
        start_layer: 0,
        end_layer: 4,
        batch_tokens: 1,
        hidden_size: 1,
        device: 3,
        payload: 1.5_f32.to_le_bytes().to_vec(),
    }
    .encode()
    .unwrap_or_else(|e| panic!("{e}"));
    let ret_peer = WsPeerTarget::new(&target.return_ws_url, target.bearer_token.as_deref());
    let rej = pool
        .request_multiplexed(&ret_peer, 5001, forged, Duration::from_secs(5))
        .await;
    assert!(matches!(
        rej,
        Err(RingStreamError::PeerError {
            status_code: 403,
            ..
        })
    ));
    assert_eq!(listener.registry().rejected_tickets(), 1);
    assert_eq!(listener.registry().pending_len(), 1);

    // Valid ticket delivers immediately!
    let legit = LayerRangeBinaryResultFrame {
        request_id: 5001,
        return_ticket: target.return_ticket,
        dtype: ActivationDType::F32,
        start_layer: 0,
        end_layer: 4,
        batch_tokens: 1,
        hidden_size: 1,
        device: 3,
        payload: 2.5_f32.to_le_bytes().to_vec(),
    }
    .encode()
    .unwrap_or_else(|e| panic!("{e}"));
    pool.send_one_way(&ret_peer, legit.clone())
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    let delivered = guard.recv().await.unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(delivered, legit);
    assert_eq!(listener.registry().delivered_frames(), 1);

    // Multiplexed out-of-order responses on a single persistent TCP socket.
    let echo_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    let echo_addr = echo_listener.local_addr().unwrap_or_else(|e| panic!("{e}"));
    tokio::spawn(async move {
        let Ok((tcp, _)) = echo_listener.accept().await else {
            return;
        };
        let Ok(mut ws) = tokio_tungstenite::accept_async(tcp).await else {
            return;
        };
        let mut received = Vec::with_capacity(2);
        while received.len() < 2 {
            let Some(Ok(Message::Binary(bin))) = ws.next().await else {
                return;
            };
            if super::is_keepalive_frame(&bin) {
                continue;
            }
            let Ok(frame) = LayerRangeBinaryForwardFrame::decode(&bin) else {
                return;
            };
            received.push(frame);
        }
        // Reply in REVERSE order (`f2` before `f1`) to verify request_id multiplexing!
        received.reverse();
        for f in received {
            let reply = LayerRangeBinaryResultFrame {
                request_id: f.request_id,
                return_ticket: 0,
                dtype: f.dtype,
                start_layer: f.start_layer,
                end_layer: f.end_layer,
                batch_tokens: f.batch_tokens,
                hidden_size: f.hidden_size,
                device: 0,
                payload: f.payload,
            };
            match reply.encode() {
                Ok(bytes) => {
                    if let Err(err) = ws.send(Message::Binary(bytes.into())).await {
                        tracing::debug!(error = %err, "echo send failed");
                    }
                }
                Err(err) => tracing::debug!(error = %err, "echo encode failed"),
            }
        }
    });

    let pool_arc = Arc::new(pool);
    let echo_url = format!("ws://{echo_addr}{LAYER_RANGE_STREAM_PATH}");
    let make_fwd = |id: u128, val: f32| {
        LayerRangeBinaryForwardFrame {
            request_id: id,
            ring_depth: 0,
            dtype: ActivationDType::F32,
            origin_start_layer: 0,
            start_layer: 0,
            end_layer: 1,
            seq_pos: 0,
            batch_tokens: 1,
            hidden_size: 1,
            session_id: None,
            tokens: None,
            downstream_hops: Vec::new(),
            direct_return: None,
            control: RingFrameControl::default(),
            stage_telemetry: RingStageTelemetry::default(),
            payload: val.to_le_bytes().to_vec(),
        }
        .encode()
        .unwrap_or_else(|e| panic!("{e}"))
    };
    let (p1, p2) = (Arc::clone(&pool_arc), Arc::clone(&pool_arc));
    let (u1, u2) = (echo_url.clone(), echo_url);
    let (r1, r2) = tokio::join!(
        async move {
            p1.request_multiplexed(
                &WsPeerTarget::new(&u1, None),
                100,
                make_fwd(100, 11.0),
                Duration::from_secs(5),
            )
            .await
        },
        async move {
            p2.request_multiplexed(
                &WsPeerTarget::new(&u2, None),
                200,
                make_fwd(200, 22.0),
                Duration::from_secs(5),
            )
            .await
        }
    );
    let d1 = LayerRangeBinaryResultFrame::decode(&r1.unwrap_or_else(|e| panic!("{e}")))
        .unwrap_or_else(|e| panic!("{e}"));
    let d2 = LayerRangeBinaryResultFrame::decode(&r2.unwrap_or_else(|e| panic!("{e}")))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(d1.request_id, 100);
    assert_eq!(d1.payload, 11.0_f32.to_le_bytes());
    assert_eq!(d2.request_id, 200);
    assert_eq!(d2.payload, 22.0_f32.to_le_bytes());
}

#[test]
fn keepalive_controls_telemetry_gpu_wake_and_p2p_guards_round_trip() {
    let ka = super::encode_keepalive_frame();
    assert_eq!(ka.len(), super::RING_FRAME_HEADER_BYTES);
    assert!(super::is_keepalive_frame(&ka));
    assert_eq!(
        RingBinaryFrame::decode(&ka).unwrap_or_else(|e| panic!("{e}")),
        RingBinaryFrame::KeepAlive
    );

    let t0 = std::time::Instant::now();
    assert!(super::next_keepalive_deadline(None, t0, t0, 8).is_none());
    assert!(super::next_keepalive_deadline(Some(t0), t0, t0, 0).is_none());
    assert_eq!(
        super::next_keepalive_deadline(Some(t0), t0, t0, 8),
        Some(t0 + Duration::from_millis(8))
    );
    let idle = t0 + Duration::from_millis(super::ACTIVE_KEEPALIVE_WINDOW_MS + 1);
    assert!(super::next_keepalive_deadline(Some(t0), t0, idle, 8).is_none());

    let wake = super::RingBinaryGpuWakeFrame {
        seq_pos: 42,
        budget_ms: 12,
    };
    let wake_bytes = wake.encode();
    assert_eq!(wake_bytes.len(), 12);
    assert_eq!(
        super::RingBinaryGpuWakeFrame::decode(&wake_bytes).unwrap_or_else(|e| panic!("{e}")),
        wake
    );

    let ctrl = RingFrameControl {
        spec_verify: true,
        reset_before: true,
        rollback_to_pos: Some(17),
        save_slot: Some(2),
        load_slot: Some(1),
        drop_slots: [Some(3), Some(super::DROP_ALL_CHECKPOINT_SLOTS)],
    };
    let stage_tel = RingStageTelemetry::default()
        .accumulate_hop(1.5, 3.25, 1.2, 2.4, 9.0)
        .accumulate_hop(2.0, 7.5, 1.1, 2.1, 8.5);
    let fwd = LayerRangeBinaryForwardFrame {
        request_id: 77,
        ring_depth: 1,
        dtype: ActivationDType::Bf16,
        origin_start_layer: 0,
        start_layer: 2,
        end_layer: 4,
        seq_pos: 17,
        batch_tokens: 1,
        hidden_size: 2,
        session_id: Some("ctrl-sess".to_owned()),
        tokens: None,
        downstream_hops: Vec::new(),
        direct_return: None,
        control: ctrl,
        stage_telemetry: stage_tel,
        payload: vec![0_u8; 4],
    };
    let encoded = fwd.encode().unwrap_or_else(|e| panic!("{e}"));
    let view =
        LayerRangeBinaryForwardFrame::decode_view(&encoded).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(view.control, ctrl);
    assert_eq!(view.stage_telemetry, stage_tel);
    let owned = view.into_owned();
    assert_eq!(owned, fwd);
    assert_eq!(owned.control, ctrl);
    assert_eq!(owned.stage_telemetry, stage_tel);
    assert_eq!(owned.encode().unwrap_or_else(|e| panic!("{e}")), encoded);

    // Slot 0 (pinned system prefix) and MAX_CHECKPOINT_SLOT_ID (65_534) roundtrip cleanly.
    let mut slot_zero_ctrl = RingFrameControl {
        save_slot: Some(0),
        load_slot: Some(super::MAX_CHECKPOINT_SLOT_ID),
        ..RingFrameControl::default()
    };
    slot_zero_ctrl.push_drop_slot(0);
    slot_zero_ctrl.push_drop_slot(super::MAX_CHECKPOINT_SLOT_ID);
    assert!(!slot_zero_ctrl.is_empty());
    assert!(slot_zero_ctrl.has_checkpoint_or_state_op());
    let sz_bytes = fwd
        .encode_with_meta(slot_zero_ctrl, RingStageTelemetry::default())
        .unwrap_or_else(|e| panic!("{e}"));
    let sz_owned =
        LayerRangeBinaryForwardFrame::decode(&sz_bytes).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(sz_owned.control, slot_zero_ctrl);
    assert_eq!(sz_owned.control.save_slot, Some(0));
    assert_eq!(
        sz_owned.control.load_slot,
        Some(super::MAX_CHECKPOINT_SLOT_ID)
    );
    assert_eq!(
        sz_owned.control.drop_slots,
        [Some(0), Some(super::MAX_CHECKPOINT_SLOT_ID)]
    );
    assert!(
        !RingFrameControl {
            spec_verify: true,
            ..RingFrameControl::default()
        }
        .has_checkpoint_or_state_op()
    );

    let bad_ctrl = RingFrameControl {
        save_slot: Some(super::DROP_ALL_CHECKPOINT_SLOTS),
        ..RingFrameControl::default()
    };
    assert!(matches!(
        fwd.encode_with_meta(bad_ctrl, stage_tel),
        Err(RingStreamError::Codec(_))
    ));

    let res = LayerRangeBinaryResultFrame {
        request_id: 77,
        return_ticket: 99,
        dtype: ActivationDType::Bf16,
        start_layer: 0,
        end_layer: 4,
        batch_tokens: 1,
        hidden_size: 2,
        device: 0,
        payload: vec![0_u8; 4],
    };
    let res_bytes = res
        .encode_with_telemetry(stage_tel)
        .unwrap_or_else(|e| panic!("{e}"));
    let (dec_res, dec_tel) = LayerRangeBinaryResultFrame::decode_with_telemetry(&res_bytes)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(dec_res, res);
    assert_eq!(dec_tel, stage_tel);
}

#[test]
fn p2p_shard_host_and_cleartext_bearer_guards() {
    assert!(crate::p2p_shard::is_private_or_lan_host("127.0.0.1"));
    assert!(crate::p2p_shard::is_private_or_lan_host("localhost"));
    assert!(crate::p2p_shard::is_private_or_lan_host("[::1]"));
    assert!(crate::p2p_shard::is_private_or_lan_host(
        "[::ffff:127.0.0.1]"
    ));
    assert!(crate::p2p_shard::is_private_or_lan_host(
        "[::ffff:192.168.1.50]"
    ));
    assert!(crate::p2p_shard::is_private_or_lan_host("192.168.1.42"));
    assert!(crate::p2p_shard::is_private_or_lan_host("10.0.0.7"));
    assert!(crate::p2p_shard::is_private_or_lan_host("[fd12::1]"));
    assert!(!crate::p2p_shard::is_private_or_lan_host("169.254.169.254"));
    assert!(!crate::p2p_shard::is_private_or_lan_host("169.254.1.2"));
    assert!(!crate::p2p_shard::is_private_or_lan_host("[fe80::1]"));
    assert!(!crate::p2p_shard::is_private_or_lan_host(
        "[::ffff:169.254.169.254]"
    ));
    assert!(!crate::p2p_shard::is_private_or_lan_host(
        "[::ffff:1.2.3.4]"
    ));
    assert!(!crate::p2p_shard::is_private_or_lan_host(
        "[::ffff:100.64.0.1]"
    ));
    assert!(!crate::p2p_shard::is_private_or_lan_host("8.8.8.8"));
    assert!(!crate::p2p_shard::is_private_or_lan_host("100.64.1.9"));
    assert!(!crate::p2p_shard::is_private_or_lan_host(
        "relay.example.com"
    ));

    let dl = crate::p2p_shard::P2pShardDownloader::new(Vec::new())
        .unwrap_or_else(|e| panic!("downloader init failed: {e}"));
    let tok = Some("cluster-secret".to_owned());
    for bad_peer in [
        crate::p2p_shard::P2pPeerEndpoint::new("http://192.168.1.50:8080", tok.clone()),
        crate::p2p_shard::P2pPeerEndpoint::new("http://169.254.169.254:8080", None),
        crate::p2p_shard::P2pPeerEndpoint::new("http://169.254.169.254:8080", tok.clone()),
        crate::p2p_shard::P2pPeerEndpoint::new("http://[::ffff:169.254.169.254]:8080", None),
        crate::p2p_shard::P2pPeerEndpoint::new("http://[fe80::1]:8080", None),
        crate::p2p_shard::P2pPeerEndpoint::new("https://169.254.169.254:8443", tok.clone()),
    ] {
        assert!(
            matches!(
                dl.validate_peer_endpoint(&bad_peer),
                Err(crate::p2p_shard::P2pShardError::InvalidPeerUrl { .. })
            ),
            "expected InvalidPeerUrl for {:?}",
            bad_peer.base_url
        );
    }
    let dl_wan = crate::p2p_shard::P2pShardDownloader::new(Vec::new())
        .unwrap_or_else(|e| panic!("downloader init failed: {e}"))
        .with_allow_non_lan_peers(true);
    assert!(matches!(
        dl_wan.validate_peer_endpoint(&crate::p2p_shard::P2pPeerEndpoint::new(
            "http://192.168.1.50:8080",
            tok.clone(),
        )),
        Err(crate::p2p_shard::P2pShardError::InvalidPeerUrl { .. })
    ));
    for ok_peer in [
        crate::p2p_shard::P2pPeerEndpoint::new("https://192.168.1.50:8080", tok.clone()),
        crate::p2p_shard::P2pPeerEndpoint::new("http://192.168.1.50:8080", None),
        crate::p2p_shard::P2pPeerEndpoint::new("http://127.0.0.1:8080", tok.clone()),
        crate::p2p_shard::P2pPeerEndpoint::new("http://[::1]:8080", tok.clone()),
        crate::p2p_shard::P2pPeerEndpoint::new("http://localhost:8080", tok),
    ] {
        assert!(
            matches!(dl.validate_peer_endpoint(&ok_peer), Ok(())),
            "expected peer accepted for {:?}",
            ok_peer.base_url
        );
    }

    assert!(matches!(
        crate::p2p_shard::validate_relative_model_subdir("../escape"),
        Err(crate::p2p_shard::P2pShardError::InvalidPath { .. })
    ));
    assert!(matches!(
        crate::p2p_shard::validate_shard_filename("config.toml", true),
        Err(crate::p2p_shard::P2pShardError::InvalidPath { .. })
    ));
    assert!(matches!(
        crate::p2p_shard::validate_shard_filename("model-001.safetensors", false),
        Ok("model-001.safetensors")
    ));
}

#[test]
fn remote_layer_range_rejects_checkpoint_control_over_http_and_scopes_by_session() {
    use flm_engine::device::{LayerRange, LayerRangeExecutor, RemoteLayerRangeRequest};

    let dev = crate::remote_layer_range::RemoteLayerRangeDevice::new(
        "http://127.0.0.1:9",
        LayerRange {
            start: 0,
            end: 1,
            device: 0,
        },
        4,
        ActivationDType::F32,
        &crate::remote_layer_range::RemotePeerAuth::None,
    )
    .unwrap_or_else(|e| panic!("device init: {e}"))
    .with_ring_transport(flm_config::placement::RingTransportMode::Http);

    // Slot 0 accepted when staging remote checkpoints!
    dev.save_checkpoint_slot(Some("sess-a"), 0)
        .unwrap_or_else(|e| panic!("save slot 0 failed: {e}"));
    // Session B must NOT consume Session A's pending checkpoint control; clear A only after checking.
    dev.clear_pending_control(Some("sess-b"));
    let req_a = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: 1,
        seq_pos: 0,
        batch_tokens: 1,
        hidden_size: 4,
        hidden_state: vec![0.0_f32; 4],
        session_id: Some("sess-a".to_owned()),
        tokens: None,
        capture_speculative_snapshots: false,
    };
    let Err(err) = dev.forward_layer_range(&req_a) else {
        panic!("HTTP forward with pending checkpoint save must fail loudly");
    };
    assert!(
        err.to_string()
            .contains("in-band checkpoint control requires binary WebSocket ring transport"),
        "unexpected error: {err}"
    );
}
