//! Web Worker `BenchKvCache` handler combining real browser `WgpuDevice` + `OpfsByteSource` (`Track L197.B-2`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::Instant;
use flm_engine::eval::kv_cache_bench::{
    KvCacheBenchConfig, build_sample_cartridge_bundle, run_kv_cache_benchmark_async,
};
use flm_model::modules::sparse_kv::{FlmKvCartridge, KvColdPageStore};
use flm_safetensors::ByteSource;
use gpu_compute::{
    ComputeDevice,
    wgpu::{WgpuDevice, WgpuDeviceOptions},
};

use super::{WorkerHost, worker_control::current_wasm_linear_memory_bytes};
use crate::{
    OpfsByteSource,
    error::{Result, WebError},
    protocol::WorkerResponse,
};

const OPFS_CARTRIDGE_PATH: &str = "l197_bench/cartridge.flmikv1";
const OPFS_COLD_SLOT_PATH: &str = "l197_bench/cold_slot.kvp";
const MICROS_PER_SEC_F64: f64 = 1_000_000.0;

impl WorkerHost {
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "OPFS JsFuture is !Send on single-threaded wasm32"
        )
    )]
    async fn run_opfs_cartridge_and_cold_probe(&self) -> Result<(f64, u64)> {
        let bundle = build_sample_cartridge_bundle()
            .map_err(|err| WebError::Engine(format!("build_sample_cartridge_bundle: {err}")))?;
        self.opfs_multiplexer
            .write_all_bytes_ephemeral(OPFS_CARTRIDGE_PATH, &bundle.cartridge_bytes)
            .await?;
        self.opfs_multiplexer
            .write_all_bytes_ephemeral(OPFS_COLD_SLOT_PATH, &bundle.cold_slot_bytes)
            .await?;

        let probe_res: Result<(f64, u64)> = async {
            let cartridge_src = OpfsByteSource::open_with_multiplexer(
                OPFS_CARTRIDGE_PATH,
                Arc::clone(&self.opfs_multiplexer),
            )
            .await?;
            let cold_src = OpfsByteSource::open_with_multiplexer(
                OPFS_COLD_SLOT_PATH,
                Arc::clone(&self.opfs_multiplexer),
            )
            .await?;

            let opfs_cartridge_bytes = cartridge_src.len();
            let decoded_cartridge = FlmKvCartridge::from_byte_source(&cartridge_src)
                .map_err(|err| WebError::Opfs(format!("OPFS FLMIKV1 decode failed: {err}")))?;
            let reencoded = decoded_cartridge
                .to_aligned_bytes()
                .map_err(|err| WebError::Opfs(format!("OPFS FLMIKV1 re-encode failed: {err}")))?;
            if reencoded != bundle.cartridge_bytes {
                return Err(WebError::Opfs(
                    "OPFS FLMIKV1 cartridge round-trip was not bit-exact".to_owned(),
                ));
            }

            let cold_len = usize::try_from(cold_src.len())
                .map_err(|err| WebError::Opfs(format!("OPFS cold slot length overflow: {err}")))?;
            let mut cold_raw = vec![0_u8; cold_len];
            let t0 = Instant::now();
            cold_src
                .read_exact_at(0, &mut cold_raw)
                .map_err(|err| WebError::Opfs(format!("OPFS cold slot read failed: {err}")))?;
            let decoded_page = KvColdPageStore::decode_slot(&cold_raw, None)
                .map_err(|err| WebError::Opfs(format!("OPFS cold slot decode failed: {err}")))?;
            let (_, re_checksum) = KvColdPageStore::encode_slot(&decoded_page)
                .map_err(|err| WebError::Opfs(format!("OPFS cold slot re-encode failed: {err}")))?;
            let opfs_cold_read_us = t0.elapsed().as_secs_f64() * MICROS_PER_SEC_F64;
            if re_checksum != bundle.cold_slot_checksum {
                return Err(WebError::Opfs(format!(
                    "OPFS cold slot checksum mismatch: got {re_checksum:#018x}, expected {:#018x}",
                    bundle.cold_slot_checksum
                )));
            }
            Ok((opfs_cold_read_us, opfs_cartridge_bytes))
        }
        .await;

        for rel in [OPFS_CARTRIDGE_PATH, OPFS_COLD_SLOT_PATH] {
            if let Err(err) = self.opfs_multiplexer.close_file(rel) {
                tracing::warn!(path = rel, error = %err, "Failed closing temporary OPFS bench handle");
            }
        }
        probe_res
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "OPFS JsFuture and worker callbacks are !Send on single-threaded wasm32"
        )
    )]
    pub(super) async fn handle_bench_kv_cache(
        &mut self,
        request_id: u64,
        seq_lens: Vec<usize>,
        reps: usize,
        warmup: usize,
        on_response: &mut impl FnMut(WorkerResponse),
    ) -> Result<()> {
        let exec: Result<WorkerResponse> = async {
            let device = if let Some(existing) =
                self.device.as_ref().filter(|dev| !dev.is_lost()).cloned()
            {
                existing
            } else {
                let created = WgpuDevice::new_async(WgpuDeviceOptions::default())
                    .await
                    .map_err(|err| {
                        WebError::Capability(format!("WebGPU initialization failed: {err}"))
                    })?;
                let shared = Arc::new(created);
                self.device = Some(Arc::clone(&shared));
                shared
            };
            let (opfs_cold_read_us, opfs_cartridge_bytes) =
                self.run_opfs_cartridge_and_cold_probe().await?;
            let device_dyn: Arc<dyn ComputeDevice> = device;
            let cfg = KvCacheBenchConfig {
                seq_lens,
                reps,
                warmup,
                cold_dir: None,
            };
            let report = run_kv_cache_benchmark_async(&device_dyn, &cfg)
                .await
                .map_err(|err| WebError::Engine(format!("run_kv_cache_benchmark failed: {err}")))?;
            Ok(WorkerResponse::KvCacheBenchReport {
                request_id,
                report,
                wasm_heap_bytes: current_wasm_linear_memory_bytes(),
                opfs_cold_read_us,
                opfs_cartridge_bytes,
            })
        }
        .await;

        match exec {
            Ok(resp) => {
                on_response(resp);
                Ok(())
            }
            Err(err) => {
                on_response(WorkerResponse::Error {
                    request_id,
                    error: err.to_string(),
                });
                Err(err)
            }
        }
    }
}
