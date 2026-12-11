// verification-level: V5
//! End-to-end `L191.C` parity, streaming `ByteSource`, adaptive mobile `LowRamStream` `D`/`U`
//! pinning, `trim_memory()` reclamation, and fail-loud validation tests for `flm_model::strata`.

use std::{
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_common::{
    Error, Result,
    memory_budget::{
        GIB_BYTES, MIB_BYTES, ResolvedStrataResidency, StrataDuChoice, StrataResidencyMode,
    },
    policy::{DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile},
};
use flm_model::strata::{
    StrataByteSources, StrataExpertFormat, StrataGpuPolicy, StrataLatentDenseFormat,
    SyntheticStrataOptions, build_synthetic_strata_byte_sources,
    session::{StrataEngine, StrataGenerateRequest, StrataLoadOptions, StrataSamplingParams},
    write_synthetic_strata_pack,
};
use flm_safetensors::{Advice, ByteSource};

/// Non-mapped `ByteSource` (`as_slice() == None`) emulating browser `OpfsByteSource` / `FilePreadSource`
/// while counting 64-bit `read_exact_at_u64` invocations and bytes streamed.
#[derive(Debug)]
struct CountingStreamByteSource {
    inner: Arc<dyn ByteSource>,
    reads: AtomicU64,
    bytes_read: AtomicU64,
}

impl CountingStreamByteSource {
    fn wrap(inner: Arc<dyn ByteSource>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            reads: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
        })
    }

    fn read_count(&self) -> u64 {
        self.reads.load(Ordering::Relaxed)
    }

    fn total_bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    fn as_dyn_source(self: &Arc<Self>) -> Arc<dyn ByteSource> {
        Arc::<Self>::clone(self)
    }
}

impl ByteSource for CountingStreamByteSource {
    fn len(&self) -> u64 {
        self.inner.len_u64()
    }

    fn as_slice(&self) -> Option<&[u8]> {
        None
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes_read
            .fetch_add(buf.len() as u64, Ordering::Relaxed);
        self.inner.read_exact_at_u64(offset, buf)
    }

    fn advise(&self, _range: Range<usize>, _advice: Advice) -> Result<()> {
        Ok(())
    }

    fn warm(&self, _range: Range<usize>) {}
}

fn desktop_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 128 * GIB_BYTES,
            available_budget_bytes: 96 * GIB_BYTES,
            device_local_budget_bytes: 4 * GIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    }
}

fn pixel_fold_12gb_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 12 * GIB_BYTES,
            available_budget_bytes: 6 * GIB_BYTES,
            device_local_budget_bytes: 6 * GIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    }
}

fn assert_bitwise_equal_logits(label: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{label}: logit length mismatch");
    for (idx, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            va.is_finite() && vb.is_finite(),
            "{label}: non-finite logit at {idx}: {va} vs {vb}"
        );
        assert_eq!(
            va.to_bits(),
            vb.to_bits(),
            "{label}: logit bit mismatch at vocab index {idx}: {va} ({:#010x}) != {vb} ({:#010x})",
            va.to_bits(),
            vb.to_bits()
        );
    }
}

#[test]
fn q3k_and_nvfp4_resident_lowram_and_streaming_bytesource_bit_exact_parity() {
    let prompt: [u32; 14] = [11, 22, 33, 44, 55, 66, 77, 11, 22, 88, 99, 101, 102, 103];
    let req = StrataGenerateRequest {
        max_new_tokens: 6,
        sampling: StrataSamplingParams::greedy(),
        starts_in_thinking: false,
        collect_stage_profile: true,
    };

    for (expert_format, nvfp4_ple, seed) in [
        (StrataExpertFormat::Q3kIq4Nl, false, 0x191C_0001_u64),
        (StrataExpertFormat::Nvfp4, true, 0x191C_0002_u64),
    ] {
        let synth_opts = SyntheticStrataOptions {
            expert_format,
            seed,
            nvfp4_ple,
        };
        let tmp = tempfile::tempdir().expect("tempdir");
        write_synthetic_strata_pack(tmp.path(), synth_opts).expect("write synthetic strata pack");

        // 1. Native `ResidentFast` (`mmap`).
        let eng_resident = StrataEngine::load(
            tmp.path(),
            StrataLoadOptions {
                residency_mode: StrataResidencyMode::ResidentFast,
                du_choice: StrataDuChoice::Q4,
                max_context_len: 256,
                memory_budget_bytes: None,
                device_profile: Some(desktop_profile()),
                gpu_device: None,
                gpu_policy: StrataGpuPolicy::Disabled,
            },
        )
        .expect("load ResidentFast");
        assert_eq!(
            eng_resident.fit_plan().residency,
            ResolvedStrataResidency::ResidentFast
        );

        // 2. Native `LowRamStream` unpinned (`pread` + `DontNeed` on skeleton, D/U, experts, PLE).
        let eng_lowram_unpinned = StrataEngine::load(
            tmp.path(),
            StrataLoadOptions {
                residency_mode: StrataResidencyMode::LowRamStream,
                du_choice: StrataDuChoice::Q4,
                max_context_len: 256,
                memory_budget_bytes: Some(256 * MIB_BYTES),
                device_profile: Some(DeviceProfile {
                    memory: MemoryProfile {
                        total_ram_bytes: 4 * GIB_BYTES,
                        available_budget_bytes: 2 * GIB_BYTES,
                        device_local_budget_bytes: 2 * GIB_BYTES,
                        pressure: MemoryPressure::Normal,
                        architecture: MemoryArchitecture::Unified,
                        reclaimable_breakdown: None,
                    },
                    ..DeviceProfile::default()
                }),
                gpu_device: None,
                gpu_policy: StrataGpuPolicy::Disabled,
            },
        )
        .expect("load LowRamStream");

        // 3. Native `LowRamStream` adaptive pinned `latent_dense_q4` on 12 GB mobile profile.
        let eng_lowram_pinned = StrataEngine::load(
            tmp.path(),
            StrataLoadOptions {
                residency_mode: StrataResidencyMode::LowRamStream,
                du_choice: StrataDuChoice::Q4,
                max_context_len: 256,
                memory_budget_bytes: None,
                device_profile: Some(pixel_fold_12gb_profile()),
                gpu_device: None,
                gpu_policy: StrataGpuPolicy::Disabled,
            },
        )
        .expect("load LowRamStream pinned");
        assert!(eng_lowram_pinned.fit_plan().pin_latent_dense_mmap);

        // 4. In-memory `StrataEngine::from_byte_sources` (`SliceSource` zero-copy).
        let mem_sources =
            build_synthetic_strata_byte_sources(synth_opts).expect("build byte sources");
        let eng_bytes_resident = StrataEngine::from_byte_sources(
            mem_sources.clone(),
            StrataLoadOptions {
                residency_mode: StrataResidencyMode::ResidentFast,
                du_choice: StrataDuChoice::Q4,
                max_context_len: 256,
                memory_budget_bytes: None,
                device_profile: Some(desktop_profile()),
                gpu_device: None,
                gpu_policy: StrataGpuPolicy::Disabled,
            },
        )
        .expect("from_byte_sources ResidentFast");

        // 5. Non-mapped streaming `StrataEngine::from_byte_sources` (`as_slice() == None`, OPFS-style).
        let skel_cnt = CountingStreamByteSource::wrap(Arc::clone(&mem_sources.skeleton_gguf));
        let exp_cnt = CountingStreamByteSource::wrap(Arc::clone(&mem_sources.experts_bin));
        let du_cnt = CountingStreamByteSource::wrap(Arc::clone(&mem_sources.latent_dense));
        let ple_cnt = CountingStreamByteSource::wrap(Arc::clone(
            mem_sources.ple_gguf.as_ref().expect("ple_gguf"),
        ));
        let skel_dyn = skel_cnt.as_dyn_source();
        let exp_dyn = exp_cnt.as_dyn_source();
        let du_dyn = du_cnt.as_dyn_source();
        let ple_dyn = ple_cnt.as_dyn_source();

        let stream_sources = StrataByteSources {
            pack_name: "counting-stream-pack".to_owned(),
            skeleton_gguf: skel_dyn,
            experts_bin: exp_dyn,
            latent_dense: du_dyn,
            latent_dense_format: StrataLatentDenseFormat::Q4_0,
            alt_latent_dense: None,
            ple_gguf: Some(ple_dyn),
            ..mem_sources
        };
        let eng_bytes_stream = StrataEngine::from_byte_sources(
            stream_sources,
            StrataLoadOptions {
                residency_mode: StrataResidencyMode::LowRamStream,
                du_choice: StrataDuChoice::Q4,
                max_context_len: 256,
                memory_budget_bytes: None,
                device_profile: Some(pixel_fold_12gb_profile()),
                gpu_device: None,
                gpu_policy: StrataGpuPolicy::Disabled,
            },
        )
        .expect("from_byte_sources LowRamStream");

        let mut sess_resident = eng_resident.new_session().expect("sess_resident");
        let mut sess_lowram = eng_lowram_unpinned.new_session().expect("sess_lowram");
        let mut sess_pinned = eng_lowram_pinned.new_session().expect("sess_pinned");
        let mut sess_mapped_src = eng_bytes_resident.new_session().expect("sess_mapped_src");
        let mut sess_stream_src = eng_bytes_stream.new_session().expect("sess_stream_src");

        let logits_resident = sess_resident
            .prefill(&prompt)
            .expect("prefill resident")
            .to_vec();
        let logits_lowram = sess_lowram
            .prefill(&prompt)
            .expect("prefill lowram")
            .to_vec();
        let logits_pinned = sess_pinned
            .prefill(&prompt)
            .expect("prefill pinned")
            .to_vec();
        let logits_mapped_src = sess_mapped_src
            .prefill(&prompt)
            .expect("prefill mapped_src")
            .to_vec();
        let logits_stream_src = sess_stream_src
            .prefill(&prompt)
            .expect("prefill stream_src")
            .to_vec();

        assert_bitwise_equal_logits(
            "LowRam unpinned vs Resident prefill",
            &logits_resident,
            &logits_lowram,
        );
        assert_bitwise_equal_logits(
            "LowRam pinned vs Resident prefill",
            &logits_resident,
            &logits_pinned,
        );
        assert_bitwise_equal_logits(
            "ByteSources resident vs Resident prefill",
            &logits_resident,
            &logits_mapped_src,
        );
        assert_bitwise_equal_logits(
            "ByteSources stream vs Resident prefill",
            &logits_resident,
            &logits_stream_src,
        );

        sess_resident.reset();
        sess_lowram.reset();
        sess_pinned.reset();
        sess_mapped_src.reset();
        sess_stream_src.reset();

        let out_resident = sess_resident
            .generate_tokens(&prompt, &req, |_, _| true)
            .expect("gen resident");
        let out_lowram = sess_lowram
            .generate_tokens(&prompt, &req, |_, _| true)
            .expect("gen lowram");
        let out_pinned = sess_pinned
            .generate_tokens(&prompt, &req, |_, _| true)
            .expect("gen pinned");
        let out_mapped_src = sess_mapped_src
            .generate_tokens(&prompt, &req, |_, _| true)
            .expect("gen mapped_src");
        let out_stream_src = sess_stream_src
            .generate_tokens(&prompt, &req, |_, _| true)
            .expect("gen stream_src");

        assert_eq!(out_resident.token_ids, out_lowram.token_ids);
        assert_eq!(out_resident.token_ids, out_pinned.token_ids);
        assert_eq!(out_resident.token_ids, out_mapped_src.token_ids);
        assert_eq!(out_resident.token_ids, out_stream_src.token_ids);
        assert_eq!(out_resident.raw_text, out_stream_src.raw_text);

        // Verify genuine 64-bit streaming reads occurred on every non-mapped ByteSource!
        assert!(skel_cnt.read_count() > 0 && skel_cnt.total_bytes_read() > 0);
        assert!(exp_cnt.read_count() > 0 && exp_cnt.total_bytes_read() > 0);
        assert!(du_cnt.read_count() > 0 && du_cnt.total_bytes_read() > 0);
        assert!(ple_cnt.read_count() > 0 && ple_cnt.total_bytes_read() > 0);
    }
}

#[test]
fn adaptive_lowram_trim_memory_reclaims_du_and_evicts_ple_cache_preserving_parity() {
    let synth_opts = SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: 0x191C_7777,
        nvfp4_ple: false,
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    write_synthetic_strata_pack(tmp.path(), synth_opts).expect("write synthetic strata pack");
    let du_q4_file_len = std::fs::metadata(tmp.path().join("latent_dense_q4.bin"))
        .expect("du_q4 metadata")
        .len();

    let engine = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::LowRamStream,
            du_choice: StrataDuChoice::Q4,
            max_context_len: 256,
            memory_budget_bytes: None,
            device_profile: Some(pixel_fold_12gb_profile()),
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
        },
    )
    .expect("load adaptive LowRamStream");
    assert!(engine.fit_plan().pin_latent_dense_mmap);

    let mut sess = engine.new_session().expect("session");
    let prompt = [5u32, 6, 7, 8, 9, 10];
    let baseline_logits = sess.prefill(&prompt).expect("cold prefill").to_vec();
    let (hits_cold, misses_cold, _) = engine.model().ple_io_stats();
    assert!(misses_cold > 0, "cold prefill must populate PLE row cache");

    // Warm run before trim: all n-gram rows hit `PleRowCache` (`misses` does not grow).
    sess.reset();
    let warm_logits = sess.prefill(&prompt).expect("warm prefill").to_vec();
    assert_bitwise_equal_logits("warm vs cold prefill", &baseline_logits, &warm_logits);
    let (hits_warm, misses_warm, _) = engine.model().ple_io_stats();
    assert!(hits_warm > hits_cold, "warm prefill must hit PLE row cache");
    assert_eq!(misses_warm, misses_cold);

    // Trigger Android/OS memory trim (`DontNeed` on pinned `latent_dense_q4.bin` + PLE cache clear).
    let reclaimed = engine.trim_memory();
    assert!(
        reclaimed > du_q4_file_len,
        "trim_memory ({reclaimed} B) must reclaim both pinned latent_dense_q4 ({du_q4_file_len} B) and occupied PLE cache slots"
    );

    // Post-trim run: PLE cache misses climb again AND output logits stay bit-for-bit identical!
    sess.reset();
    let post_trim_logits = sess.prefill(&prompt).expect("post-trim prefill").to_vec();
    let (_hits_after, misses_after, _) = engine.model().ple_io_stats();
    assert!(
        misses_after > misses_warm,
        "post-trim prefill must miss evicted PLE row cache ({misses_after} vs {misses_warm})"
    );
    assert_bitwise_equal_logits(
        "post-trim vs baseline prefill",
        &baseline_logits,
        &post_trim_logits,
    );
}

#[test]
fn bytesource_validation_fails_loudly_on_truncated_weights_or_missing_ple() {
    let base = build_synthetic_strata_byte_sources(SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: 0x191C_9999,
        nvfp4_ple: false,
    })
    .expect("build synthetic byte sources");

    // 1. Missing `ple_gguf` when skeleton declares PLE layers (`qwen4exp.ple.layers = [1]`).
    let mut no_ple = base.clone();
    no_ple.ple_gguf = None;
    let err_ple = StrataEngine::from_byte_sources(no_ple, StrataLoadOptions::default())
        .expect_err("missing ple_gguf must fail loudly");
    assert!(
        matches!(&err_ple, Error::Config(msg) if msg.contains("ple_gguf")),
        "unexpected error: {err_ple:?}"
    );

    // 2. Truncated `experts.bin` ByteSource.
    let mut bad_exp = base.clone();
    let trunc_exp: Arc<dyn ByteSource> = Arc::new(flm_safetensors::SliceSource::new(vec![0u8; 64]));
    bad_exp.experts_bin = trunc_exp;
    let err_exp = StrataEngine::from_byte_sources(bad_exp, StrataLoadOptions::default())
        .expect_err("truncated experts_bin must fail loudly");
    assert!(
        matches!(&err_exp, Error::Config(msg) if msg.contains("experts ByteSource size")),
        "unexpected error: {err_exp:?}"
    );

    // 3. Truncated `latent_dense` ByteSource.
    let mut bad_du = base;
    let trunc_du: Arc<dyn ByteSource> = Arc::new(flm_safetensors::SliceSource::new(vec![0u8; 18]));
    bad_du.latent_dense = trunc_du;
    bad_du.alt_latent_dense = None;
    let err_du = StrataEngine::from_byte_sources(bad_du, StrataLoadOptions::default())
        .expect_err("truncated latent_dense must fail loudly");
    assert!(
        matches!(&err_du, Error::InvalidShape(msg) if msg.contains("latent_dense")),
        "unexpected error: {err_du:?}"
    );
}

#[cfg(feature = "vulkan")]
fn poll_ready<F: Future>(fut: F) -> Option<F::Output> {
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    match core::pin::pin!(fut).poll(&mut cx) {
        std::task::Poll::Ready(val) => Some(val),
        std::task::Poll::Pending => None,
    }
}

#[cfg(feature = "vulkan")]
fn rel_l2_logits(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "logit length mismatch");
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        assert!(
            va.is_finite() && vb.is_finite(),
            "non-finite logit {va} vs {vb}"
        );
        let diff = f64::from(va) - f64::from(vb);
        num += diff * diff;
        den += f64::from(vb) * f64::from(vb);
    }
    (num / (den + 1e-30)).sqrt()
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_gpu_bytesource_resident_and_lowram_stream_hot_weights_dispatch_and_parity() {
    let require_gpu = std::env::var("FLM_REQUIRE_GPU").is_ok_and(|v| v == "1");
    let dev: Arc<dyn gpu_compute::device::ComputeDevice> = match gpu_compute::vulkan::Context::new()
    {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            assert!(
                !require_gpu,
                "FLM_REQUIRE_GPU=1 set but Vulkan Context::new failed: {err}"
            );
            return;
        }
    };

    let prompt: [u32; 8] = [12, 24, 36, 48, 60, 12, 24, 72];
    for (expert_format, nvfp4_ple, seed) in [
        (StrataExpertFormat::Q3kIq4Nl, false, 0x191C_A110_u64),
        (StrataExpertFormat::Nvfp4, true, 0x191C_A220_u64),
    ] {
        let base_sources = build_synthetic_strata_byte_sources(SyntheticStrataOptions {
            expert_format,
            seed,
            nvfp4_ple,
        })
        .expect("build synthetic byte sources");

        let wrap_stream = |src: &StrataByteSources| -> StrataByteSources {
            let skel = CountingStreamByteSource::wrap(Arc::clone(&src.skeleton_gguf));
            let exp = CountingStreamByteSource::wrap(Arc::clone(&src.experts_bin));
            let du = CountingStreamByteSource::wrap(Arc::clone(&src.latent_dense));
            let ple = CountingStreamByteSource::wrap(Arc::clone(
                src.ple_gguf.as_ref().expect("ple_gguf"),
            ));
            StrataByteSources {
                pack_name: "vulkan-stream-bytesource".to_owned(),
                skeleton_gguf: skel.as_dyn_source(),
                experts_bin: exp.as_dyn_source(),
                latent_dense: du.as_dyn_source(),
                latent_dense_format: StrataLatentDenseFormat::Q4_0,
                alt_latent_dense: None,
                ple_gguf: Some(ple.as_dyn_source()),
                ..src.clone()
            }
        };

        // CPU reference over non-slice streaming ByteSources.
        let cpu_engine = StrataEngine::from_byte_sources(
            wrap_stream(&base_sources),
            StrataLoadOptions {
                residency_mode: StrataResidencyMode::LowRamStream,
                du_choice: StrataDuChoice::Q4,
                max_context_len: 128,
                device_profile: Some(desktop_profile()),
                gpu_device: None,
                gpu_policy: StrataGpuPolicy::Disabled,
                ..StrataLoadOptions::default()
            },
        )
        .expect("load CPU reference engine");
        let mut cpu_sess = cpu_engine.new_session().expect("cpu session");
        let cpu_prefill = cpu_sess.prefill(&prompt).expect("cpu prefill").to_vec();
        let next_tok = flm_model::strata::session::argmax_tie_lowest(&cpu_prefill);
        let cpu_decode = cpu_sess.decode_step(next_tok).expect("cpu decode").to_vec();

        // 1. `ResidentFast` + `StrataGpuPolicy::Auto` over non-slice ByteSources on real Vulkan GPU.
        let gpu_res_engine = StrataEngine::from_byte_sources(
            wrap_stream(&base_sources),
            StrataLoadOptions {
                residency_mode: StrataResidencyMode::ResidentFast,
                du_choice: StrataDuChoice::Q4,
                max_context_len: 128,
                device_profile: Some(desktop_profile()),
                gpu_device: Some(Arc::clone(&dev)),
                gpu_policy: StrataGpuPolicy::Auto,
                ..StrataLoadOptions::default()
            },
        )
        .expect("load GPU ResidentFast engine from non-slice ByteSources");
        let res_gpu = gpu_res_engine.model().gpu().expect("gpu active");
        assert!(res_gpu.has_any_gpu_weights());
        assert!(res_gpu.vram_bytes_used() > 0);

        let mut res_sess = gpu_res_engine.new_session().expect("gpu res session");
        let res_prefill = res_sess.prefill(&prompt).expect("gpu res prefill").to_vec();
        let after_prefill_dispatches = gpu_res_engine.gpu_dispatch_count();
        assert!(
            after_prefill_dispatches > 0,
            "ResidentFast Auto prefill must record > 0 GPU dispatches"
        );
        let res_decode = res_sess
            .decode_step(next_tok)
            .expect("gpu res decode")
            .to_vec();
        assert!(
            gpu_res_engine.gpu_dispatch_count() > after_prefill_dispatches,
            "ResidentFast Auto decode must advance gpu_dispatch_count"
        );
        let err_res_pf = rel_l2_logits(&res_prefill, &cpu_prefill);
        let err_res_dc = rel_l2_logits(&res_decode, &cpu_decode);
        assert!(
            err_res_pf < 2e-3 && err_res_dc < 2e-3,
            "ResidentFast Auto GPU vs CPU rel_l2 exceeded 2e-3 (prefill={err_res_pf}, decode={err_res_dc})"
        );

        // 2. `LowRamStream` + `StrataGpuPolicy::Auto` over non-slice ByteSources (both Discrete W6400
        //    and Unified 12 GB mobile profiles!).
        for (prof_label, prof) in [
            ("discrete-w6400", desktop_profile()),
            ("unified-12gb-mobile", pixel_fold_12gb_profile()),
        ] {
            let gpu_low_engine = StrataEngine::from_byte_sources(
                wrap_stream(&base_sources),
                StrataLoadOptions {
                    residency_mode: StrataResidencyMode::LowRamStream,
                    du_choice: StrataDuChoice::Q4,
                    max_context_len: 128,
                    device_profile: Some(prof),
                    gpu_device: Some(Arc::clone(&dev)),
                    gpu_policy: StrataGpuPolicy::Auto,
                    ..StrataLoadOptions::default()
                },
            )
            .expect("load GPU LowRamStream engine from non-slice ByteSources");
            let low_gpu = gpu_low_engine.model().gpu().expect("gpu active");
            assert!(
                low_gpu.has_any_gpu_weights(),
                "[{prof_label}] LowRamStream must upload hot weights from non-slice ByteSources"
            );
            let mut low_sess = gpu_low_engine.new_session().expect("gpu low session");
            let low_prefill = low_sess.prefill(&prompt).expect("gpu low prefill").to_vec();
            let low_decode = low_sess
                .decode_step(next_tok)
                .expect("gpu low decode")
                .to_vec();
            assert!(
                gpu_low_engine.gpu_dispatch_count() > 0,
                "[{prof_label}] LowRamStream Auto must execute > 0 GPU dispatches"
            );
            let err_low_pf = rel_l2_logits(&low_prefill, &cpu_prefill);
            let err_low_dc = rel_l2_logits(&low_decode, &cpu_decode);
            assert!(
                err_low_pf < 2e-3 && err_low_dc < 2e-3,
                "[{prof_label}] LowRamStream Auto GPU vs CPU rel_l2 exceeded 2e-3 (prefill={err_low_pf}, decode={err_low_dc})"
            );

            // Also verify `prefill_async` + `decode_step_async` (`wasm32` WebGPU codepath) parity!
            low_sess.reset();
            let before_async = gpu_low_engine.gpu_dispatch_count();
            let async_pf = poll_ready(low_sess.prefill_async(&prompt))
                .expect("ready")
                .expect("prefill_async")
                .to_vec();
            let async_dc = poll_ready(low_sess.decode_step_async(next_tok))
                .expect("ready")
                .expect("decode_step_async")
                .to_vec();
            assert!(gpu_low_engine.gpu_dispatch_count() > before_async);
            assert!(rel_l2_logits(&async_pf, &cpu_prefill) < 2e-3);
            assert!(rel_l2_logits(&async_dc, &cpu_decode) < 2e-3);
        }

        // 3. `ForceAll` with 0 VRAM budget exercises streamed `run_bf16_gemv`, `run_kquant_gemv`
        //    (`Q3_K` + `IQ4_NL` + `Q4_0`/`Q8_0`), and `run_nvfp4_gemv` in live `ops_moe` forward!
        let force_engine = StrataEngine::from_byte_sources(
            wrap_stream(&base_sources),
            StrataLoadOptions {
                residency_mode: StrataResidencyMode::LowRamStream,
                du_choice: StrataDuChoice::Q4,
                max_context_len: 128,
                memory_budget_bytes: Some(256 * MIB_BYTES),
                device_profile: Some(DeviceProfile {
                    memory: MemoryProfile {
                        total_ram_bytes: 4 * GIB_BYTES,
                        available_budget_bytes: 2 * GIB_BYTES,
                        device_local_budget_bytes: 0,
                        pressure: MemoryPressure::Normal,
                        architecture: MemoryArchitecture::Unified,
                        reclaimable_breakdown: None,
                    },
                    ..DeviceProfile::default()
                }),
                gpu_device: Some(Arc::clone(&dev)),
                gpu_policy: StrataGpuPolicy::ForceAll,
            },
        )
        .expect("load ForceAll GPU engine");
        let mut force_sess = force_engine.new_session().expect("force session");
        let force_pf = force_sess
            .prefill(&prompt[..2])
            .expect("force prefill")
            .to_vec();
        let cpu_short = {
            cpu_sess.reset();
            cpu_sess.prefill(&prompt[..2]).expect("cpu short").to_vec()
        };
        assert!(force_engine.gpu_dispatch_count() > 0);
        let err_force = rel_l2_logits(&force_pf, &cpu_short);
        assert!(
            err_force < 1.5e-2,
            "ForceAll streamed GPU vs CPU rel_l2={err_force} too high"
        );
    }
}
