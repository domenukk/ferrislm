// verification-level: V5
//! End-to-end 20-phone distributed HTTP ring tests for native in-model Multi-Token Prediction
//! (`MTP` / `nextn`):
//! 1. Aligned `DeepSeek-V3` MLA + MoE + `model.layers.{L}.{enorm,hnorm,eh_proj,shared_head.norm,...}`
//!    proving partial-disk shard deletion, `>70%` native draft acceptance, genuine multi-token ring
//!    compression (`verify_steps < emitted_tokens - 1`), and 100% greedy parity with monolithic decode.
//! 2. Non-zero random-weight `DeepSeek-V3` MLA + MoE + `nextn` over 20 live HTTP workers forcing
//!    mid-batch rejections & rollbacks: 100% greedy parity + stochastic (`T=0.7, top_p=0.9, top_k=8`)
//!    generation with exact worker KV length alignment.
//! 3. Non-zero random-weight `Qwen3-Next` / `Qwen3.5` (`mtp.{pre_fc_norm_embedding,pre_fc_norm_hidden,
//!    fc,norm,layers.0.*}` with gated GQA `q_proj`, `q_norm`/`k_norm`, and `shared_expert_gate` MoE)
//!    over 20 live HTTP workers with partial-disk loading, greedy parity, and stochastic KV alignment.
//! 4. Split `GGUF` checkpoint with `blk.{L}.nextn.{enorm,hnorm,eh_proj,shared_head_norm}.weight`
//!    proving selective shard filtering, partial-disk loading, and live pipeline greedy parity.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    fs,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::{GenerationConfig, sampling::SamplingOptions};
use flm_config::placement::{
    ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, LayerRangeSpec, PipelineTopology,
    PlacementConfig, WireActivationDType,
};
use flm_engine::{
    ComputeDevice, Engine, Model,
    device::{LayerRange, LayerRangeExecutor, LocalLayerRangeExecutor},
};
use flm_get::shard_filter::{ShardLayerFilter, select_split_gguf_shards};
use flm_runtime::{
    layer_range_placement::build_layer_range_pipeline_with_options,
    prefix_cache::io::flm_model::{
        loader::{
            ActiveLayerMask, load_model_from_dir_with_arch_and_layer_mask,
            load_model_from_gguf_file, load_model_from_gguf_file_with_mask,
        },
        modules::mtp::MtpFlavor,
    },
};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMetadataValue, GgufTensorType, build_gguf_v3_bytes,
};
use flm_serve::{
    AppState, InferenceBackend, ServeConfig,
    api::{
        layer_range::LayerRangeServingBackend,
        layer_range_pipeline::{LayerRangePipelineBackend, MtpPipelineStats},
    },
    backend::{ChatTemplateStyle, ModelDescriptor},
    build_router,
};
use flm_testkit::MockBackend;
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const TWENTY_WORKERS: usize = 20;
const DS_HIDDEN: usize = 64;
const DS_DENSE_INTER: usize = 128;
const DS_MOE_INTER: usize = 64;
const DS_EXPERTS: usize = 4;
const DS_VOCAB: usize = 64;
const DS_FIRST_K_DENSE: usize = 2;
const DS_Q_LORA: usize = 64;
const DS_KV_LORA: usize = 64;
const DS_NOPE_DIM: usize = 16;
const DS_ROPE_DIM: usize = 16;
const DS_V_DIM: usize = 32;
const DS_HEADS: usize = 2;

const QWEN_HIDDEN: usize = 64;
const QWEN_MOE_INTER: usize = 64;
const QWEN_SHARED_INTER: usize = 64;
const QWEN_EXPERTS: usize = 4;
const QWEN_VOCAB: usize = 64;
const QWEN_Q_HEADS: usize = 4;
const QWEN_KV_HEADS: usize = 2;
const QWEN_HEAD_DIM: usize = 16;

const TEST_PROMPT: &str = "distributed twenty phone native mtp verification";
const LCG_MUL: u64 = 6_364_136_223_846_793_005;
const LCG_INC: u64 = 1_442_695_040_888_963_407;

mod fixtures;
use fixtures::{
    BuiltShardedCheckpoint, DetRng, ensure_crypto, f32_slice_to_le_bytes, greedy_decode_monolithic,
    materialize_filtered_node_dir, write_20_layer_deepseek_mtp_checkpoint,
    write_20_layer_qwen_mtp_checkpoint,
};

struct LiveWorkerNode {
    addr: SocketAddr,
    executor: Arc<LocalLayerRangeExecutor>,
    _disk_dir: tempfile::TempDir,
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
}

impl Drop for LiveWorkerNode {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _closed = tx.send(());
        }
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

struct LiveTwentyPhoneMtpCluster {
    head_model: Arc<Model>,
    head_backend: Arc<LayerRangePipelineBackend>,
    _head_dir: tempfile::TempDir,
    workers: Vec<LiveWorkerNode>,
    full_model: Arc<Model>,
    tokenizer: Arc<dyn Tokenizer>,
}

impl LiveTwentyPhoneMtpCluster {
    async fn spawn_from_checkpoint(
        ckpt: &BuiltShardedCheckpoint,
        expected_flavor: MtpFlavor,
        mtp_draft_k: usize,
    ) -> TestResult<Self> {
        let cpu: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());

        let full_model = Arc::new(load_model_from_dir_with_arch_and_layer_mask(
            Arc::clone(&cpu),
            ckpt.dir.path(),
            None,
            ActiveLayerMask::All,
        )?);
        assert_eq!(full_model.mtp_layers.len(), 1);
        assert_eq!(full_model.mtp_layers[0].flavor, expected_flavor);

        // Partial-disk CoordinatorOnly head: physically delete ALL 20 worker layer shards!
        let (head_dir, head_kept) = materialize_filtered_node_dir(
            ckpt.dir.path(),
            &ckpt.repo_files,
            &ckpt.index_json,
            ShardLayerFilter::coordinator_only(),
        )?;
        assert!(
            head_kept.iter().any(|f| f == &ckpt.mtp_shard_name),
            "head ShardLayerFilter must retain MTP shard {}",
            ckpt.mtp_shard_name
        );
        for l in 0..TWENTY_WORKERS {
            let worker_shard = format!(
                "model-{:05}-of-{:05}.safetensors",
                l + 2,
                TWENTY_WORKERS + 3
            );
            assert!(
                !head_dir.path().join(&worker_shard).exists(),
                "head dir must physically omit worker shard {worker_shard}"
            );
        }

        let head_model = Arc::new(load_model_from_dir_with_arch_and_layer_mask(
            Arc::clone(&cpu),
            head_dir.path(),
            None,
            ActiveLayerMask::for_coordinator_only(),
        )?);
        assert_eq!(head_model.active_layer_weight_bytes(), 0);
        assert!(head_model.has_mtp());
        assert_eq!(head_model.mtp_layers.len(), 1);
        assert_eq!(head_model.mtp_layers[0].flavor, expected_flavor);
        assert!(head_model.mtp_host_bytes() > 0);

        let mut head_engine = Engine::new(
            Arc::clone(&head_model),
            Arc::clone(&tokenizer),
            GenerationConfig::default(),
        )?
        .with_force_cpu(true);
        head_engine.policy.quant.kv = flm_common::KvPrecision::F32;
        let head_engine = Arc::new(head_engine);

        // Spawn 20 live Axum HTTP workers in reverse order so each worker receives strictly its
        // immediate O(1) next-hop ring neighbor, with the MTP shard physically deleted on EVERY worker!
        let mut workers_rev: Vec<LiveWorkerNode> = Vec::with_capacity(TWENTY_WORKERS);
        let mut next_peer: Option<ClusterPeerConfig> = None;

        for layer_idx in (0..TWENTY_WORKERS).rev() {
            let (w_dir, w_kept) = materialize_filtered_node_dir(
                ckpt.dir.path(),
                &ckpt.repo_files,
                &ckpt.index_json,
                ShardLayerFilter::worker(layer_idx, layer_idx + 1)?,
            )?;
            assert!(
                !w_kept.iter().any(|f| f == &ckpt.mtp_shard_name),
                "worker {layer_idx} ShardLayerFilter must exclude MTP shard"
            );
            assert!(
                !w_dir.path().join(&ckpt.mtp_shard_name).exists(),
                "worker {layer_idx} disk must NOT contain MTP shard {}",
                ckpt.mtp_shard_name
            );

            let worker_model = Arc::new(load_model_from_dir_with_arch_and_layer_mask(
                Arc::clone(&cpu),
                w_dir.path(),
                None,
                ActiveLayerMask::for_worker_range(layer_idx, layer_idx + 1),
            )?);
            assert!(
                worker_model.mtp_layers.is_empty(),
                "worker {layer_idx} must have zero loaded MTP modules"
            );
            assert_eq!(worker_model.mtp_host_bytes(), 0);
            assert!(worker_model.layers[layer_idx].is_active());

            let mut worker_policy = head_engine.policy.clone();
            worker_policy.quant.kv = flm_common::KvPrecision::F32;
            let exec = Arc::new(
                LocalLayerRangeExecutor::new(
                    worker_model,
                    LayerRange {
                        start: layer_idx,
                        end: layer_idx + 1,
                        device: 0,
                    },
                    worker_policy,
                )?
                .with_cpu_only(),
            );
            let exec_clone = Arc::clone(&exec);
            let exec_dyn: Arc<dyn LayerRangeExecutor> = exec_clone;
            let worker_label = format!("phone-{layer_idx:02}");
            let backend = Arc::new(LayerRangeServingBackend::new(
                Arc::new(MockBackend::new(&worker_label)),
                exec_dyn,
            ));
            let serve_cfg = ServeConfig {
                cluster_peers: next_peer.iter().cloned().collect(),
                ..ServeConfig::default()
            };
            let router = build_router(Arc::new(AppState::new(backend, serve_cfg)));
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let (tx, rx) = oneshot::channel::<()>();
            let task = tokio::spawn(async move {
                let srv = axum::serve(listener, router).with_graceful_shutdown(async move {
                    let _done = rx.await;
                });
                let _res = srv.await;
            });
            let range_spec = LayerRangeSpec {
                start: layer_idx,
                end: layer_idx + 1,
            };
            next_peer = Some(ClusterPeerConfig {
                name: format!("phone-{layer_idx:02}"),
                url: format!("http://{addr}"),
                token_ref: None,
                tls_cert_fp: None,
                roles: ClusterPeerRoles::pipeline_only(),
                layer_range: Some(range_spec),
            });
            workers_rev.push(LiveWorkerNode {
                addr,
                executor: exec,
                _disk_dir: w_dir,
                shutdown_tx: Some(tx),
                task: Some(task),
            });
        }
        workers_rev.reverse();

        let peers: Vec<ClusterPeerConfig> = workers_rev
            .iter()
            .enumerate()
            .map(|(l, w)| ClusterPeerConfig {
                name: format!("phone-{l:02}"),
                url: format!("http://{}", w.addr),
                token_ref: None,
                tls_cert_fp: None,
                roles: ClusterPeerRoles::pipeline_only(),
                layer_range: Some(LayerRangeSpec {
                    start: l,
                    end: l + 1,
                }),
            })
            .collect();
        let placement = PlacementConfig {
            layer_range: None,
            routing_mode: ClusterRoutingMode::LayerRangePipeline,
            activation_dtype: WireActivationDType::F32,
            topology: PipelineTopology::Ring,
            ring_transport: flm_config::placement::RingTransportMode::Http,
            prefill_microbatch_tokens: Some(4),
            max_worker_sessions: Some(8),
            remote: Vec::new(),
            peers,
            ..PlacementConfig::default()
        };
        placement.validate()?;

        let pipe_model = Arc::clone(&head_model);
        let pipe_engine = Arc::clone(&head_engine);
        let head_backend =
            tokio::task::spawn_blocking(move || -> TestResult<Arc<LayerRangePipelineBackend>> {
                let pipeline = build_layer_range_pipeline_with_options(
                    pipe_model,
                    &pipe_engine.policy,
                    &placement,
                    None,
                )?;
                Ok(Arc::new(
                    LayerRangePipelineBackend::new(
                        pipe_engine,
                        pipeline,
                        "twenty-phone-mtp-head".to_owned(),
                        ChatTemplateStyle::ChatMl,
                        ModelDescriptor::unknown(),
                    )
                    .with_native_mtp_draft_tokens(mtp_draft_k),
                ))
            })
            .await??;

        Ok(Self {
            head_model,
            head_backend,
            _head_dir: head_dir,
            workers: workers_rev,
            full_model,
            tokenizer,
        })
    }

    fn monolithic_greedy_tokens(&self, prompt: &str, max_tokens: usize) -> TestResult<Vec<u32>> {
        greedy_decode_monolithic(
            &self.full_model,
            self.tokenizer.as_ref(),
            prompt,
            max_tokens,
        )
    }

    fn run_pipeline_greedy(
        &self,
        prompt: &str,
        max_tokens: usize,
    ) -> TestResult<(Vec<u32>, MtpPipelineStats)> {
        self.head_backend.reset_mtp_stats();
        let prompt_owned = prompt.to_owned();
        let out = tokio::task::block_in_place(|| -> Result<Vec<u32>, String> {
            let mut tokens = Vec::new();
            let _text = self.head_backend.generate_stream(
                &prompt_owned,
                None,
                Some(max_tokens),
                None,
                true,
                &mut |_piece, tok| {
                    tokens.push(tok);
                    Ok(true)
                },
            )?;
            Ok(tokens)
        })?;
        Ok((out, self.head_backend.mtp_stats()))
    }

    fn run_pipeline_stochastic(
        &self,
        prompt: &str,
        max_tokens: usize,
        seed: u64,
    ) -> TestResult<(Vec<u32>, MtpPipelineStats, usize)> {
        self.head_backend.reset_mtp_stats();
        let opts = SamplingOptions {
            greedy: false,
            temperature: 0.7,
            top_p: Some(0.9),
            top_k: Some(8),
            seed: Some(seed),
            ..SamplingOptions::default()
        };
        let prompt_owned = prompt.to_owned();
        let out = tokio::task::block_in_place(|| -> Result<Vec<u32>, String> {
            let mut tokens = Vec::new();
            let _text = self.head_backend.generate_stream_with_options(
                &prompt_owned,
                Some(max_tokens),
                &opts,
                &mut |_piece, tok| {
                    tokens.push(tok);
                    Ok(true)
                },
            )?;
            Ok(tokens)
        })?;
        let head_seq = self.head_backend.committed_seq_pos()?;
        Ok((out, self.head_backend.mtp_stats(), head_seq))
    }

    fn assert_all_workers_kv_aligned(&self, expected_seq_pos: usize) -> TestResult {
        for (idx, worker) in self.workers.iter().enumerate() {
            let worker_pos = worker.executor.seq_pos()?;
            assert_eq!(
                worker_pos, expected_seq_pos,
                "worker {idx} KV length {worker_pos} != head committed_seq_pos {expected_seq_pos}"
            );
        }
        Ok(())
    }

    async fn shutdown(self) -> TestResult {
        let Self {
            head_backend,
            workers,
            ..
        } = self;
        tokio::task::spawn_blocking(move || drop(head_backend)).await?;
        drop(workers);
        Ok(())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn twenty_phone_aligned_deepseek_mtp_achieves_multi_token_ring_compression_and_exact_parity()
-> TestResult {
    ensure_crypto();
    let ckpt = write_20_layer_deepseek_mtp_checkpoint(true, 0xD5EE_A119_0001)?;
    let cluster =
        LiveTwentyPhoneMtpCluster::spawn_from_checkpoint(&ckpt, MtpFlavor::DeepSeekNextN, 3)
            .await?;
    assert_eq!(cluster.head_model.mtp_layer_count(), 1);
    assert_eq!(cluster.workers.len(), TWENTY_WORKERS);

    let max_tokens = 14usize;
    let reference = cluster.monolithic_greedy_tokens(TEST_PROMPT, max_tokens)?;
    assert_eq!(reference.len(), max_tokens);

    let (got_tokens, stats) = cluster.run_pipeline_greedy(TEST_PROMPT, max_tokens)?;
    assert_eq!(
        got_tokens, reference,
        "20-phone aligned DeepSeek native MTP must match monolithic greedy decode 100%"
    );
    assert_eq!(stats.emitted_tokens, max_tokens as u64);
    assert!(stats.draft_tokens_proposed > 0);
    assert!(
        stats.draft_tokens_accepted > 0,
        "aligned MTP must accept draft tokens, got {stats:?}"
    );
    // Acceptance rate strictly > 70% (in fact 100% by construction!).
    assert!(
        stats.draft_tokens_accepted * 10 >= stats.draft_tokens_proposed * 7,
        "expected >= 70% native MTP acceptance rate, got {}/{} ({stats:?})",
        stats.draft_tokens_accepted,
        stats.draft_tokens_proposed
    );
    assert!(
        stats.verify_steps < stats.emitted_tokens.saturating_sub(1),
        "native MTP must compress 20-phone ring passes: verify_steps={} vs emitted_tokens={}",
        stats.verify_steps,
        stats.emitted_tokens
    );

    let prompt_len = cluster.tokenizer.encode(TEST_PROMPT, true)?.len();
    let expected_kv_pos = prompt_len + max_tokens - 1;
    assert_eq!(cluster.head_backend.committed_seq_pos()?, expected_kv_pos);
    cluster.assert_all_workers_kv_aligned(expected_kv_pos)?;
    cluster.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn twenty_phone_random_deepseek_and_qwen_mtp_rollback_parity_and_stochastic_sampling()
-> TestResult {
    ensure_crypto();
    let max_tokens = 10usize;

    // 1. Non-zero random-weight DeepSeek-V3 MLA + per-expert MoE + `model.layers.20.*` MTP
    let ds_ckpt = write_20_layer_deepseek_mtp_checkpoint(false, 0xD5EE_2A4D_0002)?;
    let ds_cluster =
        LiveTwentyPhoneMtpCluster::spawn_from_checkpoint(&ds_ckpt, MtpFlavor::DeepSeekNextN, 3)
            .await?;
    let ds_ref = ds_cluster.monolithic_greedy_tokens(TEST_PROMPT, max_tokens)?;
    let (ds_got, ds_stats) = ds_cluster.run_pipeline_greedy(TEST_PROMPT, max_tokens)?;
    assert_eq!(
        ds_got, ds_ref,
        "random-weight DeepSeek 20-phone MTP with rejections/rollbacks must match monolithic decode"
    );
    assert_eq!(ds_stats.emitted_tokens, max_tokens as u64);
    assert!(ds_stats.draft_tokens_proposed > 0);
    assert!(
        ds_stats.draft_tokens_accepted < ds_stats.draft_tokens_proposed,
        "random weights must exercise real draft rejections and rollbacks: {ds_stats:?}"
    );
    let ds_prompt_len = ds_cluster.tokenizer.encode(TEST_PROMPT, true)?.len();
    ds_cluster.assert_all_workers_kv_aligned(ds_prompt_len + max_tokens - 1)?;

    // Stochastic (`temperature=0.7, top_p=0.9, top_k=8`) deterministic seed + exact KV alignment!
    let (ds_stoch_1, _s1, ds_seq_1) =
        ds_cluster.run_pipeline_stochastic(TEST_PROMPT, max_tokens, 777)?;
    assert_eq!(ds_stoch_1.len(), max_tokens);
    assert!(ds_stoch_1.iter().all(|&t| (t as usize) < DS_VOCAB));
    assert_eq!(ds_seq_1, ds_prompt_len + max_tokens - 1);
    ds_cluster.assert_all_workers_kv_aligned(ds_seq_1)?;
    let (ds_stoch_2, _s2, ds_seq_2) =
        ds_cluster.run_pipeline_stochastic(TEST_PROMPT, max_tokens, 777)?;
    assert_eq!(ds_stoch_1, ds_stoch_2);
    assert_eq!(ds_seq_1, ds_seq_2);

    // Disabling via `set_native_mtp_draft_tokens(0)` skips MTP and preserves exact greedy output!
    ds_cluster.head_backend.set_native_mtp_draft_tokens(0);
    let (ds_disabled, ds_off_stats) = ds_cluster.run_pipeline_greedy(TEST_PROMPT, max_tokens)?;
    assert_eq!(ds_disabled, ds_ref);
    assert_eq!(ds_off_stats.verify_steps, 0);
    assert_eq!(ds_off_stats.draft_tokens_proposed, 0);
    ds_cluster.shutdown().await?;

    // 2. Non-zero random-weight Qwen3-Next / Qwen3.5 (`mtp.*`, gated `q_proj`, `q_norm`/`k_norm`,
    //    `shared_expert_gate` MoE) across 20 live HTTP workers!
    let qwen_ckpt = write_20_layer_qwen_mtp_checkpoint(0x5135_2A4D_0003)?;
    let qwen_cluster =
        LiveTwentyPhoneMtpCluster::spawn_from_checkpoint(&qwen_ckpt, MtpFlavor::QwenMtp, 3).await?;
    let qwen_ref = qwen_cluster.monolithic_greedy_tokens(TEST_PROMPT, max_tokens)?;
    let (qwen_got, qwen_stats) = qwen_cluster.run_pipeline_greedy(TEST_PROMPT, max_tokens)?;
    assert_eq!(
        qwen_got, qwen_ref,
        "random-weight Qwen 20-phone native MTP with rejections/rollbacks must match monolithic decode"
    );
    assert_eq!(qwen_stats.emitted_tokens, max_tokens as u64);
    assert!(qwen_stats.draft_tokens_proposed > 0);
    assert!(
        qwen_stats.draft_tokens_accepted < qwen_stats.draft_tokens_proposed,
        "random-weight Qwen MTP must exercise real mid-batch rollbacks: {qwen_stats:?}"
    );
    let qwen_prompt_len = qwen_cluster.tokenizer.encode(TEST_PROMPT, true)?.len();
    qwen_cluster.assert_all_workers_kv_aligned(qwen_prompt_len + max_tokens - 1)?;

    let (qwen_stoch, _qs, qwen_seq) =
        qwen_cluster.run_pipeline_stochastic(TEST_PROMPT, max_tokens, 2026)?;
    assert_eq!(qwen_stoch.len(), max_tokens);
    assert!(qwen_stoch.iter().all(|&t| (t as usize) < QWEN_VOCAB));
    assert_eq!(qwen_seq, qwen_prompt_len + max_tokens - 1);
    qwen_cluster.assert_all_workers_kv_aligned(qwen_seq)?;
    qwen_cluster.shutdown().await?;
    Ok(())
}

/// Writes the 3-shard split `GGUF` `nextn` checkpoint into `dir` and returns each shard's declared
/// `(file_name, tensor_names)` listing in shard order.
fn write_nextn_split_gguf(dir: &Path) -> TestResult<Vec<(String, Vec<String>)>> {
    const H: usize = 32;
    const INTER: usize = 64;
    const VOCAB: usize = 64;
    const N_LAYERS: usize = 4;

    let shard_path = |i: u16| -> PathBuf { dir.join(format!("nextn-{i:05}-of-00003.gguf")) };
    let mut rng = DetRng::new(0x660F_4E74_0004);

    let gguf_norm = |nm: String, d: usize, r: &mut DetRng| {
        (
            nm,
            vec![d as u64],
            f32_slice_to_le_bytes(&r.norm_vec(d, 0.1)),
        )
    };
    let gguf_mat = |nm: String, d0: usize, d1: usize, sc: f32, r: &mut DetRng| {
        (
            nm,
            vec![d0 as u64, d1 as u64],
            f32_slice_to_le_bytes(&r.vec(d0 * d1, sc)),
        )
    };
    let layer_tensors = |blk: usize, r: &mut DetRng| -> Vec<(String, Vec<u64>, Vec<u8>)> {
        let p = format!("blk.{blk}");
        let mut ts = vec![
            gguf_norm(format!("{p}.attn_norm.weight"), H, r),
            gguf_norm(format!("{p}.ffn_norm.weight"), H, r),
            gguf_norm(format!("{p}.attn_q_norm.weight"), 16, r),
            gguf_norm(format!("{p}.attn_k_norm.weight"), 16, r),
        ];
        for (sfx, d0, d1) in [
            ("attn_q", H, H),
            ("attn_k", H, H),
            ("attn_v", H, H),
            ("attn_output", H, H),
            ("ffn_gate", H, INTER),
            ("ffn_up", H, INTER),
            ("ffn_down", INTER, H),
        ] {
            ts.push(gguf_mat(format!("{p}.{sfx}.weight"), d0, d1, 0.2, r));
        }
        ts
    };

    let mut head_w = rng.vec(H * VOCAB, 0.3);
    head_w[..4 * H].fill(0.0);
    let mut s1 = vec![
        gguf_mat("token_embd.weight".to_owned(), H, VOCAB, 0.3, &mut rng),
        gguf_norm("output_norm.weight".to_owned(), H, &mut rng),
        (
            "output.weight".to_owned(),
            vec![H as u64, VOCAB as u64],
            f32_slice_to_le_bytes(&head_w),
        ),
    ];
    s1.extend(layer_tensors(0, &mut rng));
    s1.extend(layer_tensors(1, &mut rng));
    let mut s2 = layer_tensors(2, &mut rng);
    s2.extend(layer_tensors(3, &mut rng));
    let mut s3 = vec![
        gguf_norm(format!("blk.{N_LAYERS}.nextn.enorm.weight"), H, &mut rng),
        gguf_norm(format!("blk.{N_LAYERS}.nextn.hnorm.weight"), H, &mut rng),
        gguf_mat(
            format!("blk.{N_LAYERS}.nextn.eh_proj.weight"),
            2 * H,
            H,
            0.25,
            &mut rng,
        ),
        gguf_norm(
            format!("blk.{N_LAYERS}.nextn.shared_head_norm.weight"),
            H,
            &mut rng,
        ),
    ];
    s3.extend(layer_tensors(N_LAYERS, &mut rng));

    let write_gguf = |idx: u16,
                      extra_meta: Vec<(&str, GgufMetadataValue)>,
                      ts: &[(String, Vec<u64>, Vec<u8>)]|
     -> TestResult {
        let mut meta = extra_meta;
        meta.push(("split.no", GgufMetadataValue::U16(idx)));
        meta.push(("split.count", GgufMetadataValue::U16(3)));
        let t_refs: Vec<_> = ts
            .iter()
            .map(|(n, d, b)| (n.as_str(), d.as_slice(), GgufTensorType::F32, b.as_slice()))
            .collect();
        fs::write(
            shard_path(idx + 1),
            build_gguf_v3_bytes(&meta, &t_refs, GGUF_DEFAULT_ALIGNMENT)?,
        )?;
        Ok(())
    };

    let meta0 = vec![
        (
            "general.architecture",
            GgufMetadataValue::String("qwen3".to_owned()),
        ),
        (
            "qwen3.block_count",
            GgufMetadataValue::U32(u32::try_from(N_LAYERS)?),
        ),
        (
            "qwen3.embedding_length",
            GgufMetadataValue::U32(u32::try_from(H)?),
        ),
        (
            "qwen3.feed_forward_length",
            GgufMetadataValue::U32(u32::try_from(INTER)?),
        ),
        ("qwen3.attention.head_count", GgufMetadataValue::U32(2)),
        ("qwen3.attention.head_count_kv", GgufMetadataValue::U32(2)),
        ("qwen3.attention.key_length", GgufMetadataValue::U32(16)),
        ("qwen3.context_length", GgufMetadataValue::U32(256)),
        (
            "qwen3.vocab_size",
            GgufMetadataValue::U32(u32::try_from(VOCAB)?),
        ),
        (
            "tokenizer.ggml.tokens",
            GgufMetadataValue::StringArray((0..VOCAB).map(|i| format!("tok{i}")).collect()),
        ),
    ];
    write_gguf(0, meta0, &s1)?;
    write_gguf(1, Vec::new(), &s2)?;
    write_gguf(2, Vec::new(), &s3)?;

    Ok(vec![
        (
            "nextn-00001-of-00003.gguf".to_owned(),
            s1.iter().map(|t| t.0.clone()).collect(),
        ),
        (
            "nextn-00002-of-00003.gguf".to_owned(),
            s2.iter().map(|t| t.0.clone()).collect(),
        ),
        (
            "nextn-00003-of-00003.gguf".to_owned(),
            s3.iter().map(|t| t.0.clone()).collect(),
        ),
    ])
}

#[test]
fn gguf_nextn_split_checkpoint_loader_shard_filter_and_pipeline_mtp_parity() -> TestResult {
    let dir = tempfile::tempdir()?;
    let shard_path = |i: u16| -> PathBuf { dir.path().join(format!("nextn-{i:05}-of-00003.gguf")) };
    let declared = write_nextn_split_gguf(dir.path())?;
    assert_eq!(
        select_split_gguf_shards(&declared, ShardLayerFilter::worker(2, 4)?)?,
        vec!["nextn-00001-of-00003.gguf", "nextn-00002-of-00003.gguf"]
    );
    assert_eq!(
        select_split_gguf_shards(&declared, ShardLayerFilter::head(0, 2)?)?,
        vec!["nextn-00001-of-00003.gguf", "nextn-00003-of-00003.gguf"]
    );

    let cpu: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let full = Arc::new(load_model_from_gguf_file(
        Arc::clone(&cpu),
        shard_path(1),
        None,
    )?);
    assert_eq!(full.mtp_layers.len(), 1);
    assert_eq!(full.mtp_layers[0].flavor, MtpFlavor::GgufNextN);

    // Partial-disk head (shard 2 deleted) + partial-disk worker (shard 3 MTP deleted)!
    let head_dir = tempfile::tempdir()?;
    for idx in [1_u16, 3] {
        fs::copy(
            shard_path(idx),
            head_dir
                .path()
                .join(format!("nextn-{idx:05}-of-00003.gguf")),
        )?;
    }
    let head = Arc::new(load_model_from_gguf_file_with_mask(
        Arc::clone(&cpu),
        head_dir.path().join("nextn-00001-of-00003.gguf"),
        None,
        ActiveLayerMask::for_head_range(0, 2),
    )?);
    assert_eq!(head.mtp_layers.len(), 1);

    let worker_dir = tempfile::tempdir()?;
    for idx in [1_u16, 2] {
        fs::copy(
            shard_path(idx),
            worker_dir
                .path()
                .join(format!("nextn-{idx:05}-of-00003.gguf")),
        )?;
    }
    let worker = Arc::new(load_model_from_gguf_file_with_mask(
        Arc::clone(&cpu),
        worker_dir.path().join("nextn-00001-of-00003.gguf"),
        None,
        ActiveLayerMask::for_worker_range(2, 4),
    )?);
    assert!(worker.mtp_layers.is_empty());

    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let mut head_eng = Engine::new(
        Arc::clone(&head),
        Arc::clone(&tokenizer),
        GenerationConfig::default(),
    )?
    .with_force_cpu(true);
    head_eng.policy.quant.kv = flm_common::KvPrecision::F32;
    let head_eng = Arc::new(head_eng);

    let r0 = LayerRange {
        start: 0,
        end: 2,
        device: 0,
    };
    let r1 = LayerRange {
        start: 2,
        end: 4,
        device: 1,
    };
    let e0: Arc<dyn LayerRangeExecutor> = Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(&head), r0, head_eng.policy.clone())?
            .with_cpu_only(),
    );
    let e1: Arc<dyn LayerRangeExecutor> = Arc::new(
        LocalLayerRangeExecutor::new(worker, r1, head_eng.policy.clone())?.with_cpu_only(),
    );
    let plan = flm_engine::device::DevicePlacementPlan {
        split_mode: flm_engine::device::SplitMode::Layer,
        ranges: vec![r0, r1],
        embed_device: 0,
        head_device: 0,
    };
    let pipeline = flm_engine::device::LayerRangePipeline::new(head, plan, vec![e0, e1])?;
    let backend = LayerRangePipelineBackend::new(
        head_eng,
        pipeline,
        "gguf-nextn".to_owned(),
        ChatTemplateStyle::ChatMl,
        ModelDescriptor::unknown(),
    )
    .with_native_mtp_draft_tokens(2);

    let mut got = Vec::new();
    let _txt = backend.generate_stream(
        TEST_PROMPT,
        None,
        Some(8),
        None,
        true,
        &mut |_piece, tok| {
            got.push(tok);
            Ok(true)
        },
    )?;
    let stats = backend.mtp_stats();
    assert_eq!(stats.emitted_tokens, 8);
    assert!(stats.verify_steps > 0 && stats.draft_tokens_proposed > 0);

    let want = greedy_decode_monolithic(&full, tokenizer.as_ref(), TEST_PROMPT, 8)?;
    assert_eq!(
        got, want,
        "GGUF nextn pipeline MTP must match monolithic greedy decode"
    );
    Ok(())
}
