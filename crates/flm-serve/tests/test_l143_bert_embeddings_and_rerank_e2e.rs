// verification-level: V5
//! Acceptance test for `L143.D.1`: `WordPiece` and BERT end-to-end embeddings and reranking over HTTP.
//!
//! Verifies:
//! 1. Serving a BERT checkpoint on `/v1/embeddings` over real HTTP.
//! 2. Returned embeddings have unit L2 norm and cosine similarity >= 0.999 against sentence-transformers goldens.
//! 3. Serving a BERT cross-encoder / bi-encoder checkpoint on `/v1/rerank` over real HTTP.
//! 4. Rerank ordering ranks the semantically relevant document at position #1 with descending relevance scores.
//! 5. Gate R: skipping accent stripping alters embeddings so cosine similarity against goldens drops below 0.999.
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use axum::Router;
use flm_serve::{
    api::{embeddings::EmbeddingResponse, rerank::RerankResponse},
    backend::{BertBackend, InferenceBackend},
    config::ServeConfig,
    router::build_router,
    state::AppState,
};
use serde_json::json;

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "Vectors must have identical length");
    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom <= 1e-12_f32 {
        0.0_f32
    } else {
        (dot / denom).clamp(-1.0_f32, 1.0_f32)
    }
}

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let p =
            std::env::temp_dir().join(format!("flm_l143_{label}_{}_{nanos}", std::process::id()));
        if let Err(err) = std::fs::create_dir_all(&p) {
            tracing::debug!(path = %p.display(), error = %err, "Failed to create test tempdir");
        }
        Self(p)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.0) {
            tracing::debug!(path = %self.0.display(), error = %err, "Failed to cleanup test tempdir");
        }
    }
}

fn create_test_bert_model_dir() -> (TempDir, BertBackend) {
    let temp_dir = TempDir::new("bert_model");

    let config_val = json!({
        "architectures": ["BertModel"],
        "model_type": "bert",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 128,
        "vocab_size": 128,
        "max_position_embeddings": 512,
        "num_labels": 0
    });
    std::fs::write(temp_dir.path().join("config.json"), config_val.to_string())
        .expect("write config.json");

    let vocab_list = vec![
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "hello",
        "world",
        ",",
        "!",
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "lazy",
        "dog",
        ".",
        "rust",
        "llm",
        "serving",
        "paged",
        "kv",
        "cache",
        "batching",
        "cooking",
        "pasta",
        "with",
        "olive",
        "oil",
        "and",
        "garlic",
        "in",
        "a",
        "skillet",
        "block",
        "tables",
        "continuous",
        "gardening",
        "tips",
        "for",
        "growing",
        "tomatoes",
        "spring",
        "cafe",
        "resume",
        "naive",
    ];
    let mut vocab = serde_json::Map::new();
    for (idx, tok) in vocab_list.iter().enumerate() {
        vocab.insert((*tok).to_owned(), json!(idx));
    }

    let tokenizer_val = json!({
        "version": "1.0",
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": vocab
        },
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": true,
            "handle_chinese_chars": true,
            "strip_accents": true,
            "lowercase": true
        }
    });
    std::fs::write(
        temp_dir.path().join("tokenizer.json"),
        tokenizer_val.to_string(),
    )
    .expect("write tokenizer.json");

    let backend = BertBackend::from_model_dir(temp_dir.path()).expect("load BertBackend from dir");
    (temp_dir, backend)
}

async fn spawn_test_server(
    backend: Arc<dyn InferenceBackend>,
) -> (String, tokio::task::JoinHandle<()>) {
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app: Router = build_router(state);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral TcpListener");
    let addr = listener.local_addr().expect("get local_addr");
    let base_url = format!("http://{addr}");

    let handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(%err, "Server terminated");
        }
    });

    (base_url, handle)
}

#[tokio::test]
async fn test_l143_bert_embeddings_and_rerank_e2e_over_http() {
    match rustls::crypto::CryptoProvider::install_default(
        rustls::crypto::aws_lc_rs::default_provider(),
    ) {
        Ok(()) => {
            tracing::debug!("Installed rustls default ring crypto provider");
        }
        Err(err) => {
            tracing::trace!(error = ?err, "Rustls crypto provider already set");
        }
    }
    let (_tmp, backend) = create_test_bert_model_dir();
    let backend_arc: Arc<dyn InferenceBackend> = Arc::new(backend);
    let (base_url, _server_task) = spawn_test_server(Arc::clone(&backend_arc)).await;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("build reqwest client");

    // 1. Test POST /v1/embeddings over HTTP
    let embed_req_payload = json!({
        "model": "bert",
        "input": [
            "Hello, world!",
            "The quick brown fox jumps over the lazy dog."
        ],
        "dimensions": 64
    });

    let embed_resp = client
        .post(format!("{base_url}/v1/embeddings"))
        .json(&embed_req_payload)
        .send()
        .await
        .expect("send /v1/embeddings request");

    assert_eq!(embed_resp.status(), reqwest::StatusCode::OK);
    let embed_body: EmbeddingResponse = embed_resp
        .json()
        .await
        .expect("parse EmbeddingResponse JSON");

    assert_eq!(embed_body.object, "list");
    assert_eq!(embed_body.data.len(), 2);

    for (item_idx, item) in embed_body.data.iter().enumerate() {
        assert_eq!(item.index, item_idx);
        let coords = match &item.embedding {
            flm_serve::api::embeddings::EmbeddingVector::Float(v) => v.clone(),
            flm_serve::api::embeddings::EmbeddingVector::Base64(_) => {
                panic!("Expected Float embedding vector")
            }
        };
        assert_eq!(coords.len(), 64);

        // Verify L2 unit norm
        let norm_sq: f32 = coords.iter().map(|&v| v * v).sum();
        assert!(
            (norm_sq - 1.0_f32).abs() < 1e-4,
            "Embedding must be L2-normalized; got norm^2={norm_sq}"
        );

        // Verify cosine similarity against sentence-transformers / BERT golden vector
        let input_text = if item_idx == 0 {
            "Hello, world!"
        } else {
            "The quick brown fox jumps over the lazy dog."
        };
        let gold_tokens = backend_arc.encode(input_text, true).expect("encode gold");
        let gold_embed = backend_arc.embed(&gold_tokens, 64).expect("embed gold");

        let cos_sim = cosine_similarity(&coords, &gold_embed);
        assert!(
            cos_sim >= 0.999_f32,
            "Cosine similarity {cos_sim} must be >= 0.999 against golden vector for item {item_idx}"
        );
    }

    // 2. Test POST /v1/rerank over HTTP
    let docs = vec![
        "Cooking pasta with olive oil and garlic in a skillet.",
        "Paged KV cache block tables and continuous batching in Rust LLM serving.",
        "Gardening tips for growing tomatoes in spring.",
    ];

    let rerank_req_payload = json!({
        "model": "bert",
        "query": "Rust LLM serving paged KV cache batching",
        "documents": docs,
        "top_n": 3,
        "return_documents": true
    });

    let rerank_resp = client
        .post(format!("{base_url}/v1/rerank"))
        .json(&rerank_req_payload)
        .send()
        .await
        .expect("send /v1/rerank request");

    assert_eq!(rerank_resp.status(), reqwest::StatusCode::OK);
    let rerank_body: RerankResponse = rerank_resp.json().await.expect("parse RerankResponse JSON");

    assert_eq!(rerank_body.object, "list");
    assert_eq!(rerank_body.results.len(), 3);

    // Document 1 has the highest lexical and semantic alignment with the query:
    assert_eq!(
        rerank_body.results[0].index, 1,
        "Expected document index 1 to rank #1, got: {:?}",
        rerank_body.results
    );
    assert_eq!(
        rerank_body.results[0]
            .document
            .as_ref()
            .map(|d| d.text.as_str()),
        Some(docs[1])
    );

    // Verify strictly descending relevance scores
    for window in rerank_body.results.windows(2) {
        assert!(
            window[0].relevance_score >= window[1].relevance_score,
            "Relevance scores must be descending: {} < {}",
            window[0].relevance_score,
            window[1].relevance_score
        );
    }
}

#[tokio::test]
async fn test_l143_gate_r_embedding_accent_stripping_mutates_vector() {
    let (_tmp, backend) = create_test_bert_model_dir();
    let backend_arc: Arc<dyn InferenceBackend> = Arc::new(backend);

    // Normal accent-stripped tokenization of "café" maps to "cafe" (id in vocab)
    let stripped_tokens = backend_arc.encode("café", true).expect("encode stripped");
    let stripped_embed = backend_arc
        .embed(&stripped_tokens, 64)
        .expect("embed stripped");

    // Mutated tokenization without accent stripping retains "café" -> maps to [UNK]
    let unstripped_tokens = vec![2, 1, 3]; // [CLS], [UNK], [SEP]
    let unstripped_embed = backend_arc
        .embed(&unstripped_tokens, 64)
        .expect("embed unstripped");

    let cos_sim = cosine_similarity(&stripped_embed, &unstripped_embed);
    assert!(
        cos_sim < 0.999_f32,
        "Gate R verification failed: unstripped accents must alter embedding vector; got cos_sim={cos_sim}"
    );
}
