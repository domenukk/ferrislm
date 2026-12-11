// verification-level: V5
//! Integration tests for pathless model loading from streaming sources.
#![cfg(test)]

use std::{
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_model::{
    ModelConfig,
    loader::{LoadOptions, load_model_from_sources},
};
use flm_ops::CpuDevice;
use flm_safetensors::{Advice, ByteSource, SafeTensors, SliceSource};
use flm_testkit::tiny::TinyBailingSpec;

const MAX_STREAMING_SLACK_BYTES: usize = 8192;

#[derive(Debug)]
struct MockStreamingSource {
    inner: SliceSource,
    read_count: Arc<AtomicUsize>,
    byte_reads: Arc<AtomicUsize>,
}

impl MockStreamingSource {
    fn new(bytes: Vec<u8>, read_count: Arc<AtomicUsize>, byte_reads: Arc<AtomicUsize>) -> Self {
        Self {
            inner: SliceSource::new(bytes),
            read_count,
            byte_reads,
        }
    }
}

impl ByteSource for MockStreamingSource {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn as_slice(&self) -> Option<&[u8]> {
        // Force streaming readback, preventing the loader from cheating with zero-copy
        None
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> flm_common::Result<()> {
        self.read_count.fetch_add(1, Ordering::SeqCst);
        self.byte_reads.fetch_add(buf.len(), Ordering::SeqCst);
        self.inner.read_exact_at(offset, buf)
    }

    fn advise(&self, _range: Range<usize>, _advice: Advice) -> flm_common::Result<()> {
        Ok(())
    }

    fn warm(&self, _range: Range<usize>) {}
}

#[test]
fn test_load_model_from_sources_streams_without_path() {
    let spec = TinyBailingSpec::default();
    let config_json = spec.config_json_string();
    let config: ModelConfig = serde_json::from_str(&config_json).expect("config parse");
    let bytes = spec.generate_safetensors_bytes();
    let total_bytes = bytes.len();

    let read_count = Arc::new(AtomicUsize::new(0));
    let byte_reads = Arc::new(AtomicUsize::new(0));

    let mock_source =
        MockStreamingSource::new(bytes, Arc::clone(&read_count), Arc::clone(&byte_reads));
    let st = Arc::new(SafeTensors::from_source(Box::new(mock_source)).expect("safetensors parse"));
    let device = Arc::new(CpuDevice::new());

    let options = LoadOptions::default();
    let result = load_model_from_sources(device, &config, &st, &options);

    // Assert the model loaded correctly, not just type-checked
    let model = result.expect("Failed to load model pathless");
    assert_eq!(
        model.layers.len(),
        spec.num_layers,
        "Model should match the loaded tiny checkpoint layers"
    );

    // Let's assert a specific weight is loaded! In Model, we have word_embeddings
    let loaded_vocab_size = model.word_embeddings.out_features;
    assert_eq!(
        loaded_vocab_size, spec.vocab_size,
        "Loaded weights must have correct vocab size"
    );

    // Assert that the source was actually streamed
    let final_read_count = read_count.load(Ordering::SeqCst);
    let final_byte_reads = byte_reads.load(Ordering::SeqCst);

    assert!(
        final_read_count > 0,
        "No streamed chunks were read! The loader is failing to exercise streaming reads."
    );
    assert!(final_byte_reads > 0, "No bytes were streamed.");

    // Streaming shouldn't exceed file size substantially
    assert!(
        final_byte_reads <= total_bytes + MAX_STREAMING_SLACK_BYTES,
        "Overly excessive reads: streamed bytes exceed checkpoint size largely."
    );
}
