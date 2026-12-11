// verification-level: V2
//! Regression: CPU forward over positional-read (`FilePreadSource`) weights streams bounded
//! row chunks (`QuantLinear::forward_rows_streamed`) and must match the memory-mapped result
//! bit-for-bit-within-tolerance without ever materializing the whole matrix on the heap.

use std::{fs::File, io::Write, sync::Arc};

use flm_model::{ExpertBundle, QuantLinear};
use flm_safetensors::{FilePreadSource, SafeTensors};

const HIDDEN: usize = 4096;
const GROUP_SIZE: usize = 64;
/// At `HIDDEN = 4096` one 1 MiB streamed chunk holds ~450 rows, so 1000 rows exercise two full
/// chunks plus a ragged remainder on every forward path.
const ROWS: usize = 1000;
const PREFIX: &str = "proj";
const BATCH_TOKENS: usize = 8;
const REL_TOLERANCE: f32 = 1e-4;
/// 4-bit nibbles packed per `U32` weight word.
const NIBBLES_PER_U32: usize = 8;
/// Maps a 16-bit random draw onto `[0, 1)`.
const UNIT_SCALE: f32 = 65_536.0;

/// Deterministic xorshift so the fixture is reproducible without extra dependencies.
struct XorShift(u64);

impl XorShift {
    const fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        let [_, _, _, _, b4, b5, b6, b7] = self.0.to_le_bytes();
        u32::from_le_bytes([b4, b5, b6, b7])
    }

    fn next_unit(&mut self) -> f32 {
        let [_, _, b2, b3] = self.next_u32().to_le_bytes();
        let bits16 = u16::from_le_bytes([b2, b3]);
        f32::from(bits16) / UNIT_SCALE - 0.5
    }
}

const fn bf16_bytes(v: f32) -> [u8; 2] {
    let [_, _, b2, b3] = v.to_bits().to_le_bytes();
    [b2, b3]
}

fn write_checkpoint(path: &std::path::Path, rng: &mut XorShift) -> std::io::Result<()> {
    let words_per_row = HIDDEN.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = HIDDEN.div_euclid(GROUP_SIZE);
    let mut weights = Vec::with_capacity(ROWS * words_per_row * 4);
    for _ in 0..ROWS * words_per_row {
        weights.extend_from_slice(&rng.next_u32().to_le_bytes());
    }
    let mut scales = Vec::with_capacity(ROWS * groups_per_row * 2);
    let mut biases = Vec::with_capacity(ROWS * groups_per_row * 2);
    for _ in 0..ROWS * groups_per_row {
        scales.extend_from_slice(&bf16_bytes(rng.next_unit() * 0.1));
        biases.extend_from_slice(&bf16_bytes(rng.next_unit() * 0.1));
    }

    let w_end = weights.len();
    let s_end = w_end + scales.len();
    let b_end = s_end + biases.len();
    let header = serde_json::json!({
        format!("{PREFIX}.weight"): {"dtype": "U32", "shape": [ROWS, words_per_row], "data_offsets": [0, w_end]},
        format!("{PREFIX}.scales"): {"dtype": "BF16", "shape": [ROWS, groups_per_row], "data_offsets": [w_end, s_end]},
        format!("{PREFIX}.biases"): {"dtype": "BF16", "shape": [ROWS, groups_per_row], "data_offsets": [s_end, b_end]},
    });
    let mut header_json = serde_json::to_vec(&header)?;
    while (8 + header_json.len()) % 8 != 0 {
        header_json.push(b' ');
    }
    let header_len = u64::try_from(header_json.len())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let mut file = File::create(path)?;
    file.write_all(&header_len.to_le_bytes())?;
    file.write_all(&header_json)?;
    file.write_all(&weights)?;
    file.write_all(&scales)?;
    file.write_all(&biases)?;
    file.flush()
}

fn assert_close(label: &str, expected: &[f32], actual: &[f32]) {
    assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
    let scale = expected.iter().fold(1.0_f32, |m, v| m.max(v.abs()));
    for (idx, (e, a)) in expected.iter().zip(actual).enumerate() {
        assert!(
            (e - a).abs() <= REL_TOLERANCE * scale,
            "{label}: mismatch at {idx}: mapped {e} vs streamed {a}"
        );
    }
}

fn assert_no_fallback(label: &str, linear: &QuantLinear) {
    assert!(
        !linear.w_q.is_mapped(),
        "{label}: fixture must exercise the pread path"
    );
    assert!(
        !linear.w_q.has_fallback()
            && !linear.scales.has_fallback()
            && !linear.biases.has_fallback(),
        "{label}: streamed CPU forward must not materialize the whole matrix fallback"
    );
}

#[test]
fn test_pread_streamed_forward_matches_mapped_without_fallback() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let path = temp_dir.path().join("streamed.safetensors");
    let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
    write_checkpoint(&path, &mut rng).expect("write checkpoint");

    let mapped_st = Arc::new(SafeTensors::open(&path).expect("open mapped"));
    let mapped = flm_model::loader::load_quant_linear(&mapped_st, PREFIX, HIDDEN, ROWS, GROUP_SIZE)
        .expect("load mapped");
    let pread_src = FilePreadSource::open(&path).expect("open FilePreadSource");
    let pread_st =
        Arc::new(SafeTensors::from_source(Box::new(pread_src)).expect("safetensors from pread"));
    let streamed =
        flm_model::loader::load_quant_linear(&pread_st, PREFIX, HIDDEN, ROWS, GROUP_SIZE)
            .expect("load pread");

    let x: Vec<f32> = std::iter::repeat_with(|| rng.next_unit())
        .take(HIDDEN)
        .collect();
    let mut want = vec![0.0_f32; ROWS];
    let mut got = vec![0.0_f32; ROWS];
    mapped.forward(&x, &mut want);
    streamed.forward(&x, &mut got);
    assert_close("forward", &want, &got);
    assert_no_fallback("forward", &streamed);

    let x_batch: Vec<f32> = std::iter::repeat_with(|| rng.next_unit())
        .take(BATCH_TOKENS * HIDDEN)
        .collect();
    let mut want_batch = vec![0.0_f32; BATCH_TOKENS * ROWS];
    let mut got_batch = vec![0.0_f32; BATCH_TOKENS * ROWS];
    mapped.forward_batch(&x_batch, BATCH_TOKENS, &mut want_batch);
    streamed.forward_batch(&x_batch, BATCH_TOKENS, &mut got_batch);
    assert_close("forward_batch", &want_batch, &got_batch);
    assert_no_fallback("forward_batch", &streamed);

    let (start_row, num_rows) = (300, 500);
    let mut got_range = vec![0.0_f32; num_rows];
    streamed.forward_row_range(start_row, num_rows, &x, &mut got_range);
    assert_close(
        "forward_row_range",
        want.get(start_row..start_row + num_rows)
            .expect("range in bounds"),
        &got_range,
    );
    assert_no_fallback("forward_row_range", &streamed);

    let streamed_b = streamed.clone();
    let mut got_group_a = vec![0.0_f32; ROWS];
    let mut got_group_b = vec![0.0_f32; ROWS];
    flm_model::reset_matmul_telemetry();
    QuantLinear::forward_group(
        [&streamed, &streamed_b],
        &x,
        1,
        [&mut got_group_a, &mut got_group_b],
    );
    assert_eq!(flm_model::qmv_invocations(), 2);
    assert_close("forward_group decode a", &want, &got_group_a);
    assert_close("forward_group decode b", &want, &got_group_b);

    let mut got_group_batch_a = vec![0.0_f32; BATCH_TOKENS * ROWS];
    let mut got_group_batch_b = vec![0.0_f32; BATCH_TOKENS * ROWS];
    flm_model::reset_matmul_telemetry();
    QuantLinear::forward_group(
        [&streamed, &streamed_b],
        &x_batch,
        BATCH_TOKENS,
        [&mut got_group_batch_a, &mut got_group_batch_b],
    );
    assert_eq!(flm_model::qmm_invocations(), 2);
    assert_close("forward_group batch a", &want_batch, &got_group_batch_a);
    assert_close("forward_group batch b", &want_batch, &got_group_batch_b);
    assert_no_fallback("forward_group", &streamed);

    let mapped_expert = ExpertBundle::new(0, mapped.clone(), mapped.clone(), mapped);
    let pread_expert = ExpertBundle::new(0, streamed.clone(), streamed.clone(), streamed);
    assert!(
        mapped_expert.is_mapped(),
        "mapped expert must report is_mapped()"
    );
    assert!(
        !pread_expert.is_mapped(),
        "pread expert must report !is_mapped()"
    );
    let mapped_ref = mapped_expert.as_bundle_ref();
    assert_eq!(
        pread_expert.bundle_bytes(),
        mapped_ref.total_bytes(),
        "bundle_bytes must match ExpertBundleRef::total_bytes"
    );
    let mut want_bundle = vec![0u8; mapped_ref.total_bytes()];
    let want_written = mapped_ref.copy_to(&mut want_bundle);
    let mut got_bundle = vec![0u8; pread_expert.bundle_bytes()];
    let got_written = pread_expert
        .copy_bundle_bytes_into(&mut got_bundle)
        .expect("copy_bundle_bytes_into");
    assert_eq!(want_written, got_written, "bundle written length mismatch");
    assert_eq!(
        want_bundle, got_bundle,
        "pread ExpertBundle::copy_bundle_bytes_into must match mapped ExpertBundleRef::copy_to byte-for-byte"
    );
    assert_no_fallback("expert.up_proj", &pread_expert.up_proj);
    assert_no_fallback("expert.gate_proj", &pread_expert.gate_proj);
    assert_no_fallback("expert.down_proj", &pread_expert.down_proj);
}
