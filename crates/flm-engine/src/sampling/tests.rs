use fast_rands::{Rand, RomuDuoJrRand};

use super::*;

#[test]
fn test_top_p_retains_crossing_token() {
    let mut logits = [10.0, 8.75, 8.0];
    mask_logits(&mut logits, 1.0, None, Some(0.6));
    assert!((logits[0] - 10.0f32).abs() < 1e-5);
    assert!(logits[1].is_infinite() && logits[1].is_sign_negative());
    assert!(logits[2].is_infinite() && logits[2].is_sign_negative());
    let mut logits2 = [10.0, 8.75, 8.0];
    mask_logits(&mut logits2, 1.0, None, Some(0.8));
    assert!((logits2[0] - 10.0f32).abs() < 1e-5);
    assert!((logits2[1] - 8.75f32).abs() < 1e-5);
    assert!(logits2[2].is_infinite() && logits2[2].is_sign_negative());
}

#[test]
fn test_top_p_all_equal() {
    let mut logits = [1.0, 1.0, 1.0, 1.0];
    mask_logits(&mut logits, 1.0, None, Some(0.5));
    let valid_count = logits.iter().filter(|&&v| v > f32::NEG_INFINITY).count();
    assert_eq!(valid_count, 2);
}

#[test]
fn test_sampling_workspace_bit_identical_and_zero_alloc() {
    let vocab_size = 512;
    let mut ws = SamplingWorkspace::new(vocab_size);
    let mut warmup = vec![1.0f32; vocab_size];
    ws.mask_logits(&mut warmup, 0.8, Some(32), Some(0.9));
    let (cap_seen, cap_indexed, cap_snapshot) = (
        ws.seen_bitset.capacity(),
        ws.indexed_vals.capacity(),
        ws.chain_snapshot.capacity(),
    );
    let mut rng = RomuDuoJrRand::with_seed(12345);
    let history: Vec<u32> = (0..24)
        .map(|_step| u32::try_from(rng.next() % (vocab_size as u64)).expect("vocab fits u32"))
        .collect();
    for step in 0..30 {
        let base_logits: Vec<f32> = (0..vocab_size)
            .map(|i| {
                let rem = u16::try_from(rng.next() % 10000).expect("remainder fits in u16");
                let r = f32::from(rem) / 1000.0 - 5.0;
                if i % 37 == 0 { r + 3.5 } else { r }
            })
            .collect();
        let greedy_ref = sample_greedy(&base_logits).expect("greedy ref");
        let mut logits_greedy = base_logits.clone();
        let greedy_opts = SamplingOptions {
            temperature: 0.0,
            greedy: true,
            ..Default::default()
        };
        let greedy_ws = ws
            .sample_token_step(&mut logits_greedy, &history, &greedy_opts, None, None)
            .expect("greedy ws");
        assert_eq!(greedy_ws, greedy_ref);
        let opts = SamplingOptions {
            temperature: 0.85,
            top_k: Some(40),
            top_p: Some(0.92),
            repetition_penalty: Some(1.35),
            seed: Some(98765 + step),
            greedy: false,
            ..Default::default()
        };
        let (mut logits_a, mut logits_b) = (base_logits.clone(), base_logits);
        let tok_ws = ws
            .sample_token_step(&mut logits_a, &history, &opts, None, None)
            .expect("tok_ws");
        let tok_standalone =
            sample_token_step(&mut logits_b, &history, &opts, None, None).expect("tok_standalone");
        assert_eq!(tok_ws, tok_standalone);
        for (a, b) in logits_a.iter().zip(logits_b.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "Logit distribution bit mismatch");
        }
        assert_eq!(
            (
                ws.seen_bitset.capacity(),
                ws.indexed_vals.capacity(),
                ws.chain_snapshot.capacity()
            ),
            (cap_seen, cap_indexed, cap_snapshot)
        );
    }
}

#[test]
fn sampling_options_from_generation_config_copies_penalties_and_defaults_seed() {
    let cfg = crate::GenerationConfig {
        temperature: 0.42,
        top_k: 16,
        top_p: 0.88,
        repetition_penalty: Some(1.15),
        ..Default::default()
    };
    let opts = SamplingOptions::from_generation_config(&cfg, Some(99), false);
    assert!((opts.temperature - 0.42).abs() < 1e-6);
    assert_eq!(opts.top_k, Some(16));
    assert!((opts.top_p.expect("top_p") - 0.88).abs() < 1e-6);
    assert_eq!(opts.repetition_penalty, Some(1.15));
    assert_eq!(opts.seed, Some(99));
    assert!(!opts.greedy);
}

#[test]
fn fold_history_delta_extends_incrementally_and_resets_on_epoch_bump() {
    let mut ws = SamplingWorkspace::new(256);
    let mut history = vec![3u32, 7, 3, 11];

    // First fold captures prompt history [3, 7, 3, 11] plus next token 19.
    let d0 = ws.fold_history_delta(&history, 19, 0, 256, 64);
    assert_eq!(d0.start, 0);
    assert_eq!(d0.total_len, 4);
    assert_eq!(ws.unique_history, vec![3, 7, 11, 19]);
    assert_eq!(ws.synced_epoch, 0);
    assert_eq!(ws.synced_len, 5);

    // Step 1: 19 committed into history, duplicate token 7 arrives -> delta is empty.
    history.push(19);
    let d1 = ws.fold_history_delta(&history, 7, 0, 256, 64);
    assert!(d1.is_empty());
    assert_eq!(d1.start, 4);
    assert_eq!(d1.total_len, 4);
    assert_eq!(ws.unique_history, vec![3, 7, 11, 19]);
    assert_eq!(ws.synced_len, 6);

    // Step 2: 7 committed into history, fresh token 25 arrives -> only 25 appended.
    history.push(7);
    let d2 = ws.fold_history_delta(&history, 25, 0, 256, 64);
    assert_eq!(d2.start, 4);
    assert_eq!(d2.total_len, 5);
    assert_eq!(ws.unique_history, vec![3, 7, 11, 19, 25]);
    assert_eq!(ws.synced_len, 7);

    // Epoch bump (e.g. context shift / snapshot restore / reset) even with equal-or-longer history
    // must reset unique_history and re-fold from index 0 cleanly.
    let shifted_history = vec![42u32, 43, 44, 45, 46, 47, 48];
    let d3 = ws.fold_history_delta(&shifted_history, 42, 1, 256, 64);
    assert_eq!(d3.start, 0);
    assert_eq!(d3.total_len, 7);
    assert_eq!(ws.unique_history, vec![42, 43, 44, 45, 46, 47, 48]);
    assert_eq!(ws.synced_epoch, 1);
    assert_eq!(ws.synced_len, 8);

    // Shorter history under same epoch (e.g. step retry before commit) also resets safely.
    let shorter = vec![9u32, 10];
    let d4 = ws.fold_history_delta(&shorter, 11, 1, 256, 64);
    assert_eq!(d4.start, 0);
    assert_eq!(d4.total_len, 3);
    assert_eq!(ws.unique_history, vec![9, 10, 11]);
    assert_eq!(ws.synced_len, 3);
}
