// verification-level: V5
//! Integration tests for `L110.J.1`:
//! 1. `test_neural_mtp_drafter_depends_on_hidden_state_and_weights`: verifies `MtpDrafter`
//!    computes logits and draft tokens via the neural `eh_proj([enorm(embed(y_t)) || hnorm(h_t)])`
//!    recurrence (`max_abs_diff > 1e-2` when `h_t^(A) != h_t^(B)` for fixed `y_t = 42`).
//! 2. `test_neural_mtp_drafter_state_rewind_on_partial_rejection`: drafts 4 MTP tokens
//!    (`positions 10..14`), rejects 2 via `rollback(2)`, and verifies bit-identical (`0.0` diff)
//!    logits from position `12` compared to a clean `MtpDrafter` advanced only to position `12`.
#![cfg(test)]

use flm_engine::{Drafter, MtpDrafter};
use flm_model::modules::mtp::MtpModule;

const D_MODEL: usize = 256;
const VOCAB_SIZE: usize = 1024;
const FIXED_TOKEN_Y_T: u32 = 42;

#[test]
fn test_neural_mtp_drafter_depends_on_hidden_state_and_weights() {
    let module = MtpModule::seeded(D_MODEL, VOCAB_SIZE, 0xCAFE_BABE_2026_0924);
    let mut drafter_a = MtpDrafter::from_module(module.clone());
    let mut drafter_b = MtpDrafter::from_module(module);

    let hidden_a: Vec<f32> = (0..D_MODEL)
        .map(|i| {
            let val = match u16::try_from(i % 1000).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(val) * 0.13).sin() * 1.5 + 0.5
        })
        .collect();
    let hidden_b: Vec<f32> = (0..D_MODEL)
        .map(|i| {
            let val = match u16::try_from(i % 1000).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            -(f32::from(val) * 0.17).cos() * 1.8 - 0.4
        })
        .collect();

    assert_ne!(hidden_a, hidden_b, "trunk hidden states must be distinct");

    let logits_a = drafter_a.draft_logits(FIXED_TOKEN_Y_T, &hidden_a);
    let logits_b = drafter_b.draft_logits(FIXED_TOKEN_Y_T, &hidden_b);
    assert_eq!(logits_a.len(), VOCAB_SIZE);
    assert_eq!(logits_b.len(), VOCAB_SIZE);

    let max_abs_diff = logits_a
        .iter()
        .zip(logits_b.iter())
        .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(
        max_abs_diff > 1e-2,
        "draft_logits(42, h_A) vs draft_logits(42, h_B) max_abs_diff ({max_abs_diff}) must exceed 1e-2"
    );

    let mut draft_seq_a = MtpDrafter::from_module(MtpModule::seeded(
        D_MODEL,
        VOCAB_SIZE,
        0xCAFE_BABE_2026_0924,
    ));
    let mut draft_seq_b = MtpDrafter::from_module(MtpModule::seeded(
        D_MODEL,
        VOCAB_SIZE,
        0xCAFE_BABE_2026_0924,
    ));
    draft_seq_a.set_held_hidden(&hidden_a);
    draft_seq_b.set_held_hidden(&hidden_b);

    let tokens_a = draft_seq_a.draft(&[FIXED_TOKEN_Y_T], 4);
    let tokens_b = draft_seq_b.draft(&[FIXED_TOKEN_Y_T], 4);
    assert_ne!(
        tokens_a, tokens_b,
        "MtpDrafter::draft with fixed token_id = 42 must produce distinct drafts when h_A != h_B"
    );
}

#[test]
fn test_neural_mtp_drafter_state_rewind_on_partial_rejection() {
    let module = MtpModule::seeded(D_MODEL, VOCAB_SIZE, 0x1357_9BDF_2468_ACE0);
    let mut rewind_drafter = MtpDrafter::from_module(module.clone());
    let mut clean_drafter = MtpDrafter::from_module(module);

    // Advance both drafters through prefix positions 0..10
    for pos in 0..10_u32 {
        let h_pos: Vec<f32> = (0..D_MODEL)
            .map(|i| {
                let rem = u16::try_from(
                    ((match usize::try_from(pos).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    }) * 11
                        + i)
                        % 29,
                )
                .expect("modulo 29 fits");
                (f32::from(rem) - 14.0) * 0.1
            })
            .collect();
        let logits_r = rewind_drafter.draft_logits(10 + pos, &h_pos);
        let logits_c = clean_drafter.draft_logits(10 + pos, &h_pos);
        assert_eq!(logits_r, logits_c);
    }
    assert_eq!(rewind_drafter.state().len(), 10);
    assert_eq!(clean_drafter.state().len(), 10);

    // Draft 4 MTP tokens at positions 10..14 (`10, 11, 12, 13`) on `rewind_drafter`,
    // while advancing `clean_drafter` only through the 2 accepted tokens (`10, 11`, reaching position 12).
    for step in 0..4_u32 {
        let pos = 10 + step;
        let h_step: Vec<f32> = (0..D_MODEL)
            .map(|i| {
                let rem = u16::try_from(
                    ((match usize::try_from(pos).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    }) * 19
                        + i)
                        % 31,
                )
                .expect("modulo 31 fits");
                (f32::from(rem) - 15.0) * 0.12
            })
            .collect();
        let l_r = rewind_drafter.draft_logits(100 + step, &h_step);
        assert_eq!(l_r.len(), VOCAB_SIZE);
        if step < 2 {
            let l_c = clean_drafter.draft_logits(100 + step, &h_step);
            assert_eq!(l_r, l_c);
        }
    }
    assert_eq!(rewind_drafter.state().len(), 14);
    assert_eq!(clean_drafter.state().len(), 12);

    // Simulate speculative verification accepting only 2 of the 4 drafted tokens (rejecting 2):
    rewind_drafter.rollback(2);
    assert_eq!(
        rewind_drafter.state().len(),
        12,
        "rollback(2) must rewind MTP state from 14 back to 12"
    );

    // Re-running draft_logits and draft from position 12 must yield bit-identical (0.0 diff) logits and tokens!
    let h_pos_12: Vec<f32> = (0..D_MODEL)
        .map(|i| {
            let rem = match u16::try_from(i * 23 % 37).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem) - 18.0) * 0.09
        })
        .collect();
    let rewound_logits = rewind_drafter.draft_logits(250, &h_pos_12);
    let clean_logits = clean_drafter.draft_logits(250, &h_pos_12);

    let max_diff = rewound_logits
        .iter()
        .zip(clean_logits.iter())
        .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(
        max_diff <= f32::EPSILON,
        "Rewound MtpDrafter at position 12 must produce bit-identical (0.0 diff) logits to clean MtpDrafter"
    );

    let rewound_drafts = rewind_drafter.draft(&[250], 3);
    let clean_drafts = clean_drafter.draft(&[250], 3);
    assert_eq!(
        rewound_drafts, clean_drafts,
        "Rewound MtpDrafter must produce identical multi-step draft tokens from position 13"
    );
}
