# Golden chat-template renders

Reference renders of [`models/edge0-8b/chat_template.jinja`](../../../../../models/edge0-8b/chat_template.jinja),
one file per case, compared byte-for-byte by `tests/test_chat_template.rs`.

**Provenance.** Generated on 2026-09-16 from the Rust renderer at the moment its
`minijinja` differential tests passed byte-for-byte on all seven cases — that differential was the
last thing `minijinja` was used for, and the dependency was removed in the same change. The goldens
therefore encode the upstream Jinja template's behaviour, captured before the oracle was retired.

**Regenerating.** `FLM_UPDATE_GOLDEN=1 cargo test -p flm-tokenizer --test test_chat_template`. Do this
only when the template itself changes, and review the diff: these files are the definition of correct
output, so an unreviewed regeneration silently redefines correctness. A missing golden fails the test
loudly rather than being recreated on the fly.

**Re-deriving independently.** To confirm the goldens against upstream rather than against ourselves,
render the same seven cases with `transformers` offline (the opt-in, out-of-band job of TODO L32.11)
and diff. That closes the one circularity left here: the goldens were captured from our renderer, at a
point where it agreed with a Jinja engine, and never since checked against a third party.
