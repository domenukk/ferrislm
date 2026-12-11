// verification-level: V5
//! Contract test for `L67.2.1`: [`gpu_compute::ComputeDevice::enqueue_read`] and
//! [`gpu_compute::ComputeDevice::poll_read`] are **required** trait methods.
//!
//! A default implementation would let any backend inherit a synchronous, blocking readback by
//! omission, which blocks the thread natively and hard-errors on `wasm32`. This test reads the
//! trait definition and fails if either method regrows a default body.
#![cfg(test)]

use std::{fs, path::PathBuf};

/// Location of the trait definition, relative to the crate manifest directory.
const DEVICE_SOURCE_RELATIVE_PATH: &str = "src/device/mod.rs";

/// Declaration that opens the trait whose methods are under contract.
const TRAIT_DECLARATION: &str = "pub trait ComputeDevice";

/// Failure message when the crate source cannot be read.
const ERR_READ_DEVICE_SOURCE: &str = "read crates/gpu-compute/src/device/mod.rs";

/// Failure message when the trait declaration is absent from the source.
const ERR_TRAIT_MISSING: &str = "`pub trait ComputeDevice` not found in src/device/mod.rs";

/// A method that must be declared without a body, with the message reported when it is absent.
struct RequiredMethod {
    /// Opening text of the method declaration.
    signature: &'static str,
    /// Failure message when `signature` is absent from the trait body.
    missing: &'static str,
}

/// Method signatures that must be declared without a body.
const REQUIRED_METHODS: [RequiredMethod; 2] = [
    RequiredMethod {
        signature: "fn enqueue_read(",
        missing: "`fn enqueue_read(` not found in `pub trait ComputeDevice`",
    },
    RequiredMethod {
        signature: "fn poll_read(",
        missing: "`fn poll_read(` not found in `pub trait ComputeDevice`",
    },
];

/// Separator that ends one trait method declaration and begins the next.
const METHOD_SEPARATOR: &str = "\n    fn ";

/// Terminator of a method declaration that carries no default body.
const DECLARATION_TERMINATOR: char = ';';

/// Opening brace of a default method body.
const DEFAULT_BODY_OPENER: char = '{';

/// Process-wide readback cache that only a default implementation needs.
const DEFAULT_QUEUE_SYMBOL: &str = "DEFAULT_READBACK_QUEUE";

fn device_source() -> Result<String, String> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(DEVICE_SOURCE_RELATIVE_PATH);
    fs::read_to_string(path).map_err(|e| format!("{ERR_READ_DEVICE_SOURCE}: {e}"))
}

/// Returns the text of the trait method declaration introduced by `method`.
fn declaration_of<'a>(source: &'a str, method: &RequiredMethod) -> Result<&'a str, String> {
    let trait_start = source
        .find(TRAIT_DECLARATION)
        .ok_or_else(|| ERR_TRAIT_MISSING.to_owned())?;
    let trait_body = &source[trait_start..];
    let signature_start = trait_body
        .find(method.signature)
        .ok_or_else(|| method.missing.to_owned())?;
    let declaration = &trait_body[signature_start..];
    let declaration_end = declaration
        .find(METHOD_SEPARATOR)
        .unwrap_or(declaration.len());
    Ok(&declaration[..declaration_end])
}

#[test]
fn enqueue_read_and_poll_read_are_required_trait_methods() -> Result<(), String> {
    let source = device_source()?;
    for method in &REQUIRED_METHODS {
        let signature = method.signature;
        let declaration = declaration_of(&source, method)?;
        let terminator = declaration.find(DECLARATION_TERMINATOR);
        let body_opener = declaration.find(DEFAULT_BODY_OPENER);
        assert!(
            terminator.is_some(),
            "`{signature}` has no `{DECLARATION_TERMINATOR}` terminator: it is not a required \
             trait method (L67.2.1)"
        );
        if let (Some(terminator_at), Some(body_at)) = (terminator, body_opener) {
            assert!(
                terminator_at < body_at,
                "`{signature}` still has a default body: every backend that omits it silently \
                 inherits a blocking readback (L67.2.1)"
            );
        }
    }
    Ok(())
}

#[test]
fn no_process_wide_default_readback_cache_remains() -> Result<(), String> {
    assert!(
        !device_source()?.contains(DEFAULT_QUEUE_SYMBOL),
        "`{DEFAULT_QUEUE_SYMBOL}` still exists: the removed default implementation cached \
         synchronous reads in a process-wide map (L67.2.1)"
    );
    Ok(())
}
