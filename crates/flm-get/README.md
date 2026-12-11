# `flm-get`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Model repository discovery, `hf://` and `ollama://` registry pulls, and resumable Range downloader for `ferrisLM`.

## Overview

`flm-get` is GPU-free and manages checkpoint discovery, resumable downloads, digest verification, and on-the-fly bundle alignment:

- **Universal source URIs (`uri.rs`, `hub.rs`, `ollama.rs`)**: Resolves Hugging Face (`hf://<org>/<repo>[:<QUANT>]` with split-shard collection and sibling `mmproj` pairing), Ollama registries (`ollama://[<host>/][<ns>/]<model>[:<tag>]` with SHA-256 layer verification and Go-template translation), `ModelScope`, and custom mirrors via typed identifiers (`HubSource`, `RepoId`, `HubProvider`, `Revision`).
- **Async resumable HTTP Range transfers (`client/`)**: Streams `206 Partial Content` byte ranges into `.part` staging files with non-blocking `spawn_blocking` disk writes, `ETag` / `If-Range` validation, aggregate low-speed floors, bounded retry backoff, and single-flight `ActiveRepoDownloadGuard` deduplication.
- **16 KiB `StreamingBundleIngestor` (`bundle_ingest/`, `StreamTransposePolicy`)**: Scatters streamed `.safetensors` layer strips directly into 16,384-byte-aligned `EXPERT_BUNDLE_PACKED` offsets at `1.00x` disk space (`flm download --stream-transpose`) with atomic `.repack.cursor` crash recovery.
- **Verified catalogue markers**: Writes `.flm_verified.json` SHA-256 manifests and `.downloading` / `.failed` lifecycle markers so interrupted transfers never expose partial files.

## Getting Started

```rust
use flm_get::{HubProvider, RepoId, Revision};

let repo = RepoId::parse("Edge0/Edge0-8B-A1B-preview").unwrap();
assert_eq!(repo.owner(), "Edge0");
assert_eq!(repo.name(), "Edge0-8B-A1B-preview");
assert_eq!(Revision::default().as_str(), "main");
assert_eq!(HubProvider::default(), HubProvider::HuggingFace);
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
