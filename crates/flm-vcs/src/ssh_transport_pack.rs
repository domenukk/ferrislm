//! Pure-Rust Git `PACKv2` zlib packfile builder/unpacker and delta engine.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
};

use sha1_smol::Sha1;

use crate::engine::VcsError;
pub use crate::{
    git_smart_http::{
        MAX_GIT_HTTP_BODY_BYTES, SharedRemoteFileMap, build_smart_http_info_refs_advertisement,
        build_smart_http_upload_pack_request, decode_chunked_http_body, negotiate_smart_http_clone,
        parse_smart_http_info_refs, push_via_smart_http, spawn_loopback_smart_http_git_server,
    },
    ssh_wire_keys::{
        build_ed25519_pub_wire, decode_hex_sha1, derive_ed25519_public_key_from_seed,
        extract_ed25519_seed_and_pubkey_from_openssh_pem, find_subslice, git_object_sha1, hex_sha1,
        io_err, parse_first_pkt_line_sha1, read_u32_be, read_wire_bytes, write_wire_bytes,
    },
};

const OBJ_COMMIT: u8 = 1;
const OBJ_TREE: u8 = 2;
const OBJ_BLOB: u8 = 3;
const OBJ_OFS_DELTA: u8 = 6;
const OBJ_REF_DELTA: u8 = 7;
const PACK_HEADER_BYTES: usize = 12;
const SHA1_DIGEST_BYTES: usize = 20;
const MAX_PACK_OBJECT_COUNT: usize = 100_000;
const MAX_PACK_TREE_DEPTH: usize = jj_tree_sync::MAX_GIT_TREE_DEPTH;
const MAX_PACK_ENTRY_COUNT: usize = jj_tree_sync::MAX_GIT_TREE_ENTRIES;
const MAX_PACK_TOTAL_UNPACKED_BYTES: usize = 256 * 1024 * 1024;
const GIT_TREE_MODE_REGULAR: &str = "100644";
const GIT_TREE_MODE_DIR: &str = "40000";
const GIT_TREE_MODE_DIR_PADDED: &str = "040000";

/// Builds a Git `PACKv2` stream containing the given `path -> file_bytes` map as a single root
/// commit (`refs/heads/main`) with flat or nested tree entries.
///
/// Used both by deterministic tests and by virtual-to-packfile conversion.
///
/// # Errors
///
/// Returns [`VcsError`] if packfile serialization or path/depth validation fails.
pub fn build_packv2_from_files(
    files: &BTreeMap<String, Vec<u8>>,
    commit_message: &str,
) -> Result<([u8; 20], Vec<u8>), VcsError> {
    if files.len() > MAX_PACK_ENTRY_COUNT {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "Pack file entry count {} exceeds max {MAX_PACK_ENTRY_COUNT}",
                files.len()
            ),
        });
    }
    let mut sorted_entries: Vec<(&str, &[u8])> = Vec::with_capacity(files.len());
    for (path, content) in files {
        let valid_rel = crate::git_clone::validate_remote_relative_path(path)?;
        sorted_entries.push((valid_rel, content.as_slice()));
    }
    sorted_entries.sort_by_key(|(a, _)| *a);

    let mut objects: Vec<(u8, Vec<u8>)> = Vec::new();
    let root_tree_sha = build_tree_recursive(&sorted_entries, 0, 0, &mut objects)?;

    let tree_hex = hex_sha1(&root_tree_sha);
    let commit_body = format!(
        "tree {tree_hex}\nauthor ferrisLM <vcs@ferrislm.local> 1700000000 +0000\ncommitter ferrisLM <vcs@ferrislm.local> 1700000000 +0000\n\n{commit_message}\n"
    )
    .into_bytes();
    let commit_sha = git_object_sha1("commit", &commit_body);
    objects.push((OBJ_COMMIT, commit_body));

    let mut pack = Vec::with_capacity(512);
    pack.extend_from_slice(b"PACK");
    pack.extend_from_slice(&2u32.to_be_bytes());
    let count = u32::try_from(objects.len()).map_err(|err| VcsError::InvalidOperation {
        detail: format!("Pack object count overflow: {err}"),
    })?;
    pack.extend_from_slice(&count.to_be_bytes());

    for (obj_type, raw_data) in &objects {
        encode_pack_entry_header(&mut pack, *obj_type, raw_data.len());
        let compressed = miniz_oxide::deflate::compress_to_vec_zlib(raw_data, 6);
        pack.extend_from_slice(&compressed);
    }

    let mut sha1 = Sha1::new();
    sha1.update(&pack);
    let checksum = sha1.digest().bytes();
    pack.extend_from_slice(&checksum);

    Ok((commit_sha, pack))
}

fn pack_tree_entry_cmp(a_name: &str, a_is_dir: bool, b_name: &str, b_is_dir: bool) -> Ordering {
    let a_bytes = a_name.as_bytes();
    let b_bytes = b_name.as_bytes();
    let common = a_bytes.len().min(b_bytes.len());
    for idx in 0..common {
        match a_bytes.get(idx).cmp(&b_bytes.get(idx)) {
            Ordering::Equal => {}
            non_eq => return non_eq,
        }
    }
    let a_next = if a_bytes.len() > common {
        a_bytes.get(common).copied()
    } else if a_is_dir {
        Some(b'/')
    } else {
        None
    };
    let b_next = if b_bytes.len() > common {
        b_bytes.get(common).copied()
    } else if b_is_dir {
        Some(b'/')
    } else {
        None
    };
    a_next.cmp(&b_next)
}

fn build_tree_recursive(
    entries_slice: &[(&str, &[u8])],
    prefix_len: usize,
    depth: usize,
    objects: &mut Vec<(u8, Vec<u8>)>,
) -> Result<[u8; 20], VcsError> {
    if depth > MAX_PACK_TREE_DEPTH {
        return Err(VcsError::InvalidOperation {
            detail: format!("Git tree depth {depth} exceeds max {MAX_PACK_TREE_DEPTH}"),
        });
    }
    let mut tree_entries: Vec<(String, bool, &'static str, [u8; 20])> = Vec::new();
    let mut idx = 0usize;
    while let Some(&(full_path, content)) = entries_slice.get(idx) {
        let Some(rel_str) = full_path.get(prefix_len..) else {
            idx += 1;
            continue;
        };
        if let Some((dir_name, _rest)) = rel_str.split_once('/') {
            let next_prefix_len = prefix_len + dir_name.len() + 1;
            let Some(dir_prefix) = full_path.get(..next_prefix_len) else {
                idx += 1;
                continue;
            };
            let mut group_end = idx + 1;
            while let Some(&(cand_path, _)) = entries_slice.get(group_end) {
                if cand_path.starts_with(dir_prefix) {
                    group_end += 1;
                } else {
                    break;
                }
            }
            let group = entries_slice.get(idx..group_end).unwrap_or(&[]);
            let child_sha = build_tree_recursive(group, next_prefix_len, depth + 1, objects)?;
            tree_entries.push((dir_name.to_owned(), true, GIT_TREE_MODE_DIR, child_sha));
            idx = group_end;
        } else {
            let blob_sha = git_object_sha1("blob", content);
            objects.push((OBJ_BLOB, content.to_vec()));
            tree_entries.push((rel_str.to_owned(), false, GIT_TREE_MODE_REGULAR, blob_sha));
            idx += 1;
        }
    }

    tree_entries.sort_by(|(a_name, a_dir, _, _), (b_name, b_dir, _, _)| {
        pack_tree_entry_cmp(a_name, *a_dir, b_name, *b_dir)
    });

    let mut tree_raw = Vec::new();
    for (name, _is_dir, mode, sha) in tree_entries {
        tree_raw.extend_from_slice(mode.as_bytes());
        tree_raw.push(b' ');
        tree_raw.extend_from_slice(name.as_bytes());
        tree_raw.push(0);
        tree_raw.extend_from_slice(&sha);
    }
    let tree_sha = git_object_sha1("tree", &tree_raw);
    objects.push((OBJ_TREE, tree_raw));
    Ok(tree_sha)
}

fn account_unpacked_bytes(total: &mut usize, added: usize) -> Result<(), VcsError> {
    *total = total
        .checked_add(added)
        .filter(|&sum| sum <= MAX_PACK_TOTAL_UNPACKED_BYTES)
        .ok_or_else(|| VcsError::InvalidOperation {
            detail: format!(
                "Git PACKv2 cumulative unpacked bytes exceed max {MAX_PACK_TOTAL_UNPACKED_BYTES}"
            ),
        })?;
    Ok(())
}

fn record_resolved_pack_object(
    by_offset: &mut BTreeMap<usize, (u8, Vec<u8>, [u8; 20])>,
    by_sha1: &mut BTreeMap<[u8; 20], (u8, Vec<u8>)>,
    total_unpacked_bytes: &mut usize,
    entry_offset: usize,
    obj_type: u8,
    data: Vec<u8>,
) -> Result<(), VcsError> {
    account_unpacked_bytes(total_unpacked_bytes, data.len())?;
    let type_name = match obj_type {
        OBJ_COMMIT => "commit",
        OBJ_TREE => "tree",
        _ => "blob",
    };
    let sha = git_object_sha1(type_name, &data);
    let _prev_off = by_offset.insert(entry_offset, (obj_type, data.clone(), sha));
    let _prev_sha = by_sha1.insert(sha, (obj_type, data));
    Ok(())
}

fn resolve_pending_pack_deltas(state: &mut PackDecodeState) -> Result<(), VcsError> {
    let mut pending_ofs = std::mem::take(&mut state.pending_ofs_deltas);
    let mut pending_ref = std::mem::take(&mut state.pending_ref_deltas);
    let mut progressed = true;
    while progressed && (!pending_ofs.is_empty() || !pending_ref.is_empty()) {
        progressed = false;
        let mut next_ofs = Vec::new();
        for (entry_offset, base_offset, delta_bytes) in pending_ofs {
            if let Some((base_type, base_data, _)) = state.by_offset.get(&base_offset).cloned() {
                let target = apply_git_delta(&base_data, &delta_bytes)?;
                record_resolved_pack_object(
                    &mut state.by_offset,
                    &mut state.by_sha1,
                    &mut state.total_unpacked_bytes,
                    entry_offset,
                    base_type,
                    target,
                )?;
                progressed = true;
            } else {
                next_ofs.push((entry_offset, base_offset, delta_bytes));
            }
        }
        pending_ofs = next_ofs;

        let mut next_ref = Vec::new();
        for (entry_offset, base_sha, delta_bytes) in pending_ref {
            if let Some((base_type, base_data)) = state.by_sha1.get(&base_sha).cloned() {
                let target = apply_git_delta(&base_data, &delta_bytes)?;
                record_resolved_pack_object(
                    &mut state.by_offset,
                    &mut state.by_sha1,
                    &mut state.total_unpacked_bytes,
                    entry_offset,
                    base_type,
                    target,
                )?;
                progressed = true;
            } else {
                next_ref.push((entry_offset, base_sha, delta_bytes));
            }
        }
        pending_ref = next_ref;
    }
    if !pending_ofs.is_empty() || !pending_ref.is_empty() {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "Git PACKv2 contains unresolved delta objects (ofs={}, ref={})",
                pending_ofs.len(),
                pending_ref.len()
            ),
        });
    }
    Ok(())
}

struct PackDecodeState {
    by_offset: BTreeMap<usize, (u8, Vec<u8>, [u8; 20])>,
    by_sha1: BTreeMap<[u8; 20], (u8, Vec<u8>)>,
    pending_ofs_deltas: Vec<(usize, usize, Vec<u8>)>,
    pending_ref_deltas: Vec<(usize, [u8; 20], Vec<u8>)>,
    total_unpacked_bytes: usize,
}

fn decode_single_pack_entry(
    pack: &[u8],
    cursor: &mut usize,
    state: &mut PackDecodeState,
) -> Result<(), VcsError> {
    let entry_offset = *cursor;
    let (obj_type, uncompressed_size) = decode_pack_entry_header(pack, cursor)?;
    match obj_type {
        OBJ_COMMIT..=OBJ_BLOB => {
            let tail = pack.get(*cursor..).unwrap_or(&[]);
            let (inflated, consumed) = inflate_zlib_at(tail, uncompressed_size)?;
            *cursor = cursor
                .checked_add(consumed)
                .ok_or_else(|| VcsError::InvalidOperation {
                    detail: "PACKv2 cursor overflow after object inflate".to_owned(),
                })?;
            record_resolved_pack_object(
                &mut state.by_offset,
                &mut state.by_sha1,
                &mut state.total_unpacked_bytes,
                entry_offset,
                obj_type,
                inflated,
            )?;
        }
        OBJ_OFS_DELTA => {
            let neg_offset = decode_ofs_delta_distance(pack, cursor)?;
            if neg_offset == 0 || neg_offset > entry_offset {
                return Err(VcsError::InvalidOperation {
                    detail: format!(
                        "Invalid OBJ_OFS_DELTA backward distance {neg_offset} at offset {entry_offset}"
                    ),
                });
            }
            let base_offset = entry_offset - neg_offset;
            let tail = pack.get(*cursor..).unwrap_or(&[]);
            let (delta_bytes, consumed) = inflate_zlib_at(tail, uncompressed_size)?;
            *cursor = cursor
                .checked_add(consumed)
                .ok_or_else(|| VcsError::InvalidOperation {
                    detail: "PACKv2 cursor overflow after OFS_DELTA inflate".to_owned(),
                })?;
            account_unpacked_bytes(&mut state.total_unpacked_bytes, delta_bytes.len())?;
            if let Some((base_type, base_data, _)) = state.by_offset.get(&base_offset).cloned() {
                let target = apply_git_delta(&base_data, &delta_bytes)?;
                record_resolved_pack_object(
                    &mut state.by_offset,
                    &mut state.by_sha1,
                    &mut state.total_unpacked_bytes,
                    entry_offset,
                    base_type,
                    target,
                )?;
            } else {
                state
                    .pending_ofs_deltas
                    .push((entry_offset, base_offset, delta_bytes));
            }
        }
        OBJ_REF_DELTA => {
            let sha_end = cursor.checked_add(SHA1_DIGEST_BYTES).ok_or_else(|| {
                VcsError::InvalidOperation {
                    detail: "OBJ_REF_DELTA cursor overflow".to_owned(),
                }
            })?;
            let Some(sha_slice) = pack.get(*cursor..sha_end) else {
                return Err(VcsError::InvalidOperation {
                    detail: "OBJ_REF_DELTA base SHA-1 truncated".to_owned(),
                });
            };
            let mut base_sha = [0u8; SHA1_DIGEST_BYTES];
            base_sha.copy_from_slice(sha_slice);
            *cursor = sha_end;
            let tail = pack.get(*cursor..).unwrap_or(&[]);
            let (delta_bytes, consumed) = inflate_zlib_at(tail, uncompressed_size)?;
            *cursor = cursor
                .checked_add(consumed)
                .ok_or_else(|| VcsError::InvalidOperation {
                    detail: "PACKv2 cursor overflow after REF_DELTA inflate".to_owned(),
                })?;
            account_unpacked_bytes(&mut state.total_unpacked_bytes, delta_bytes.len())?;
            if let Some((base_type, base_data)) = state.by_sha1.get(&base_sha).cloned() {
                let target = apply_git_delta(&base_data, &delta_bytes)?;
                record_resolved_pack_object(
                    &mut state.by_offset,
                    &mut state.by_sha1,
                    &mut state.total_unpacked_bytes,
                    entry_offset,
                    base_type,
                    target,
                )?;
            } else {
                state
                    .pending_ref_deltas
                    .push((entry_offset, base_sha, delta_bytes));
            }
        }
        4 => {
            let tail = pack.get(*cursor..).unwrap_or(&[]);
            let (inflated, consumed) = inflate_zlib_at(tail, uncompressed_size)?;
            *cursor = cursor
                .checked_add(consumed)
                .ok_or_else(|| VcsError::InvalidOperation {
                    detail: "PACKv2 cursor overflow after tag inflate".to_owned(),
                })?;
            account_unpacked_bytes(&mut state.total_unpacked_bytes, inflated.len())?;
        }
        invalid_type => {
            return Err(VcsError::InvalidOperation {
                detail: format!("Invalid Git PACKv2 object type {invalid_type}"),
            });
        }
    }
    Ok(())
}

/// Unpacks a Git `PACKv2` byte stream (`PACK\0\0\0\x02...`) in pure Rust using `miniz_oxide`.
///
/// Resolves commits, trees, blobs, `OBJ_OFS_DELTA`, and `OBJ_REF_DELTA`, verifies the mandatory
/// 20-byte SHA-1 pack trailer, rejects cyclic/deep trees and unsafe `.git`/`.jj` paths, and
/// returns the materialized working-copy `path -> bytes` map.
///
/// # Errors
///
/// Returns [`VcsError`] if the pack header, trailer, decompression, tree safety, or size limits fail.
pub fn unpack_git_packv2_to_files(
    pack_bytes: &[u8],
) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
    let Some(pack_start) = find_subslice(pack_bytes, b"PACK\0\0\0\x02") else {
        return Err(VcsError::InvalidOperation {
            detail: "Git PACKv2 magic ('PACK\\0\\0\\0\\x02') not found in stream".to_owned(),
        });
    };
    let pack = pack_bytes
        .get(pack_start..)
        .ok_or_else(|| VcsError::InvalidOperation {
            detail: "Git PACKv2 offset out of bounds".to_owned(),
        })?;
    if pack.len() < PACK_HEADER_BYTES + SHA1_DIGEST_BYTES {
        return Err(VcsError::InvalidOperation {
            detail: "Git PACKv2 stream truncated (< 32 bytes including SHA-1 trailer)".to_owned(),
        });
    }
    let Some(&[b8, b9, b10, b11, ..]) = pack.get(8..) else {
        return Err(VcsError::InvalidOperation {
            detail: "Git PACKv2 stream truncated (< 12 bytes)".to_owned(),
        });
    };
    let num_objects = u32::from_be_bytes([b8, b9, b10, b11]) as usize;
    if num_objects > MAX_PACK_OBJECT_COUNT {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "Git PACKv2 object count {num_objects} exceeds max {MAX_PACK_OBJECT_COUNT}"
            ),
        });
    }
    let mut cursor = PACK_HEADER_BYTES;

    let mut state = PackDecodeState {
        by_offset: BTreeMap::new(),
        by_sha1: BTreeMap::new(),
        pending_ofs_deltas: Vec::new(),
        pending_ref_deltas: Vec::new(),
        total_unpacked_bytes: 0,
    };

    for _ in 0..num_objects {
        decode_single_pack_entry(pack, &mut cursor, &mut state)?;
    }

    let trailer_end =
        cursor
            .checked_add(SHA1_DIGEST_BYTES)
            .ok_or_else(|| VcsError::InvalidOperation {
                detail: "Git PACKv2 SHA-1 trailer offset overflow".to_owned(),
            })?;
    let (Some(body), Some(expected)) = (pack.get(..cursor), pack.get(cursor..trailer_end)) else {
        return Err(VcsError::InvalidOperation {
            detail: "Git PACKv2 stream truncated: missing mandatory 20-byte SHA-1 checksum trailer"
                .to_owned(),
        });
    };
    let mut sha1 = Sha1::new();
    sha1.update(body);
    let computed = sha1.digest().bytes();
    if computed != expected {
        return Err(VcsError::InvalidOperation {
            detail: "Git PACKv2 trailing SHA-1 checksum mismatch".to_owned(),
        });
    }

    resolve_pending_pack_deltas(&mut state)?;

    let mut files = BTreeMap::new();
    let commit_tree_sha = state
        .by_offset
        .values()
        .rev()
        .find(|(t, _, _)| *t == OBJ_COMMIT)
        .and_then(|(_, data, _)| parse_commit_tree_sha1(data));

    if let Some(root_sha) = commit_tree_sha {
        let mut guard = TreeExtractGuard {
            ancestors: BTreeSet::new(),
            visited_entries: 0,
            materialized_bytes: 0,
        };
        extract_tree_files("", &root_sha, 0, &state.by_sha1, &mut guard, &mut files)?;
    }
    Ok(files)
}

struct TreeExtractGuard {
    ancestors: BTreeSet<[u8; SHA1_DIGEST_BYTES]>,
    visited_entries: usize,
    materialized_bytes: usize,
}

fn parse_commit_tree_sha1(commit_bytes: &[u8]) -> Option<[u8; 20]> {
    let text = match std::str::from_utf8(commit_bytes) {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, "Commit payload is not valid UTF-8");
            return None;
        }
    };
    for line in text.lines() {
        if let Some(hex_str) = line.strip_prefix("tree ") {
            return decode_hex_sha1(hex_str.trim());
        }
    }
    None
}

fn extract_tree_files(
    prefix: &str,
    tree_sha: &[u8; 20],
    depth: usize,
    by_sha1: &BTreeMap<[u8; 20], (u8, Vec<u8>)>,
    guard: &mut TreeExtractGuard,
    out: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), VcsError> {
    if depth > MAX_PACK_TREE_DEPTH {
        return Err(VcsError::InvalidOperation {
            detail: format!("Git PACKv2 tree depth {depth} exceeds max {MAX_PACK_TREE_DEPTH}"),
        });
    }
    if !guard.ancestors.insert(*tree_sha) {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "Cyclic Git tree object {} detected in PACKv2",
                hex_sha1(tree_sha)
            ),
        });
    }
    let Some((OBJ_TREE, tree_bytes)) = by_sha1.get(tree_sha) else {
        let _removed = guard.ancestors.remove(tree_sha);
        return Err(VcsError::InvalidOperation {
            detail: format!("Missing Git tree object {} in PACKv2", hex_sha1(tree_sha)),
        });
    };
    let mut cur = 0usize;
    while let Some(rem_space) = tree_bytes.get(cur..) {
        if rem_space.is_empty() {
            break;
        }
        let Some(space_rel) = rem_space.iter().position(|&b| b == b' ') else {
            let _removed = guard.ancestors.remove(tree_sha);
            return Err(VcsError::InvalidOperation {
                detail: "Malformed Git tree entry: missing mode separator".to_owned(),
            });
        };
        let mode_slice = rem_space.get(..space_rel).unwrap_or(&[]);
        let mode = std::str::from_utf8(mode_slice).map_err(|err| VcsError::InvalidOperation {
            detail: format!("Invalid UTF-8 in Git tree entry mode: {err}"),
        })?;
        cur = cur
            .checked_add(space_rel)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| VcsError::InvalidOperation {
                detail: "Git tree entry mode offset overflow".to_owned(),
            })?;
        let Some(rem_nul) = tree_bytes.get(cur..) else {
            break;
        };
        let Some(nul_rel) = rem_nul.iter().position(|&b| b == 0) else {
            let _removed = guard.ancestors.remove(tree_sha);
            return Err(VcsError::InvalidOperation {
                detail: "Malformed Git tree entry: missing NUL filename terminator".to_owned(),
            });
        };
        let name_slice = rem_nul.get(..nul_rel).unwrap_or(&[]);
        let name = std::str::from_utf8(name_slice).map_err(|err| VcsError::InvalidOperation {
            detail: format!("Invalid UTF-8 in Git tree entry filename: {err}"),
        })?;
        if name.is_empty()
            || name == "."
            || name == ".."
            || name.contains('/')
            || name.contains('\\')
            || jj_tree_sync::is_forbidden_vcs_path_segment(name)
        {
            let _removed = guard.ancestors.remove(tree_sha);
            return Err(VcsError::InvalidOperation {
                detail: format!("Unsafe Git tree entry name '{name}' in PACKv2"),
            });
        }
        let sha_start = cur
            .checked_add(nul_rel)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| VcsError::InvalidOperation {
                detail: "Git tree entry name offset overflow".to_owned(),
            })?;
        let sha_end =
            sha_start
                .checked_add(SHA1_DIGEST_BYTES)
                .ok_or_else(|| VcsError::InvalidOperation {
                    detail: "Git tree entry SHA-1 offset overflow".to_owned(),
                })?;
        let Some(sha_slice) = tree_bytes.get(sha_start..sha_end) else {
            let _removed = guard.ancestors.remove(tree_sha);
            return Err(VcsError::InvalidOperation {
                detail: "Malformed Git tree entry: truncated 20-byte SHA-1".to_owned(),
            });
        };
        let mut entry_sha = [0u8; SHA1_DIGEST_BYTES];
        entry_sha.copy_from_slice(sha_slice);
        cur = sha_end;

        guard.visited_entries = guard
            .visited_entries
            .checked_add(1)
            .filter(|&n| n <= MAX_PACK_ENTRY_COUNT)
            .ok_or_else(|| VcsError::InvalidOperation {
                detail: format!("Git PACKv2 tree entry count exceeds max {MAX_PACK_ENTRY_COUNT}"),
            })?;

        let full_path = if prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{prefix}/{name}")
        };
        let _valid_path = crate::git_clone::validate_remote_relative_path(&full_path)?;
        if mode == GIT_TREE_MODE_DIR || mode == GIT_TREE_MODE_DIR_PADDED {
            extract_tree_files(&full_path, &entry_sha, depth + 1, by_sha1, guard, out)?;
        } else if mode == "120000" {
            let _removed = guard.ancestors.remove(tree_sha);
            return Err(VcsError::InvalidOperation {
                detail: format!("Symlink tree entry '{full_path}' rejected in remote PACKv2"),
            });
        } else if let Some((OBJ_BLOB, blob_bytes)) = by_sha1.get(&entry_sha) {
            account_unpacked_bytes(&mut guard.materialized_bytes, blob_bytes.len())?;
            let _prev = out.insert(full_path, blob_bytes.clone());
        }
    }
    let _removed = guard.ancestors.remove(tree_sha);
    Ok(())
}

fn encode_pack_entry_header(out: &mut Vec<u8>, obj_type: u8, mut size: usize) {
    let low_nibble = (size & 0x0F).to_le_bytes()[0];
    let mut first = ((obj_type & 0x07) << 4) | low_nibble;
    size >>= 4;
    if size > 0 {
        first |= 0x80;
    }
    out.push(first);
    while size > 0 {
        let mut next = (size & 0x7F).to_le_bytes()[0];
        size >>= 7;
        if size > 0 {
            next |= 0x80;
        }
        out.push(next);
    }
}

const MAX_PACK_OBJECT_BYTES: usize = 64 * 1024 * 1024;

fn decode_pack_entry_header(pack: &[u8], cursor: &mut usize) -> Result<(u8, usize), VcsError> {
    let Some(&first) = pack.get(*cursor) else {
        return Err(VcsError::InvalidOperation {
            detail: "Pack entry header truncated".to_owned(),
        });
    };
    *cursor += 1;
    let obj_type = (first >> 4) & 0x07;
    let mut size = usize::from(first & 0x0F);
    let mut shift = 4u32;
    let mut b = first;
    while (b & 0x80) != 0 {
        if shift >= usize::BITS {
            return Err(VcsError::InvalidOperation {
                detail: "Pack entry header size shift overflow".to_owned(),
            });
        }
        let Some(&next_b) = pack.get(*cursor) else {
            return Err(VcsError::InvalidOperation {
                detail: "Pack entry variable length truncated".to_owned(),
            });
        };
        b = next_b;
        *cursor += 1;
        let part =
            usize::from(b & 0x7F)
                .checked_shl(shift)
                .ok_or_else(|| VcsError::InvalidOperation {
                    detail: "Pack entry header size overflow".to_owned(),
                })?;
        size |= part;
        shift += 7;
    }
    if size > MAX_PACK_OBJECT_BYTES {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "Pack entry uncompressed size {size} exceeds max {MAX_PACK_OBJECT_BYTES}"
            ),
        });
    }
    Ok((obj_type, size))
}

fn decode_ofs_delta_distance(pack: &[u8], cursor: &mut usize) -> Result<usize, VcsError> {
    let Some(&first) = pack.get(*cursor) else {
        return Err(VcsError::InvalidOperation {
            detail: "OFS_DELTA offset truncated".to_owned(),
        });
    };
    let mut b = first;
    *cursor += 1;
    let mut offset = usize::from(b & 0x7F);
    while (b & 0x80) != 0 {
        let Some(&next_b) = pack.get(*cursor) else {
            return Err(VcsError::InvalidOperation {
                detail: "OFS_DELTA continuation truncated".to_owned(),
            });
        };
        b = next_b;
        *cursor += 1;
        offset = offset
            .checked_add(1)
            .and_then(|v| v.checked_shl(7))
            .map(|v| v | usize::from(b & 0x7F))
            .ok_or_else(|| VcsError::InvalidOperation {
                detail: "OFS_DELTA offset overflow".to_owned(),
            })?;
    }
    Ok(offset)
}

fn inflate_zlib_at(input: &[u8], expected_size: usize) -> Result<(Vec<u8>, usize), VcsError> {
    use miniz_oxide::inflate::{
        TINFLStatus,
        core::{DecompressorOxide, decompress, inflate_flags},
    };

    if expected_size > MAX_PACK_OBJECT_BYTES {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "Zlib expected object size {expected_size} exceeds max {MAX_PACK_OBJECT_BYTES}"
            ),
        });
    }

    let mut decomp = DecompressorOxide::new();
    let initial_cap = expected_size.clamp(64, 16 * 1024 * 1024);
    let mut out = vec![0u8; initial_cap];
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;

    loop {
        let flags = inflate_flags::TINFL_FLAG_PARSE_ZLIB_HEADER
            | inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF
            | inflate_flags::TINFL_FLAG_HAS_MORE_INPUT;
        let in_slice = input.get(in_pos..).unwrap_or(&[]);
        let (status, consumed, produced) =
            decompress(&mut decomp, in_slice, &mut out, out_pos, flags);
        in_pos += consumed;
        out_pos += produced;
        match status {
            TINFLStatus::Done => {
                out.truncate(out_pos);
                return Ok((out, in_pos));
            }
            TINFLStatus::HasMoreOutput => {
                if out_pos > MAX_PACK_OBJECT_BYTES || out.len() >= MAX_PACK_OBJECT_BYTES {
                    return Err(VcsError::InvalidOperation {
                        detail: format!(
                            "Zlib decompressed object exceeds max {MAX_PACK_OBJECT_BYTES} bytes"
                        ),
                    });
                }
                let next_len = out.len().saturating_mul(2).clamp(64, MAX_PACK_OBJECT_BYTES);
                out.resize(next_len, 0);
            }
            _ => {
                return Err(VcsError::InvalidOperation {
                    detail: format!("Zlib decompression failed in PACKv2: {status:?}"),
                });
            }
        }
    }
}

fn apply_git_delta(base: &[u8], delta: &[u8]) -> Result<Vec<u8>, VcsError> {
    let mut cur = 0usize;
    let src_len = read_delta_varint(delta, &mut cur)?;
    if src_len != base.len() {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "Git PACKv2 delta base size mismatch: expected {src_len} bytes, got {}",
                base.len()
            ),
        });
    }
    let dst_len = read_delta_varint(delta, &mut cur)?;
    if dst_len > MAX_PACK_OBJECT_BYTES {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "Git PACKv2 delta target size {dst_len} exceeds max {MAX_PACK_OBJECT_BYTES}"
            ),
        });
    }
    let mut out = Vec::with_capacity(dst_len.min(16 * 1024 * 1024));
    while let Some(&cmd) = delta.get(cur) {
        cur += 1;
        if (cmd & 0x80) != 0 {
            let mut cp_off = 0usize;
            let mut cp_size = 0usize;
            for i in 0..4 {
                if (cmd & (1 << i)) != 0
                    && let Some(&b) = delta.get(cur)
                {
                    cp_off |= usize::from(b) << (i * 8);
                    cur += 1;
                }
            }
            for i in 0..3 {
                if (cmd & (0x10 << i)) != 0
                    && let Some(&b) = delta.get(cur)
                {
                    cp_size |= usize::from(b) << (i * 8);
                    cur += 1;
                }
            }
            if cp_size == 0 {
                cp_size = 0x10000;
            }
            let Some(cp_end) = cp_off.checked_add(cp_size) else {
                return Err(VcsError::InvalidOperation {
                    detail: "Git PACKv2 delta copy offset overflow".to_owned(),
                });
            };
            let Some(src_slice) = base.get(cp_off..cp_end) else {
                return Err(VcsError::InvalidOperation {
                    detail: "Git PACKv2 delta copy command out of base object bounds".to_owned(),
                });
            };
            if out.len().saturating_add(src_slice.len()) > MAX_PACK_OBJECT_BYTES {
                return Err(VcsError::InvalidOperation {
                    detail: format!(
                        "Git PACKv2 delta output exceeds max {MAX_PACK_OBJECT_BYTES} bytes"
                    ),
                });
            }
            out.extend_from_slice(src_slice);
        } else if cmd > 0 {
            let len = usize::from(cmd);
            let Some(ins_end) = cur.checked_add(len) else {
                return Err(VcsError::InvalidOperation {
                    detail: "Git PACKv2 delta insert offset overflow".to_owned(),
                });
            };
            let Some(ins_slice) = delta.get(cur..ins_end) else {
                return Err(VcsError::InvalidOperation {
                    detail: "Git PACKv2 delta insert command truncated".to_owned(),
                });
            };
            if out.len().saturating_add(ins_slice.len()) > MAX_PACK_OBJECT_BYTES {
                return Err(VcsError::InvalidOperation {
                    detail: format!(
                        "Git PACKv2 delta output exceeds max {MAX_PACK_OBJECT_BYTES} bytes"
                    ),
                });
            }
            out.extend_from_slice(ins_slice);
            cur = ins_end;
        } else {
            return Err(VcsError::InvalidOperation {
                detail: "Git PACKv2 delta reserved opcode 0x00 encountered".to_owned(),
            });
        }
    }
    if out.len() != dst_len {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "Git PACKv2 delta target size mismatch: expected {dst_len} bytes, produced {}",
                out.len()
            ),
        });
    }
    Ok(out)
}

fn read_delta_varint(buf: &[u8], cur: &mut usize) -> Result<usize, VcsError> {
    let mut val = 0usize;
    let mut shift = 0u32;
    while let Some(&b) = buf.get(*cur) {
        if shift >= usize::BITS {
            return Err(VcsError::InvalidOperation {
                detail: "Git PACKv2 delta varint shift overflow".to_owned(),
            });
        }
        *cur += 1;
        let part =
            usize::from(b & 0x7F)
                .checked_shl(shift)
                .ok_or_else(|| VcsError::InvalidOperation {
                    detail: "Git PACKv2 delta varint overflow".to_owned(),
                })?;
        val |= part;
        if (b & 0x80) == 0 {
            break;
        }
        shift += 7;
    }
    Ok(val)
}
