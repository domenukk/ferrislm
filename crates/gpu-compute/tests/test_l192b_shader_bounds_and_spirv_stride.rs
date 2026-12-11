// verification-level: V5
//! `L192.B` integration tests closing `L188.M(a)` (typed programmatic [`WgpuShaderBoundsPolicy`])
//! and `L188.M(d)` (Khronos `spirv-val` `VUID-StandaloneSpirv-None-10684` `Workgroup` /
//! non-explicit layout decoration normalization and auditing).

#![cfg(all(test, not(target_arch = "wasm32")))]
#![forbid(unsafe_code)]

use std::{error::Error, ffi::OsStr, fs, process::Command, sync::Arc};

use gpu_compute::{
    CommandStream, ComputeDevice, Dispatch, KernelId, KernelSpec, TypedBuffer,
    WGPU_BOUNDS_POLICY_CHECKED_STR, WGPU_BOUNDS_POLICY_TRUSTED_STR, WgpuShaderBoundsPolicy,
    audit_no_non_explicit_layout_decorations, audit_no_workgroup_layout_decorations,
    checked_shader_module_count, resolve_wgpu_shader_bounds_policy_for_target,
    resolve_wgpu_shader_bounds_policy_with_env, strip_workgroup_array_strides,
    trusted_shader_module_count,
};
use tempfile::TempDir;

type TestResult = Result<(), Box<dyn Error>>;

const WORKGROUP_ONLY_WGSL: &str = include_str!("shaders/l192b_workgroup_only_stride.tmpl.wgsl");
const STORAGE_ONLY_WGSL: &str = include_str!("shaders/l192b_storage_only_stride.tmpl.wgsl");
const SHARED_ARRAY_WGSL: &str = include_str!("shaders/l192b_shared_wg_and_storage_array.tmpl.wgsl");
const NESTED_SHARED_WGSL: &str =
    include_str!("shaders/l192b_nested_shared_array_and_struct.tmpl.wgsl");

const ENV_REQUIRE_GPU: &str = "FLM_REQUIRE_GPU";
const TILE_LEN: usize = 64;
const MATRIX_DIM: usize = 8;
const SPIRV_WORD_COUNT_SHIFT: u32 = 16;
const SPIRV_OPCODE_MASK: u32 = 0xFFFF;
const SPIRV_OP_TYPE_ARRAY: u16 = 28;
const SPIRV_OP_DECORATE: u16 = 71;

fn require_gpu_enabled() -> bool {
    std::env::var_os(ENV_REQUIRE_GPU).is_some()
}

fn at_f32(slice: &[f32], idx: usize) -> f32 {
    slice.get(idx).copied().unwrap_or(f32::NAN)
}

fn reference_workgroup_only(input: &[f32; TILE_LEN]) -> [f32; TILE_LEN] {
    let mut out = [0.0f32; TILE_LEN];
    for (tid, dst) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for step in 0u8..4u8 {
            let idx = (tid + usize::from(step)) & (TILE_LEN - 1);
            let factor = f32::from(step + 1) * 0.25;
            acc = at_f32(input, idx).mul_add(factor, acc);
        }
        *dst = acc;
    }
    out
}

fn reference_shared_array(input: &[f32; TILE_LEN]) -> [f32; TILE_LEN] {
    let mut workgroup_copy = [0.0f32; TILE_LEN];
    for (dst, &src) in workgroup_copy.iter_mut().zip(input.iter()) {
        *dst = src * 2.0;
    }
    let mut out = [0.0f32; TILE_LEN];
    for (tid, dst) in out.iter_mut().enumerate() {
        let rev = at_f32(&workgroup_copy, (TILE_LEN - 1) - tid);
        let cur = at_f32(&workgroup_copy, tid);
        *dst = cur.mul_add(0.5, rev);
    }
    out
}

#[test]
fn l192b_bounds_policy_env_override_and_wasm32_clamp_without_env_mutation() {
    assert_eq!(
        WgpuShaderBoundsPolicy::default(),
        WgpuShaderBoundsPolicy::Checked
    );
    assert_eq!(
        WgpuShaderBoundsPolicy::Checked.as_str(),
        WGPU_BOUNDS_POLICY_CHECKED_STR
    );
    assert_eq!(
        WgpuShaderBoundsPolicy::Trusted.as_str(),
        WGPU_BOUNDS_POLICY_TRUSTED_STR
    );
    assert!(!WgpuShaderBoundsPolicy::Checked.is_trusted());
    assert!(WgpuShaderBoundsPolicy::Trusted.is_trusted());
    assert_ne!(
        WgpuShaderBoundsPolicy::Checked.cache_tag(),
        WgpuShaderBoundsPolicy::Trusted.cache_tag()
    );

    assert_eq!(
        resolve_wgpu_shader_bounds_policy_with_env(WgpuShaderBoundsPolicy::Checked, None),
        WgpuShaderBoundsPolicy::Checked
    );
    assert_eq!(
        resolve_wgpu_shader_bounds_policy_with_env(WgpuShaderBoundsPolicy::Trusted, None),
        WgpuShaderBoundsPolicy::Trusted
    );
    assert_eq!(
        resolve_wgpu_shader_bounds_policy_with_env(
            WgpuShaderBoundsPolicy::Trusted,
            Some(OsStr::new("   ")),
        ),
        WgpuShaderBoundsPolicy::Trusted
    );

    for truthy in ["1", "true", "TRUE", " 1 "] {
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_with_env(
                WgpuShaderBoundsPolicy::Checked,
                Some(OsStr::new(truthy)),
            ),
            WgpuShaderBoundsPolicy::Trusted,
            "truthy env `{truthy}` must promote Checked -> Trusted"
        );
    }

    for falsy in ["0", "false", "FALSE", " 0 "] {
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_with_env(
                WgpuShaderBoundsPolicy::Trusted,
                Some(OsStr::new(falsy)),
            ),
            WgpuShaderBoundsPolicy::Checked,
            "falsy env `{falsy}` must override Trusted -> Checked"
        );
    }

    assert_eq!(
        resolve_wgpu_shader_bounds_policy_with_env(
            WgpuShaderBoundsPolicy::Checked,
            Some(OsStr::new("invalid")),
        ),
        WgpuShaderBoundsPolicy::Checked
    );
    assert_eq!(
        resolve_wgpu_shader_bounds_policy_with_env(
            WgpuShaderBoundsPolicy::Trusted,
            Some(OsStr::new("invalid")),
        ),
        WgpuShaderBoundsPolicy::Trusted
    );

    for env_opt in [None, Some(OsStr::new("1")), Some(OsStr::new("true"))] {
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_for_target(
                WgpuShaderBoundsPolicy::Trusted,
                env_opt,
                true,
            ),
            WgpuShaderBoundsPolicy::Checked,
            "wasm32 must always clamp to Checked"
        );
    }
}

#[cfg(feature = "wgpu")]
type TileDispatchOutput = (Vec<f32>, Arc<dyn gpu_compute::ComputeKernel>);

#[cfg(feature = "wgpu")]
fn run_wgpu_tile_kernel(
    device: &Arc<gpu_compute::wgpu::WgpuDevice>,
    id: KernelId,
    source: &str,
    input: &[f32; TILE_LEN],
) -> Result<TileDispatchOutput, Box<dyn Error>> {
    let kernel = device.compile(&KernelSpec::new(id, source).with_entry_point("main"))?;
    let src_buf = TypedBuffer::<f32>::storage_with(device.as_ref(), TILE_LEN, |s| {
        s.copy_from_slice(input);
    })?;
    let dst_buf = TypedBuffer::<f32>::storage_with(device.as_ref(), TILE_LEN, |s| s.fill(-999.0))?;

    let dev_clone = Arc::clone(device);
    let dev_dyn: Arc<dyn ComputeDevice> = dev_clone;
    let mut stream = CommandStream::recording(dev_dyn)?;
    stream.dispatch(kernel.as_ref(), Dispatch::x(1), &[&src_buf, &dst_buf])?;
    stream.submit_and_wait()?;
    let out = dst_buf.read()?;
    Ok((out, kernel))
}

#[cfg(feature = "wgpu")]
#[test]
fn l192b_wgpu_checked_and_trusted_contexts_coexist_isolate_caches_and_match_bitwise() -> TestResult
{
    use gpu_compute::wgpu::{WgpuDevice, WgpuDeviceOptions, WgpuKernel, WgpuPipelineCacheKey};

    assert!(
        std::env::var_os(gpu_compute::ENV_WGPU_TRUSTED_SHADERS).is_none(),
        "coexistence test expects GPU_COMPUTE_WGPU_TRUSTED_SHADERS to be unset"
    );

    let cache_tmp = TempDir::new()?;
    let checked_opts = WgpuDeviceOptions::default()
        .cache_dir(cache_tmp.path())
        .with_shader_bounds_policy(WgpuShaderBoundsPolicy::Checked);
    let trusted_opts = WgpuDeviceOptions::default()
        .cache_dir(cache_tmp.path())
        .with_shader_bounds_policy(WgpuShaderBoundsPolicy::Trusted);
    assert_eq!(
        checked_opts.shader_bounds_policy(),
        WgpuShaderBoundsPolicy::Checked
    );
    assert_eq!(
        trusted_opts.shader_bounds_policy(),
        WgpuShaderBoundsPolicy::Trusted
    );

    let dev_checked = match WgpuDevice::new_with_options(checked_opts) {
        Ok(d) => Arc::new(d),
        Err(err) => {
            assert!(
                !require_gpu_enabled(),
                "FLM_REQUIRE_GPU=1 set but Checked WgpuDevice init failed: {err}"
            );
            return Ok(());
        }
    };
    let dev_trusted = Arc::new(WgpuDevice::new_with_options(trusted_opts)?);

    assert_eq!(
        dev_checked.shader_bounds_policy(),
        WgpuShaderBoundsPolicy::Checked
    );
    assert_eq!(
        dev_trusted.shader_bounds_policy(),
        WgpuShaderBoundsPolicy::Trusted
    );
    assert_ne!(
        dev_checked.pipeline_cache_path(),
        dev_trusted.pipeline_cache_path(),
        "Checked and Trusted devices in same cache_dir must use distinct cache files"
    );

    let mut input = [0.0f32; TILE_LEN];
    for (i, slot) in input.iter_mut().enumerate() {
        let lane = u16::try_from(i)?;
        *slot = (f32::from(lane) - 19.5) * 0.375;
    }

    let checked_before = checked_shader_module_count();
    let trusted_before = trusted_shader_module_count();

    let (out_checked, k_checked_dyn) = run_wgpu_tile_kernel(
        &dev_checked,
        KernelId::new("l192b_coexist_wg"),
        WORKGROUP_ONLY_WGSL,
        &input,
    )?;
    assert_eq!(dev_checked.checked_compile_count(), 1);
    assert_eq!(dev_checked.trusted_compile_count(), 0);
    assert!(checked_shader_module_count() > checked_before);

    let (out_trusted, k_trusted_dyn) = run_wgpu_tile_kernel(
        &dev_trusted,
        KernelId::new("l192b_coexist_wg"),
        WORKGROUP_ONLY_WGSL,
        &input,
    )?;
    assert_eq!(dev_trusted.trusted_compile_count(), 1);
    assert_eq!(dev_trusted.checked_compile_count(), 0);
    assert!(trusted_shader_module_count() > trusted_before);

    let k_checked = k_checked_dyn
        .as_any()
        .downcast_ref::<WgpuKernel>()
        .ok_or("expected checked WgpuKernel")?;
    let k_trusted = k_trusted_dyn
        .as_any()
        .downcast_ref::<WgpuKernel>()
        .ok_or("expected trusted WgpuKernel")?;
    assert_eq!(
        k_checked.shader_bounds_policy(),
        WgpuShaderBoundsPolicy::Checked
    );
    assert_eq!(
        k_trusted.shader_bounds_policy(),
        WgpuShaderBoundsPolicy::Trusted
    );
    assert_ne!(
        k_checked.pipeline_cache_key(),
        k_trusted.pipeline_cache_key(),
        "Checked and Trusted pipeline cache keys must never collide"
    );
    assert_eq!(
        k_trusted.pipeline_cache_key(),
        WgpuPipelineCacheKey::compute_with_policy(
            WORKGROUP_ONLY_WGSL,
            "main",
            k_trusted.bindings(),
            false,
            WgpuShaderBoundsPolicy::Trusted,
        )
    );

    let expected = reference_workgroup_only(&input);
    assert_eq!(out_checked.len(), TILE_LEN);
    assert_eq!(out_trusted.len(), TILE_LEN);
    for (i, &want) in expected.iter().enumerate() {
        let got_c = at_f32(&out_checked, i);
        let got_t = at_f32(&out_trusted, i);
        assert_eq!(
            got_c.to_bits(),
            got_t.to_bits(),
            "Checked vs Trusted bit mismatch at lane {i}: {got_c} vs {got_t}"
        );
        let err = (got_t - want).abs();
        assert!(
            err <= 1.0e-5,
            "lane {i} deviated from reference: got {got_t}, expected {want} (err={err})"
        );
    }

    let saved = dev_checked.save_pipeline_cache()?;
    if saved && let Some(checked_cache_file) = dev_checked.pipeline_cache_path() {
        let cross_trusted = WgpuDevice::new_with_options(WgpuDeviceOptions {
            shader_bounds_policy: WgpuShaderBoundsPolicy::Trusted,
            pipeline_cache_path: Some(checked_cache_file.to_path_buf()),
            ..WgpuDeviceOptions::default()
        })?;
        assert!(
            !cross_trusted.is_pipeline_cache_warm(),
            "Trusted device must reject Checked pipeline cache envelope"
        );
    }
    Ok(())
}

#[cfg(all(feature = "wgsl", feature = "spirv-compile"))]
fn emit_raw_naga_spirv(wgsl_source: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    let expanded = wgsl_tmpl::lower_dialect(wgsl_source, wgsl_tmpl::TargetDialect::Vulkan);
    let module = naga::front::wgsl::parse_str(&expanded.source)?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        gpu_compute::PRODUCTION_CAPABILITIES,
    );
    let info = validator.validate(&module)?;
    let opts = naga::back::spv::Options {
        lang_version: (1, 3),
        flags: naga::back::spv::WriterFlags::empty(),
        zero_initialize_workgroup_memory: naga::back::spv::ZeroInitializeWorkgroupMemoryMode::None,
        force_loop_bounding: false,
        ..Default::default()
    };
    let pipe_opts = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: "main".to_owned(),
    };
    Ok(naga::back::spv::write_vec(
        &module,
        &info,
        &opts,
        Some(&pipe_opts),
    )?)
}

#[cfg(all(feature = "wgsl", feature = "spirv-compile"))]
fn count_spirv_arrays_and_strides(words: &[u32]) -> (usize, usize) {
    let mut arrays = 0usize;
    let mut strides = 0usize;
    let mut off = gpu_compute::spirv_sanitize::SPIRV_HEADER_WORDS;
    while let Some(&w0) = words.get(off) {
        let wc = (w0 >> SPIRV_WORD_COUNT_SHIFT) as usize;
        if wc == 0 {
            break;
        }
        let op = (w0 & SPIRV_OPCODE_MASK) as u16;
        if op == SPIRV_OP_TYPE_ARRAY {
            arrays += 1;
        } else if op == SPIRV_OP_DECORATE
            && let Some(&dec) = words.get(off + 2)
            && dec == gpu_compute::spirv_sanitize::DECORATION_ARRAY_STRIDE
        {
            strides += 1;
        }
        off += wc;
    }
    (arrays, strides)
}

#[cfg(all(feature = "wgsl", feature = "spirv-compile"))]
fn validate_with_external_spirv_val_if_present(label: &str, words: &[u32]) -> TestResult {
    let Some(spirv_val) = gpu_compute::wgsl_conformance::find_external_tool("spirv-val") else {
        return Ok(());
    };
    let tmp = TempDir::new()?;
    let spv_path = tmp.path().join(format!("{label}.spv"));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    fs::write(&spv_path, &bytes)?;
    let out = Command::new(&spirv_val)
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&spv_path)
        .output()?;
    assert!(
        out.status.success(),
        "spirv-val rejected `{label}`: {}{}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout),
    );
    Ok(())
}

#[cfg(all(feature = "wgsl", feature = "spirv-compile"))]
#[test]
fn l192b_spirv_workgroup_stride_strip_split_preserve_and_negative_audit() -> TestResult {
    // (iv) Negative proof: raw un-sanitized Naga SPIR-V with `var<workgroup> sh_tile: array<f32, 64>`
    // must fail `audit_no_workgroup_layout_decorations`.
    let mut wg_only_words = emit_raw_naga_spirv(WORKGROUP_ONLY_WGSL)?;
    let raw_errs = audit_no_workgroup_layout_decorations(&wg_only_words)
        .expect_err("un-sanitized Naga Workgroup ArrayStride must fail audit");
    assert!(
        raw_errs
            .iter()
            .any(|m| m.contains("VUID-StandaloneSpirv-None-10684") && m.contains("ArrayStride")),
        "expected VUID-StandaloneSpirv-None-10684 ArrayStride violation, got: {raw_errs:?}"
    );

    // (i) Workgroup-only array: ArrayStride stripped in place (0 clones), passes audit + spirv-val.
    let (wg_arrays_before, wg_strides_before) = count_spirv_arrays_and_strides(&wg_only_words);
    assert_eq!(wg_arrays_before, 1);
    assert!(wg_strides_before >= 2);
    let wg_changes = strip_workgroup_array_strides(&mut wg_only_words)?;
    assert!(wg_changes >= 1);
    let (wg_arrays_after, wg_strides_after) = count_spirv_arrays_and_strides(&wg_only_words);
    assert_eq!(wg_arrays_after, 1);
    assert_eq!(wg_strides_after, wg_strides_before - 1);
    assert_eq!(
        audit_no_workgroup_layout_decorations(&wg_only_words),
        Ok(())
    );
    assert_eq!(
        audit_no_non_explicit_layout_decorations(&wg_only_words),
        Ok(())
    );
    assert_eq!(strip_workgroup_array_strides(&mut wg_only_words)?, 0);
    validate_with_external_spirv_val_if_present("wg_only", &wg_only_words)?;

    // (ii) StorageBuffer-only array: ArrayStride preserved untouched (0 changes), passes audit + spirv-val.
    let mut storage_only_words = emit_raw_naga_spirv(STORAGE_ONLY_WGSL)?;
    let storage_snapshot = storage_only_words.clone();
    let (_, storage_strides_before) = count_spirv_arrays_and_strides(&storage_only_words);
    assert_eq!(storage_strides_before, 1);
    let storage_changes = strip_workgroup_array_strides(&mut storage_only_words)?;
    assert_eq!(storage_changes, 0);
    assert_eq!(storage_only_words, storage_snapshot);
    assert_eq!(
        audit_no_workgroup_layout_decorations(&storage_only_words),
        Ok(())
    );
    assert_eq!(
        audit_no_non_explicit_layout_decorations(&storage_only_words),
        Ok(())
    );
    validate_with_external_spirv_val_if_present("storage_only", &storage_only_words)?;

    // (iii) Shared `array<f32, 64>` in BOTH `var<workgroup>` AND `var<storage>`:
    // splits cleanly into decorated StorageBuffer array + undecorated Workgroup clone.
    let mut dual_words = emit_raw_naga_spirv(SHARED_ARRAY_WGSL)?;
    let dual_raw_errs = audit_no_workgroup_layout_decorations(&dual_words)
        .expect_err("shared array with ArrayStride in Workgroup must fail before split");
    assert!(dual_raw_errs.iter().any(|m| m.contains("ArrayStride")));
    let (dual_arrays_before, dual_strides_before) = count_spirv_arrays_and_strides(&dual_words);
    assert_eq!(dual_arrays_before, 1);
    assert_eq!(dual_strides_before, 1);
    let dual_changes = strip_workgroup_array_strides(&mut dual_words)?;
    assert_eq!(dual_changes, 1);
    let (dual_arrays_after, dual_strides_after) = count_spirv_arrays_and_strides(&dual_words);
    assert_eq!(dual_arrays_after, 2);
    assert_eq!(dual_strides_after, 1);
    assert_eq!(audit_no_workgroup_layout_decorations(&dual_words), Ok(()));
    assert_eq!(
        audit_no_non_explicit_layout_decorations(&dual_words),
        Ok(())
    );
    validate_with_external_spirv_val_if_present("shared_wg_sb", &dual_words)?;

    // (v) Nested 2D array + shared struct whole-value copy + Function local array.
    let mut nested_words = emit_raw_naga_spirv(NESTED_SHARED_WGSL)?;
    let nested_raw_errs = audit_no_workgroup_layout_decorations(&nested_words)
        .expect_err("raw nested array + struct in Workgroup must fail audit");
    assert!(nested_raw_errs.iter().any(|m| m.contains("ArrayStride")));
    assert!(nested_raw_errs.iter().any(|m| m.contains("Offset")));
    let nested_changes = strip_workgroup_array_strides(&mut nested_words)?;
    assert!(nested_changes >= 4);
    assert_eq!(audit_no_workgroup_layout_decorations(&nested_words), Ok(()));
    assert_eq!(
        audit_no_non_explicit_layout_decorations(&nested_words),
        Ok(())
    );
    validate_with_external_spirv_val_if_present("nested_shared", &nested_words)?;
    Ok(())
}

#[cfg(feature = "vulkan")]
fn execute_shared_and_nested_on_device(
    dev: Arc<dyn ComputeDevice>,
    backend_label: &str,
) -> TestResult {
    let mut input = [0.0f32; TILE_LEN];
    for (i, v) in input.iter_mut().enumerate() {
        let lane = u16::try_from(i)?;
        *v = f32::from(lane).mul_add(0.5, -7.25);
    }
    let expected = reference_shared_array(&input);

    let shared_kernel = dev.compile(
        &KernelSpec::new(KernelId::new("l192b_shared_exec"), SHARED_ARRAY_WGSL)
            .with_entry_point("main"),
    )?;
    let src = TypedBuffer::<f32>::storage_with(dev.as_ref(), TILE_LEN, |s| {
        s.copy_from_slice(&input);
    })?;
    let dst = TypedBuffer::<f32>::storage_with(dev.as_ref(), TILE_LEN, |s| s.fill(0.0))?;
    let mut stream = CommandStream::recording(Arc::clone(&dev))?;
    stream.dispatch(shared_kernel.as_ref(), Dispatch::x(1), &[&src, &dst])?;
    stream.submit_and_wait()?;
    let got = dst.read()?;
    for (i, &want) in expected.iter().enumerate() {
        let actual = at_f32(&got, i);
        assert!(
            (actual - want).abs() <= 1.0e-5,
            "{backend_label} shared array mismatch at {i}: got {actual}, expected {want}"
        );
    }

    let total_f32 = TILE_LEN + TILE_LEN * 2;
    let mut mat_in = vec![0.0f32; total_f32];
    for r in 0..MATRIX_DIM {
        for c in 0..MATRIX_DIM {
            if let Some(cell) = mat_in.get_mut(r * MATRIX_DIM + c) {
                let code = u16::try_from(r * 10 + c)?;
                *cell = f32::from(code);
            }
        }
    }
    for i in 0..TILE_LEN {
        let lane = u16::try_from(i)?;
        if let Some(lo) = mat_in.get_mut(TILE_LEN + i * 2) {
            *lo = f32::from(lane) * 0.25;
        }
        if let Some(hi) = mat_in.get_mut(TILE_LEN + i * 2 + 1) {
            *hi = -(f32::from(lane) + 2.0);
        }
    }
    let nested_kernel = dev.compile(
        &KernelSpec::new(KernelId::new("l192b_nested_exec"), NESTED_SHARED_WGSL)
            .with_entry_point("main"),
    )?;
    let mat_src = TypedBuffer::<f32>::storage_with(dev.as_ref(), total_f32, |s| {
        s.copy_from_slice(&mat_in);
    })?;
    let mat_dst = TypedBuffer::<f32>::storage_with(dev.as_ref(), total_f32, |s| s.fill(0.0))?;
    let mut stream2 = CommandStream::recording(dev)?;
    stream2.dispatch(
        nested_kernel.as_ref(),
        Dispatch::x(1),
        &[&mat_src, &mat_dst],
    )?;
    stream2.submit_and_wait()?;
    let mat_got = mat_dst.read()?;
    for tid in 0..TILE_LEN {
        let row = tid >> 3;
        let col = tid & 7;
        let swapped_idx = (TILE_LEN - 1) - tid;
        let want_lo =
            at_f32(&mat_in, col * MATRIX_DIM + row) + at_f32(&mat_in, TILE_LEN + swapped_idx * 2);
        let want_hi = at_f32(&mat_in, TILE_LEN + swapped_idx * 2 + 1) * 0.5;
        let got_grid = at_f32(&mat_got, row * MATRIX_DIM + col);
        let got_lo = at_f32(&mat_got, TILE_LEN + tid * 2);
        let got_hi = at_f32(&mat_got, TILE_LEN + tid * 2 + 1);
        assert!(
            (got_grid - want_lo).abs() <= 1.0e-5,
            "{backend_label} nested grid[{row}][{col}] mismatch: got {got_grid}, want {want_lo}"
        );
        assert!(
            (got_lo - want_lo).abs() <= 1.0e-5 && (got_hi - want_hi).abs() <= 1.0e-5,
            "{backend_label} nested pair[{tid}] mismatch: got ({got_lo}, {got_hi}), want ({want_lo}, {want_hi})"
        );
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
fn l192b_shared_workgroup_storage_array_executes_accurately_on_vulkan_and_wgpu() -> TestResult {
    let cache_dir = TempDir::new()?;
    let vk_ctx = match gpu_compute::vulkan::Context::builder()
        .cache_dir(cache_dir.path())
        .build()
    {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            assert!(
                !require_gpu_enabled(),
                "FLM_REQUIRE_GPU=1 set but Vulkan Context init failed: {err}"
            );
            return Ok(());
        }
    };

    let (compiled_spv, _layout) = gpu_compute::vulkan::reflect::compile_wgsl_in(
        Some(cache_dir.path()),
        SHARED_ARRAY_WGSL,
        Some("main"),
    )?;
    assert_eq!(audit_no_workgroup_layout_decorations(&compiled_spv), Ok(()));
    assert_eq!(
        audit_no_non_explicit_layout_decorations(&compiled_spv),
        Ok(())
    );

    execute_shared_and_nested_on_device(vk_ctx, "vulkan")?;

    #[cfg(feature = "wgpu")]
    {
        let wgpu_trusted = Arc::new(gpu_compute::wgpu::WgpuDevice::new_with_options(
            gpu_compute::wgpu::WgpuDeviceOptions::default()
                .cache_dir(cache_dir.path())
                .with_shader_bounds_policy(WgpuShaderBoundsPolicy::Trusted),
        )?);
        execute_shared_and_nested_on_device(wgpu_trusted, "wgpu-trusted")?;
    }
    Ok(())
}
