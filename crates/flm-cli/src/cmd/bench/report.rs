//! Comparison, tabular formatting, and report publishing routines.

use std::path::Path;

use flm_common::Result;

use super::types::{
    BaselineComparisonTable, BenchOptions, BenchmarkReport, ComparisonRow, DEFAULT_BASELINE_PATH,
    DecodeInsights, ExecutionPath, KEY_ATTENTION, KEY_GATHER_QMV_4BIT, KEY_NORM_AND_ELEMENTWISE,
    KEY_QMV_4BIT, LoadInsights, LoadPhase, METRIC_DECODE_LATENCY, METRIC_DECODE_THROUGHPUT,
    METRIC_DISK_TRAFFIC, METRIC_EXPERT_CACHE_HIT_RATE, METRIC_KERNEL_ATTENTION,
    METRIC_KERNEL_GATHER_QMV_4BIT, METRIC_KERNEL_NORM_ELEMENTWISE, METRIC_KERNEL_QMV_4BIT,
    METRIC_PEAK_GPU_RAM, METRIC_PEAK_HOST_RSS, METRIC_PREFILL_LATENCY, METRIC_PREFILL_THROUGHPUT,
    METRIC_PREROUTER_HIT_RATE, METRIC_T1_CLIP_FIRES, Provenance, STATUS_CLEAN, UNIT_FIRES, UNIT_MB,
    UNIT_MB_PER_TOK, UNIT_MS, UNIT_PERCENT, UNIT_TOK_PER_SEC,
};

fn build_throughput_and_latency_rows(
    report: &BenchmarkReport,
    baseline: &BenchmarkReport,
) -> Vec<ComparisonRow> {
    let mut rows = Vec::with_capacity(4);

    let prefill_speedup = if baseline.prefill_tok_per_sec > 0.0 {
        report.prefill_tok_per_sec / baseline.prefill_tok_per_sec
    } else {
        1.0
    };
    let prefill_diff_pct = if baseline.prefill_tok_per_sec > 0.0 {
        ((report.prefill_tok_per_sec - baseline.prefill_tok_per_sec) / baseline.prefill_tok_per_sec)
            * 100.0
    } else {
        0.0
    };
    rows.push(ComparisonRow {
        metric: METRIC_PREFILL_THROUGHPUT.to_owned(),
        baseline: baseline.prefill_tok_per_sec,
        current: report.prefill_tok_per_sec,
        diff: format!("{prefill_speedup:.2}x ({prefill_diff_pct:+.1}%)"),
        unit: UNIT_TOK_PER_SEC.to_owned(),
    });

    let prefill_lat_speedup = if report.prefill_latency_ms > 0.0 {
        baseline.prefill_latency_ms / report.prefill_latency_ms
    } else {
        1.0
    };
    let prefill_lat_diff_pct = if baseline.prefill_latency_ms > 0.0 {
        ((report.prefill_latency_ms - baseline.prefill_latency_ms) / baseline.prefill_latency_ms)
            * 100.0
    } else {
        0.0
    };
    rows.push(ComparisonRow {
        metric: METRIC_PREFILL_LATENCY.to_owned(),
        baseline: baseline.prefill_latency_ms,
        current: report.prefill_latency_ms,
        diff: format!("{prefill_lat_speedup:.2}x ({prefill_lat_diff_pct:+.1}%)"),
        unit: UNIT_MS.to_owned(),
    });

    let decode_speedup = if baseline.decode_tok_per_sec > 0.0 {
        report.decode_tok_per_sec / baseline.decode_tok_per_sec
    } else {
        1.0
    };
    let decode_diff_pct = if baseline.decode_tok_per_sec > 0.0 {
        ((report.decode_tok_per_sec - baseline.decode_tok_per_sec) / baseline.decode_tok_per_sec)
            * 100.0
    } else {
        0.0
    };
    rows.push(ComparisonRow {
        metric: METRIC_DECODE_THROUGHPUT.to_owned(),
        baseline: baseline.decode_tok_per_sec,
        current: report.decode_tok_per_sec,
        diff: format!("{decode_speedup:.2}x ({decode_diff_pct:+.1}%)"),
        unit: UNIT_TOK_PER_SEC.to_owned(),
    });

    let decode_lat_speedup = if report.decode_latency_ms > 0.0 {
        baseline.decode_latency_ms / report.decode_latency_ms
    } else {
        1.0
    };
    let decode_lat_diff_pct = if baseline.decode_latency_ms > 0.0 {
        ((report.decode_latency_ms - baseline.decode_latency_ms) / baseline.decode_latency_ms)
            * 100.0
    } else {
        0.0
    };
    rows.push(ComparisonRow {
        metric: METRIC_DECODE_LATENCY.to_owned(),
        baseline: baseline.decode_latency_ms,
        current: report.decode_latency_ms,
        diff: format!("{decode_lat_speedup:.2}x ({decode_lat_diff_pct:+.1}%)"),
        unit: UNIT_MS.to_owned(),
    });

    rows
}

fn u64_to_f64(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high).mul_add(4_294_967_296.0, f64::from(low))
}

fn build_resource_and_cache_rows(
    report: &BenchmarkReport,
    baseline: &BenchmarkReport,
) -> Vec<ComparisonRow> {
    let mut rows = Vec::with_capacity(5);

    let (b_rss_mb, c_rss_mb) = (
        u64_to_f64(baseline.peak_host_rss_bytes) / (1024.0 * 1024.0),
        u64_to_f64(report.peak_host_rss_bytes) / (1024.0 * 1024.0),
    );
    let rss_delta_mb = c_rss_mb - b_rss_mb;
    let rss_diff_pct = if b_rss_mb > 0.0 {
        (rss_delta_mb / b_rss_mb) * 100.0
    } else {
        0.0
    };
    rows.push(ComparisonRow {
        metric: METRIC_PEAK_HOST_RSS.to_owned(),
        baseline: b_rss_mb,
        current: c_rss_mb,
        diff: format!("{rss_delta_mb:+.2} MB ({rss_diff_pct:+.1}%)"),
        unit: UNIT_MB.to_owned(),
    });

    let (b_gpu_mb, c_gpu_mb) = (
        u64_to_f64(baseline.peak_gpu_allocated_bytes) / (1024.0 * 1024.0),
        u64_to_f64(report.peak_gpu_allocated_bytes) / (1024.0 * 1024.0),
    );
    let gpu_delta_mb = c_gpu_mb - b_gpu_mb;
    let gpu_diff_pct = if b_gpu_mb > 0.0 {
        (gpu_delta_mb / b_gpu_mb) * 100.0
    } else {
        0.0
    };
    rows.push(ComparisonRow {
        metric: METRIC_PEAK_GPU_RAM.to_owned(),
        baseline: b_gpu_mb,
        current: c_gpu_mb,
        diff: format!("{gpu_delta_mb:+.2} MB ({gpu_diff_pct:+.1}%)"),
        unit: UNIT_MB.to_owned(),
    });

    let (b_lru_pct, c_lru_pct) = (
        baseline.expert_cache_hit_rate * 100.0,
        report.expert_cache_hit_rate * 100.0,
    );
    rows.push(ComparisonRow {
        metric: METRIC_EXPERT_CACHE_HIT_RATE.to_owned(),
        baseline: b_lru_pct,
        current: c_lru_pct,
        diff: format!("{:+.2}%", c_lru_pct - b_lru_pct),
        unit: UNIT_PERCENT.to_owned(),
    });

    let (b_prerouter_pct, c_prerouter_pct) = (
        baseline.prerouter_hit_rate * 100.0,
        report.prerouter_hit_rate * 100.0,
    );
    rows.push(ComparisonRow {
        metric: METRIC_PREROUTER_HIT_RATE.to_owned(),
        baseline: b_prerouter_pct,
        current: c_prerouter_pct,
        diff: format!("{:+.2}%", c_prerouter_pct - b_prerouter_pct),
        unit: UNIT_PERCENT.to_owned(),
    });

    let disk_delta = report.mb_read_per_token - baseline.mb_read_per_token;
    let disk_diff_str = if baseline.mb_read_per_token > 0.0 {
        let diff_pct = (disk_delta / baseline.mb_read_per_token) * 100.0;
        format!("{disk_delta:+.2} MB/tok ({diff_pct:+.1}%)")
    } else {
        format!("{disk_delta:+.2} MB/tok")
    };
    rows.push(ComparisonRow {
        metric: METRIC_DISK_TRAFFIC.to_owned(),
        baseline: baseline.mb_read_per_token,
        current: report.mb_read_per_token,
        diff: disk_diff_str,
        unit: UNIT_MB_PER_TOK.to_owned(),
    });

    rows
}

fn build_kernel_and_guard_rows(
    report: &BenchmarkReport,
    baseline: &BenchmarkReport,
) -> Vec<ComparisonRow> {
    let mut rows = Vec::with_capacity(5);

    let canonical_kernels = [
        (KEY_QMV_4BIT, METRIC_KERNEL_QMV_4BIT),
        (KEY_GATHER_QMV_4BIT, METRIC_KERNEL_GATHER_QMV_4BIT),
        (KEY_ATTENTION, METRIC_KERNEL_ATTENTION),
        (KEY_NORM_AND_ELEMENTWISE, METRIC_KERNEL_NORM_ELEMENTWISE),
    ];
    for (key, metric_label) in canonical_kernels {
        let b_val = baseline.per_kernel_ms.get(key).copied().unwrap_or(0.0);
        let c_val = report.per_kernel_ms.get(key).copied().unwrap_or(0.0);
        let diff_str = if b_val > 0.0 && c_val > 0.0 {
            let speedup = b_val / c_val;
            let diff_pct = ((c_val - b_val) / b_val) * 100.0;
            format!("{speedup:.2}x ({diff_pct:+.1}%)")
        } else {
            let delta = c_val - b_val;
            format!("{delta:+.2} ms")
        };
        rows.push(ComparisonRow {
            metric: metric_label.to_owned(),
            baseline: b_val,
            current: c_val,
            diff: diff_str,
            unit: UNIT_MS.to_owned(),
        });
    }

    let (b_fires, c_fires) = (
        u64_to_f64(baseline.t1_clip_guard_fires as u64),
        u64_to_f64(report.t1_clip_guard_fires as u64),
    );
    let t1_diff_str = match report
        .t1_clip_guard_fires
        .cmp(&baseline.t1_clip_guard_fires)
    {
        std::cmp::Ordering::Equal => STATUS_CLEAN.to_owned(),
        std::cmp::Ordering::Greater => {
            format!(
                "+{}",
                report.t1_clip_guard_fires - baseline.t1_clip_guard_fires
            )
        }
        std::cmp::Ordering::Less => {
            format!(
                "-{}",
                baseline.t1_clip_guard_fires - report.t1_clip_guard_fires
            )
        }
    };
    rows.push(ComparisonRow {
        metric: METRIC_T1_CLIP_FIRES.to_owned(),
        baseline: b_fires,
        current: c_fires,
        diff: t1_diff_str,
        unit: UNIT_FIRES.to_owned(),
    });

    rows
}

/// Generate a structured comparison table between a current benchmark report and a reference baseline.
#[must_use]
pub fn compare_with_baseline(
    report: &BenchmarkReport,
    baseline: &BenchmarkReport,
) -> BaselineComparisonTable {
    let mut rows = Vec::with_capacity(14);
    rows.extend(build_throughput_and_latency_rows(report, baseline));
    rows.extend(build_resource_and_cache_rows(report, baseline));
    rows.extend(build_kernel_and_guard_rows(report, baseline));
    BaselineComparisonTable { rows }
}

/// Helper to print comparative benchmark table to standard output.
pub fn print_comparison_table(report: &BenchmarkReport, baseline: &BenchmarkReport) {
    let table = compare_with_baseline(report, baseline);
    crate::out_println!("{}", table.to_terminal());
}

/// Publish comparative benchmark report to a Markdown file.
///
/// # Errors
/// Returns `Error::Config` if the file or parent directory cannot be written.
pub fn publish_comparison_markdown(table: &BaselineComparisonTable, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| {
            flm_common::Error::Config(format!(
                "failed to create directory {}: {e}",
                parent.display()
            ))
        })?;
    }
    let markdown = table.to_markdown();
    std::fs::write(path, markdown).map_err(|e| {
        flm_common::Error::Config(format!(
            "failed to write comparison report to {}: {e}",
            path.display()
        ))
    })?;
    Ok(())
}

/// Load a benchmark report from a JSON file.
///
/// # Errors
/// Returns `Error::Config` if the file cannot be read or parsed.
pub fn load_baseline_report(path: &Path) -> Result<BenchmarkReport> {
    let content = std::fs::read_to_string(path).map_err(|e| {
        flm_common::Error::Config(format!(
            "failed to read baseline report from {}: {e}",
            path.display()
        ))
    })?;
    let report: BenchmarkReport = serde_json::from_str(&content).map_err(|e| {
        flm_common::Error::Config(format!(
            "failed to parse baseline report from {}: {e}",
            path.display()
        ))
    })?;
    Ok(report)
}

/// Save a benchmark report as a baseline JSON file.
///
/// Ensures the report contains populated provenance metadata per `docs/design/conformance_and_benchmarks.md` §9.8 and TODO L9.9,
/// and writes the formatted JSON payload to `path`.
///
/// # Errors
/// Returns `Error::Config` if the report lacks populated provenance or cannot be written.
pub fn save_baseline_report(report: &BenchmarkReport, path: &Path) -> Result<()> {
    if !report.provenance.is_populated() {
        return Err(flm_common::Error::Config(
            "cannot generate baseline without populated provenance metadata (TODO L9.9)".to_owned(),
        ));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| {
            flm_common::Error::Config(format!(
                "failed to create directory {}: {e}",
                parent.display()
            ))
        })?;
    }
    let json = serde_json::to_string_pretty(report).map_err(|e| {
        flm_common::Error::Config(format!("failed to serialize baseline report to JSON: {e}"))
    })?;
    std::fs::write(path, json).map_err(|e| {
        flm_common::Error::Config(format!(
            "failed to write baseline report to {}: {e}",
            path.display()
        ))
    })?;
    tracing::info!("Wrote baseline report to {}", path.display());
    Ok(())
}

fn print_provenance_section(provenance: &Provenance) {
    if provenance.is_populated() {
        let is_cpu = provenance.execution_path == ExecutionPath::CpuReference;
        crate::out_println!("Provenance:");
        crate::out_println!("  Commit SHA:        {}", provenance.commit_sha);
        crate::out_println!("  Host Machine:      {}", provenance.host_machine);
        crate::out_println!("  CPU Model:         {}", provenance.cpu_model);
        crate::out_println!("  OS / Kernel:       {}", provenance.os_kernel_version);
        if !is_cpu {
            crate::out_println!(
                "  Vulkan Device:     {} ({})",
                provenance.vulkan_driver_name,
                provenance.vulkan_device_id
            );
        }
        crate::out_println!(
            "  Execution Path:    {}",
            provenance.execution_path.as_str()
        );
        if !provenance.kernel_providers.is_empty() {
            crate::out_println!(
                "  Kernel Providers:  {}",
                provenance.kernel_providers.join(", ")
            );
        }
        crate::out_println!("  Binary Path:       {}", provenance.binary_path);
        crate::out_println!("  Timestamp:         {}", provenance.timestamp);
        crate::out_println!("------------------------------------------------------------");
    }
}

/// Helper to display the benchmark report in human-readable table format.
pub(crate) fn print_benchmark_table(
    report: &BenchmarkReport,
    model_dir: &Path,
    prompt_len: usize,
    tokens: usize,
) {
    let is_cpu = report.provenance.execution_path == ExecutionPath::CpuReference
        && report.peak_gpu_allocated_bytes == 0;
    crate::out_println!("============================================================");
    crate::out_println!("Flm Inference Benchmark: {}", model_dir.display());
    crate::out_println!("============================================================");
    print_provenance_section(&report.provenance);
    crate::out_println!(
        "Execution Class:     {} ({})",
        report.execution_class.code(),
        report.execution_class.as_str()
    );
    crate::out_println!("Host Tier:           {}", report.host_tier.as_str());
    crate::out_println!("Slot Pool Size:      {}", report.slot_pool_size);
    crate::out_println!(
        "Prefill Throughput:  {:>10.2} tok/s  ({prompt_len} tokens in {:.2} ms)",
        report.prefill_tok_per_sec,
        report.prefill_latency_ms
    );
    crate::out_println!(
        "Decode Throughput:   {:>10.2} tok/s  ({tokens} tokens in {:.2} ms)",
        report.decode_tok_per_sec,
        report.decode_latency_ms
    );
    crate::out_println!(
        "Peak Host RSS:       {:>10.2} MB",
        u64_to_f64(report.peak_host_rss_bytes) / (1024.0 * 1024.0)
    );
    if !is_cpu {
        crate::out_println!(
            "Peak GPU Allocation: {:>10.2} MB",
            u64_to_f64(report.peak_gpu_allocated_bytes) / (1024.0 * 1024.0)
        );
    }
    crate::out_println!(
        "Expert LRU Hit Rate: {:>10.2} %",
        report.expert_cache_hit_rate * 100.0
    );
    crate::out_println!(
        "Prerouter Hit Rate:  {:>10.2} %  (cold-miss repair, consumer layers)",
        report.prerouter_hit_rate * 100.0
    );
    crate::out_println!(
        "Prerouter Overlap:   {:>10.2} %  (|pred ∩ actual| / top_k, consumer layers)",
        report.prerouter_overlap_accuracy * 100.0
    );
    if let Some(ref coact) = report.coactivation {
        crate::out_println!(
            "Co-Activation Rate:  {:>10.2} %  (contiguous pairs: {}/{}, random baseline: {:.2} %)",
            coact.mean_contiguous_pair_adjacency_rate * 100.0,
            coact.total_contiguous_pairs,
            coact.total_pairs_evaluated,
            coact.random_baseline_adjacency_rate * 100.0
        );
    }
    if report.per_stage_ms.values().any(|&ms| ms >= 0.005) {
        crate::out_println!("--- Host Decode Stage Wall-Clock Breakdown ---");
        for (stage, ms) in &report.per_stage_ms {
            crate::out_println!("  Stage {:<24} {:>10.2} ms", format!("{stage}:"), ms);
        }
    }
    if let Some(load) = &report.load_insights {
        print_load_insights_section(load, is_cpu);
    }
    if let Some(insights) = &report.decode_insights {
        print_decode_insights_section(insights, report.peak_gpu_allocated_bytes, is_cpu);
    }
    crate::out_println!("Trap T1 Clip Fires:  {:>10}", report.t1_clip_guard_fires);
    if !is_cpu {
        print_matmul_plan_section(&report.matmul_plan);
    }
    crate::out_println!("============================================================");
}

fn fmt_mib(bytes: Option<u64>) -> String {
    bytes.map_or_else(
        || "n/a".to_owned(),
        |b| format!("{:.1} MiB", u64_to_f64(b) / (1024.0 * 1024.0)),
    )
}

fn print_load_phase(label: &str, phase: &LoadPhase) {
    crate::out_println!(
        "  {label:<22} {:>9.1} ms | storage read {} | major faults {}",
        phase.ms,
        fmt_mib(phase.storage_read_bytes),
        phase
            .major_faults
            .map_or_else(|| "n/a".to_owned(), |f| f.to_string())
    );
}

/// Prints load timing together with the page-cache state that makes it comparable.
fn print_load_insights_section(load: &LoadInsights, is_cpu: bool) {
    crate::out_println!("--- Load ---");
    let resident = load.page_cache_resident_bytes_before.map_or_else(
        || "n/a".to_owned(),
        |r| {
            let pct = if load.model_file_bytes > 0 {
                u64_to_f64(r) / u64_to_f64(load.model_file_bytes) * 100.0
            } else {
                0.0
            };
            format!("{} ({pct:.0}%)", fmt_mib(Some(r)))
        },
    );
    crate::out_println!(
        "  Page cache before:     {:?} — {resident} of {} resident",
        load.page_cache_state,
        fmt_mib(Some(load.model_file_bytes))
    );
    if load.page_cache_eviction_requested {
        crate::out_println!(
            "  Eviction requested:    {}",
            match load.page_cache_evicted {
                Some(true) => "honoured",
                Some(false) => "not supported by this OS (residency above is what was measured)",
                None => "n/a",
            }
        );
    }
    print_load_phase("Engine load:", &load.engine_load);
    if !is_cpu || load.gpu_init.ms >= 0.05 {
        print_load_phase("GPU init:", &load.gpu_init);
    }
    crate::out_println!(
        "  Total load:            {:>9.1} ms{}",
        load.total_ms,
        load.storage_read_mib_per_s
            .map_or_else(String::new, |r| format!(
                " | storage throughput {r:.0} MiB/s"
            ))
    );
    crate::out_println!("  Compare load times only between runs with the same page-cache state.");
}

fn print_latency_line(label: &str, stats: Option<&flm_common::bench_stats::LatencyStats>) {
    if let Some(s) = stats {
        crate::out_println!(
            "  {label:<22} p10 {:>8.2} | p50 {:>8.2} | p90 {:>8.2} | p99 {:>8.2} | max {:>8.2} ms  (n={}, CV {:.1}%)",
            s.p10_ms,
            s.p50_ms,
            s.p90_ms,
            s.p99_ms,
            s.max_ms,
            s.count,
            s.cv * 100.0
        );
    }
}

/// Prints latency distributions, bottleneck attribution, memory and measurement-noise verdict.
fn print_decode_insights_section(
    insights: &DecodeInsights,
    gpu_allocated_bytes: u64,
    is_cpu: bool,
) {
    crate::out_println!("--- Decode Insights ---");
    crate::out_println!(
        "  Phases:                warmup {} | measured {} | profiled {} tokens",
        insights.warmup_tokens,
        insights.measured_tokens,
        insights.profiled_tokens
    );
    if !is_cpu {
        let pc = insights.pipeline_compiles;
        crate::out_println!(
            "  Pipeline compiles:     cold {} | warm {} (pp {} + tg {}, pp_warmup {} tok)",
            pc.cold_pipeline_compiles,
            pc.warm_pipeline_compiles,
            pc.warm_prefill_compiles,
            pc.warm_decode_compiles,
            pc.prefill_warmup_tokens
        );
    }
    print_latency_line("Token latency:", insights.token_latency.as_ref());
    if !is_cpu {
        print_latency_line(
            "Profiled latency:",
            insights.profiled_token_latency.as_ref(),
        );
        print_latency_line("GPU time / token:", insights.gpu_ms_per_token.as_ref());
        if let Some(ratio) = insights.profiling_overhead_ratio {
            crate::out_println!("  Profiling overhead:    {ratio:.2}x median latency");
        }
    }
    let a = &insights.attribution;
    if is_cpu {
        crate::out_println!(
            "  Per-token wall:        {:.2} ms (host CPU execution)",
            a.wall_ms_per_token
        );
    } else {
        crate::out_println!(
            "  Per-token wall:        {:.2} ms = record {:.2} + wait {:.2} + other {:.2}",
            a.wall_ms_per_token,
            a.record_ms_per_token,
            a.wait_ms_per_token,
            a.unaccounted_ms_per_token
        );
        if let (Some(gpu), Some(busy), Some(idle)) = (
            a.gpu_ms_per_token,
            a.gpu_busy_fraction,
            a.gpu_idle_wait_ms_per_token,
        ) {
            crate::out_println!(
                "  GPU:                   {gpu:.2} ms/token busy ({:.0}% of wall), {idle:.2} ms/token waited while GPU idle",
                busy * 100.0
            );
        }
        crate::out_println!("  Bottleneck:            {:?}", a.bottleneck);
    }
    if !insights.per_kernel_ms_per_token.is_empty() {
        let mut kernels: Vec<_> = insights.per_kernel_ms_per_token.iter().collect();
        kernels.sort_by(|x, y| y.1.total_cmp(x.1));
        let span_sum: f64 = kernels.iter().map(|(_, ms)| **ms).sum();
        let gpu_total = insights.gpu_ms_per_token.map_or(span_sum, |g| g.mean_ms);
        crate::out_println!("  GPU kernels (mean ms per profiled token, disjoint spans):");
        for (kernel, ms) in kernels {
            let share = if gpu_total > 0.0 {
                ms / gpu_total * 100.0
            } else {
                0.0
            };
            crate::out_println!("    {:<24} {:>8.3}  {:>5.1}%", kernel, ms, share);
        }
        crate::out_println!(
            "    {:<24} {:>8.3}  (GPU total {:.3})",
            "sum",
            span_sum,
            gpu_total
        );
    }
    let m = &insights.memory;
    crate::out_println!(
        "  Memory:                RSS {} (peak {}) | anon {} | file {}",
        fmt_mib(m.rss_bytes),
        fmt_mib(m.peak_rss_bytes),
        fmt_mib(m.rss_anon_bytes),
        fmt_mib(m.rss_file_bytes)
    );
    if !is_cpu || m.phys_footprint_bytes.is_some() || gpu_allocated_bytes > 0 {
        crate::out_println!(
            "                         phys_footprint {} (peak {}) | GPU allocated {}",
            fmt_mib(m.phys_footprint_bytes),
            fmt_mib(m.peak_phys_footprint_bytes),
            fmt_mib(Some(gpu_allocated_bytes))
        );
    }
    if let Some(c) = &insights.window_counters {
        crate::out_println!(
            "  Timed window:          major faults {} | minor faults {} | preemptions {} | CPU user {:.0} ms, sys {:.0} ms",
            c.major_faults,
            c.minor_faults,
            c.involuntary_ctx_switches,
            u64_to_f64(c.user_cpu_us) / 1000.0,
            u64_to_f64(c.system_cpu_us) / 1000.0
        );
    }
    crate::out_println!(
        "  Host:                  swap used {} of {} | load avg (1m) {}",
        fmt_mib(insights.swap.map(|s| s.used_bytes)),
        fmt_mib(insights.swap.map(|s| s.total_bytes)),
        insights
            .loadavg_1m
            .map_or_else(|| "n/a".to_owned(), |l| format!("{l:.2}"))
    );
    if insights.noise.clean {
        crate::out_println!("  Measurement:           CLEAN");
    } else {
        crate::out_println!(
            "  Measurement:           NOISY — treat numbers as an upper bound on latency"
        );
        for warning in &insights.noise.warnings {
            crate::out_println!("    ! {warning}");
        }
    }
}

/// Prints the `L148.D.1` matmul-plan block; every value is a typed `Display` (`write_str`), no per-field formatting.
fn print_matmul_plan_section(plan: &super::types::MatmulPlanTelemetry) {
    crate::out_println!("--- Matmul Plan (docs/design/llama_cpp_parity.md §2.2) ---");
    crate::out_println!("  Prefill plan:            {}", plan.prefill);
    crate::out_println!("  Decode plan:             {}", plan.decode);
    crate::out_println!("  CoopMat tier:            {}", plan.coopmat_tier);
    crate::out_println!(
        "  quantize_q8_1 dispatches: {}",
        plan.q8_1_quantize_dispatches
    );
}

pub(crate) fn resolve_baseline_table(
    opts: &BenchOptions<'_>,
    report: &BenchmarkReport,
) -> Result<Option<BaselineComparisonTable>> {
    let baseline_to_compare = if let Some(path) = opts.baseline_path {
        Some(load_baseline_report(path)?)
    } else if opts.output_markdown.is_some() {
        let default_path = Path::new(DEFAULT_BASELINE_PATH);
        if default_path.exists() {
            Some(load_baseline_report(default_path)?)
        } else {
            return Err(flm_common::Error::Config(
                "cannot publish comparison table without a baseline JSON file".to_owned(),
            ));
        }
    } else {
        None
    };

    Ok(baseline_to_compare
        .as_ref()
        .map(|base| compare_with_baseline(report, base)))
}

/// Verify a benchmark report against a committed baseline JSON file within a tolerance fraction.
///
/// Ensures throughput does not regress by more than `tolerance_fraction` (e.g. 0.15 for 15%),
/// that Trap T1 clamp guards did not fire, that peak host and GPU memory remain within the hard ceiling,
/// and that structured provenance metadata is present and populated on both report and baseline (TODO L9.9, L9.6, L13.9).
///
/// # Errors
/// Returns `Error::Config` if the baseline cannot be read or parsed, if regression is detected,
/// or if provenance metadata is missing.
pub fn verify_against_baseline(
    report: &BenchmarkReport,
    baseline_path: &Path,
    tolerance_fraction: f64,
) -> Result<()> {
    if !report.provenance.is_populated() {
        return Err(flm_common::Error::Config(
            "benchmark report is missing required provenance metadata (TODO L9.9)".to_owned(),
        ));
    }

    let baseline = load_baseline_report(baseline_path)?;

    if !baseline.provenance.is_populated() {
        return Err(flm_common::Error::Config(
            "baseline report is missing required provenance metadata (TODO L9.9)".to_owned(),
        ));
    }

    if report.t1_clip_guard_fires > 0 {
        return Err(flm_common::Error::Config(format!(
            "Trap T1 clamp guard fired {} times during benchmark",
            report.t1_clip_guard_fires
        )));
    }

    if report.peak_host_rss_bytes > flm_common::HARD_CEILING_BYTES {
        return Err(flm_common::Error::Config(format!(
            "peak host RSS exceeded hard ceiling: got {} bytes, max {} bytes",
            report.peak_host_rss_bytes,
            flm_common::HARD_CEILING_BYTES
        )));
    }

    if report.peak_gpu_allocated_bytes > flm_common::HARD_CEILING_BYTES {
        return Err(flm_common::Error::Config(format!(
            "peak GPU allocated bytes exceeded hard ceiling: got {} bytes, max {} bytes",
            report.peak_gpu_allocated_bytes,
            flm_common::HARD_CEILING_BYTES
        )));
    }

    let min_prefill = baseline.prefill_tok_per_sec * (1.0 - tolerance_fraction);
    if !report.prefill_tok_per_sec.is_finite()
        || !min_prefill.is_finite()
        || report.prefill_tok_per_sec < min_prefill
    {
        return Err(flm_common::Error::Config(format!(
            "prefill throughput regression: got {:.2} tok/s, expected >= {:.2} tok/s (baseline: {:.2}, tolerance: {:.1}%)",
            report.prefill_tok_per_sec,
            min_prefill,
            baseline.prefill_tok_per_sec,
            tolerance_fraction * 100.0,
        )));
    }

    let min_decode = baseline.decode_tok_per_sec * (1.0 - tolerance_fraction);
    if !report.decode_tok_per_sec.is_finite()
        || !min_decode.is_finite()
        || report.decode_tok_per_sec < min_decode
    {
        return Err(flm_common::Error::Config(format!(
            "decode throughput regression: got {:.2} tok/s, expected >= {:.2} tok/s (baseline: {:.2}, tolerance: {:.1}%)",
            report.decode_tok_per_sec,
            min_decode,
            baseline.decode_tok_per_sec,
            tolerance_fraction * 100.0,
        )));
    }

    if !report.expert_cache_hit_rate.is_finite() || !baseline.expert_cache_hit_rate.is_finite() {
        return Err(flm_common::Error::Config(format!(
            "expert cache hit rate must be finite: got report={}, baseline={}",
            report.expert_cache_hit_rate, baseline.expert_cache_hit_rate
        )));
    }

    if baseline.expert_cache_hit_rate > 0.0 {
        let min_hit_rate = (baseline.expert_cache_hit_rate * (1.0 - tolerance_fraction)).max(0.0);
        if !min_hit_rate.is_finite() || report.expert_cache_hit_rate < min_hit_rate {
            return Err(flm_common::Error::Config(format!(
                "expert cache hit rate regression: got {:.2}%, expected >= {:.2}% (baseline: {:.2}%, tolerance: {:.1}%)",
                report.expert_cache_hit_rate * 100.0,
                min_hit_rate * 100.0,
                baseline.expert_cache_hit_rate * 100.0,
                tolerance_fraction * 100.0,
            )));
        }
    }

    Ok(())
}
