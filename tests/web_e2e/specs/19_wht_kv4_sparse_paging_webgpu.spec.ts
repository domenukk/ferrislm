import { test, expect, type BrowserContext } from "@playwright/test";
import { FlutterAppPage } from "../fixtures/flutter_page.js";

const DEFAULT_BENCH_SEQ_LENS = [4_096, 16_384, 32_768];
const DEFAULT_BENCH_REPS = 4;
const DEFAULT_BENCH_WARMUP = 1;
const MIN_KL_RATIO_Q4_OVER_WHT_DC = 4.0;

interface KvQualityReport {
  kl_q4_0: number;
  kl_wht_no_dc: number;
  kl_wht_dc_lsq: number;
  kl_ratio_q4_over_wht_dc: number;
  mse_q4_0: number;
  mse_wht_dc_lsq: number;
  mse_ratio_q4_over_wht_dc: number;
  kl_k3v2_double_quant: number;
  needle_ranks: [number, number, number];
}

interface ColdAndCartridgeReport {
  direct_io_active: boolean;
  write_mb_s: number;
  read_mb_s: number;
  cold_fetches: number;
  hot_kv4_bytes: number;
  cold_spilled_bytes: number;
  cartridge_bytes: number;
  cartridge_encode_us: number;
  cartridge_mount_us: number;
  bit_exact_mount: boolean;
  kda_rejected_loudly: boolean;
}

interface GqaDecodeSweepPoint {
  seq_len: number;
  dense_bf16_us: number | null;
  dense_fp8_us: number | null;
  dense_q4_0_us: number | null;
  dense_wht_kv4_us: number | null;
  sparse_wht_kv4_us: number | null;
  sparse_wht_kv4_centroids_us: number | null;
  wht_page_score_us: number | null;
  wht_page_topk_us: number | null;
  skipped_reason?: string | null;
}

interface MlaDecodeSweepPoint {
  seq_len: number;
  dense_bf16_us: number | null;
  dense_wht_kv4_us: number | null;
  sparse_wht_kv4_us: number | null;
  wht_page_score_us: number | null;
  wht_page_topk_us: number | null;
  skipped_reason?: string | null;
}

interface KvCacheBenchReport {
  device_name: string;
  backend_kind: string;
  max_storage_buffer_binding_size: number;
  max_buffer_size: number;
  footprints: Array<Record<string, unknown>>;
  gqa_decode_sweep: GqaDecodeSweepPoint[];
  mla_decode_sweep: MlaDecodeSweepPoint[];
  pack_throughput: {
    num_tokens: number;
    row_dim: number;
    total_us: number;
    us_per_token: number;
    tokens_per_sec: number;
    bandwidth_gb_s: number;
  };
  quality: KvQualityReport;
  cold_and_cartridge: ColdAndCartridgeReport;
}

interface KvCacheBenchResponseFrame {
  type: "kv_cache_bench_report";
  request_id: number;
  report: KvCacheBenchReport;
  wasm_heap_bytes: number;
  opfs_cold_read_us: number;
  opfs_cartridge_bytes: number;
}

interface BrowserWorkerHarness {
  worker: Worker;
  send(
    msg: Record<string, unknown>,
    until: string[],
    timeoutMs?: number,
  ): Promise<Array<Record<string, unknown>>>;
  gpuDispatches(): Promise<number>;
}

interface WindowWithHarness {
  __flmOpenWorker?: () => BrowserWorkerHarness;
}

interface NodeProcessGlobal {
  env?: Record<string, string | undefined>;
}

const WORKER_GPU_HOOK_PREAMBLE =
  "let __gpuCount=0;if(typeof GPUComputePassEncoder!=='undefined'){const o=GPUComputePassEncoder.prototype.dispatchWorkgroups;GPUComputePassEncoder.prototype.dispatchWorkgroups=function(...a){__gpuCount+=1;return o.apply(this,a);};}const __ch=new BroadcastChannel('__flm_gpu_probe__');__ch.onmessage=(e)=>{if(e.data==='q')__ch.postMessage(__gpuCount);};\n";

async function instrumentWorkerRoute(ctx: BrowserContext): Promise<void> {
  await ctx.route("**/flm_worker.js", async (route) => {
    const resp = await route.fetch();
    await route.fulfill({ response: resp, body: WORKER_GPU_HOOK_PREAMBLE + (await resp.text()) });
  });
}

function installBrowserWorkerHarness(): void {
  (window as unknown as WindowWithHarness).__flmOpenWorker = (): BrowserWorkerHarness => {
    const worker = new Worker(`${window.location.origin}/flm_worker.js`, { type: "module" });
    const send: BrowserWorkerHarness["send"] = (msg, until, timeoutMs = 240_000) =>
      new Promise((resolve, reject) => {
        const frames: Array<Record<string, unknown>> = [];
        const timer = window.setTimeout(
          () => reject(new Error(`RPC timeout waiting for: ${until.join(",")}`)),
          timeoutMs,
        );
        const onMsg = (ev: MessageEvent): void => {
          const payload: Record<string, unknown> =
            typeof ev.data === "string"
              ? (JSON.parse(ev.data) as Record<string, unknown>)
              : (ev.data as Record<string, unknown>);
          frames.push(payload);
          const msgType = typeof payload.type === "string" ? payload.type : "";
          if (msgType === "error" || until.includes(msgType)) {
            window.clearTimeout(timer);
            worker.removeEventListener("message", onMsg);
            if (msgType === "error") {
              reject(new Error(`Worker RPC error: ${JSON.stringify(payload)}`));
            } else {
              resolve(frames);
            }
          }
        };
        worker.addEventListener("message", onMsg);
        worker.postMessage(JSON.stringify(msg));
      });
    return {
      worker,
      send,
      gpuDispatches: () =>
        new Promise<number>((resolve) => {
          let sum = 0;
          const ch = new BroadcastChannel("__flm_gpu_probe__");
          ch.onmessage = (e: MessageEvent) => {
            if (typeof e.data === "number") sum += e.data;
          };
          ch.postMessage("q");
          window.setTimeout(() => {
            ch.close();
            resolve(sum);
          }, 100);
        }),
    };
  };
}

function resolveBenchSeqLens(): number[] {
  const proc = (globalThis as unknown as { process?: NodeProcessGlobal }).process;
  const raw = proc?.env?.FLM_KV_BENCH_SEQ_LENS;
  if (raw === undefined || raw.trim().length === 0) {
    return DEFAULT_BENCH_SEQ_LENS;
  }
  const parsed = raw
    .split(",")
    .map((s) => Number.parseInt(s.trim(), 10))
    .filter((n) => Number.isFinite(n) && n > 0);
  if (parsed.length === 0) {
    throw new Error(`Invalid FLM_KV_BENCH_SEQ_LENS: '${raw}'`);
  }
  return parsed;
}

test.describe("WHT-KV4 & WHT-2bit Sparse KV Paging WebGPU + OPFS Benchmark (L197.B-2)", () => {
  test("Chromium WebGPU Worker executes BenchKvCache with OPFS FLMIKV1 + cold-slot verification", async ({
    page,
  }) => {
    test.setTimeout(360_000);
    const seqLens = resolveBenchSeqLens();
    await instrumentWorkerRoute(page.context());
    await page.addInitScript(installBrowserWorkerHarness);
    await new FlutterAppPage(page).gotoApp("/");

    const outcome = await page.evaluate(
      async ({ targetSeqLens, reps, warmup }) => {
        const openFn = (window as unknown as WindowWithHarness).__flmOpenWorker;
        if (openFn === undefined) {
          throw new Error("Missing __flmOpenWorker harness");
        }
        const { worker, send, gpuDispatches } = openFn();
        try {
          const frames = await send(
            {
              type: "bench_kv_cache",
              request_id: 197,
              seq_lens: targetSeqLens,
              reps,
              warmup,
            },
            ["kv_cache_bench_report"],
            300_000,
          );
          const benchFrame = frames.find(
            (f): f is KvCacheBenchResponseFrame & Record<string, unknown> =>
              f.type === "kv_cache_bench_report",
          );
          if (benchFrame === undefined) {
            throw new Error(`Missing kv_cache_bench_report frame: ${JSON.stringify(frames)}`);
          }
          const webgpuDispatches = await gpuDispatches();
          return { benchFrame, webgpuDispatches };
        } finally {
          worker.terminate();
        }
      },
      { targetSeqLens: seqLens, reps: DEFAULT_BENCH_REPS, warmup: DEFAULT_BENCH_WARMUP },
    );

    const { benchFrame, webgpuDispatches } = outcome;
    const { report } = benchFrame;

    console.log(
      JSON.stringify(
        {
          webgpu_dispatches: webgpuDispatches,
          wasm_heap_bytes: benchFrame.wasm_heap_bytes,
          opfs_cold_read_us: benchFrame.opfs_cold_read_us,
          opfs_cartridge_bytes: benchFrame.opfs_cartridge_bytes,
          report,
        },
        null,
        2,
      ),
    );

    expect(benchFrame.request_id).toBe(197);
    expect(benchFrame.opfs_cartridge_bytes).toBeGreaterThan(0);
    expect(benchFrame.opfs_cold_read_us).toBeGreaterThanOrEqual(0);
    expect(webgpuDispatches).toBeGreaterThan(0);
    expect(report.footprints.length).toBeGreaterThan(0);
    expect(report.gqa_decode_sweep.length).toBe(seqLens.length);
    expect(report.mla_decode_sweep.length).toBe(seqLens.length);
    expect(report.pack_throughput.tokens_per_sec).toBeGreaterThan(0);
    expect(report.quality.kl_ratio_q4_over_wht_dc).toBeGreaterThanOrEqual(
      MIN_KL_RATIO_Q4_OVER_WHT_DC,
    );
    expect(report.quality.needle_ranks).toEqual([1, 1, 1]);
    expect(report.cold_and_cartridge.bit_exact_mount).toBe(true);
    expect(report.cold_and_cartridge.kda_rejected_loudly).toBe(true);
  });
});
