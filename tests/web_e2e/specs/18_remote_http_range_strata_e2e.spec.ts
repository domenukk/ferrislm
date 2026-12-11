import { test, expect, type BrowserContext } from "@playwright/test";
import { FlutterAppPage } from "../fixtures/flutter_page.js";
import { buildExecutableNvfp4StrataRepoFiles } from "./strata_pack_fixture.js";

const MAX_REMOTE_STREAM_WASM_HEAP_BYTES = 536_870_912; // 512 MiB

interface NodeBufferCtor {
  from(data: Uint8Array | string): Uint8Array & { toString(enc?: string): string };
}
interface NodeServerResponse {
  setHeader(k: string, v: string): void;
  writeHead(status: number, headers?: Record<string, string>): void;
  end(body?: Uint8Array | string): void;
}
interface NodeFsModule {
  existsSync(p: string): boolean;
  statSync(p: string): { size: number; isFile(): boolean };
  readFileSync(p: string): Uint8Array;
  openSync(p: string, flags: string): number;
  readSync(fd: number, buf: Uint8Array, offset: number, length: number, position: number): number;
  closeSync(fd: number): void;
}
interface NodePathModule {
  resolve(...a: string[]): string;
  join(...a: string[]): string;
  normalize(p: string): string;
}
interface NodeHttpModule {
  createServer(
    handler: (
      req: {
        method?: string;
        url?: string;
        headers: Record<string, string | string[] | undefined>;
      },
      res: NodeServerResponse,
    ) => void,
  ): {
    listen(p: number, h: string, cb: () => void): void;
    address(): { port: number } | string | null;
    close(cb: () => void): void;
  };
}
interface NodeProcessGlobal {
  cwd(): string;
  getBuiltinModule<T>(name: string): T;
}

function getHttpAndBuffer(): {
  http: NodeHttpModule;
  fs: NodeFsModule;
  path: NodePathModule;
  cwd: string;
  bufCtor: NodeBufferCtor;
} {
  const proc = (globalThis as unknown as { process?: NodeProcessGlobal }).process;
  const bufCtor = (globalThis as unknown as { Buffer?: NodeBufferCtor }).Buffer;
  if (proc === undefined || bufCtor === undefined) {
    throw new Error("Node process/Buffer unavailable");
  }
  return {
    http: proc.getBuiltinModule<NodeHttpModule>("node:http"),
    fs: proc.getBuiltinModule<NodeFsModule>("node:fs"),
    path: proc.getBuiltinModule<NodePathModule>("node:path"),
    cwd: proc.cwd(),
    bufCtor,
  };
}

interface BrowserWorkerHarness {
  worker: Worker;
  send(
    msg: Record<string, unknown>,
    until: string[],
    timeoutMs?: number,
  ): Promise<Array<Record<string, unknown>>>;
  runPrompt(
    reqId: number,
    text: string,
    maxToks: number,
    timeoutMs?: number,
  ): Promise<{ text: string; chunks: number; elapsedMs: number }>;
  wasmBytes(reqId: number): Promise<number>;
  gpuDispatches(): Promise<number>;
}
interface WindowWithHarness {
  __flmOpenWorker?: () => BrowserWorkerHarness;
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
    const send: BrowserWorkerHarness["send"] = (msg, until, timeoutMs = 90_000) =>
      new Promise((resolve, reject) => {
        const frames: Array<Record<string, unknown>> = [];
        const timer = window.setTimeout(
          () => reject(new Error(`RPC timeout: ${until.join(",")}`)),
          timeoutMs,
        );
        const onMsg = (ev: MessageEvent): void => {
          const p: Record<string, unknown> =
            typeof ev.data === "string"
              ? (JSON.parse(ev.data) as Record<string, unknown>)
              : (ev.data as Record<string, unknown>);
          frames.push(p);
          const t = typeof p.type === "string" ? p.type : "";
          if (t === "error" || until.includes(t)) {
            window.clearTimeout(timer);
            worker.removeEventListener("message", onMsg);
            if (t === "error") reject(new Error(`Worker RPC error: ${JSON.stringify(p)}`));
            else resolve(frames);
          }
        };
        worker.addEventListener("message", onMsg);
        worker.postMessage(JSON.stringify(msg));
      });
    return {
      worker,
      send,
      runPrompt: async (reqId, text, maxToks, timeoutMs = 120_000) => {
        const t0 = performance.now();
        const gf = await send(
          {
            type: "generate",
            request_id: reqId,
            temperature: 0.0,
            top_p: 1.0,
            max_tokens: maxToks,
            messages: [
              {
                id: `turn-${reqId}`,
                role: "User",
                content: [{ Text: text }],
                meta: { timestamp_ms: null, token_count: null, model_id: null },
              },
            ],
          },
          ["finish"],
          timeoutMs,
        );
        const elapsedMs = Math.round(performance.now() - t0);
        const cs = gf.filter((f) => f.type === "token_chunk" && typeof f.text === "string");
        return { text: cs.map((f) => String(f.text)).join(""), chunks: cs.length, elapsedMs };
      },
      wasmBytes: async (reqId: number) => {
        const df = await send(
          { control_op: "engine_diagnostics", request_id: reqId },
          ["engine_diagnostics_ready"],
          30_000,
        );
        const d = (df.find((f) => f.type === "engine_diagnostics_ready")?.diagnostics ??
          {}) as Record<string, unknown>;
        return typeof d.wasm_linear_memory_bytes === "number" ? d.wasm_linear_memory_bytes : 0;
      },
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

function parseByteRange(rangeHdr: string | null, total: number): [number, number] | null {
  if (rangeHdr === null || !rangeHdr.startsWith("bytes=")) return null;
  const [sStr, eStr] = rangeHdr.slice(6).split("-");
  const s = Number.parseInt(sStr ?? "0", 10);
  const e = Math.min(eStr && eStr.length > 0 ? Number.parseInt(eStr, 10) : total - 1, total - 1);
  return !Number.isNaN(s) && s >= 0 && s < total && e >= s ? [s, e] : null;
}

test.describe("Zero-OPFS Remote HTTP 206 Range MoE & Weight Streaming in Incognito Browser", () => {
  test("Incognito Chromium Worker streams StrataPack MoE weights over HTTP 206 Range + WebGPU with 0 OPFS files", async ({
    page,
  }) => {
    const { bufCtor } = getHttpAndBuffer();
    const strataFiles = await buildExecutableNvfp4StrataRepoFiles();

    let range206Requests = 0;
    let expertsRangeRequests = 0;
    let rangeBytesServed = 0;

    await page.context().route("**/remote-strata/**", async (route) => {
      const req = route.request();
      const pathname = decodeURIComponent(new URL(req.url()).pathname);
      const prefix = "/remote-strata/";
      const rel = pathname.startsWith(prefix) ? pathname.slice(prefix.length) : "";
      const fileEntry = strataFiles.get(rel);
      if (fileEntry === undefined) {
        await route.fulfill({ status: 404, body: "missing asset" });
        return;
      }
      const full = fileEntry.bytes;
      const rangeHeader = req.headers()["range"] ?? null;
      const rng = parseByteRange(rangeHeader, full.byteLength);
      if (rng !== null) {
        const slice = full.subarray(rng[0], rng[1] + 1);
        range206Requests += 1;
        rangeBytesServed += slice.byteLength;
        if (rel === "experts.bin") {
          expertsRangeRequests += 1;
        }
        await route.fulfill({
          status: 206,
          contentType: "application/octet-stream",
          body: bufCtor.from(slice) as unknown as string,
          headers: {
            "Accept-Ranges": "bytes",
            "Content-Range": `bytes ${rng[0]}-${rng[1]}/${full.byteLength}`,
            "Content-Length": String(slice.byteLength),
          },
        });
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: "application/octet-stream",
        body: bufCtor.from(full) as unknown as string,
        headers: {
          "Accept-Ranges": "bytes",
          "Content-Length": String(full.byteLength),
        },
      });
    });

    await instrumentWorkerRoute(page.context());
    await page.addInitScript(installBrowserWorkerHarness);
    await new FlutterAppPage(page).gotoApp("/");

    const outcome = await page.evaluate(async () => {
      const packUrl = `${window.location.origin}/remote-strata`;
      const openFn = (window as unknown as WindowWithHarness).__flmOpenWorker;
      if (openFn === undefined) throw new Error("Missing worker harness");
      const { worker, send, runPrompt, wasmBytes, gpuDispatches } = openFn();

      const initFrames = await send(
        { type: "initialize", model_name: packUrl, max_context_length: 128 },
        ["init_result"],
      );
      const initOk = initFrames.some((f) => f.type === "init_result" && f.success === true);
      const gen1 = await runPrompt(1801, "Hi", 4, 90_000);
      const gen2 = await runPrompt(1802, "Hi", 4, 90_000);
      const wasmLinearMemoryBytes = await wasmBytes(1803);
      const webgpuDispatches = await gpuDispatches();

      const rootDir = await navigator.storage.getDirectory();
      const opfsNames: string[] = [];
      const iter = (rootDir as unknown as { keys(): AsyncIterable<string> }).keys();
      for await (const name of iter) {
        if (name.includes("remote-strata")) {
          opfsNames.push(name);
        }
      }
      worker.terminate();
      return {
        initOk,
        gen1,
        gen2,
        wasmLinearMemoryBytes,
        webgpuDispatches,
        opfsNames,
      };
    });

    console.log(
      "ZERO_OPFS_REMOTE_HTTP_RANGE_WEB_RECEIPT=" +
        JSON.stringify({
          ...outcome,
          range206Requests,
          expertsRangeRequests,
          rangeBytesServed,
        }),
    );

    expect(outcome.initOk).toBe(true);
    expect(outcome.gen1.text.length).toBeGreaterThan(0);
    expect(outcome.gen2.text).toBe(outcome.gen1.text);
    expect(outcome.webgpuDispatches).toBeGreaterThan(0);
    expect(outcome.opfsNames).toEqual([]);
    expect(outcome.wasmLinearMemoryBytes).toBeGreaterThan(0);
    expect(outcome.wasmLinearMemoryBytes).toBeLessThan(MAX_REMOTE_STREAM_WASM_HEAP_BYTES);
    expect(range206Requests).toBeGreaterThan(0);
    expect(expertsRangeRequests).toBeGreaterThan(0);
    expect(rangeBytesServed).toBeGreaterThan(0);
  });
});
