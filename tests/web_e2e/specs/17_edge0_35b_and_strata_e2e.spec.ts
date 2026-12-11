import { test, expect, chromium, type BrowserContext } from "@playwright/test";
import { FlutterAppPage, UI_CONSTANTS } from "../fixtures/flutter_page.js";
import { buildExecutableNvfp4StrataRepoFiles } from "./strata_pack_fixture.js";

const SEEDED_PART_BYTES = 4096;
const WASM_LINEAR_HEAP_CEILING_BYTES = 1_610_612_736; // 1.5 GiB
const WASM32_MAX_LINEAR_HEAP_BYTES = 4_294_967_296; // 4.0 GiB
const DEFAULT_APP_BASE_URL = "http://127.0.0.1:8085";

interface NodeBufferCtor {
  from(data: Uint8Array | string): Uint8Array & { toString(enc?: string): string };
  byteLength(text: string): number;
}
interface NodeServerResponse {
  setHeader(k: string, v: string): void;
  writeHead(status: number, headers?: Record<string, string>): void;
  end(body?: string): void;
}
interface NodeFsModule {
  existsSync(p: string): boolean;
  mkdirSync(p: string, opts: { recursive: boolean }): void;
  readFileSync(p: string, enc: "utf-8"): string;
  readdirSync(p: string, opts: { withFileTypes: true }): Array<{ name: string; isFile(): boolean }>;
  statSync(p: string): { size: number; isFile(): boolean };
  createReadStream(
    p: string,
    opts?: { start: number; end: number },
  ): { pipe(d: NodeServerResponse): void };
  mkdtempSync(prefix: string): string;
  rmSync(p: string, opts: { recursive: boolean; force: boolean }): void;
}
interface NodeHttpModule {
  createServer(
    handler?: (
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
interface NodeChildProcessModule {
  spawn(
    cmd: string,
    args: string[],
    opts: { cwd: string; detached: boolean; stdio: Array<"ignore" | "pipe"> },
  ): {
    pid?: number;
    exitCode: number | null;
    stderr: { on(ev: "data", cb: (c: { toString(enc?: string): string }) => void): void } | null;
    once(ev: "exit", cb: () => void): void;
  };
}
interface NodeProcessGlobal {
  cwd(): string;
  env: Record<string, string | undefined>;
  kill(pid: number, signal: string): void;
  getBuiltinModule<T>(name: string): T;
}

function nodeProc(): NodeProcessGlobal {
  const p = (globalThis as unknown as { process?: NodeProcessGlobal }).process;
  if (p === undefined) throw new Error("Node process global unavailable");
  return p;
}

function getNodeModules() {
  const proc = nodeProc();
  const bufCtor = (globalThis as unknown as { Buffer?: NodeBufferCtor }).Buffer;
  if (bufCtor === undefined) throw new Error("Node Buffer unavailable");
  return {
    fs: proc.getBuiltinModule<NodeFsModule>("node:fs"),
    path: proc.getBuiltinModule<{
      resolve(...a: string[]): string;
      join(...a: string[]): string;
      basename(p: string): string;
    }>("node:path"),
    os: proc.getBuiltinModule<{ tmpdir(): string; homedir(): string }>("node:os"),
    http: proc.getBuiltinModule<NodeHttpModule>("node:http"),
    cp: proc.getBuiltinModule<NodeChildProcessModule>("node:child_process"),
    bufCtor,
  };
}

function resolveRepoRoot(): string {
  const { fs, path } = getNodeModules();
  const cwd = nodeProc().cwd();
  return fs.existsSync(path.join(cwd, "Cargo.toml")) ? cwd : path.resolve(cwd, "../..");
}

interface VerifiedFileEntry {
  size: number;
  sha256: string;
  digest?: { algo?: string; hex?: string };
}
interface VerifiedManifestJson {
  files?: Record<string, VerifiedFileEntry>;
}
interface LocalModelHttpServer {
  baseUrl: string;
  rangeRequestsObserved: number;
  close(): Promise<void>;
}

async function startLocalModelDirHttpServer(
  modelDir: string,
  repoSlug: string,
): Promise<LocalModelHttpServer> {
  const { fs, path, http, bufCtor } = getNodeModules();
  const verifiedPath = path.join(modelDir, ".flm_verified.json");
  const verifiedRaw: VerifiedManifestJson = fs.existsSync(verifiedPath)
    ? (JSON.parse(fs.readFileSync(verifiedPath, "utf-8")) as VerifiedManifestJson)
    : {};
  const manifestFiles = verifiedRaw.files ?? {};

  const siblings: Array<{
    rfilename: string;
    size: number;
    blobId?: string;
    lfs?: { oid: string; size: number; pointerSize: number };
  }> = [];
  for (const ent of fs.readdirSync(modelDir, { withFileTypes: true })) {
    if (!ent.isFile() || ent.name.startsWith(".")) continue;
    const stat = fs.statSync(path.join(modelDir, ent.name));
    const meta = manifestFiles[ent.name];
    const hex = meta?.size === stat.size ? (meta.digest?.hex ?? meta.sha256 ?? "") : "";
    siblings.push({
      rfilename: ent.name,
      size: stat.size,
      ...(hex.length >= 40 ? { blobId: hex.slice(0, 40) } : {}),
      ...(hex.length === 64 ? { lfs: { oid: hex, size: stat.size, pointerSize: 134 } } : {}),
    });
  }

  let rangeRequestsObserved = 0;
  const server = http.createServer((req, res) => {
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Range, If-Range, Authorization, Content-Type");
    res.setHeader(
      "Access-Control-Expose-Headers",
      "Content-Length, Content-Range, Accept-Ranges, ETag",
    );
    if (req.method === "OPTIONS") {
      res.writeHead(204);
      res.end();
      return;
    }
    const pathname = decodeURIComponent(new URL(req.url ?? "/", "http://127.0.0.1").pathname);
    if (pathname.startsWith(`/api/models/${repoSlug}/revision/`)) {
      const payload = JSON.stringify({ id: repoSlug, sha: "191d35b00001", siblings });
      res.writeHead(200, {
        "Content-Type": "application/json",
        "Content-Length": String(bufCtor.byteLength(payload)),
      });
      res.end(payload);
      return;
    }

    const resolvePrefix = `/${repoSlug}/resolve/`;
    if (!pathname.startsWith(resolvePrefix)) {
      res.writeHead(404);
      res.end("unhandled");
      return;
    }
    const tail = pathname.slice(resolvePrefix.length);
    const slash = tail.indexOf("/");
    const relFile = slash >= 0 ? tail.slice(slash + 1) : "";
    const safeName = path.basename(relFile);
    const fullPath = path.join(modelDir, safeName);
    if (safeName !== relFile || !fs.existsSync(fullPath) || !fs.statSync(fullPath).isFile()) {
      res.writeHead(404);
      res.end("not found");
      return;
    }

    const totalSize = fs.statSync(fullPath).size;
    const meta = manifestFiles[safeName];
    const etag = `"${meta?.size === totalSize ? (meta.digest?.hex ?? meta.sha256 ?? safeName) : safeName}-${totalSize}"`;
    const rangeRaw = req.headers["range"];
    const rng = parseByteRange(typeof rangeRaw === "string" ? rangeRaw : null, totalSize);
    if (rng !== null) {
      rangeRequestsObserved += 1;
      res.writeHead(206, {
        "Content-Type": "application/octet-stream",
        "Accept-Ranges": "bytes",
        "Content-Range": `bytes ${rng[0]}-${rng[1]}/${totalSize}`,
        "Content-Length": String(rng[1] - rng[0] + 1),
        ETag: etag,
      });
      if (req.method === "HEAD") res.end();
      else fs.createReadStream(fullPath, { start: rng[0], end: rng[1] }).pipe(res);
      return;
    }
    res.writeHead(200, {
      "Content-Type": "application/octet-stream",
      "Accept-Ranges": "bytes",
      "Content-Length": String(totalSize),
      ETag: etag,
    });
    if (req.method === "HEAD") res.end();
    else fs.createReadStream(fullPath).pipe(res);
  });

  await new Promise<void>((r) => server.listen(0, "127.0.0.1", () => r()));
  const addr = server.address();
  const port = typeof addr === "object" && addr !== null ? addr.port : 0;
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    get rangeRequestsObserved(): number {
      return rangeRequestsObserved;
    },
    close: () => new Promise<void>((r) => server.close(() => r())),
  };
}

interface LiveFlmServeHandle {
  baseUrl: string;
  modelId: string;
  stop(): Promise<void>;
}

async function allocateFreePort(): Promise<number> {
  const srv = getNodeModules().http.createServer();
  await new Promise<void>((r) => srv.listen(0, "127.0.0.1", () => r()));
  const addr = srv.address();
  const port = typeof addr === "object" && addr !== null ? addr.port : 0;
  await new Promise<void>((r) => srv.close(() => r()));
  return port;
}

async function startOrAttachFlmServe120b(repoRoot: string): Promise<LiveFlmServeHandle | null> {
  const { fs, path, os, cp } = getNodeModules();
  const procGlobal = nodeProc();
  const envUrl = procGlobal.env["FLM_LIVE_SERVE_URL"]?.trim();
  if (envUrl !== undefined && envUrl.length > 0) {
    const cleanBase = envUrl.replace(/\/v1\/?$/, "");
    const body = (await (await fetch(`${cleanBase}/v1/models`)).json()) as {
      data?: Array<{ id?: string }>;
    };
    return { baseUrl: cleanBase, modelId: body.data?.[0]?.id ?? "edge0-120b-q3k", async stop() {} };
  }
  const flmBin = path.join(repoRoot, "target", "release", "flm");
  const model120bDir = path.join(repoRoot, "models", "edge0-120b");
  if (!fs.existsSync(flmBin) || !fs.existsSync(model120bDir)) return null;

  const port = await allocateFreePort();
  const tmpStore = fs.mkdtempSync(path.join(os.tmpdir(), "flm-web-e2e-120b-"));
  const serveArgs = [
    "serve",
    model120bDir,
    "--host",
    "127.0.0.1",
    "--port",
    String(port),
    "--store-dir",
    tmpStore,
  ];
  const child = cp.spawn(flmBin, serveArgs, {
    cwd: repoRoot,
    detached: true,
    stdio: ["ignore", "ignore", "pipe"],
  });
  let stderrTail = "";
  child.stderr?.on("data", (c) => {
    stderrTail = (stderrTail + c.toString("utf-8")).slice(-2000);
  });

  const killGroup = (sig: string): void => {
    if (child.pid === undefined || child.exitCode !== null) return;
    try {
      procGlobal.kill(-child.pid, sig);
    } catch (err: unknown) {
      if ((err as { code?: string }).code !== "ESRCH") throw err;
    }
  };
  const stop = async (): Promise<void> => {
    if (child.pid !== undefined && child.exitCode === null) {
      killGroup("SIGTERM");
      await new Promise<void>((r) => {
        const t = setTimeout(() => (killGroup("SIGKILL"), r()), 5000);
        child.once("exit", () => (clearTimeout(t), r()));
      });
    }
    fs.rmSync(tmpStore, { recursive: true, force: true });
  };

  const baseUrl = `http://127.0.0.1:${port}`;
  const deadline = Date.now() + 180_000;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) {
      await stop();
      throw new Error(`flm serve exited early (${child.exitCode}): ${stderrTail}`);
    }
    try {
      const resp = await fetch(`${baseUrl}/v1/models`);
      if (resp.ok) {
        const body = (await resp.json()) as { data?: Array<{ id?: string }> };
        return { baseUrl, modelId: body.data?.[0]?.id ?? "edge0-120b-q3k", stop };
      }
    } catch (err: unknown) {
      if (Date.now() + 1000 >= deadline) {
        await stop();
        throw err;
      }
    }
    await new Promise((r) => setTimeout(r, 1000));
  }
  await stop();
  throw new Error(`Timed out waiting for flm serve on ${baseUrl}: ${stderrTail}`);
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
      runPrompt: async (reqId, text, maxToks, timeoutMs = 300_000) => {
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

test.describe("L191.D: Browser OPFS/WebGPU Strata Pack, Persistent 20 GB Edge0-35B, & Live Edge0-120B Serve UI", () => {
  let activeServe: LiveFlmServeHandle | null = null;

  test.afterEach(async () => {
    if (activeServe !== null) {
      const handle = activeServe;
      activeServe = null;
      await handle.stop();
    }
  });

  test("1. OPFS HTTP 206 Range resume + Strata WebGPU + < 1.5 GiB wasm32 heap + OPFS prune", async ({
    page,
  }) => {
    test.setTimeout(180_000);
    const { bufCtor } = getNodeModules();
    const strataFiles = await buildExecutableNvfp4StrataRepoFiles();
    const seededPrefix = Array.from(
      (strataFiles.get("experts.bin")?.bytes ?? new Uint8Array()).subarray(0, SEEDED_PART_BYTES),
    );
    const observedRequests: Array<{ path: string; range: string | null }> = [];
    await page.context().route("**/mock-l191d-strata/**", async (route) => {
      const req = route.request();
      const subPath = decodeURIComponent(
        new URL(req.url()).pathname.replace(/^\/mock-l191d-strata/, ""),
      );
      const rangeHeader = req.headers()["range"] ?? null;
      observedRequests.push({ path: subPath, range: rangeHeader });
      const revMatch = /^\/api\/models\/([^/]+\/[^/]+)\/revision\/([^/]+)$/.exec(subPath);
      if (revMatch !== null) {
        const siblings = Array.from(strataFiles.entries()).map(([rfilename, info]) => ({
          rfilename,
          size: info.bytes.byteLength,
          lfs: { oid: info.sha256, size: info.bytes.byteLength, pointerSize: 132 },
        }));
        const body = JSON.stringify({ id: revMatch[1] ?? "", sha: "191dcafe0001", siblings });
        await route.fulfill({ status: 200, contentType: "application/json", body });
        return;
      }
      const resolveMatch = /^\/([^/]+\/[^/]+)\/resolve\/[^/]+\/(.+)$/.exec(subPath);
      const fileEntry = resolveMatch !== null ? strataFiles.get(resolveMatch[2] ?? "") : undefined;
      if (fileEntry === undefined) {
        await route.fulfill({ status: 404, body: "not found" });
        return;
      }
      const full = fileEntry.bytes;
      const rng = parseByteRange(rangeHeader, full.byteLength);
      const slice = rng !== null ? full.subarray(rng[0], rng[1] + 1) : full;
      const headers: Record<string, string> = {
        "Accept-Ranges": "bytes",
        "Content-Length": String(slice.byteLength),
        ETag: `"${fileEntry.sha256}"`,
      };
      if (rng !== null) headers["Content-Range"] = `bytes ${rng[0]}-${rng[1]}/${full.byteLength}`;
      await route.fulfill({
        status: rng !== null ? 206 : 200,
        contentType: "application/octet-stream",
        body: bufCtor.from(slice) as unknown as string,
        headers,
      });
    });

    await instrumentWorkerRoute(page.context());
    await page.addInitScript(installBrowserWorkerHarness);
    await new FlutterAppPage(page).gotoApp("/");
    const outcome = await page.evaluate(
      async (args: { prefixBytes: number[] }) => {
        const openFn = (window as unknown as WindowWithHarness).__flmOpenWorker;
        if (openFn === undefined) throw new Error("Missing worker harness");
        const { worker, send, runPrompt, wasmBytes, gpuDispatches } = openFn();
        const repoId = "synth-l191d/strata-nvfp4";
        const opfsPrefix = "synth-l191d__strata-nvfp4__";

        await send({ type: "delete_opfs_model", request_id: 1710, repo_id: repoId }, [
          "model_deleted",
        ]);
        const rootDir = await navigator.storage.getDirectory();
        const writable = await (
          await rootDir.getFileHandle(`${opfsPrefix}experts.bin.part`, { create: true })
        ).createWritable();
        await writable.write(new Uint8Array(args.prefixBytes));
        await writable.close();

        await send(
          {
            type: "download_hf_model",
            request_id: 1711,
            repo_id: repoId,
            revision: "main",
            hf_token: null,
            base_url: `${window.location.origin}/mock-l191d-strata`,
          },
          ["finish"],
        );
        const existsInOpfs = async (key: string): Promise<boolean> => {
          try {
            return (await (await rootDir.getFileHandle(key, { create: false })).getFile()).size > 0;
          } catch (err: unknown) {
            if (err instanceof DOMException && err.name === "NotFoundError") return false;
            throw err;
          }
        };

        const expectedRetained =
          "model.json,model-skeleton.gguf,experts.bin,native_experts.txt,index.txt,labels.bin,latent_dense_q4.bin,ple-fp8.gguf,tokenizer__tokenizer.json".split(
            ",",
          );
        const retainedKeys: string[] = [];
        for (const k of expectedRetained)
          if (await existsInOpfs(`${opfsPrefix}${k}`)) retainedKeys.push(k);
        const skippedKeys: string[] = [];
        for (const k of ["dense.bin", "mmproj-bf16.gguf"])
          if (await existsInOpfs(`${opfsPrefix}${k}`)) skippedKeys.push(k);

        const initFrames = await send(
          { type: "initialize", model_name: repoId, max_context_length: 128 },
          ["init_result"],
        );
        const initOk = initFrames.some((f) => f.type === "init_result" && f.success === true);
        const generatedText = (await runPrompt(1712, "Hi", 4, 90_000)).text;
        const wasmLinearMemoryBytes = await wasmBytes(1713);
        const webgpuDispatches = await gpuDispatches();

        await send({ type: "delete_opfs_model", request_id: 1714, repo_id: repoId }, [
          "model_deleted",
        ]);
        const prunedRemaining: string[] = [];
        for (const k of [...expectedRetained, "experts.bin.part"])
          if (await existsInOpfs(`${opfsPrefix}${k}`)) prunedRemaining.push(k);
        worker.terminate();
        return {
          initOk,
          generatedText,
          wasmLinearMemoryBytes,
          webgpuDispatches,
          retainedKeys,
          skippedKeys,
          prunedRemaining,
        };
      },
      { prefixBytes: seededPrefix },
    );
    console.log("L191D_WEB_STRATA_RECEIPT=" + JSON.stringify(outcome));

    expect(outcome.initOk).toBe(true);
    expect(outcome.generatedText.length).toBeGreaterThan(0);
    expect(outcome.webgpuDispatches).toBeGreaterThan(0);
    expect(outcome.wasmLinearMemoryBytes).toBeGreaterThan(0);
    expect(outcome.wasmLinearMemoryBytes).toBeLessThan(WASM_LINEAR_HEAP_CEILING_BYTES);
    expect(outcome.retainedKeys.length).toBe(9);
    expect(outcome.skippedKeys).toEqual([]);
    expect(outcome.prunedRemaining).toEqual([]);
    expect(
      observedRequests.some(
        (r) =>
          r.path.endsWith("/experts.bin") &&
          r.range?.startsWith(`bytes=${SEEDED_PART_BYTES}-`) === true,
      ),
    ).toBe(true);
    expect(
      observedRequests.some(
        (r) => r.path.includes("dense.bin") && !r.path.includes("latent_dense"),
      ),
    ).toBe(false);
    expect(observedRequests.some((r) => r.path.includes("mmproj"))).toBe(false);
  });

  test("2. Real models/edge0-35b (20 GB) persistent-context Chromium OPFS download + WebLocalBackend 64-bit OpfsByteSource WebGPU generation", async () => {
    test.setTimeout(900_000);
    const { fs, path, os } = getNodeModules();
    const repoRoot = resolveRepoRoot();
    const edge035bDir = path.join(repoRoot, "models", "edge0-35b");
    if (!fs.existsSync(edge035bDir)) return;

    const appBaseUrl = nodeProc().env["FLM_WEB_URL"] ?? DEFAULT_APP_BASE_URL;
    const configuredScratch = nodeProc().env["FLM_PW_PERSISTENT_DIR"]?.trim();
    const cacheRoot =
      configuredScratch && configuredScratch.length > 0
        ? configuredScratch
        : path.join(os.homedir(), ".cache", "flm-pw-opfs-35b");
    fs.mkdirSync(cacheRoot, { recursive: true });
    const tmpUserDataDir = fs.mkdtempSync(path.join(cacheRoot, "profile-"));

    const repoSlug = "local-l191d/edge0-35b";
    const modelServer = await startLocalModelDirHttpServer(edge035bDir, repoSlug);
    const persistentCtx = await chromium.launchPersistentContext(tmpUserDataDir, {
      channel: "chromium",
      headless: true,
      viewport: { width: 1280, height: 800 },
      args: [
        "--no-proxy-server",
        "--enable-unsafe-webgpu",
        "--enable-features=Vulkan,UseSkiaRenderer",
        "--use-angle=vulkan",
        "--ignore-gpu-blocklist",
        `--unsafely-treat-insecure-origin-as-secure=${appBaseUrl}`,
      ],
    });

    try {
      await persistentCtx.addInitScript(installBrowserWorkerHarness);
      const pPage = persistentCtx.pages()[0] ?? (await persistentCtx.newPage());
      await pPage.goto(`${appBaseUrl}/?demo=true&ttft_ms=50&hf_base_url=origin`);
      const outcome = await pPage.evaluate(
        async (args: { serverUrl: string; slug: string }) => {
          await navigator.storage.persist();
          const quotaBytes = (await navigator.storage.estimate()).quota ?? 0;
          const openFn = (window as unknown as WindowWithHarness).__flmOpenWorker;
          if (openFn === undefined) throw new Error("Missing worker harness");
          const { worker, send, runPrompt } = openFn();

          await send(
            { type: "delete_opfs_model", request_id: 1720, repo_id: args.slug },
            ["model_deleted"],
            60_000,
          );
          const dlStart = performance.now();
          await send(
            {
              type: "download_hf_model",
              request_id: 1721,
              repo_id: args.slug,
              revision: "main",
              hf_token: null,
              base_url: args.serverUrl,
            },
            ["finish"],
            600_000,
          );
          const downloadElapsedMs = Math.round(performance.now() - dlStart);

          const initFrames = await send(
            { type: "initialize", model_name: args.slug, max_context_length: 256 },
            ["init_result"],
            300_000,
          );
          const initRes = initFrames.find((f) => f.type === "init_result");
          const initOk = initRes?.success === true;
          const initError = initOk ? null : JSON.stringify(initRes ?? {});

          const gen = initOk
            ? await runPrompt(
                1722,
                "What is the capital of France? Answer in one word.",
                8,
                300_000,
              )
            : { text: "", chunks: 0, elapsedMs: 0 };
          const df = await send(
            { control_op: "engine_diagnostics", request_id: 1723 },
            ["engine_diagnostics_ready"],
            30_000,
          );
          const diag = (df.find((f) => f.type === "engine_diagnostics_ready")?.diagnostics ??
            {}) as Record<string, unknown>;
          const wasmLinearMemoryBytes =
            typeof diag.wasm_linear_memory_bytes === "number" ? diag.wasm_linear_memory_bytes : 0;
          const gpuSlotCapacity =
            typeof diag.gpu_slot_capacity === "number" ? diag.gpu_slot_capacity : 0;
          const gpuSlotResidentExperts =
            typeof diag.gpu_slot_resident_experts === "number" ? diag.gpu_slot_resident_experts : 0;
          const delFrames = await send(
            { type: "delete_opfs_model", request_id: 1724, repo_id: args.slug },
            ["model_deleted"],
            120_000,
          );
          worker.terminate();
          const tokPerSec =
            gen.elapsedMs > 0 ? Number(((gen.chunks * 1000) / gen.elapsedMs).toFixed(2)) : 0;
          return {
            quotaBytes,
            downloadElapsedMs,
            initOk,
            initError,
            generatedText: gen.text,
            tokPerSec,
            wasmLinearMemoryBytes,
            gpuSlotCapacity,
            gpuSlotResidentExperts,
            prunedCleanly: delFrames.some((f) => f.type === "model_deleted"),
          };
        },
        { serverUrl: modelServer.baseUrl, slug: repoSlug },
      );

      console.log("L191D_EDGE0_35B_PERSISTENT_RECEIPT=" + JSON.stringify(outcome));
      expect(outcome.quotaBytes).toBeGreaterThan(0);
      expect(outcome.initOk, `edge0-35b init failed: ${outcome.initError}`).toBe(true);
      expect(outcome.generatedText.toLowerCase()).toContain("paris");
      expect(outcome.gpuSlotCapacity).toBeGreaterThan(0);
      expect(outcome.gpuSlotResidentExperts).toBeGreaterThan(0);
      expect(outcome.wasmLinearMemoryBytes).toBeGreaterThan(0);
      expect(outcome.wasmLinearMemoryBytes).toBeLessThan(WASM32_MAX_LINEAR_HEAP_BYTES);
      expect(outcome.prunedCleanly).toBe(true);
    } finally {
      await persistentCtx.close();
      await modelServer.close();
      fs.rmSync(tmpUserDataDir, { recursive: true, force: true });
    }
  });

  test("3. Browser Flutter Web UI streams a real chat turn from live flm serve models/edge0-120b", async ({
    page,
  }) => {
    test.setTimeout(240_000);
    activeServe = await startOrAttachFlmServe120b(resolveRepoRoot());
    if (activeServe === null) return;

    const serveOrigin = activeServe.baseUrl;
    let serveTrafficSeen = 0;
    page.on("request", (req) => {
      if (req.url().startsWith(serveOrigin)) serveTrafficSeen += 1;
    });
    page.on("websocket", (ws) => {
      if (ws.url().includes(new URL(serveOrigin).host)) serveTrafficSeen += 1;
    });

    const endpoint = `${serveOrigin}/v1`;
    const modelId = activeServe.modelId;
    const tomlText = `schema_version = 1\n\n[routing]\ndefault = "remote"\n\n[[backends.remote]]\nid = "remote"\nprovider = "flm_serve"\nendpoint = "${endpoint}"\ndefault_model = "${modelId}"\n`;
    const cfgEntries: Array<[string, unknown]> = [
      ["tomlText", tomlText],
      ["onboardingCompleted", true],
      ["defaultBackend", "remote"],
      ["remoteEndpoint", endpoint],
      ["remoteProvider", "flm_serve"],
      ["remoteDefaultModel", modelId],
      ["remoteResolvedEndpoint", endpoint],
    ];
    await page.addInitScript(
      (raw: string) => window.localStorage.setItem("flm_browser_config_v1", raw),
      JSON.stringify(Object.fromEntries(cfgEntries)),
    );

    const uiApp = new FlutterAppPage(page);
    await uiApp.gotoApp("/?hf_base_url=origin");
    const prompt = "What is the capital of France? Reply with the single word Paris.";
    await uiApp.typeComposer(prompt);
    await page.keyboard.press("Enter");
    await page.waitForTimeout(UI_CONSTANTS.STREAMING_WAIT_MS);
    await uiApp.waitForTurnCompletionAndRevealActions(1);

    expect(await uiApp.containsSemanticsText(prompt)).toBe(true);
    await expect
      .poll(
        async () =>
          (await uiApp.getSemanticsTextList()).some(
            (s) => s !== prompt && s.toLowerCase().includes("paris"),
          ),
        { timeout: 30_000 },
      )
      .toBe(true);
    expect(serveTrafficSeen).toBeGreaterThanOrEqual(1);
    console.log(
      "L191D_WEB_UI_120B_SERVE_RECEIPT=" +
        JSON.stringify({ endpoint, modelId, serveTrafficSeen, verifiedReplyContainsParis: true }),
    );
  });
});
