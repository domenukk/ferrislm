#!/usr/bin/env npx tsx
/**
 * scripts/test_browser_e2e.ts
 * End-to-end browser OPFS streaming & WebGPU compute sanity harness (L21.21, L21.22, L21.23).
 *
 * Runs headless Chrome via ChromeDriver, executes real OPFS streaming and a verified
 * raw WebGPU compute dispatch sanity check in a DedicatedWorker, and fails loudly
 * if WebGPU is unavailable or the readback verification fails.
 */

import { spawn, type ChildProcess } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

interface WebGpuAdapterInfo {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
}

interface WebDriverSessionInfo {
  sessionId: string;
  browserName: string;
  browserVersion: string;
}

interface BrowserSmokePayload {
  status: string;
  ok?: boolean;
  error?: string;
  userAgent: string;
  persist: boolean;
  persistError?: string;
  quota: number;
  usage: number;
  dlBytes: number;
  dlMs: number;
  opfsReadBytes: number;
  readMs: number;
  adapterInfo: WebGpuAdapterInfo;
  sanityDispatches: number;
  sanityDispatchMs: number;
  sanityVerifiedElements: number;
}

const RANGED_SERVER_PORT = 8765;
const CHROMEDRIVER_PORT = 9515;
const SERVICE_READY_TIMEOUT_MS = 5_000;
const SERVICE_POLL_INTERVAL_MS = 200;
const OPFS_READ_CHUNK_BYTES = 64 * 1024;
const SANITY_DISPATCH_COUNT = 32;
const SANITY_ELEMENT_COUNT = 256;
const SANITY_BUFFER_BYTES = SANITY_ELEMENT_COUNT * Uint32Array.BYTES_PER_ELEMENT;
const SANITY_WORKGROUP_SIZE = 64;
const SANITY_WORKGROUP_COUNT = SANITY_ELEMENT_COUNT / SANITY_WORKGROUP_SIZE;
const SANITY_XOR_MASK = 0x5a;
const BYTES_PER_MIB = 1024 * 1024;
const BYTES_PER_GIB = 1024 * 1024 * 1024;
const MS_PER_SEC = 1_000;

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForUrl(url: string, timeoutMs: number): Promise<boolean> {
  const start = Date.now();
  let lastError: unknown = null;
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) return true;
    } catch (err) {
      lastError = err;
    }
    await sleep(SERVICE_POLL_INTERVAL_MS);
  }
  if (lastError !== null) {
    console.warn(`Timed out waiting for ${url}; last error: ${String(lastError)}`);
  }
  return false;
}

function findChromeDriver(): string {
  if (process.env.CHROMEDRIVER && fs.existsSync(process.env.CHROMEDRIVER)) {
    return process.env.CHROMEDRIVER;
  }
  const homeDir = os.homedir();
  const wasmPackCache = path.join(homeDir, ".cache", ".wasm-pack");
  if (fs.existsSync(wasmPackCache)) {
    const entries = fs.readdirSync(wasmPackCache);
    for (const entry of entries) {
      if (entry.startsWith("chromedriver")) {
        const candidate = path.join(wasmPackCache, entry, "chromedriver");
        if (fs.existsSync(candidate)) return candidate;
      }
    }
  }
  return "chromedriver";
}

function startProcess(bin: string, args: string[]): ChildProcess {
  return spawn(bin, args, { stdio: ["ignore", "pipe", "pipe"] });
}

interface WebDriverSessionResponse {
  value?: {
    sessionId?: string;
    capabilities?: {
      browserName?: string;
      browserVersion?: string;
    };
  };
}

async function createWebDriverSession(): Promise<WebDriverSessionInfo> {
  const sessionRes = await fetch(`http://127.0.0.1:${CHROMEDRIVER_PORT}/session`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      capabilities: {
        alwaysMatch: {
          browserName: "chrome",
          "goog:chromeOptions": {
            args: [
              "--headless=new",
              "--enable-unsafe-webgpu",
              "--use-gl=angle",
              "--enable-features=Vulkan,DefaultANGLEVulkan,WebGPU",
              "--no-sandbox",
              "--disable-gpu-sandbox",
              "--disable-setuid-sandbox",
            ],
          },
        },
      },
    }),
  });

  if (!sessionRes.ok) {
    throw new Error(`Failed to create WebDriver session: ${sessionRes.statusText}`);
  }

  const session = (await sessionRes.json()) as WebDriverSessionResponse;
  const sessionId = session.value?.sessionId;
  if (!sessionId) {
    throw new Error("No sessionId in WebDriver session response");
  }
  const browserName = session.value?.capabilities?.browserName ?? "unreported";
  const browserVersion = session.value?.capabilities?.browserVersion ?? "unreported";
  return { sessionId, browserName, browserVersion };
}

const IN_BROWSER_WORKER_CODE = `
self.onmessage = async () => {
  try {
    const root = await navigator.storage.getDirectory();
    const fh = await root.getFileHandle("smoke_opfs_stream.bin", { create: true });
    const handle = await fh.createSyncAccessHandle();
    handle.truncate(0);

    const fetchStart = performance.now();
    const res = await fetch("http://127.0.0.1:${RANGED_SERVER_PORT}/synthetic_model.bin");
    if (!res.ok || !res.body) {
      throw new Error("Failed fetching synthetic payload: HTTP " + res.status);
    }
    const reader = res.body.getReader();
    let dlBytes = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      handle.write(value, { at: dlBytes });
      dlBytes += value.byteLength;
    }
    handle.flush();
    const dlMs = performance.now() - fetchStart;

    const readBuf = new Uint8Array(${OPFS_READ_CHUNK_BYTES});
    const readStart = performance.now();
    let opfsReadBytes = 0;
    for (let offset = 0; offset < dlBytes; offset += readBuf.byteLength) {
      const n = handle.read(readBuf, { at: offset });
      opfsReadBytes += n;
    }
    const readMs = performance.now() - readStart;
    handle.close();

    if (!navigator.gpu) {
      throw new Error("WebGPU unavailable in DedicatedWorker: navigator.gpu is undefined");
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      throw new Error("WebGPU unavailable in DedicatedWorker: requestAdapter() returned null");
    }
    const rawInfo = adapter.info || {};
    const adapterInfo = {
      vendor: rawInfo.vendor || "unreported",
      architecture: rawInfo.architecture || "unreported",
      device: rawInfo.device || "unreported",
      description: rawInfo.description || "unreported",
    };

    const device = await adapter.requestDevice();
    const sm = device.createShaderModule({
      code:
        "@group(0) @binding(0) var<storage, read> in_buf: array<u32>;" +
        " @group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;" +
        " @compute @workgroup_size(${SANITY_WORKGROUP_SIZE})" +
        " fn main(@builtin(global_invocation_id) gid: vec3<u32>) {" +
        " let idx = gid.x;" +
        " if (idx < arrayLength(&in_buf)) { out_buf[idx] = in_buf[idx] ^ ${SANITY_XOR_MASK}u; }" +
        " }",
    });
    const pipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module: sm, entryPoint: "main" },
    });
    const inputWords = new Uint32Array(${SANITY_ELEMENT_COUNT});
    for (let i = 0; i < inputWords.length; i++) {
      inputWords[i] = (i * 17 + 3) >>> 0;
    }
    const inBuf = device.createBuffer({
      size: ${SANITY_BUFFER_BYTES},
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const outBuf = device.createBuffer({
      size: ${SANITY_BUFFER_BYTES},
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readbackBuf = device.createBuffer({
      size: ${SANITY_BUFFER_BYTES},
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    device.queue.writeBuffer(inBuf, 0, inputWords);
    const bg = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: outBuf } },
      ],
    });

    const sanityDispatches = ${SANITY_DISPATCH_COUNT};
    const compStart = performance.now();
    for (let i = 0; i < sanityDispatches; i++) {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(${SANITY_WORKGROUP_COUNT});
      pass.end();
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    const sanityDispatchMs = performance.now() - compStart;

    const verifyEnc = device.createCommandEncoder();
    verifyEnc.copyBufferToBuffer(outBuf, 0, readbackBuf, 0, ${SANITY_BUFFER_BYTES});
    device.queue.submit([verifyEnc.finish()]);
    await readbackBuf.mapAsync(GPUMapMode.READ);
    const gotWords = new Uint32Array(readbackBuf.getMappedRange().slice(0));
    readbackBuf.unmap();
    for (let i = 0; i < inputWords.length; i++) {
      const expected = (inputWords[i] ^ ${SANITY_XOR_MASK}) >>> 0;
      if (gotWords[i] !== expected) {
        throw new Error(
          "WebGPU compute sanity readback mismatch at index " +
            i +
            ": got " +
            gotWords[i] +
            ", expected " +
            expected,
        );
      }
    }

    self.postMessage({
      ok: true,
      dlBytes,
      dlMs,
      opfsReadBytes,
      readMs,
      adapterInfo,
      sanityDispatches,
      sanityDispatchMs,
      sanityVerifiedElements: inputWords.length,
    });
  } catch (err) {
    self.postMessage({ ok: false, err: String(err) });
  }
};
`;

function buildBrowserScript(): string {
  return `
    const done = arguments[arguments.length - 1];
    (async () => {
      try {
        let persist = false;
        let persistError;
        try {
          if (navigator.storage && navigator.storage.persist) {
            persist = await navigator.storage.persist();
          }
        } catch (err) {
          persistError = String(err);
          console.warn("navigator.storage.persist() rejected:", err);
        }

        const estimate = navigator.storage && navigator.storage.estimate
          ? await navigator.storage.estimate()
          : { quota: 0, usage: 0 };

        const workerCode = ${JSON.stringify(IN_BROWSER_WORKER_CODE)};
        const blob = new Blob([workerCode], { type: "application/javascript" });
        const worker = new Worker(URL.createObjectURL(blob));

        worker.onmessage = (e) => {
          if (e.data.ok) {
            done({
              status: "success",
              userAgent: navigator.userAgent,
              persist,
              persistError,
              quota: estimate.quota || 0,
              usage: estimate.usage || 0,
              ...e.data
            });
          } else {
            done({ status: "error", error: e.data.err });
          }
        };
        worker.onerror = (e) => done({ status: "error", error: e.message });
        worker.postMessage({});
      } catch (err) {
        done({ status: "error", error: String(err) });
      }
    })();
  `;
}

async function runSmokeSession(sessionId: string): Promise<BrowserSmokePayload> {
  const urlRes = await fetch(`http://127.0.0.1:${CHROMEDRIVER_PORT}/session/${sessionId}/url`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url: `http://127.0.0.1:${RANGED_SERVER_PORT}/health` }),
  });
  if (!urlRes.ok) throw new Error(`Navigation failed: ${urlRes.statusText}`);

  const asyncScript = buildBrowserScript();
  const execRes = await fetch(
    `http://127.0.0.1:${CHROMEDRIVER_PORT}/session/${sessionId}/execute/async`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ script: asyncScript, args: [] }),
    },
  );

  if (!execRes.ok) throw new Error(`Async script execution failed: ${execRes.statusText}`);
  const result = (await execRes.json()) as { value?: BrowserSmokePayload };
  if (!result.value || result.value.status !== "success") {
    throw new Error(`In-browser execution error: ${result.value?.error ?? "unreported error"}`);
  }
  return result.value;
}

function printHonestReport(session: WebDriverSessionInfo, data: BrowserSmokePayload): void {
  const cpus = os.cpus();
  const cpuModel = cpus.length > 0 ? cpus[0].model : "Unreported CPU";
  const ramGb = (os.totalmem() / BYTES_PER_GIB).toFixed(1);
  const quotaMb = (data.quota / BYTES_PER_MIB).toFixed(1);
  const dlMb = data.dlBytes / BYTES_PER_MIB;
  const dlMbPerSec = data.dlMs > 0 ? dlMb / (data.dlMs / MS_PER_SEC) : 0;
  const opfsMb = data.opfsReadBytes / BYTES_PER_MIB;
  const opfsMbPerSec = data.readMs > 0 ? opfsMb / (data.readMs / MS_PER_SEC) : 0;

  console.log("\n=======================================================");
  console.log("   FERRISLM IN-BROWSER OPFS & WEBGPU SANITY CHECK");
  console.log("=======================================================");
  console.log(`Machine:                 ${os.type()} ${os.arch()} (${cpuModel}, ${ramGb} GB RAM)`);
  console.log(`WebDriver Browser:       ${session.browserName} ${session.browserVersion}`);
  console.log(`Browser User-Agent:      ${data.userAgent}`);
  console.log(
    `WebGPU Adapter:          ${data.adapterInfo.vendor} / ${data.adapterInfo.architecture} (${data.adapterInfo.description})`,
  );
  console.log(
    `Storage Persisted:       ${data.persist}${data.persistError ? ` (error: ${data.persistError})` : ""}`,
  );
  console.log(`Storage Quota:           ${quotaMb} MB`);
  console.log("-------------------------------------------------------");
  console.log(
    `OPFS Download Rate:      ${dlMbPerSec.toFixed(2)} MB/s (${dlMb.toFixed(2)} MB in ${data.dlMs.toFixed(1)} ms)`,
  );
  console.log(
    `OPFS Read Rate:          ${opfsMbPerSec.toFixed(2)} MB/s (${data.readMs.toFixed(2)} ms for ${opfsMb.toFixed(2)} MB)`,
  );
  console.log(
    `WebGPU Dispatch Sanity:  ${data.sanityDispatches} raw XOR dispatches in ${data.sanityDispatchMs.toFixed(1)} ms (${data.sanityVerifiedElements} u32 elements verified; raw compute smoke check, NOT token decode speed)`,
  );
  console.log("=======================================================\n");
}

async function main(): Promise<void> {
  const entryPath = process.argv[1];
  const projectRoot = entryPath
    ? path.resolve(path.dirname(path.resolve(entryPath)), "..")
    : process.cwd();
  const cdPath = findChromeDriver();
  console.log(`Using ChromeDriver at: ${cdPath}`);

  const serverScript = path.join(projectRoot, "scripts", "ranged_test_server.py");
  const rangedServer = startProcess("python3", [
    serverScript,
    "--port",
    String(RANGED_SERVER_PORT),
  ]);
  const cdProcess = startProcess(cdPath, [`--port=${CHROMEDRIVER_PORT}`]);

  let session: WebDriverSessionInfo | null = null;
  try {
    const rangedReady = await waitForUrl(
      `http://127.0.0.1:${RANGED_SERVER_PORT}/health`,
      SERVICE_READY_TIMEOUT_MS,
    );
    if (!rangedReady) throw new Error("Ranged test server failed to start");

    const cdReady = await waitForUrl(
      `http://127.0.0.1:${CHROMEDRIVER_PORT}/status`,
      SERVICE_READY_TIMEOUT_MS,
    );
    if (!cdReady) throw new Error("ChromeDriver failed to start");

    console.log("Spawning WebDriver session in headless browser...");
    session = await createWebDriverSession();

    console.log(
      `Running in-browser OPFS & WebGPU compute sanity check on session ${session.sessionId}...`,
    );
    const smokeData = await runSmokeSession(session.sessionId);
    printHonestReport(session, smokeData);
  } finally {
    if (session) {
      try {
        await fetch(`http://127.0.0.1:${CHROMEDRIVER_PORT}/session/${session.sessionId}`, {
          method: "DELETE",
        });
      } catch (cleanupErr) {
        console.warn("Failed to close WebDriver session during cleanup:", cleanupErr);
      }
    }
    rangedServer.kill("SIGTERM");
    cdProcess.kill("SIGTERM");
  }
}

main().catch((err) => {
  console.error("Browser E2E sanity runner failed:", err);
  process.exit(1);
});
