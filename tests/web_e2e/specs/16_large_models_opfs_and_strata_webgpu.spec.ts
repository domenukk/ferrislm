import { test, expect } from "@playwright/test";
import { FlutterAppPage } from "../fixtures/flutter_page.js";
import { buildExecutableNvfp4StrataRepoFiles } from "./strata_pack_fixture.js";

const GGUF_ALIGNMENT = 32;
const GGUF_VERSION_V3 = 3;
const GGUF_META_UINT16 = 2;
const GGUF_META_UINT32 = 4;
const GGUF_META_INT32 = 5;
const GGUF_META_FLOAT32 = 6;
const GGUF_META_STRING = 8;
const GGUF_META_ARRAY = 9;
const GGML_TYPE_F32 = 0;
const GGML_TYPE_Q4_0 = 2;

const GGUF_HIDDEN_SIZE = 64;
const GGUF_INTERMEDIATE_SIZE = 128;
const GGUF_NUM_LAYERS = 2;
const GGUF_NUM_HEADS = 2;
const GGUF_VOCAB_SIZE = 320;
const GGUF_CONTEXT_LENGTH = 256;
const Q4_0_BLOCK_ELEMS = 32;
const Q4_0_BLOCK_BYTES = 18;
const F16_ONE_LE0 = 0x00;
const F16_ONE_LE1 = 0x3c;
const F16_SMALL_LE0 = 0x00;
const F16_SMALL_LE1 = 0x24;

const SEEDED_PART_BYTES = 4096;
const WASM_LINEAR_MEMORY_CEILING_BYTES = 1_610_612_736; // 1.5 GiB

type GgufMetaEntry =
  | { key: string; kind: "u16"; value: number }
  | { key: string; kind: "u32"; value: number }
  | { key: string; kind: "f32"; value: number }
  | { key: string; kind: "str"; value: string }
  | { key: string; kind: "str_arr"; value: string[] }
  | { key: string; kind: "f32_arr"; value: number[] }
  | { key: string; kind: "i32_arr"; value: number[] };

interface GgufTensorEntry {
  name: string;
  dims: number[];
  ggmlType: number;
  payload: Uint8Array;
}

interface ServedRepoFile {
  bytes: Uint8Array;
  sha256: string;
}

const UTF8_ENCODER = new TextEncoder();

class BinaryWriter {
  private readonly chunks: Uint8Array[] = [];
  private totalLength = 0;

  get length(): number {
    return this.totalLength;
  }

  pushBytes(buf: Uint8Array): void {
    this.chunks.push(buf);
    this.totalLength += buf.byteLength;
  }

  pushU16(val: number): void {
    const b = new Uint8Array(2);
    new DataView(b.buffer).setUint16(0, val, true);
    this.pushBytes(b);
  }

  pushU32(val: number): void {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, val >>> 0, true);
    this.pushBytes(b);
  }

  pushI32(val: number): void {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setInt32(0, val | 0, true);
    this.pushBytes(b);
  }

  pushF32(val: number): void {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setFloat32(0, val, true);
    this.pushBytes(b);
  }

  pushU64(val: number): void {
    const b = new Uint8Array(8);
    new DataView(b.buffer).setBigUint64(0, BigInt(val), true);
    this.pushBytes(b);
  }

  pushGgufString(text: string): void {
    const utf8 = UTF8_ENCODER.encode(text);
    this.pushU64(utf8.byteLength);
    this.pushBytes(utf8);
  }

  padToAlignment(align: number): void {
    const rem = this.totalLength % align;
    if (rem !== 0) {
      this.pushBytes(new Uint8Array(align - rem));
    }
  }

  finish(): Uint8Array {
    const out = new Uint8Array(this.totalLength);
    let offset = 0;
    for (const c of this.chunks) {
      out.set(c, offset);
      offset += c.byteLength;
    }
    return out;
  }
}

function alignUp(offset: number, align: number): number {
  const rem = offset % align;
  return rem === 0 ? offset : offset + (align - rem);
}

interface NodeBufferConstructor {
  from(data: Uint8Array): Uint8Array;
}

function toNodeBuffer(bytes: Uint8Array): Uint8Array {
  const ctor = (globalThis as unknown as { Buffer?: NodeBufferConstructor }).Buffer;
  return ctor !== undefined ? ctor.from(bytes) : bytes;
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await crypto.subtle.digest("SHA-256", copy);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function buildGgufV3Bytes(meta: GgufMetaEntry[], tensors: GgufTensorEntry[]): Uint8Array {
  const w = new BinaryWriter();
  w.pushBytes(UTF8_ENCODER.encode("GGUF"));
  w.pushU32(GGUF_VERSION_V3);
  w.pushU64(tensors.length);
  w.pushU64(meta.length);

  for (const item of meta) {
    w.pushGgufString(item.key);
    switch (item.kind) {
      case "u16":
        w.pushU32(GGUF_META_UINT16);
        w.pushU16(item.value);
        break;
      case "u32":
        w.pushU32(GGUF_META_UINT32);
        w.pushU32(item.value);
        break;
      case "f32":
        w.pushU32(GGUF_META_FLOAT32);
        w.pushF32(item.value);
        break;
      case "str":
        w.pushU32(GGUF_META_STRING);
        w.pushGgufString(item.value);
        break;
      case "str_arr":
        w.pushU32(GGUF_META_ARRAY);
        w.pushU32(GGUF_META_STRING);
        w.pushU64(item.value.length);
        for (const s of item.value) {
          w.pushGgufString(s);
        }
        break;
      case "f32_arr":
        w.pushU32(GGUF_META_ARRAY);
        w.pushU32(GGUF_META_FLOAT32);
        w.pushU64(item.value.length);
        for (const f of item.value) {
          w.pushF32(f);
        }
        break;
      case "i32_arr":
        w.pushU32(GGUF_META_ARRAY);
        w.pushU32(GGUF_META_INT32);
        w.pushU64(item.value.length);
        for (const n of item.value) {
          w.pushI32(n);
        }
        break;
    }
  }

  let relOffset = 0;
  const relOffsets: number[] = [];
  for (const t of tensors) {
    relOffset = alignUp(relOffset, GGUF_ALIGNMENT);
    relOffsets.push(relOffset);
    w.pushGgufString(t.name);
    w.pushU32(t.dims.length);
    for (const d of t.dims) {
      w.pushU64(d);
    }
    w.pushU32(t.ggmlType);
    w.pushU64(relOffset);
    relOffset += t.payload.byteLength;
  }

  w.padToAlignment(GGUF_ALIGNMENT);
  const dataStart = w.length;
  for (let i = 0; i < tensors.length; i++) {
    const tensor = tensors[i];
    const targetOffset = dataStart + (relOffsets[i] ?? 0);
    if (w.length < targetOffset) {
      w.pushBytes(new Uint8Array(targetOffset - w.length));
    }
    if (tensor !== undefined) {
      w.pushBytes(tensor.payload);
    }
  }
  return w.finish();
}

function encodeQ4_0Matrix(
  outRows: number,
  inCols: number,
  seed: number,
  boostRow: number | null,
): Uint8Array {
  const blocksPerRow = inCols / Q4_0_BLOCK_ELEMS;
  const buf = new Uint8Array(outRows * blocksPerRow * Q4_0_BLOCK_BYTES);
  let cursor = 0;
  let state = (seed + 0x9e3779b9) >>> 0;
  for (let row = 0; row < outRows; row++) {
    const boosted = boostRow === row;
    for (let blk = 0; blk < blocksPerRow; blk++) {
      buf[cursor++] = boosted ? F16_ONE_LE0 : F16_SMALL_LE0;
      buf[cursor++] = boosted ? F16_ONE_LE1 : F16_SMALL_LE1;
      for (let q = 0; q < 16; q++) {
        state = (Math.imul(state, 1664525) + 1013904223 + row * 31 + blk * 7 + q) >>> 0;
        if (boosted) {
          buf[cursor++] = 0xee;
        } else {
          const lo = ((state >>> 16) & 0x03) + 7;
          const hi = ((state >>> 24) & 0x03) + 7;
          buf[cursor++] = lo | (hi << 4);
        }
      }
    }
  }
  return buf;
}

function encodeF32Ones(count: number): Uint8Array {
  const buf = new Uint8Array(count * 4);
  const view = new DataView(buf.buffer);
  for (let i = 0; i < count; i++) {
    view.setFloat32(i * 4, 1.0, true);
  }
  return buf;
}

async function buildSplitLlamaGgufRepoFiles(): Promise<Map<string, ServedRepoFile>> {
  const tokens: string[] = ["<unk>", "<s>", "</s>"];
  const scores: number[] = [0.0, 0.0, 0.0];
  const tokenTypes: number[] = [2, 3, 3];

  for (let b = 0; b <= 255; b++) {
    tokens.push(`<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`);
    scores.push(-8.0);
    tokenTypes.push(6);
  }
  const words = [
    "\u2581WebGPU",
    "\u2581OPFS",
    "\u2581GGUF",
    "\u2581stream",
    "\u2581verified",
    "\u2581ready",
  ];
  for (const w of words) {
    tokens.push(w);
    scores.push(-1.0);
    tokenTypes.push(1);
  }
  while (tokens.length < GGUF_VOCAB_SIZE) {
    tokens.push(`\u2581tok${tokens.length}`);
    scores.push(-2.5);
    tokenTypes.push(1);
  }

  const targetWordId = 259; // "\u2581WebGPU"
  const tensors: GgufTensorEntry[] = [
    {
      name: "token_embd.weight",
      dims: [GGUF_HIDDEN_SIZE, GGUF_VOCAB_SIZE],
      ggmlType: GGML_TYPE_Q4_0,
      payload: encodeQ4_0Matrix(GGUF_VOCAB_SIZE, GGUF_HIDDEN_SIZE, 11, 1),
    },
    {
      name: "output_norm.weight",
      dims: [GGUF_HIDDEN_SIZE],
      ggmlType: GGML_TYPE_F32,
      payload: encodeF32Ones(GGUF_HIDDEN_SIZE),
    },
    {
      name: "output.weight",
      dims: [GGUF_HIDDEN_SIZE, GGUF_VOCAB_SIZE],
      ggmlType: GGML_TYPE_Q4_0,
      payload: encodeQ4_0Matrix(GGUF_VOCAB_SIZE, GGUF_HIDDEN_SIZE, 29, targetWordId),
    },
  ];

  for (let l = 0; l < GGUF_NUM_LAYERS; l++) {
    const seedBase = (l + 1) * 100;
    tensors.push({
      name: `blk.${l}.attn_norm.weight`,
      dims: [GGUF_HIDDEN_SIZE],
      ggmlType: GGML_TYPE_F32,
      payload: encodeF32Ones(GGUF_HIDDEN_SIZE),
    });
    tensors.push({
      name: `blk.${l}.ffn_norm.weight`,
      dims: [GGUF_HIDDEN_SIZE],
      ggmlType: GGML_TYPE_F32,
      payload: encodeF32Ones(GGUF_HIDDEN_SIZE),
    });
    for (const [idx, sfx] of ["attn_q", "attn_k", "attn_v", "attn_output"].entries()) {
      tensors.push({
        name: `blk.${l}.${sfx}.weight`,
        dims: [GGUF_HIDDEN_SIZE, GGUF_HIDDEN_SIZE],
        ggmlType: GGML_TYPE_Q4_0,
        payload: encodeQ4_0Matrix(GGUF_HIDDEN_SIZE, GGUF_HIDDEN_SIZE, seedBase + idx + 1, null),
      });
    }
    tensors.push({
      name: `blk.${l}.ffn_gate.weight`,
      dims: [GGUF_HIDDEN_SIZE, GGUF_INTERMEDIATE_SIZE],
      ggmlType: GGML_TYPE_Q4_0,
      payload: encodeQ4_0Matrix(GGUF_INTERMEDIATE_SIZE, GGUF_HIDDEN_SIZE, seedBase + 5, null),
    });
    tensors.push({
      name: `blk.${l}.ffn_up.weight`,
      dims: [GGUF_HIDDEN_SIZE, GGUF_INTERMEDIATE_SIZE],
      ggmlType: GGML_TYPE_Q4_0,
      payload: encodeQ4_0Matrix(GGUF_INTERMEDIATE_SIZE, GGUF_HIDDEN_SIZE, seedBase + 6, null),
    });
    tensors.push({
      name: `blk.${l}.ffn_down.weight`,
      dims: [GGUF_INTERMEDIATE_SIZE, GGUF_HIDDEN_SIZE],
      ggmlType: GGML_TYPE_Q4_0,
      payload: encodeQ4_0Matrix(GGUF_HIDDEN_SIZE, GGUF_INTERMEDIATE_SIZE, seedBase + 7, null),
    });
  }

  const mid = Math.floor(tensors.length / 2);
  const meta0: GgufMetaEntry[] = [
    { key: "general.architecture", kind: "str", value: "llama" },
    { key: "llama.block_count", kind: "u32", value: GGUF_NUM_LAYERS },
    { key: "llama.context_length", kind: "u32", value: GGUF_CONTEXT_LENGTH },
    { key: "llama.embedding_length", kind: "u32", value: GGUF_HIDDEN_SIZE },
    { key: "llama.feed_forward_length", kind: "u32", value: GGUF_INTERMEDIATE_SIZE },
    { key: "llama.attention.head_count", kind: "u32", value: GGUF_NUM_HEADS },
    { key: "llama.attention.head_count_kv", kind: "u32", value: GGUF_NUM_HEADS },
    { key: "llama.attention.layer_norm_rms_epsilon", kind: "f32", value: 1e-5 },
    { key: "llama.rope.freq_base", kind: "f32", value: 10000.0 },
    { key: "general.vocab_size", kind: "u32", value: GGUF_VOCAB_SIZE },
    { key: "tokenizer.ggml.model", kind: "str", value: "llama" },
    { key: "tokenizer.ggml.tokens", kind: "str_arr", value: tokens },
    { key: "tokenizer.ggml.scores", kind: "f32_arr", value: scores },
    { key: "tokenizer.ggml.token_type", kind: "i32_arr", value: tokenTypes },
    { key: "tokenizer.ggml.unknown_token_id", kind: "u32", value: 0 },
    { key: "tokenizer.ggml.bos_token_id", kind: "u32", value: 1 },
    { key: "tokenizer.ggml.eos_token_id", kind: "u32", value: 2 },
    { key: "split.no", kind: "u16", value: 0 },
    { key: "split.count", kind: "u16", value: 2 },
  ];
  const meta1: GgufMetaEntry[] = [
    { key: "general.architecture", kind: "str", value: "llama" },
    { key: "split.no", kind: "u16", value: 1 },
    { key: "split.count", kind: "u16", value: 2 },
  ];

  const shard0 = buildGgufV3Bytes(meta0, tensors.slice(0, mid));
  const shard1 = buildGgufV3Bytes(meta1, tensors.slice(mid));
  const mmprojUnused = new Uint8Array(2048).fill(0x7f);

  const files = new Map<string, ServedRepoFile>();
  for (const [relPath, buf] of [
    ["tiny-llama-Q4_0-00001-of-00002.gguf", shard0],
    ["tiny-llama-Q4_0-00002-of-00002.gguf", shard1],
    ["mmproj-vision-f16.gguf", mmprojUnused],
  ] as const) {
    files.set(relPath, { bytes: buf, sha256: await sha256Hex(buf) });
  }
  return files;
}

async function buildStrataMobileFilterRepoFiles(): Promise<Map<string, ServedRepoFile>> {
  const entries: Array<[string, Uint8Array]> = [
    ["README.md", UTF8_ENCODER.encode("# Strata Repo\n")],
    ["model.json", UTF8_ENCODER.encode(JSON.stringify({ pack_format: "strata pack index v3" }))],
    ["model-skeleton.gguf", UTF8_ENCODER.encode("GGUF_skeleton_header_stub")],
    ["experts.bin", new Uint8Array(1024).fill(0x33)],
    ["native_experts.txt", UTF8_ENCODER.encode("# strata native experts v6\n")],
    ["index.txt", UTF8_ENCODER.encode("# strata pack index v3\n")],
    ["labels.bin", new Uint8Array(128).fill(0x01)],
    ["latent_dense_q4.bin", new Uint8Array(512).fill(0x44)],
    ["latent_dense_q8.bin", new Uint8Array(1024).fill(0x88)],
    ["dense.bin", new Uint8Array(2048).fill(0xdd)],
    ["ple-fp8.gguf", new Uint8Array(512).fill(0x55)],
    ["profile.bin", new Uint8Array(256).fill(0x66)],
    ["scales/l0.f32", encodeF32Ones(16)],
    ["tokenizer/vocab.json", UTF8_ENCODER.encode(JSON.stringify({ hello: 0 }))],
    ["mtp/draft_head0.gguf", new Uint8Array(1024).fill(0x99)],
    ["mmproj-bf16.gguf", new Uint8Array(1024).fill(0xaa)],
  ];
  const files = new Map<string, ServedRepoFile>();
  for (const [relPath, buf] of entries) {
    files.set(relPath, { bytes: buf, sha256: await sha256Hex(buf) });
  }
  return files;
}

interface GgufWebGpuOutcome {
  initOk: boolean;
  generatedText: string;
  shard0Bytes: number;
  shard1Bytes: number;
  configJsonExists: boolean;
  mmprojExists: boolean;
  wasmLinearMemoryBytes: number;
  prunedRemaining: string[];
}

interface StrataFilterOutcome {
  retainedKeysPresent: string[];
  skippedKeysPresent: string[];
  prunedRemaining: string[];
}

test.describe("Track L191.B: Multi-Format OPFS Loader (Split GGUF WebGPU Inference & Strata MobileLowRam Filtering)", () => {
  test("resumes split-GGUF HTTP 206 Range download into OPFS and runs WebGPU inference without config.json", async ({
    page,
  }) => {
    test.setTimeout(150_000);
    const ggufFiles = await buildSplitLlamaGgufRepoFiles();
    const observedRequests: Array<{ path: string; range: string | null }> = [];

    await page.context().route("**/mock-l191b-hub/**", async (route) => {
      const req = route.request();
      const parsed = new URL(req.url());
      const subPath = decodeURIComponent(parsed.pathname.replace(/^\/mock-l191b-hub/, ""));
      const hdrs = req.headers();
      const rangeHdr = hdrs["range"] ?? null;
      observedRequests.push({ path: subPath, range: rangeHdr });

      const revMatch = /^\/api\/models\/([^/]+\/[^/]+)\/revision\/([^/]+)$/.exec(subPath);
      if (revMatch !== null) {
        const repoId = revMatch[1] ?? "";
        const siblings = Array.from(ggufFiles.entries()).map(([rfilename, info]) => ({
          rfilename,
          size: info.bytes.byteLength,
          lfs: {
            oid: info.sha256,
            size: info.bytes.byteLength,
            pointerSize: 132,
          },
        }));
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({ id: repoId, sha: "191b0000cafe", siblings }),
        });
        return;
      }

      const resolveMatch = /^\/([^/]+\/[^/]+)\/resolve\/[^/]+\/(.+)$/.exec(subPath);
      if (resolveMatch !== null) {
        const relFile = resolveMatch[2] ?? "";
        const fileEntry = ggufFiles.get(relFile);
        if (fileEntry === undefined) {
          await route.fulfill({ status: 404, body: "not found" });
          return;
        }
        const total = fileEntry.bytes.byteLength;
        const etag = `"${fileEntry.sha256}"`;
        if (rangeHdr !== null) {
          const m = /^bytes=(\d+)-(\d+)?$/.exec(rangeHdr.trim());
          if (m !== null) {
            const start = Number.parseInt(m[1] ?? "0", 10);
            const rawEnd = m[2] !== undefined ? Number.parseInt(m[2], 10) : total - 1;
            const end = Math.min(rawEnd, total - 1);
            if (start < total && start <= end) {
              const slice = fileEntry.bytes.subarray(start, end + 1);
              await route.fulfill({
                status: 206,
                contentType: "application/octet-stream",
                headers: {
                  "Accept-Ranges": "bytes",
                  "Content-Range": `bytes ${start}-${end}/${total}`,
                  "Content-Length": String(slice.byteLength),
                  ETag: etag,
                },
                body: toNodeBuffer(slice) as unknown as string,
              });
              return;
            }
          }
        }
        await route.fulfill({
          status: 200,
          contentType: "application/octet-stream",
          headers: {
            "Accept-Ranges": "bytes",
            "Content-Length": String(total),
            ETag: etag,
          },
          body: toNodeBuffer(fileEntry.bytes) as unknown as string,
        });
        return;
      }

      await route.fulfill({ status: 404, body: "unhandled mock route" });
    });

    const app = new FlutterAppPage(page);
    await app.gotoApp("/");

    const shard0Expected = ggufFiles.get("tiny-llama-Q4_0-00001-of-00002.gguf");
    const shard1Expected = ggufFiles.get("tiny-llama-Q4_0-00002-of-00002.gguf");
    expect(shard0Expected).toBeDefined();
    expect(shard1Expected).toBeDefined();
    const shard0Prefix = Array.from(
      (shard0Expected?.bytes ?? new Uint8Array(0)).subarray(0, SEEDED_PART_BYTES),
    );

    const outcome = await page.evaluate(
      async ({ seededPrefixBytes }): Promise<GgufWebGpuOutcome> => {
        const origin = window.location.origin;
        const mockBaseUrl = `${origin}/mock-l191b-hub`;
        const worker = new Worker(`${origin}/flm_worker.js`, { type: "module" });

        const sendRpc = (
          msg: Record<string, unknown>,
          untilTypes: string[],
        ): Promise<Array<Record<string, unknown>>> =>
          new Promise((resolve, reject) => {
            const frames: Array<Record<string, unknown>> = [];
            const timer = window.setTimeout(() => {
              worker.removeEventListener("message", onMsg);
              reject(
                new Error(
                  `Worker RPC timeout waiting for ${untilTypes.join(",")} on ${String(msg.type ?? msg.control_op)}`,
                ),
              );
            }, 60_000);

            function onMsg(ev: MessageEvent): void {
              const raw = ev.data;
              const parsed: Record<string, unknown> =
                typeof raw === "string"
                  ? (JSON.parse(raw) as Record<string, unknown>)
                  : (raw as Record<string, unknown>);
              frames.push(parsed);
              const t = typeof parsed.type === "string" ? parsed.type : "";
              if (t === "error") {
                window.clearTimeout(timer);
                worker.removeEventListener("message", onMsg);
                reject(new Error(`Worker returned error: ${JSON.stringify(parsed)}`));
                return;
              }
              if (untilTypes.includes(t)) {
                window.clearTimeout(timer);
                worker.removeEventListener("message", onMsg);
                resolve(frames);
              }
            }

            worker.addEventListener("message", onMsg);
            worker.postMessage(JSON.stringify(msg));
          });

        await sendRpc({ type: "probe" }, ["probe_result"]);
        await sendRpc(
          {
            type: "delete_opfs_model",
            request_id: 1601,
            repo_id: "synth-e2e/tiny-llama-split-gguf",
          },
          ["model_deleted"],
        );

        const rootDir = await navigator.storage.getDirectory();
        const partName =
          "synth-e2e__tiny-llama-split-gguf__tiny-llama-Q4_0-00001-of-00002.gguf.part";
        const partHandle = await rootDir.getFileHandle(partName, { create: true });
        const writable = await partHandle.createWritable();
        await writable.write(new Uint8Array(seededPrefixBytes));
        await writable.close();

        await sendRpc(
          {
            type: "download_hf_model",
            request_id: 1602,
            repo_id: "synth-e2e/tiny-llama-split-gguf",
            revision: "main",
            hf_token: null,
            base_url: mockBaseUrl,
          },
          ["finish"],
        );

        const opfsFileSize = async (key: string): Promise<number | null> => {
          try {
            const h = await rootDir.getFileHandle(key, { create: false });
            const f = await h.getFile();
            return f.size;
          } catch (err: unknown) {
            if (err instanceof DOMException && err.name === "NotFoundError") {
              return null;
            }
            throw err;
          }
        };

        const s0Key = "synth-e2e__tiny-llama-split-gguf__tiny-llama-Q4_0-00001-of-00002.gguf";
        const s1Key = "synth-e2e__tiny-llama-split-gguf__tiny-llama-Q4_0-00002-of-00002.gguf";
        const shard0Bytes = (await opfsFileSize(s0Key)) ?? 0;
        const shard1Bytes = (await opfsFileSize(s1Key)) ?? 0;
        const configJsonExists =
          (await opfsFileSize("synth-e2e__tiny-llama-split-gguf__config.json")) !== null;
        const mmprojExists =
          (await opfsFileSize("synth-e2e__tiny-llama-split-gguf__mmproj-vision-f16.gguf")) !== null;

        const initFrames = await sendRpc(
          {
            type: "initialize",
            model_name: "synth-e2e/tiny-llama-split-gguf",
            max_context_length: 128,
          },
          ["init_result"],
        );
        const initOk = initFrames.some((f) => f.type === "init_result" && f.success === true);

        const genFrames = await sendRpc(
          {
            type: "generate",
            request_id: 1603,
            messages: [
              {
                id: "l191b-gguf-turn-1",
                role: "User",
                content: [{ Text: "Hello split GGUF WebGPU" }],
                meta: { timestamp_ms: null, token_count: null, model_id: null },
              },
            ],
            temperature: 0.0,
            top_p: 1.0,
            max_tokens: 4,
          },
          ["finish"],
        );
        const generatedText = genFrames
          .filter((f) => f.type === "token_chunk" && typeof f.text === "string")
          .map((f) => String(f.text))
          .join("");

        const diagFrames = await sendRpc(
          {
            control_op: "engine_diagnostics",
            request_id: 1604,
          },
          ["engine_diagnostics_ready"],
        );
        const diagFrame = diagFrames.find((f) => f.type === "engine_diagnostics_ready");
        const diagObj = (diagFrame?.diagnostics ?? {}) as Record<string, unknown>;
        const wasmLinearMemoryBytes =
          typeof diagObj.wasm_linear_memory_bytes === "number"
            ? diagObj.wasm_linear_memory_bytes
            : 0;

        await sendRpc(
          {
            type: "delete_opfs_model",
            request_id: 1605,
            repo_id: "synth-e2e/tiny-llama-split-gguf",
          },
          ["model_deleted"],
        );

        const prunedRemaining: string[] = [];
        for (const candidate of [s0Key, s1Key, partName]) {
          if ((await opfsFileSize(candidate)) !== null) {
            prunedRemaining.push(candidate);
          }
        }

        worker.terminate();
        return {
          initOk,
          generatedText,
          shard0Bytes,
          shard1Bytes,
          configJsonExists,
          mmprojExists,
          wasmLinearMemoryBytes,
          prunedRemaining,
        };
      },
      { seededPrefixBytes: shard0Prefix },
    );

    expect(outcome.initOk).toBe(true);
    expect(outcome.shard0Bytes).toBe(shard0Expected?.bytes.byteLength);
    expect(outcome.shard1Bytes).toBe(shard1Expected?.bytes.byteLength);
    expect(outcome.configJsonExists).toBe(false);
    expect(outcome.mmprojExists).toBe(false);
    expect(outcome.generatedText.trim().length).toBeGreaterThan(0);
    expect(outcome.wasmLinearMemoryBytes).toBeGreaterThan(0);
    expect(outcome.wasmLinearMemoryBytes).toBeLessThan(WASM_LINEAR_MEMORY_CEILING_BYTES);
    expect(outcome.prunedRemaining).toEqual([]);

    const shard0ResumedRange = observedRequests.some(
      (r) =>
        r.path.endsWith("/tiny-llama-Q4_0-00001-of-00002.gguf") &&
        r.range !== null &&
        r.range.startsWith(`bytes=${SEEDED_PART_BYTES}-`),
    );
    expect(shard0ResumedRange).toBe(true);
    const mmprojRequested = observedRequests.some((r) => r.path.includes("mmproj"));
    expect(mmprojRequested).toBe(false);
  });

  test("filters Strata pack repositories in browser OPFS to MobileLowRam subset with nested paths intact", async ({
    page,
  }) => {
    test.setTimeout(120_000);
    const strataFiles = await buildStrataMobileFilterRepoFiles();
    const observedRequests: Array<{ path: string }> = [];

    await page.context().route("**/mock-l191b-strata/**", async (route) => {
      const req = route.request();
      const parsed = new URL(req.url());
      const subPath = decodeURIComponent(parsed.pathname.replace(/^\/mock-l191b-strata/, ""));
      observedRequests.push({ path: subPath });

      const revMatch = /^\/api\/models\/([^/]+\/[^/]+)\/revision\/([^/]+)$/.exec(subPath);
      if (revMatch !== null) {
        const repoId = revMatch[1] ?? "";
        const siblings = Array.from(strataFiles.entries()).map(([rfilename, info]) => ({
          rfilename,
          size: info.bytes.byteLength,
          lfs: {
            oid: info.sha256,
            size: info.bytes.byteLength,
            pointerSize: 132,
          },
        }));
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({ id: repoId, sha: "191b0000beef", siblings }),
        });
        return;
      }

      const resolveMatch = /^\/([^/]+\/[^/]+)\/resolve\/[^/]+\/(.+)$/.exec(subPath);
      if (resolveMatch !== null) {
        const relFile = resolveMatch[2] ?? "";
        const fileEntry = strataFiles.get(relFile);
        if (fileEntry === undefined) {
          await route.fulfill({ status: 404, body: "not found" });
          return;
        }
        await route.fulfill({
          status: 200,
          contentType: "application/octet-stream",
          headers: {
            "Accept-Ranges": "bytes",
            "Content-Length": String(fileEntry.bytes.byteLength),
            ETag: `"${fileEntry.sha256}"`,
          },
          body: toNodeBuffer(fileEntry.bytes) as unknown as string,
        });
        return;
      }

      await route.fulfill({ status: 404, body: "unhandled mock strata route" });
    });

    const app = new FlutterAppPage(page);
    await app.gotoApp("/");

    const outcome = await page.evaluate(async (): Promise<StrataFilterOutcome> => {
      const origin = window.location.origin;
      const mockBaseUrl = `${origin}/mock-l191b-strata`;
      const worker = new Worker(`${origin}/flm_worker.js`, { type: "module" });

      const sendRpc = (
        msg: Record<string, unknown>,
        untilTypes: string[],
      ): Promise<Array<Record<string, unknown>>> =>
        new Promise((resolve, reject) => {
          const frames: Array<Record<string, unknown>> = [];
          const timer = window.setTimeout(() => {
            worker.removeEventListener("message", onMsg);
            reject(new Error(`Timeout waiting for ${untilTypes.join(",")}`));
          }, 60_000);

          function onMsg(ev: MessageEvent): void {
            const raw = ev.data;
            const parsed: Record<string, unknown> =
              typeof raw === "string"
                ? (JSON.parse(raw) as Record<string, unknown>)
                : (raw as Record<string, unknown>);
            frames.push(parsed);
            const t = typeof parsed.type === "string" ? parsed.type : "";
            if (t === "error") {
              window.clearTimeout(timer);
              worker.removeEventListener("message", onMsg);
              reject(new Error(`Worker returned error: ${JSON.stringify(parsed)}`));
              return;
            }
            if (untilTypes.includes(t)) {
              window.clearTimeout(timer);
              worker.removeEventListener("message", onMsg);
              resolve(frames);
            }
          }

          worker.addEventListener("message", onMsg);
          worker.postMessage(JSON.stringify(msg));
        });

      await sendRpc(
        {
          type: "delete_opfs_model",
          request_id: 1701,
          repo_id: "synth-e2e/strata-mobile-pack",
        },
        ["model_deleted"],
      );

      await sendRpc(
        {
          type: "download_hf_model",
          request_id: 1702,
          repo_id: "synth-e2e/strata-mobile-pack",
          revision: "main",
          hf_token: null,
          base_url: mockBaseUrl,
        },
        ["finish"],
      );

      const rootDir = await navigator.storage.getDirectory();
      const existsInOpfs = async (key: string): Promise<boolean> => {
        try {
          const h = await rootDir.getFileHandle(key, { create: false });
          const f = await h.getFile();
          return f.size > 0;
        } catch (err: unknown) {
          if (err instanceof DOMException && err.name === "NotFoundError") {
            return false;
          }
          throw err;
        }
      };

      const prefix = "synth-e2e__strata-mobile-pack__";
      const expectedRetained = [
        "model.json",
        "model-skeleton.gguf",
        "experts.bin",
        "native_experts.txt",
        "index.txt",
        "labels.bin",
        "latent_dense_q4.bin",
        "ple-fp8.gguf",
        "scales__l0.f32",
        "tokenizer__vocab.json",
      ];
      const expectedSkipped = [
        "dense.bin",
        "latent_dense_q8.bin",
        "profile.bin",
        "README.md",
        "mtp__draft_head0.gguf",
        "mmproj-bf16.gguf",
      ];

      const retainedKeysPresent: string[] = [];
      for (const rel of expectedRetained) {
        if (await existsInOpfs(`${prefix}${rel}`)) {
          retainedKeysPresent.push(rel);
        }
      }
      const skippedKeysPresent: string[] = [];
      for (const rel of expectedSkipped) {
        if (await existsInOpfs(`${prefix}${rel}`)) {
          skippedKeysPresent.push(rel);
        }
      }

      await sendRpc(
        {
          type: "delete_opfs_model",
          request_id: 1703,
          repo_id: "synth-e2e/strata-mobile-pack",
        },
        ["model_deleted"],
      );

      const prunedRemaining: string[] = [];
      for (const rel of expectedRetained) {
        if (await existsInOpfs(`${prefix}${rel}`)) {
          prunedRemaining.push(rel);
        }
      }

      worker.terminate();
      return {
        retainedKeysPresent,
        skippedKeysPresent,
        prunedRemaining,
      };
    });

    expect(outcome.retainedKeysPresent).toEqual([
      "model.json",
      "model-skeleton.gguf",
      "experts.bin",
      "native_experts.txt",
      "index.txt",
      "labels.bin",
      "latent_dense_q4.bin",
      "ple-fp8.gguf",
      "scales__l0.f32",
      "tokenizer__vocab.json",
    ]);
    expect(outcome.skippedKeysPresent).toEqual([]);
    expect(outcome.prunedRemaining).toEqual([]);

    for (const forbidden of [
      "/dense.bin",
      "/latent_dense_q8.bin",
      "/mtp/",
      "/mmproj",
      "/profile.bin",
    ]) {
      expect(observedRequests.some((r) => r.path.includes(forbidden))).toBe(false);
    }
  });

  test("downloads multi-file NVFP4 StrataPack into OPFS and executes real WebGPU token generation", async ({
    page,
  }) => {
    test.setTimeout(150_000);
    const strataExecFiles = await buildExecutableNvfp4StrataRepoFiles();

    await page.context().route("**/mock-l191c-strata-exec/**", async (route) => {
      const req = route.request();
      const parsed = new URL(req.url());
      const subPath = decodeURIComponent(parsed.pathname.replace(/^\/mock-l191c-strata-exec/, ""));

      const revMatch = /^\/api\/models\/([^/]+\/[^/]+)\/revision\/([^/]+)$/.exec(subPath);
      if (revMatch !== null) {
        const repoId = revMatch[1] ?? "";
        const siblings = Array.from(strataExecFiles.entries()).map(([rfilename, info]) => ({
          rfilename,
          size: info.bytes.byteLength,
          lfs: {
            oid: info.sha256,
            size: info.bytes.byteLength,
            pointerSize: 132,
          },
        }));
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({ id: repoId, sha: "191c0000exec", siblings }),
        });
        return;
      }

      const resolveMatch = /^\/([^/]+\/[^/]+)\/resolve\/[^/]+\/(.+)$/.exec(subPath);
      if (resolveMatch !== null) {
        const relFile = resolveMatch[2] ?? "";
        const fileEntry = strataExecFiles.get(relFile);
        if (fileEntry === undefined) {
          await route.fulfill({ status: 404, body: "not found" });
          return;
        }
        await route.fulfill({
          status: 200,
          contentType: "application/octet-stream",
          headers: {
            "Accept-Ranges": "bytes",
            "Content-Length": String(fileEntry.bytes.byteLength),
            ETag: `"${fileEntry.sha256}"`,
          },
          body: toNodeBuffer(fileEntry.bytes) as unknown as string,
        });
        return;
      }

      await route.fulfill({ status: 404, body: "unhandled mock strata exec route" });
    });

    await page.context().route("**/flm_worker.js", async (route) => {
      const resp = await route.fetch();
      const origText = await resp.text();
      const spyPrefix = [
        "const __flmSpyCh = new BroadcastChannel('__flm_webgpu_dispatch_spy__');",
        "if (typeof GPUComputePassEncoder !== 'undefined') {",
        "  const __origDispatch = GPUComputePassEncoder.prototype.dispatchWorkgroups;",
        "  GPUComputePassEncoder.prototype.dispatchWorkgroups = function (...args) {",
        "    __flmSpyCh.postMessage(1);",
        "    return __origDispatch.apply(this, args);",
        "  };",
        "}",
      ].join("\n");
      await route.fulfill({
        status: resp.status(),
        headers: resp.headers(),
        body: `${spyPrefix}\n${origText}`,
      });
    });

    const app = new FlutterAppPage(page);
    await app.gotoApp("/");

    const outcome = await page.evaluate(async () => {
      let webgpuComputeDispatches = 0;
      const spyChannel = new BroadcastChannel("__flm_webgpu_dispatch_spy__");
      spyChannel.onmessage = () => {
        webgpuComputeDispatches += 1;
      };
      const origin = window.location.origin;
      const mockBaseUrl = `${origin}/mock-l191c-strata-exec`;
      const worker = new Worker(`${origin}/flm_worker.js`, { type: "module" });

      const sendRpc = (
        msg: Record<string, unknown>,
        untilTypes: string[],
      ): Promise<Array<Record<string, unknown>>> =>
        new Promise((resolve, reject) => {
          const frames: Array<Record<string, unknown>> = [];
          const timer = window.setTimeout(() => {
            worker.removeEventListener("message", onMsg);
            reject(new Error(`Timeout waiting for ${untilTypes.join(",")}`));
          }, 90_000);

          function onMsg(ev: MessageEvent): void {
            const raw = ev.data;
            const parsed: Record<string, unknown> =
              typeof raw === "string"
                ? (JSON.parse(raw) as Record<string, unknown>)
                : (raw as Record<string, unknown>);
            frames.push(parsed);
            const t = typeof parsed.type === "string" ? parsed.type : "";
            if (t === "error") {
              window.clearTimeout(timer);
              worker.removeEventListener("message", onMsg);
              reject(new Error(`Worker returned error: ${JSON.stringify(parsed)}`));
              return;
            }
            if (untilTypes.includes(t)) {
              window.clearTimeout(timer);
              worker.removeEventListener("message", onMsg);
              resolve(frames);
            }
          }

          worker.addEventListener("message", onMsg);
          worker.postMessage(JSON.stringify(msg));
        });

      const repoId = "synth-e2e/mini-strata-nvfp4";
      await sendRpc({ type: "delete_opfs_model", request_id: 1901, repo_id: repoId }, [
        "model_deleted",
      ]);
      await sendRpc(
        {
          type: "download_hf_model",
          request_id: 1902,
          repo_id: repoId,
          revision: "main",
          hf_token: null,
          base_url: mockBaseUrl,
        },
        ["finish"],
      );
      const initFrames = await sendRpc(
        {
          type: "initialize",
          model_name: repoId,
          max_context_length: 128,
        },
        ["init_result"],
      );
      const initOk = initFrames.some((f) => f.type === "init_result" && f.success === true);

      const genFrames = await sendRpc(
        {
          type: "generate",
          request_id: 1904,
          messages: [
            {
              id: "l191c-strata-turn-1",
              role: "User",
              content: [{ Text: "Hi" }],
              meta: { timestamp_ms: null, token_count: null, model_id: null },
            },
          ],
          temperature: 0.0,
          top_p: 1.0,
          max_tokens: 4,
        },
        ["finish"],
      );
      const generatedText = genFrames
        .filter((f) => f.type === "token_chunk" && typeof f.text === "string")
        .map((f) => String(f.text))
        .join("");

      const diagFrames = await sendRpc({ control_op: "engine_diagnostics", request_id: 1905 }, [
        "engine_diagnostics_ready",
      ]);
      const diagFrame = diagFrames.find((f) => f.type === "engine_diagnostics_ready");
      const diagObj = (diagFrame?.diagnostics ?? {}) as Record<string, unknown>;
      const wasmLinearMemoryBytes =
        typeof diagObj.wasm_linear_memory_bytes === "number" ? diagObj.wasm_linear_memory_bytes : 0;

      await sendRpc({ type: "delete_opfs_model", request_id: 1906, repo_id: repoId }, [
        "model_deleted",
      ]);
      spyChannel.close();
      worker.terminate();
      return { initOk, generatedText, wasmLinearMemoryBytes, webgpuComputeDispatches };
    });

    expect(outcome.initOk).toBe(true);
    expect(outcome.generatedText.length).toBeGreaterThan(0);
    expect(outcome.webgpuComputeDispatches).toBeGreaterThan(0);
    expect(outcome.wasmLinearMemoryBytes).toBeGreaterThan(0);
    expect(outcome.wasmLinearMemoryBytes).toBeLessThan(WASM_LINEAR_MEMORY_CEILING_BYTES);
  });
});
