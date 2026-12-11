const GGUF_ALIGN = 32;
const GGUF_V3 = 3;
const GGML_F32 = 0;
const GGML_F16 = 1;
const GGML_Q4_0 = 2;
const GGML_Q8_0 = 8;
const GGML_I8 = 24;
const GGML_BF16 = 30;
const GGML_NVFP4 = 40;

const FIX_LAYERS = 4;
const FIX_H = 64;
const FIX_ELL = 256;
const FIX_FF = 64;
const FIX_VOCAB = 272;
const FIX_EXPERTS = 8;
const FIX_TOP_K = 3;
const FIX_GROUPS = 2;
const FIX_HC = 4;
const FIX_HC_LR = 16;
const FIX_SSM_S = 16;
const FIX_SSM_HK = 2;
const FIX_SSM_HV = 4;
const FIX_SSM_CONV = 4;
const FIX_N_HEAD = 4;
const FIX_N_KV = 2;
const FIX_HEAD_DIM = 32;
const FIX_N_ROT = 12;
const FIX_IDX_QH = 2;
const FIX_IDX_DIM = 16;
const FIX_IDX_BLOCK = 4;
const FIX_IDX_TOPK = 8;
const FIX_PLE_NGRAM = 3;
const FIX_PLE_H_PER_NG = 2;
const FIX_PLE_HEADS = 4;
const FIX_PLE_HDIM = 16;
const FIX_PLE_VOCAB_PER_HEAD = 17;

export interface ServedStrataFile {
  bytes: Uint8Array;
  sha256: string;
}

const UTF8 = new TextEncoder();

type MetaVal =
  | { kind: "str"; v: string }
  | { kind: "u32"; v: number }
  | { kind: "f32"; v: number }
  | { kind: "bool"; v: boolean }
  | { kind: "u32_arr"; v: number[] }
  | { kind: "u64_arr"; v: bigint[] }
  | { kind: "bool_arr"; v: boolean[] };

interface RawGgufTensor {
  name: string;
  dims: number[];
  ggmlType: number;
  data: Uint8Array;
}

class BufBuilder {
  private readonly parts: Uint8Array[] = [];
  private len = 0;

  get byteLength(): number {
    return this.len;
  }

  push(b: Uint8Array): void {
    this.parts.push(b);
    this.len += b.byteLength;
  }

  u32(v: number): void {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v >>> 0, true);
    this.push(b);
  }

  f32(v: number): void {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setFloat32(0, v, true);
    this.push(b);
  }

  u64(v: bigint): void {
    const b = new Uint8Array(8);
    new DataView(b.buffer).setBigUint64(0, v, true);
    this.push(b);
  }

  str(s: string): void {
    const raw = UTF8.encode(s);
    this.u64(BigInt(raw.byteLength));
    this.push(raw);
  }

  align(a: number): void {
    const rem = this.len % a;
    if (rem !== 0) {
      this.push(new Uint8Array(a - rem));
    }
  }

  finish(): Uint8Array {
    const out = new Uint8Array(this.len);
    let off = 0;
    for (const p of this.parts) {
      out.set(p, off);
      off += p.byteLength;
    }
    return out;
  }
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await crypto.subtle.digest("SHA-256", copy);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function serializeGguf(kvs: Array<[string, MetaVal]>, tensors: RawGgufTensor[]): Uint8Array {
  const w = new BufBuilder();
  w.push(UTF8.encode("GGUF"));
  w.u32(GGUF_V3);
  w.u64(BigInt(tensors.length));
  w.u64(BigInt(kvs.length));

  for (const [k, mv] of kvs) {
    w.str(k);
    switch (mv.kind) {
      case "str":
        w.u32(8);
        w.str(mv.v);
        break;
      case "u32":
        w.u32(4);
        w.u32(mv.v);
        break;
      case "f32":
        w.u32(6);
        w.f32(mv.v);
        break;
      case "bool":
        w.u32(7);
        w.push(new Uint8Array([mv.v ? 1 : 0]));
        break;
      case "u32_arr":
        w.u32(9);
        w.u32(4);
        w.u64(BigInt(mv.v.length));
        for (const x of mv.v) w.u32(x);
        break;
      case "u64_arr":
        w.u32(9);
        w.u32(10);
        w.u64(BigInt(mv.v.length));
        for (const x of mv.v) w.u64(x);
        break;
      case "bool_arr":
        w.u32(9);
        w.u32(7);
        w.u64(BigInt(mv.v.length));
        w.push(new Uint8Array(mv.v.map((b) => (b ? 1 : 0))));
        break;
    }
  }

  let curOff = 0;
  const relOffsets: number[] = [];
  for (const t of tensors) {
    if (tensors.length > 1) {
      const rem = curOff % GGUF_ALIGN;
      if (rem !== 0) curOff += GGUF_ALIGN - rem;
    }
    relOffsets.push(curOff);
    w.str(t.name);
    w.u32(t.dims.length);
    for (const d of t.dims) w.u64(BigInt(d));
    w.u32(t.ggmlType);
    w.u64(BigInt(curOff));
    curOff += t.data.byteLength;
  }

  w.align(GGUF_ALIGN);
  const dataStart = w.byteLength;
  for (let i = 0; i < tensors.length; i++) {
    const target = dataStart + (relOffsets[i] ?? 0);
    if (w.byteLength < target) {
      w.push(new Uint8Array(target - w.byteLength));
    }
    const t = tensors[i];
    if (t !== undefined) w.push(t.data);
  }
  return w.finish();
}

function f32Filled(len: number, val: number): Uint8Array {
  const b = new Uint8Array(len * 4);
  const dv = new DataView(b.buffer);
  for (let i = 0; i < len; i++) dv.setFloat32(i * 4, val, true);
  return b;
}

function bf16Small(len: number, seed: number): Uint8Array {
  const b = new Uint8Array(len * 2);
  const dv = new DataView(b.buffer);
  const tmp = new Float32Array(1);
  const u32 = new Uint32Array(tmp.buffer);
  for (let i = 0; i < len; i++) {
    tmp[0] = (((i * 17 + seed) % 19) - 9) * 0.01;
    dv.setUint16(i * 2, (u32[0] ?? 0) >>> 16, true);
  }
  return b;
}

function f16Const(len: number): Uint8Array {
  const b = new Uint8Array(len * 2);
  for (let i = 0; i < len; i++) {
    b[i * 2] = 0x9a;
    b[i * 2 + 1] = 0x2e; // ~0.1 in IEEE f16
  }
  return b;
}

function q8Matrix(ne0: number, ne1: number, boostRow: number | null): Uint8Array {
  const bpr = ne0 / 32;
  const out = new Uint8Array(ne1 * bpr * 34);
  let p = 0;
  for (let r = 0; r < ne1; r++) {
    const hiScale = boostRow === r;
    for (let b = 0; b < bpr; b++) {
      out[p++] = 0x00;
      out[p++] = hiScale ? 0x3c : 0x28; // 1.0 vs 0.03125
      for (let q = 0; q < 32; q++) {
        out[p++] = hiScale ? 4 : ((r + b + q) % 5) - 2;
      }
    }
  }
  return out;
}

function q4Matrix(ne0: number, ne1: number): Uint8Array {
  const bpr = ne0 / 32;
  const out = new Uint8Array(ne1 * bpr * 18);
  let p = 0;
  for (let r = 0; r < ne1; r++) {
    for (let b = 0; b < bpr; b++) {
      out[p++] = 0x00;
      out[p++] = 0x28;
      for (let q = 0; q < 16; q++) {
        const lo = 8 + ((r + q) % 3) - 1;
        const hi = 8 + ((b + q) % 3) - 1;
        out[p++] = (lo & 0x0f) | ((hi & 0x0f) << 4);
      }
    }
  }
  return out;
}

function pushHc(ts: RawGgufTensor[], pre: string, withInj: boolean): void {
  const hcd = FIX_HC * FIX_H;
  ts.push({
    name: `${pre}norm.weight`,
    dims: [hcd],
    ggmlType: GGML_F32,
    data: f32Filled(hcd, 1.0),
  });
  ts.push({
    name: `${pre}down.weight`,
    dims: [hcd, FIX_HC_LR],
    ggmlType: GGML_BF16,
    data: bf16Small(hcd * FIX_HC_LR, 3),
  });
  ts.push({
    name: `${pre}up.weight`,
    dims: [FIX_HC_LR, hcd],
    ggmlType: GGML_BF16,
    data: bf16Small(FIX_HC_LR * hcd, 7),
  });
  if (withInj) {
    ts.push({
      name: `${pre}inject.weight`,
      dims: [hcd, FIX_HC],
      ggmlType: GGML_BF16,
      data: bf16Small(hcd * FIX_HC, 11),
    });
  }
}

function buildGpt2ByteUnicodeTable(): string[] {
  const bs: number[] = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const out = new Array<string>(256).fill("a");
  for (let i = 0; i < 256; i++) {
    const bIdx = bs[i] ?? 0;
    out[bIdx] = String.fromCodePoint(cs[i] ?? 97);
  }
  return out;
}

export async function buildExecutableNvfp4StrataRepoFiles(): Promise<
  Map<string, ServedStrataFile>
> {
  const padId = FIX_VOCAB - 6;
  const imStartId = FIX_VOCAB - 5;
  const eosId = FIX_VOCAB - 4;
  const thinkOpenId = FIX_VOCAB - 3;
  const thinkCloseId = FIX_VOCAB - 2;
  const imgId = FIX_VOCAB - 1;
  const hcd = FIX_HC * FIX_H;
  const qDim = FIX_N_HEAD * FIX_HEAD_DIM;
  const kvDim = FIX_N_KV * FIX_HEAD_DIM;
  const ssmV = FIX_SSM_S * FIX_SSM_HV;
  const ssmC = 2 * FIX_SSM_S * FIX_SSM_HK + ssmV;

  const tensors: RawGgufTensor[] = [];
  for (let l = 0; l < FIX_LAYERS; l++) {
    const p = `blk.${l}.`;
    if (l === 1) {
      tensors.push({
        name: `${p}ple_key.weight`,
        dims: [FIX_H, hcd],
        ggmlType: GGML_BF16,
        data: bf16Small(FIX_H * hcd, 5),
      });
      tensors.push({
        name: `${p}ple_value.weight`,
        dims: [FIX_H, FIX_H],
        ggmlType: GGML_BF16,
        data: bf16Small(FIX_H * FIX_H, 9),
      });
      for (const nk of ["ple_norm_key", "ple_norm_query", "ple_norm_conv"]) {
        tensors.push({
          name: `${p}${nk}.weight`,
          dims: [hcd],
          ggmlType: GGML_F32,
          data: f32Filled(hcd, 1.0),
        });
      }
      tensors.push({
        name: `${p}ple_conv1d.weight`,
        dims: [4, hcd],
        ggmlType: GGML_F16,
        data: f16Const(4 * hcd),
      });
    }
    pushHc(tensors, `${p}hc_attn_`, true);
    if (l === 3) {
      tensors.push({
        name: `${p}attn_q.weight`,
        dims: [FIX_H, 2 * qDim],
        ggmlType: GGML_Q8_0,
        data: q8Matrix(FIX_H, 2 * qDim, null),
      });
      tensors.push({
        name: `${p}attn_k.weight`,
        dims: [FIX_H, kvDim],
        ggmlType: GGML_Q8_0,
        data: q8Matrix(FIX_H, kvDim, null),
      });
      tensors.push({
        name: `${p}attn_v.weight`,
        dims: [FIX_H, kvDim],
        ggmlType: GGML_Q8_0,
        data: q8Matrix(FIX_H, kvDim, null),
      });
      tensors.push({
        name: `${p}attn_output.weight`,
        dims: [qDim, FIX_H],
        ggmlType: GGML_Q8_0,
        data: q8Matrix(qDim, FIX_H, null),
      });
      for (const nk of ["attn_q_norm", "attn_k_norm"]) {
        tensors.push({
          name: `${p}${nk}.weight`,
          dims: [FIX_HEAD_DIM],
          ggmlType: GGML_F32,
          data: f32Filled(FIX_HEAD_DIM, 1.0),
        });
      }
      tensors.push({
        name: `${p}indexer.q_proj.weight`,
        dims: [FIX_H, FIX_IDX_QH * FIX_IDX_DIM],
        ggmlType: GGML_BF16,
        data: bf16Small(FIX_H * FIX_IDX_QH * FIX_IDX_DIM, 13),
      });
      tensors.push({
        name: `${p}indexer.k_proj.weight`,
        dims: [FIX_H, FIX_IDX_DIM],
        ggmlType: GGML_BF16,
        data: bf16Small(FIX_H * FIX_IDX_DIM, 15),
      });
      for (const nk of ["indexer.q_norm", "indexer.k_norm"]) {
        tensors.push({
          name: `${p}${nk}.weight`,
          dims: [FIX_IDX_DIM],
          ggmlType: GGML_F32,
          data: f32Filled(FIX_IDX_DIM, 1.0),
        });
      }
    } else {
      tensors.push({
        name: `${p}attn_qkv.weight`,
        dims: [FIX_H, ssmC],
        ggmlType: GGML_Q8_0,
        data: q8Matrix(FIX_H, ssmC, null),
      });
      tensors.push({
        name: `${p}attn_gate.weight`,
        dims: [FIX_H, ssmV],
        ggmlType: GGML_Q8_0,
        data: q8Matrix(FIX_H, ssmV, null),
      });
      tensors.push({
        name: `${p}ssm_out.weight`,
        dims: [ssmV, FIX_H],
        ggmlType: GGML_Q8_0,
        data: q8Matrix(ssmV, FIX_H, null),
      });
      for (const ab of ["ssm_alpha", "ssm_beta"]) {
        tensors.push({
          name: `${p}${ab}.weight`,
          dims: [FIX_H, FIX_SSM_HV],
          ggmlType: GGML_BF16,
          data: bf16Small(FIX_H * FIX_SSM_HV, 17),
        });
      }
      tensors.push({
        name: `${p}ssm_conv1d.weight`,
        dims: [FIX_SSM_CONV, ssmC],
        ggmlType: GGML_F32,
        data: f32Filled(FIX_SSM_CONV * ssmC, 0.05),
      });
      tensors.push({
        name: `${p}ssm_norm.weight`,
        dims: [FIX_SSM_S],
        ggmlType: GGML_F32,
        data: f32Filled(FIX_SSM_S, 1.0),
      });
      tensors.push({
        name: `${p}ssm_dt.bias`,
        dims: [FIX_SSM_HV],
        ggmlType: GGML_F32,
        data: f32Filled(FIX_SSM_HV, -1.5),
      });
      tensors.push({
        name: `${p}ssm_a`,
        dims: [FIX_SSM_HV],
        ggmlType: GGML_F32,
        data: f32Filled(FIX_SSM_HV, -2.0),
      });
    }
    pushHc(tensors, `${p}hc_ffn_`, true);
    tensors.push({
      name: `${p}ffn_gate_inp.weight`,
      dims: [FIX_H, FIX_EXPERTS],
      ggmlType: GGML_BF16,
      data: bf16Small(FIX_H * FIX_EXPERTS, 21),
    });
    tensors.push({
      name: `${p}ffn_gate_inp_shexp.weight`,
      dims: [FIX_H, 1],
      ggmlType: GGML_BF16,
      data: bf16Small(FIX_H, 23),
    });
    tensors.push({
      name: `${p}ffn_gate_shexp.weight`,
      dims: [FIX_H, FIX_FF],
      ggmlType: GGML_Q8_0,
      data: q8Matrix(FIX_H, FIX_FF, null),
    });
    tensors.push({
      name: `${p}ffn_up_shexp.weight`,
      dims: [FIX_H, FIX_FF],
      ggmlType: GGML_Q8_0,
      data: q8Matrix(FIX_H, FIX_FF, null),
    });
    tensors.push({
      name: `${p}ffn_down_shexp.weight`,
      dims: [FIX_FF, FIX_H],
      ggmlType: GGML_Q8_0,
      data: q8Matrix(FIX_FF, FIX_H, null),
    });
  }
  // Boost token 256 ("Hi") in output.weight so greedy decode reliably emits non-stop printable text!
  tensors.push({
    name: "output.weight",
    dims: [FIX_H, FIX_VOCAB],
    ggmlType: GGML_Q8_0,
    data: q8Matrix(FIX_H, FIX_VOCAB, 256),
  });
  tensors.push({
    name: "token_embd.weight",
    dims: [FIX_H, FIX_VOCAB],
    ggmlType: GGML_Q8_0,
    data: q8Matrix(FIX_H, FIX_VOCAB, 72),
  });
  pushHc(tensors, "output_hc_", false);

  const kvs: Array<[string, MetaVal]> = [
    ["general.architecture", { kind: "str", v: "qwen4exp" }],
    ["qwen4exp.block_count", { kind: "u32", v: FIX_LAYERS }],
    ["qwen4exp.context_length", { kind: "u32", v: 512 }],
    ["qwen4exp.embedding_length", { kind: "u32", v: FIX_H }],
    ["qwen4exp.attention.head_count", { kind: "u32", v: FIX_N_HEAD }],
    ["qwen4exp.attention.head_count_kv", { kind: "u32", v: FIX_N_KV }],
    ["qwen4exp.attention.key_length", { kind: "u32", v: FIX_HEAD_DIM }],
    ["qwen4exp.attention.value_length", { kind: "u32", v: FIX_HEAD_DIM }],
    ["qwen4exp.rope.dimension_count", { kind: "u32", v: FIX_N_ROT }],
    ["qwen4exp.rope.dimension_sections", { kind: "u32_arr", v: [2, 2, 2, 0] }],
    ["qwen4exp.rope.freq_base", { kind: "f32", v: 10_000_000.0 }],
    ["qwen4exp.attention.layer_norm_rms_epsilon", { kind: "f32", v: 1e-6 }],
    ["qwen4exp.expert_count", { kind: "u32", v: FIX_EXPERTS }],
    ["qwen4exp.expert_used_count", { kind: "u32", v: FIX_TOP_K }],
    ["qwen4exp.expert_feed_forward_length", { kind: "u32", v: FIX_FF }],
    ["qwen4exp.expert_shared_feed_forward_length", { kind: "u32", v: FIX_FF }],
    ["qwen4exp.ssm.conv_kernel", { kind: "u32", v: FIX_SSM_CONV }],
    ["qwen4exp.ssm.state_size", { kind: "u32", v: FIX_SSM_S }],
    ["qwen4exp.ssm.group_count", { kind: "u32", v: FIX_SSM_HK }],
    ["qwen4exp.ssm.time_step_rank", { kind: "u32", v: FIX_SSM_HV }],
    ["qwen4exp.ssm.inner_size", { kind: "u32", v: ssmV }],
    ["qwen4exp.attention.recurrent_layers", { kind: "bool_arr", v: [true, true, true, false] }],
    ["qwen4exp.full_attention_interval", { kind: "u32", v: 4 }],
    ["qwen4exp.hyper_connection.count", { kind: "u32", v: FIX_HC }],
    ["qwen4exp.hyper_connection.low_rank", { kind: "u32", v: FIX_HC_LR }],
    ["qwen4exp.attention.indexer.head_count", { kind: "u32", v: FIX_IDX_QH }],
    ["qwen4exp.attention.indexer.key_length", { kind: "u32", v: FIX_IDX_DIM }],
    ["qwen4exp.attention.indexer.top_k", { kind: "u32", v: FIX_IDX_TOPK }],
    ["qwen4exp.attention.compress_ratios", { kind: "u32_arr", v: [0, 0, 0, FIX_IDX_BLOCK] }],
    ["qwen4exp.ple.layers", { kind: "u32_arr", v: [1] }],
    ["qwen4exp.ple.ngram_size", { kind: "u32", v: FIX_PLE_NGRAM }],
    ["qwen4exp.ple.heads_per_ngram", { kind: "u32", v: FIX_PLE_H_PER_NG }],
    ["qwen4exp.ple.conv_kernel", { kind: "u32", v: 4 }],
    ["qwen4exp.ple.eos_token_id", { kind: "u32", v: padId }],
    ["qwen4exp.ple.image_token_id", { kind: "u32", v: imgId }],
    ["qwen4exp.embedding_length_per_layer_input", { kind: "u32", v: FIX_PLE_HDIM }],
    [
      "qwen4exp.ple.layer_multipliers",
      { kind: "u64_arr", v: [23703573157769n, 20109073645365n, 8052911324071n] },
    ],
    [
      "qwen4exp.ple.head_offsets",
      {
        kind: "u64_arr",
        v: [0n, 17n, 34n, 51n],
      },
    ],
    ["qwen4exp.ple.head_vocab_sizes", { kind: "u64_arr", v: [17n, 17n, 17n, 17n] }],
    ["tokenizer.ggml.eos_token_id", { kind: "u32", v: eosId }],
    ["tokenizer.ggml.padding_token_id", { kind: "u32", v: padId }],
    ["tokenizer.ggml.add_bos_token", { kind: "bool", v: false }],
  ];
  const skeletonBytes = serializeGguf(kvs, tensors);

  const pleRows = FIX_PLE_HEADS * FIX_PLE_VOCAB_PER_HEAD;
  const plePayload = new Uint8Array(pleRows * FIX_PLE_HDIM).fill(0x28);
  const pleGguf = serializeGguf(
    [
      ["general.architecture", { kind: "str", v: "strata-ple" }],
      ["strata.ple.format", { kind: "str", v: "f8_e4m3" }],
      ["strata.ple.scale", { kind: "f32", v: 0.002 }],
    ],
    [
      {
        name: "per_layer_token_embd.weight",
        dims: [FIX_PLE_HDIM, pleRows],
        ggmlType: GGML_I8,
        data: plePayload,
      },
    ],
  );

  // Build latent_dense_q4.bin: [L][D: G*ELL x H, U: G*H x ELL]
  const duBuilder = new BufBuilder();
  for (let l = 0; l < FIX_LAYERS; l++) {
    duBuilder.push(q4Matrix(FIX_H, FIX_GROUPS * FIX_ELL));
    duBuilder.push(q4Matrix(FIX_ELL, FIX_GROUPS * FIX_H));
  }
  const duQ4 = duBuilder.finish();

  const labelsBuf = new Uint8Array(FIX_LAYERS * FIX_EXPERTS * 4);
  const labelsDv = new DataView(labelsBuf.buffer);
  for (let l = 0; l < FIX_LAYERS; l++) {
    for (let e = 0; e < FIX_EXPERTS; e++) {
      labelsDv.setInt32((l * FIX_EXPERTS + e) * 4, (l + e) % FIX_GROUPS, true);
    }
  }

  // Build NVFP4 experts.bin + native_experts.txt
  const guRowBytes = (FIX_ELL / 64) * 36;
  const dRowBytes = (FIX_FF / 64) * 36;
  const blobBytes = 2 * FIX_FF * guRowBytes + FIX_ELL * dRowBytes + 16;
  const oneBlob = new Uint8Array(blobBytes);
  let p = 0;
  const totalBlocks = 2 * FIX_FF * (FIX_ELL / 64) + FIX_ELL * (FIX_FF / 64);
  for (let blk = 0; blk < totalBlocks; blk++) {
    oneBlob[p++] = 0x30;
    oneBlob[p++] = 0x30;
    oneBlob[p++] = 0x30;
    oneBlob[p++] = 0x30;
    for (let q = 0; q < 32; q++) oneBlob[p++] = 0x22;
  }
  const tailDv = new DataView(oneBlob.buffer, p, 16);
  tailDv.setFloat32(0, 0.05, true);
  tailDv.setFloat32(4, 0.05, true);
  tailDv.setFloat32(8, 0.05, true);
  tailDv.setFloat32(12, 0.0, true);

  const expBuilder = new BufBuilder();
  let nativeTxt = `# strata native experts v6: synthetic NVFP4 (expert_embd ${FIX_ELL}, expert_ff ${FIX_FF})\n`;
  for (let l = 0; l < FIX_LAYERS; l++) {
    const layerOff = expBuilder.byteLength;
    for (let e = 0; e < FIX_EXPERTS; e++) expBuilder.push(oneBlob);
    nativeTxt += `${l} ${GGML_NVFP4} ${GGML_NVFP4} ${layerOff} ${blobBytes}\n`;
  }

  const b2u = buildGpt2ByteUnicodeTable();
  const vocab: Record<string, number> = {};
  const tokenTypes = new Array<number>(FIX_VOCAB).fill(1);
  for (let b = 0; b < 256; b++) {
    vocab[b2u[b] ?? "a"] = b;
  }
  const pairs: Array<[number, number]> = [
    [72, 105], // Hi
    [116, 104],
    [104, 101],
    [105, 110],
    [101, 114],
    [111, 110],
    [114, 101],
    [97, 110],
    [97, 116],
    [101, 110],
  ];
  let mergesTxt = "";
  for (let i = 0; i < pairs.length; i++) {
    const pair = pairs[i];
    const ca = b2u[pair?.[0] ?? 97] ?? "a";
    const cb = b2u[pair?.[1] ?? 97] ?? "a";
    mergesTxt += `${ca} ${cb}\n`;
    vocab[`${ca}${cb}`] = 256 + i;
  }
  for (const [id, tok, tt] of [
    [padId, "<|endoftext|>", 3],
    [imStartId, "<|im_start|>", 3],
    [eosId, "<|im_end|>", 3],
    [thinkOpenId, "<think>", 4],
    [thinkCloseId, "</think>", 4],
    [imgId, "<|image_pad|>", 3],
  ] as const) {
    vocab[tok] = id;
    tokenTypes[id] = tt;
  }
  const tokManifest = {
    model: "gpt2",
    pre: "qwen35",
    vocab_size: FIX_VOCAB,
    n_merges: pairs.length,
    special_ids: {
      "tokenizer.ggml.eos_token_id": eosId,
      "tokenizer.ggml.padding_token_id": padId,
      "tokenizer.ggml.bos_token_id": padId,
    },
    add_bos_token: false,
  };
  const indexTxt =
    "# strata pack index v3 -- synthetic\n# align 64 pool 64 tensors 1\noutput_hc_norm.weight 0 2 0 64 0 64 16 0 0 0 1 0 0 0 0 0 0 0\n";
  const modelJson = {
    model_name: "synthetic-strata-nvfp4",
    display_name: "Synthetic-Strata-NVFP4",
    family: "qwen4exp",
    base_model: "Qwen3.8-Flash-Next",
    build: "NVFP4",
    latent_dim: FIX_ELL,
    pack_format: "strata pack index v3",
  };

  const entries: Array<[string, Uint8Array]> = [
    ["model.json", UTF8.encode(JSON.stringify(modelJson))],
    ["model-skeleton.gguf", skeletonBytes],
    ["experts.bin", expBuilder.finish()],
    ["native_experts.txt", UTF8.encode(nativeTxt)],
    ["index.txt", UTF8.encode(indexTxt)],
    ["labels.bin", labelsBuf],
    ["latent_dense_q4.bin", duQ4],
    ["ple-fp8.gguf", pleGguf],
    ["tokenizer/tokenizer.json", UTF8.encode(JSON.stringify(tokManifest))],
    ["tokenizer/vocab.json", UTF8.encode(JSON.stringify(vocab))],
    ["tokenizer/merges.txt", UTF8.encode(mergesTxt)],
    ["tokenizer/token_type.json", UTF8.encode(JSON.stringify(tokenTypes))],
    ["dense.bin", new Uint8Array(64)],
    ["mmproj-bf16.gguf", new Uint8Array(512).fill(0xaa)],
  ];
  const files = new Map<string, ServedStrataFile>();
  for (const [relPath, buf] of entries) {
    files.set(relPath, { bytes: buf, sha256: await sha256Hex(buf) });
  }
  return files;
}
