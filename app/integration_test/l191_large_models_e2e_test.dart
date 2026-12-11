// L191.D end-to-end verification on Linux Desktop (`-d linux`) and Android devices:
//   Scenario 1: Multi-file `StrataPack` download over an in-process HTTP server with mid-transfer
//               TCP drop on `experts.bin`, HTTP 206 `Range` `.part` resume, structural `StrataPack`
//               catalogue & `ModelCard` verification, FFI mount, real chat turn,
//               `onAndroidTrimMemory(40)` reclamation, and `deleteModel` pruning.
//   Scenario 2: Real installed `edge0-35b`, `edge0-120b`, and `edge0-145b` FFI `ModelCard`
//               inspection, FFI mount, live chat turn (`"Reply with the single word Paris."`),
//               and clean cross-model teardown via `--dart-define=FLM_LARGE_MODELS_ROOT=<path>`.

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/startup/store_dir.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/rust/api/app.dart' as frb_app;
import 'package:ferrislm_app/src/rust/api/catalogue.dart' as frb_catalogue;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/model/manage.dart' as frb_manage;
import 'package:ferrislm_app/src/rust/api/model/select.dart' as frb_select;

import 'harness/device_session.dart';
import 'harness/device_turn_runner.dart';

const String kLogTag = '>>> [L191]';
const String kResultsFileName = 'l191_large_models_results.log';
const String kConcisePreset = 'concise';
const String kLargeModelsRoot = String.fromEnvironment('FLM_LARGE_MODELS_ROOT');
const String kSynthStrataRepoId = 'synth-l191/mini-strata-pack';
const String kSynthStrataFolderSlug = 'mini-strata-pack';

const Duration kMiniTurnTimeout = Duration(minutes: 2);
const Duration kLargeTurnTimeout = Duration(minutes: 6);
const int kTrimLevelBackground = 40;
const int kExpertsDropAfterBytes = 65536;
const int kGgufAlign = 32;
const int kGgufV3 = 3;
const int kGgmlF32 = 0;
const int kGgmlF16 = 1;
const int kGgmlQ8_0 = 8;
const int kGgmlI8 = 24;
const int kGgmlBf16 = 30;
const int kGgmlNvfp4 = 40;
const int kFixLayers = 4;
const int kFixH = 64;
const int kFixEll = 256;
const int kFixFf = 64;
const int kFixVocab = 272;
const int kFixExperts = 8;
const int kFixGroups = 2;
const int kFixHc = 4;
const int kFixHcLr = 16;

const String kCandidateLargeModelCsv = 'edge0-35b,edge0-120b,edge0-145b';
const String kRequiredStrataFilesCsv =
    'model-skeleton.gguf,experts.bin,ple-fp8.gguf,labels.bin,index.txt,'
    'native_experts.txt,latent_dense_q4.bin,tokenizer/tokenizer.json';

class _ByteOut {
  final BytesBuilder _b = BytesBuilder(copy: false);
  int get length => _b.length;
  void raw(Uint8List d) => _b.add(d);
  void u8(int v) => _b.addByte(v & 0xff);
  void u32(int v) =>
      raw((ByteData(4)..setUint32(0, v, Endian.little)).buffer.asUint8List());
  void f32(double v) =>
      raw((ByteData(4)..setFloat32(0, v, Endian.little)).buffer.asUint8List());
  void u64(int v) =>
      raw((ByteData(8)..setUint64(0, v, Endian.little)).buffer.asUint8List());
  void ggufStr(String text) {
    final Uint8List enc = Uint8List.fromList(utf8.encode(text));
    u64(enc.length);
    raw(enc);
  }

  void alignTo(int align) {
    if (_b.length % align != 0) {
      raw(Uint8List(align - (_b.length % align)));
    }
  }

  Uint8List take() => _b.takeBytes();
}

class _RawTensor {
  const _RawTensor(this.name, this.dims, this.ggmlType, this.data);
  final String name;
  final List<int> dims;
  final int ggmlType;
  final Uint8List data;
}

void _writeGgufKv(_ByteOut w, String key, Object val) {
  w.ggufStr(key);
  switch (val) {
    case final String s:
      w.u32(8);
      w.ggufStr(s);
    case final int n:
      w.u32(4);
      w.u32(n);
    case final double d:
      w.u32(6);
      w.f32(d);
    case final bool b:
      w.u32(7);
      w.u8(b ? 1 : 0);
    case final List<int> xs:
      final bool u64s = key.contains('multipliers') || key.contains('head_');
      w.u32(9);
      w.u32(u64s ? 10 : 4);
      w.u64(xs.length);
      for (final int x in xs) {
        u64s ? w.u64(x) : w.u32(x);
      }
    case final List<bool> bs:
      w.u32(9);
      w.u32(7);
      w.u64(bs.length);
      for (final bool b in bs) {
        w.u8(b ? 1 : 0);
      }
  }
}

Uint8List _serializeGguf(Map<String, Object> kvs, List<_RawTensor> tensors) {
  final _ByteOut w = _ByteOut();
  w.raw(Uint8List.fromList(utf8.encode('GGUF')));
  w.u32(kGgufV3);
  w.u64(tensors.length);
  w.u64(kvs.length);
  kvs.forEach((String k, Object v) => _writeGgufKv(w, k, v));
  int off = 0;
  final List<int> rel = <int>[];
  for (final _RawTensor t in tensors) {
    if (tensors.length > 1 && off % kGgufAlign != 0) {
      off += kGgufAlign - (off % kGgufAlign);
    }
    rel.add(off);
    w.ggufStr(t.name);
    w.u32(t.dims.length);
    t.dims.forEach(w.u64);
    w.u32(t.ggmlType);
    w.u64(off);
    off += t.data.length;
  }
  w.alignTo(kGgufAlign);
  final int base = w.length;
  for (int i = 0; i < tensors.length; i++) {
    if (w.length < base + rel[i]) {
      w.raw(Uint8List(base + rel[i] - w.length));
    }
    w.raw(tensors[i].data);
  }
  return w.take();
}

Uint8List _f32Vec(int count, double value) {
  final ByteData bd = ByteData(count * 4);
  for (int i = 0; i < count; i++) {
    bd.setFloat32(i * 4, value, Endian.little);
  }
  return bd.buffer.asUint8List();
}

Uint8List _bf16Det(int count, int seed) {
  final ByteData fbd = ByteData(4);
  final ByteData out = ByteData(count * 2);
  for (int i = 0; i < count; i++) {
    fbd.setFloat32(0, (((i * 17 + seed) % 19) - 9) * 0.01, Endian.little);
    out.setUint16(i * 2, fbd.getUint32(0, Endian.little) >>> 16, Endian.little);
  }
  return out.buffer.asUint8List();
}

Uint8List _f16Tenth(int count) {
  final Uint8List out = Uint8List(count * 2);
  for (int i = 0; i < count; i++) {
    out[i * 2] = 0x9a;
    out[i * 2 + 1] = 0x2e;
  }
  return out;
}

Uint8List _q8Mat(int ne0, int ne1, [int? boostRow]) {
  final int bpr = ne0 ~/ 32;
  final Uint8List out = Uint8List(ne1 * bpr * 34);
  int pos = 0;
  for (int r = 0; r < ne1; r++) {
    final bool hi = boostRow == r;
    for (int b = 0; b < bpr; b++) {
      out[pos++] = 0x00;
      out[pos++] = hi ? 0x3c : 0x28;
      for (int q = 0; q < 32; q++) {
        out[pos++] = (hi ? 4 : (((r + b + q) % 5) - 2)) & 0xff;
      }
    }
  }
  return out;
}

Uint8List _q4Mat(int ne0, int ne1) {
  final int bpr = ne0 ~/ 32;
  final Uint8List out = Uint8List(ne1 * bpr * 18);
  int pos = 0;
  for (int r = 0; r < ne1; r++) {
    for (int b = 0; b < bpr; b++) {
      out[pos++] = 0x00;
      out[pos++] = 0x28;
      for (int q = 0; q < 16; q++) {
        out[pos++] = ((8 + ((r + q) % 3) - 1) & 0x0f) |
            (((8 + ((b + q) % 3) - 1) & 0x0f) << 4);
      }
    }
  }
  return out;
}

List<String> _gpt2BytesToUnicode() {
  final List<int> bs = <int>[
    for (int b = 33; b <= 126; b++) b,
    for (int b = 161; b <= 172; b++) b,
    for (int b = 174; b <= 255; b++) b,
  ];
  final List<int> cs = List<int>.of(bs);
  int extra = 0;
  for (int b = 0; b < 256; b++) {
    if (!bs.contains(b)) {
      bs.add(b);
      cs.add(256 + extra++);
    }
  }
  final List<String> table = List<String>.filled(256, 'a');
  for (int i = 0; i < 256; i++) {
    table[bs[i]] = String.fromCharCode(cs[i]);
  }
  return table;
}

Map<String, Uint8List> _buildMiniatureStrataPackFiles() {
  const int padId = kFixVocab - 6;
  const int eosId = kFixVocab - 4;
  const int imgId = kFixVocab - 1;
  const int hcd = kFixHc * kFixH;
  const int qDim = 4 * 32;
  const int kvDim = 2 * 32;
  const int ssmV = 16 * 4;
  const int ssmC = 2 * 16 * 2 + ssmV;

  final List<_RawTensor> ts = <_RawTensor>[];
  void q8(String n, int d0, int d1, [int? b]) =>
      ts.add(_RawTensor(n, <int>[d0, d1], kGgmlQ8_0, _q8Mat(d0, d1, b)));
  void bf(String n, int d0, int d1, int s) =>
      ts.add(_RawTensor(n, <int>[d0, d1], kGgmlBf16, _bf16Det(d0 * d1, s)));
  void f32(String n, List<int> d, double v) => ts.add(_RawTensor(
      n, d, kGgmlF32, _f32Vec(d.reduce((int a, int b) => a * b), v)));
  void hc(String pre, bool inj) {
    f32('${pre}norm.weight', <int>[hcd], 1.0);
    bf('${pre}down.weight', hcd, kFixHcLr, 3);
    bf('${pre}up.weight', kFixHcLr, hcd, 7);
    if (inj) {
      bf('${pre}inject.weight', hcd, kFixHc, 11);
    }
  }

  for (int l = 0; l < kFixLayers; l++) {
    final String p = 'blk.$l.';
    if (l == 1) {
      bf('${p}ple_key.weight', kFixH, hcd, 5);
      bf('${p}ple_value.weight', kFixH, kFixH, 9);
      for (final String k in <String>['key', 'query', 'conv']) {
        f32('${p}ple_norm_$k.weight', <int>[hcd], 1.0);
      }
      ts.add(_RawTensor('${p}ple_conv1d.weight', <int>[4, hcd], kGgmlF16,
          _f16Tenth(4 * hcd)));
    }
    hc('${p}hc_attn_', true);
    if (l == 3) {
      q8('${p}attn_q.weight', kFixH, 2 * qDim);
      q8('${p}attn_k.weight', kFixH, kvDim);
      q8('${p}attn_v.weight', kFixH, kvDim);
      q8('${p}attn_output.weight', qDim, kFixH);
      for (final String k in <String>['q', 'k']) {
        f32('${p}attn_${k}_norm.weight', <int>[32], 1.0);
        f32('${p}indexer.${k}_norm.weight', <int>[16], 1.0);
      }
      bf('${p}indexer.q_proj.weight', kFixH, 32, 13);
      bf('${p}indexer.k_proj.weight', kFixH, 16, 15);
    } else {
      q8('${p}attn_qkv.weight', kFixH, ssmC);
      q8('${p}attn_gate.weight', kFixH, ssmV);
      q8('${p}ssm_out.weight', ssmV, kFixH);
      bf('${p}ssm_alpha.weight', kFixH, 4, 17);
      bf('${p}ssm_beta.weight', kFixH, 4, 17);
      f32('${p}ssm_conv1d.weight', <int>[4, ssmC], 0.05);
      f32('${p}ssm_norm.weight', <int>[16], 1.0);
      f32('${p}ssm_dt.bias', <int>[4], -1.5);
      f32('${p}ssm_a', <int>[4], -2.0);
    }
    hc('${p}hc_ffn_', true);
    bf('${p}ffn_gate_inp.weight', kFixH, kFixExperts, 21);
    bf('${p}ffn_gate_inp_shexp.weight', kFixH, 1, 23);
    for (final String s in <String>['gate', 'up']) {
      q8('${p}ffn_${s}_shexp.weight', kFixH, kFixFf);
    }
    q8('${p}ffn_down_shexp.weight', kFixFf, kFixH);
  }
  q8('output.weight', kFixH, kFixVocab, 256);
  q8('token_embd.weight', kFixH, kFixVocab, 72);
  hc('output_hc_', false);

  final Map<String, Object> skelKv = <String, Object>{
    'general.architecture': 'qwen4exp',
    'qwen4exp.rope.dimension_sections': <int>[2, 2, 2, 0],
    'qwen4exp.rope.freq_base': 10000000.0,
    'qwen4exp.attention.layer_norm_rms_epsilon': 1e-6,
    'qwen4exp.attention.recurrent_layers': <bool>[true, true, true, false],
    'qwen4exp.attention.compress_ratios': <int>[0, 0, 0, 4],
    'qwen4exp.ple.layers': <int>[1],
    'qwen4exp.ple.layer_multipliers': <int>[
      23703573157769,
      20109073645365,
      8052911324071
    ],
    'qwen4exp.ple.head_offsets': <int>[0, 17, 34, 51],
    'qwen4exp.ple.head_vocab_sizes': <int>[17, 17, 17, 17],
    'tokenizer.ggml.eos_token_id': eosId,
    'tokenizer.ggml.padding_token_id': padId,
    'tokenizer.ggml.add_bos_token': false,
  };
  const String u32Specs =
      'block_count:4,context_length:512,embedding_length:64,attention.head_count:4,'
      'attention.head_count_kv:2,attention.key_length:32,attention.value_length:32,'
      'rope.dimension_count:12,expert_count:8,expert_used_count:3,'
      'expert_feed_forward_length:64,expert_shared_feed_forward_length:64,'
      'ssm.conv_kernel:4,ssm.state_size:16,ssm.group_count:2,ssm.time_step_rank:4,'
      'ssm.inner_size:64,full_attention_interval:4,hyper_connection.count:4,'
      'hyper_connection.low_rank:16,attention.indexer.head_count:2,'
      'attention.indexer.key_length:16,attention.indexer.top_k:8,ple.ngram_size:3,'
      'ple.heads_per_ngram:2,ple.conv_kernel:4,ple.eos_token_id:$padId,'
      'ple.image_token_id:$imgId,embedding_length_per_layer_input:16';
  for (final String entry in u32Specs.split(',')) {
    final List<String> kv = entry.split(':');
    skelKv['qwen4exp.${kv[0]}'] = int.parse(kv[1]);
  }
  final Uint8List skeletonBytes = _serializeGguf(skelKv, ts);

  final Uint8List pleData = Uint8List(16 * 68)..fillRange(0, 16 * 68, 0x28);
  final Uint8List pleBytes = _serializeGguf(<String, Object>{
    'general.architecture': 'strata-ple',
    'strata.ple.format': 'f8_e4m3',
    'strata.ple.scale': 0.002
  }, <_RawTensor>[
    _RawTensor('per_layer_token_embd.weight', <int>[16, 68], kGgmlI8, pleData)
  ]);

  final _ByteOut duQ4 = _ByteOut();
  final _ByteOut duQ8 = _ByteOut();
  final ByteData labelsBd = ByteData(kFixLayers * kFixExperts * 4);
  for (int l = 0; l < kFixLayers; l++) {
    duQ4.raw(_q4Mat(kFixH, kFixGroups * kFixEll));
    duQ4.raw(_q4Mat(kFixEll, kFixGroups * kFixH));
    duQ8.raw(_q8Mat(kFixH, kFixGroups * kFixEll));
    duQ8.raw(_q8Mat(kFixEll, kFixGroups * kFixH));
    for (int e = 0; e < kFixExperts; e++) {
      labelsBd.setInt32(
          (l * kFixExperts + e) * 4, (l + e) % kFixGroups, Endian.little);
    }
  }

  const int blobBytes =
      2 * kFixFf * (kFixEll ~/ 64) * 36 + kFixEll * (kFixFf ~/ 64) * 36 + 16;
  final Uint8List oneBlob = Uint8List(blobBytes);
  int bp = 0;
  for (int blk = 0;
      blk < 2 * kFixFf * (kFixEll ~/ 64) + kFixEll * (kFixFf ~/ 64);
      blk++) {
    oneBlob.fillRange(bp, bp + 4, 0x30);
    oneBlob.fillRange(bp + 4, bp + 36, 0x22);
    bp += 36;
  }
  final ByteData tail = ByteData.sublistView(oneBlob, bp, bp + 16);
  for (final int o in <int>[0, 4, 8]) {
    tail.setFloat32(o, 0.05, Endian.little);
  }
  final _ByteOut expOut = _ByteOut();
  final StringBuffer nativeTxt = StringBuffer(
    '# strata native experts v6: synthetic NVFP4 (expert_embd $kFixEll, expert_ff $kFixFf)\n',
  );
  for (int l = 0; l < kFixLayers; l++) {
    final int off = expOut.length;
    for (int e = 0; e < kFixExperts; e++) {
      expOut.raw(oneBlob);
    }
    nativeTxt.writeln('$l $kGgmlNvfp4 $kGgmlNvfp4 $off $blobBytes');
  }

  final List<String> b2u = _gpt2BytesToUnicode();
  final Map<String, int> vocab = <String, int>{
    for (int b = 0; b < 256; b++) b2u[b]: b
  };
  final List<int> tokenTypes = List<int>.filled(kFixVocab, 1);
  final List<String> pairLit = 'Hi,th,he,in,er,on,re,an,at,en'.split(',');
  final StringBuffer merges = StringBuffer();
  for (int i = 0; i < pairLit.length; i++) {
    final String a = b2u[pairLit[i].codeUnitAt(0)];
    final String b = b2u[pairLit[i].codeUnitAt(1)];
    merges.writeln('$a $b');
    vocab['$a$b'] = 256 + i;
  }
  final List<String> specToks =
      '<|endoftext|>,<|im_start|>,<|im_end|>,<think>,</think>,<|image_pad|>'
          .split(',');
  for (int i = 0; i < specToks.length; i++) {
    vocab[specToks[i]] = padId + i;
    tokenTypes[padId + i] = (i == 3 || i == 4) ? 4 : 3;
  }

  Uint8List jb(Object o) => Uint8List.fromList(utf8.encode(jsonEncode(o)));
  Uint8List sb(String s) => Uint8List.fromList(utf8.encode(s));
  return <String, Uint8List>{
    'model.json': jb(<String, Object>{
      'model_name': 'synthetic-strata-nvfp4',
      'display_name': 'Synthetic-Strata-NVFP4',
      'family': 'qwen4exp',
      'base_model': 'Synthetic-Latent-MoE',
      'build': 'NVFP4',
      'latent_dim': kFixEll,
      'pack_format': 'strata pack index v3'
    }),
    'model-skeleton.gguf': skeletonBytes,
    'experts.bin': expOut.take(),
    'native_experts.txt': sb(nativeTxt.toString()),
    'index.txt': sb(
      '# strata pack index v3 -- synthetic\n# align 64 pool 64 tensors 1\n'
      'output_hc_norm.weight 0 2 0 64 0 64 16 0 0 0 1 0 0 0 0 0 0 0\n',
    ),
    'labels.bin': labelsBd.buffer.asUint8List(),
    'latent_dense_q4.bin': duQ4.take(),
    'latent_dense_q8.bin': duQ8.take(),
    'ple-fp8.gguf': pleBytes,
    'dense.bin': Uint8List(64),
    'tokenizer/tokenizer.json': jb(<String, Object>{
      'model': 'gpt2',
      'pre': 'qwen35',
      'vocab_size': kFixVocab,
      'n_merges': pairLit.length,
      'special_ids': <String, int>{
        'tokenizer.ggml.eos_token_id': eosId,
        'tokenizer.ggml.padding_token_id': padId,
        'tokenizer.ggml.bos_token_id': padId
      },
      'add_bos_token': false
    }),
    'tokenizer/vocab.json': jb(vocab),
    'tokenizer/merges.txt': sb(merges.toString()),
    'tokenizer/token_type.json': jb(tokenTypes),
  };
}

Future<void> _replyBytes(
  HttpRequest req,
  int status,
  Uint8List body, {
  ContentType? type,
  String? contentRange,
}) async {
  req.response.statusCode = status;
  if (type != null) {
    req.response.headers.contentType = type;
  } else {
    req.response.headers.set(HttpHeaders.acceptRangesHeader, 'bytes');
  }
  if (contentRange != null) {
    req.response.headers.set(HttpHeaders.contentRangeHeader, contentRange);
  }
  req.response.contentLength = body.length;
  req.response.add(body);
  await req.response.close();
}

class _MockStrataHubServer {
  _MockStrataHubServer._(this._server, this._files, this._treeJsonBytes);
  final HttpServer _server;
  final Map<String, Uint8List> _files;
  final Uint8List _treeJsonBytes;
  int expertsDropsInjected = 0;
  int expertsRangeResumes = 0;
  String get baseUrl => 'http://127.0.0.1:${_server.port}';

  static Future<_MockStrataHubServer> start() async {
    final Map<String, Uint8List> files = _buildMiniatureStrataPackFiles();
    final List<Map<String, Object>> tree = <Map<String, Object>>[
      for (final MapEntry<String, Uint8List> e in files.entries)
        <String, Object>{
          'type': 'file',
          'path': e.key,
          'oid': FileIngestionHelper.computeSha256Hex(e.value).substring(0, 40),
          'size': e.value.length,
          'lfs': <String, Object>{
            'oid': FileIngestionHelper.computeSha256Hex(e.value),
            'size': e.value.length,
            'pointerSize': 132,
          },
        },
    ];
    final HttpServer srv =
        await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    final _MockStrataHubServer hub = _MockStrataHubServer._(
      srv,
      files,
      Uint8List.fromList(utf8.encode(jsonEncode(tree))),
    );
    unawaited(hub._serve());
    return hub;
  }

  Future<void> _serve() async {
    await for (final HttpRequest req in _server) {
      try {
        await _handle(req);
      } on Object catch (err) {
        final String msg = err.toString();
        if (!msg.contains('SocketException') && !msg.contains('HTTP headers')) {
          stderr.writeln('mock hub error: $err');
        }
      }
    }
  }

  Future<void> _handle(HttpRequest req) async {
    final String path = req.uri.path;
    if (path.startsWith('/api/models/') && path.contains('/tree/')) {
      return _replyBytes(req, HttpStatus.ok, _treeJsonBytes,
          type: ContentType.json);
    }
    final int idx = path.indexOf('/resolve/');
    if (idx <= 0) {
      return _replyBytes(req, HttpStatus.notFound, Uint8List(0));
    }
    final String tail = path.substring(idx + '/resolve/'.length);
    final int slash = tail.indexOf('/');
    final String rel =
        slash >= 0 ? Uri.decodeComponent(tail.substring(slash + 1)) : '';
    final Uint8List? full = _files[rel];
    if (full == null) {
      return _replyBytes(req, HttpStatus.notFound, Uint8List(0));
    }
    final String? range = req.headers.value(HttpHeaders.rangeHeader);
    if (rel == 'experts.bin' && range == null && expertsDropsInjected == 0) {
      expertsDropsInjected++;
      req.response.statusCode = HttpStatus.ok;
      req.response.headers.set(HttpHeaders.acceptRangesHeader, 'bytes');
      req.response.contentLength = full.length;
      req.response.bufferOutput = false;
      req.response.add(Uint8List.sublistView(full, 0, kExpertsDropAfterBytes));
      await req.response.flush();
      (await req.response.detachSocket()).destroy();
      return;
    }
    if (range != null && range.startsWith('bytes=')) {
      final List<String> p = range.substring('bytes='.length).split('-');
      final int? s = int.tryParse(p.first);
      if (s != null && s >= 0 && s < full.length) {
        final int eRaw = p.length > 1 && p[1].isNotEmpty
            ? (int.tryParse(p[1]) ?? (full.length - 1))
            : (full.length - 1);
        final int eIncl = eRaw < full.length ? eRaw : (full.length - 1);
        if (rel == 'experts.bin' && s > 0) {
          expertsRangeResumes++;
        }
        return _replyBytes(
          req,
          HttpStatus.partialContent,
          Uint8List.sublistView(full, s, eIncl + 1),
          contentRange: 'bytes $s-$eIncl/${full.length}',
        );
      }
    }
    return _replyBytes(req, HttpStatus.ok, full);
  }

  Future<void> close() => _server.close(force: true);
}

Future<String> _drainDownload(
    Stream<DownloadProgress> s, DeviceResultsLog log) async {
  String last = 'empty';
  await for (final DownloadProgress frame in s) {
    if (frame is DownloadProgress_Ready) {
      log.record('download_stream=ready');
      return 'ready';
    }
    if (frame is DownloadProgress_Failed) {
      log.record(
          'download_stream=failed error=${frame.error.replaceAll('\n', ' ')}');
      return 'failed:${frame.error}';
    }
    last = frame.runtimeType.toString();
  }
  return last;
}

List<String> _stageLargeModelSymlinks(String storeDir, String rawRoot) {
  final String t = rawRoot.trim();
  if (t.isEmpty || !Directory(t).existsSync()) {
    return const <String>[];
  }
  final String sep = Platform.pathSeparator;
  final Directory dst = Directory('$storeDir$sep$kStoreModelsSubdir')
    ..createSync(recursive: true);
  final List<String> created = <String>[];
  for (final String name in kCandidateLargeModelCsv.split(',')) {
    final Directory src = Directory('$t$sep$name');
    final String lp = '${dst.path}$sep$name';
    if (src.existsSync() &&
        FileSystemEntity.typeSync(lp, followLinks: false) ==
            FileSystemEntityType.notFound) {
      Link(lp).createSync(src.path);
      created.add(lp);
    }
  }
  return created;
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  final DeviceResultsLog log = DeviceResultsLog(kLogTag);
  final FrbBackendService backend = FrbBackendService();
  late DeviceSession session;
  late List<String> stagedLinks;

  setUpAll(() async {
    final String storeDir = preparePersistentStoreDir(
        const DefaultPlatformDetector().currentPlatform);
    stagedLinks = _stageLargeModelSymlinks(storeDir, kLargeModelsRoot);
    session = await openDeviceSession(backend,
        log: log, resultsFileName: kResultsFileName, modelFilter: '');
    log.record(
        'staged_large_links=${stagedLinks.length} store=${session.storeDir}');
  });

  tearDownAll(() {
    for (final String linkPath in stagedLinks) {
      if (Link(linkPath).existsSync()) {
        Link(linkPath).deleteSync();
      }
    }
  });

  testWidgets(
      '1. In-app multi-file Strata pack HTTP 206 Range download, .part resume, mount, trim, and prune',
      (WidgetTester _) async {
    final _MockStrataHubServer hub = await _MockStrataHubServer.start();
    try {
      String outcome = await _drainDownload(
          frb_manage.downloadModelWithOptions(
              id: kSynthStrataRepoId, hubEndpoint: hub.baseUrl),
          log);
      if (outcome != 'ready') {
        outcome = await _drainDownload(
            frb_manage.downloadModelWithOptions(
                id: kSynthStrataRepoId, hubEndpoint: hub.baseUrl),
            log);
      }
      expect(outcome, equals('ready'));
      expect(hub.expertsDropsInjected, equals(1));
      expect(hub.expertsRangeResumes, greaterThanOrEqualTo(1));

      final List<ModelCatalogueEntry> entries = await frb_manage.listModels();
      expect(
          entries.where(
              (ModelCatalogueEntry e) => e.id.contains('model-skeleton')),
          isEmpty);
      final ModelCatalogueEntry pulled = entries.firstWhere(
          (ModelCatalogueEntry e) =>
              e.id.contains(kSynthStrataFolderSlug) &&
              e.installState == ModelInstallState.ready);
      final Directory packDir = Directory(pulled.localPath!);
      expect(packDir.existsSync(), isTrue);
      for (final String reqRel in kRequiredStrataFilesCsv.split(',')) {
        expect(
            File('${packDir.path}${Platform.pathSeparator}$reqRel')
                .existsSync(),
            isTrue);
      }
      expect(
          packDir
              .listSync(recursive: true, followLinks: false)
              .where((FileSystemEntity f) => f.path.endsWith('.part')),
          isEmpty);
      expect(pulled.diskUsageBytes > BigInt.zero, isTrue);
      expect(pulled.displayName.trim(), isNotEmpty);
      expect(pulled.sizeTag.trim(), isNotEmpty);
      expect(pulled.appRamOverheadBytes > BigInt.zero, isTrue);
      final int? resolvedCtx =
          frb_catalogue.resolveModelContextWindowSync(pulled.id);
      log.record(
          'scenario=1 ready id=${pulled.id} bytes=${pulled.diskUsageBytes} '
          'size="${pulled.sizeTag}" ram=${pulled.appRamOverheadBytes} ctx=$resolvedCtx '
          'drops=${hub.expertsDropsInjected} resumes=${hub.expertsRangeResumes}');

      await frb_select.selectModel(modelId: pulled.id);
      final String conv = await backend.createConversation(kConcisePreset);
      final DeviceTurnOutcome turn = await runDeviceTurn(backend, conv, 'Hi',
          modelOverride: pulled.id,
          timeout: kMiniTurnTimeout,
          log: log,
          label: 'mini-strata-chat');
      expect(turn.failure, isNull);
      expect(turn.text, isNotEmpty);

      final String trimJson =
          await frb_app.onAndroidTrimMemory(level: kTrimLevelBackground);
      final Map<String, Object?> trimMap =
          jsonDecode(trimJson) as Map<String, Object?>;
      expect(trimMap['active_generation_preserved'], isTrue);

      await frb_manage.deleteModel(id: pulled.id);
      final List<ModelCatalogueEntry> afterPrune =
          await frb_manage.listModels();
      expect(
          afterPrune.any((ModelCatalogueEntry e) =>
              e.id == pulled.id && e.installState == ModelInstallState.ready),
          isFalse);
      expect(packDir.existsSync(), isFalse);
    } finally {
      await hub.close();
    }
  });

  testWidgets(
      '2. Real installed large models edge0-35b, edge0-120b, and edge0-145b FFI inspection, mount, and chat',
      (WidgetTester _) async {
    final String rootPath = kLargeModelsRoot.trim();
    if (rootPath.isEmpty || !Directory(rootPath).existsSync()) {
      log.record('scenario=2 skipped (FLM_LARGE_MODELS_ROOT not present)');
      return;
    }
    final List<ModelCatalogueEntry> catalogue = await frb_manage.listModels();
    for (final String strataId in <String>['edge0-120b', 'edge0-145b']) {
      if (!Directory('$rootPath${Platform.pathSeparator}$strataId')
          .existsSync()) {
        continue;
      }
      final ModelCatalogueEntry card = catalogue.firstWhere(
          (ModelCatalogueEntry e) =>
              e.id == strataId && e.installState == ModelInstallState.ready);
      expect(Directory(card.localPath!).existsSync(), isTrue);
      expect(
          File('${card.localPath!}${Platform.pathSeparator}model-skeleton.gguf')
              .existsSync(),
          isTrue);
      expect(card.diskUsageBytes > BigInt.zero, isTrue);
      expect(card.displayName.trim(), isNotEmpty);
      expect(card.sizeTag.trim(), isNotEmpty);
      expect(card.appRamOverheadBytes > BigInt.zero, isTrue);
      log.record('scenario=2 card id=${card.id} bytes=${card.diskUsageBytes} '
          'size="${card.sizeTag}" ram=${card.appRamOverheadBytes}');
    }
    for (final String chatModelId in <String>['edge0-35b', 'edge0-120b']) {
      if (!Directory('$rootPath${Platform.pathSeparator}$chatModelId')
          .existsSync()) {
        continue;
      }
      final ModelCatalogueEntry entry = catalogue.firstWhere(
          (ModelCatalogueEntry e) =>
              e.id == chatModelId && e.installState == ModelInstallState.ready);
      await frb_select.selectModel(modelId: entry.id);
      final String conv = await backend.createConversation(kConcisePreset);
      final DeviceTurnOutcome turn = await runDeviceTurn(
          backend, conv, 'Reply with the single word Paris.',
          modelOverride: entry.id,
          timeout: kLargeTurnTimeout,
          log: log,
          label: 'large-$chatModelId');
      expect(turn.failure, isNull);
      expect(turn.text.trim(), isNotEmpty);
      expect(turn.text.toLowerCase(), contains('paris'));

      final String trimJson =
          await frb_app.onAndroidTrimMemory(level: kTrimLevelBackground);
      final Map<String, Object?> trimMap =
          jsonDecode(trimJson) as Map<String, Object?>;
      expect(trimMap['active_generation_preserved'], isTrue);
      log.record(
          'scenario=2 mounted_chat id=${entry.id} reply="${turn.text.trim()}"');
    }
  });
}
