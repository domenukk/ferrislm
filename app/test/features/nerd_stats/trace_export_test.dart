import 'dart:convert';

import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/core/constants/platform_constants.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/trace_export_bundle.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('TraceExportBundle (L18.21)', () {
    test(
      'Serializes JSON bundle matching exact schema emitted by flm bench',
      () {
        final NerdStatsData current = NerdStatsData.initial().copyWith(
          tokensPerSecond: 24.5,
          prefillTokensPerSecond: 85.0,
          ttftMs: 250.0,
          interTokenLatencyP50Ms: 40.8,
          interTokenLatencyP95Ms: 48.2,
          turnTokensIn: 512,
          turnTokensOut: 128,
          hostRssMb: 1100.0,
          frameBuildMs: 2.5,
          frameRasterMs: 5.1,
        );

        final List<NerdStatsData> history = <NerdStatsData>[
          current.copyWith(
            timestamp: DateTime.now().subtract(const Duration(seconds: 2)),
          ),
          current.copyWith(
            timestamp: DateTime.now().subtract(const Duration(seconds: 1)),
          ),
          current,
        ];

        final Map<String, dynamic> deviceInfo = <String, dynamic>{
          'platform': 'macos',
          'os_version': '14.5',
          'cpu': 'Apple M3 Max',
          'total_ram_bytes': 38654705664,
          'gpu': <String, dynamic>{
            'name': 'Apple GPU (MoltenVK)',
            'vulkan_api_version': '1.2.0',
            'driver': 'MoltenVK 1.2',
          },
          'granted_features': <String>[
            'subgroup_basic',
            'shader_int8',
            'timestamp_query',
          ],
          'subgroup_size': 32,
          'max_storage_buffer_range': 4294967295,
        };

        final TraceExportBundle bundle = TraceExportBundle.fromData(
          currentData: current,
          history: history,
          deviceInfo: deviceInfo,
          executionPath: kExecutionPathGpuVulkan,
        );

        final Map<String, dynamic> json = bundle.toJson();

        expect(json['schema_version'], equals(1));
        expect(json['source'], equals('app'));
        expect(json['execution_path'], equals('gpu_vulkan'));
        expect(json['model']['id'], equals('edge0-8b'));
        expect(json['model']['spec']['layers'], equals(24));
        expect(json['model']['spec']['experts'], equals(128));
        expect(json['model']['spec']['top_k'], equals(8));
        expect(json['run']['prompt_tokens'], equals(512));
        expect(json['run']['generated_tokens'], equals(128));
        expect(json['summary']['decode_tok_s'], equals(24.5));
        expect(json['summary']['expert_hit_rate'], isNull);
        expect(json['summary']['bytes_read_per_token'], isNull);
        expect(json['frames'], hasLength(3));

        // Blocked metrics must be null in frames and explicitly named
        final dynamic firstFrame = json['frames'][0];
        expect(firstFrame['expert_hit_rate'], isNull);
        expect(firstFrame['io_mb_s'], isNull);
        expect(json['blocked_metrics'], contains('expert_hit_rate'));
        expect(json['blocked_metrics'], contains('bytes_read_per_token'));
        expect(json['blocked_metrics'], contains('gpu_busy_pct'));
      },
    );

    test(
      'STRICT PRIVACY: Guarantees ZERO prompt or completion text in export',
      () {
        final NerdStatsData current = NerdStatsData.initial().copyWith(
          turnTokensIn: 100,
          turnTokensOut: 50,
        );

        final TraceExportBundle bundle = TraceExportBundle.fromData(
          currentData: current,
          history: <NerdStatsData>[current],
          deviceInfo: <String, dynamic>{'platform': 'linux'},
        );

        final String jsonStr = bundle.toJsonString();
        final Map<String, dynamic> parsed =
            jsonDecode(jsonStr) as Map<String, dynamic>;

        expect(parsed.containsKey('prompt'), isFalse);
        expect(parsed.containsKey('prompt_text'), isFalse);
        expect(parsed.containsKey('completion'), isFalse);
        expect(parsed.containsKey('messages'), isFalse);
        expect(parsed.containsKey('content'), isFalse);
        expect(parsed['run'].containsKey('text'), isFalse);
        expect(parsed['run'].containsKey('prompt_text'), isFalse);
      },
    );

    test('Downsamples frames when history exceeds kTraceMaxFrames', () {
      final List<NerdStatsData> largeHistory = List<NerdStatsData>.generate(
        750,
        (int i) => NerdStatsData.initial().copyWith(
          tokensPerSecond: i.toDouble(),
          timestamp: DateTime.now().add(Duration(milliseconds: i * 10)),
        ),
      );

      final TraceExportBundle bundle = TraceExportBundle.fromData(
        currentData: largeHistory.last,
        history: largeHistory,
        deviceInfo: <String, dynamic>{'platform': 'macos'},
      );

      expect(bundle.frames.length, equals(kTraceMaxFrames));
    });
  });
}
