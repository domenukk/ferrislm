/// Deterministic scripted inference content replayed by `MockBackendService`.
///
/// The mock backend is the only inference source available on the web build and
/// in widget tests, so its output doubles as the UI fixture: every script is
/// written to exercise a distinct set of chat surfaces (reasoning card, markdown
/// renderer, fenced code block, tool card, approval bar).
library;

/// Pacing of the scripted token stream.
abstract final class MockInferenceTiming {
  /// Delay before the first token, mirroring prefill latency.
  static const Duration timeToFirstToken = Duration(milliseconds: 180);

  /// Delay between two emitted chunks during decode.
  static const Duration interToken = Duration(milliseconds: 22);

  /// Delay applied while a scripted tool "runs".
  static const Duration toolExecution = Duration(milliseconds: 240);

  /// Delay between the scripted `downloading` and `ready` download frames.
  static const Duration downloadStep = Duration(milliseconds: 100);

  /// Reported time to first token, in milliseconds.
  static const double reportedTtftMs = 182.4;

  /// Reported decode throughput, in tokens per second.
  static const double reportedTokensPerSecond = 41.7;

  /// Reported mean latency between tokens, in milliseconds.
  static const double reportedInterTokenLatencyMs = 24.0;

  /// Reported peak host RSS in bytes (`~953.0 MB`).
  static const int reportedHostRssBytes = 999292928;

  /// Reported peak device VRAM in bytes (`640.0 MB`).
  static const int reportedVramBytes = 671088640;
}

/// Word count emitted per scripted stream chunk.
const int kMockChunkWordCount = 3;

/// A scripted tool invocation replayed inside an assistant turn.
class MockToolScript {
  /// Tool name shown on the tool card.
  final String name;

  /// Raw JSON arguments as a model would emit them.
  final String argumentsJson;

  /// Pretty-printed arguments shown on the approval bar.
  final String formattedArguments;

  /// Text preview of the tool output.
  final String resultPreview;

  /// Whether the tool requires explicit user authorization before running.
  final bool requiresApproval;

  const MockToolScript({
    required this.name,
    required this.argumentsJson,
    required this.formattedArguments,
    required this.resultPreview,
    required this.requiresApproval,
  });
}

/// Selects which scripted answer the mock backend replays for a prompt.
enum MockInferenceScript {
  /// Reasoning trace followed by a markdown answer containing a code block.
  standard(reasoning: _standardReasoning, answer: _standardAnswer, tool: null),

  /// Answer that authorizes and runs a tool before responding.
  toolUse(
    reasoning: _toolUseReasoning,
    answer: _toolUseAnswer,
    tool: _shellTool,
  ),

  /// Alternative phrasing produced when regenerating a response.
  regenerated(
    reasoning: _regeneratedReasoning,
    answer: _regeneratedAnswer,
    tool: null,
  );

  /// Chain-of-thought text streamed before the answer.
  final String reasoning;

  /// Markdown answer text streamed to the transcript.
  final String answer;

  /// Optional tool invocation replayed between reasoning and answer.
  final MockToolScript? tool;

  const MockInferenceScript({
    required this.reasoning,
    required this.answer,
    required this.tool,
  });

  /// Prompt substring that selects the [toolUse] script.
  static const String toolTrigger = 'tool';

  /// Chooses the script matching [prompt].
  static MockInferenceScript forPrompt(String prompt) {
    return prompt.toLowerCase().contains(toolTrigger)
        ? MockInferenceScript.toolUse
        : MockInferenceScript.standard;
  }
}

const String _standardReasoning =
    'The question is about sparse mixture-of-experts decoding. I should explain '
    'why only the routed experts are read per token, then show the router call '
    'itself so the top-k selection is concrete.';

const String _standardAnswer = '''
A sparse **MoE** layer only reads the experts the router selects, so decode
bandwidth scales with `top_k`, not with the full expert table.

Per token the engine:

1. Scores every expert with the router projection.
2. Keeps the `top_k` highest-scoring experts.
3. Gathers just those expert rows from the weight stream.

```rust
let logits = router.forward(hidden)?;
let experts = logits.top_k(config.top_k)?;
for expert in experts.iter() {
    accum += expert.weight * expert.gate;
}
```

With `top_k = 8` out of 128 experts, that is roughly **6%** of the parameters
touched per token.
''';

const String _toolUseReasoning =
    'Answering this needs the actual on-disk weight layout rather than a guess, '
    'so I will inspect the model directory before replying.';

const String _toolUseAnswer = '''
The repacked checkpoint is laid out as one shard per expert group:

- `expert-000.e0pr` … `expert-015.e0pr` — routed expert weights
- `dense.e0pr` — attention, norms, and the shared expert
- `manifest.json` — shard offsets and checksums

Only the shards holding routed experts are streamed during decode.
''';

const String _regeneratedReasoning =
    'The previous answer led with theory. A shorter, example-first phrasing will '
    'land better here.';

const String _regeneratedAnswer = '''
Short version: **routing is what makes it sparse**.

Every token picks `top_k` experts out of the full table, so the engine streams a
small slice of the weights instead of all of them. Raising `top_k` raises both
quality and bandwidth in lockstep.
''';

const MockToolScript _shellTool = MockToolScript(
  name: 'list_directory',
  argumentsJson: '{"path":"~/.flm/models/edge0-8b"}',
  formattedArguments: 'path: ~/.flm/models/edge0-8b',
  resultPreview:
      'dense.e0pr  expert-000.e0pr  …  expert-015.e0pr  manifest.json',
  requiresApproval: true,
);

/// One scripted exchange (user prompt plus replayed answer) inside a seeded conversation.
class MockSeedTurn {
  /// Text of the user message that opens the exchange.
  final String prompt;

  /// Scripted assistant answer recorded for [prompt].
  final MockInferenceScript script;

  const MockSeedTurn({required this.prompt, required this.script});
}

/// A demo conversation seeded into the mock store together with its transcript.
///
/// The transcript is structurally non-empty: every seed has an [opening]
/// exchange, so a seeded conversation can never advertise messages it does
/// not hold.
class MockConversationSeed {
  /// Title shown in the conversation rail.
  final String title;

  /// First exchange of the conversation.
  final MockSeedTurn opening;

  /// Exchanges that follow [opening], oldest first.
  final List<MockSeedTurn> followUps;

  const MockConversationSeed({
    required this.title,
    required this.opening,
    this.followUps = const <MockSeedTurn>[],
  });

  /// Every exchange of the conversation, oldest first.
  List<MockSeedTurn> get turns => <MockSeedTurn>[opening, ...followUps];
}

/// Demo conversations seeded into the mock store so the rail is populated.
abstract final class MockConversationSeeds {
  /// Conversation walking through sparse MoE decoding, with a follow-up.
  static const MockConversationSeed sparseMoeDecodePath = MockConversationSeed(
    title: 'Sparse MoE decode path',
    opening: MockSeedTurn(
      prompt: 'Explain how sparse MoE decoding works',
      script: MockInferenceScript.standard,
    ),
    followUps: <MockSeedTurn>[
      MockSeedTurn(
        prompt: 'Give me the short version',
        script: MockInferenceScript.regenerated,
      ),
    ],
  );

  /// Conversation asking how routing behaves across the two execution paths.
  static const MockConversationSeed vulkanCpuParityRun = MockConversationSeed(
    title: 'Vulkan vs CPU parity run',
    opening: MockSeedTurn(
      prompt: 'Does routing differ between the Vulkan and CPU parity runs?',
      script: MockInferenceScript.regenerated,
    ),
  );

  /// Conversation that inspects the repacked checkpoint through a tool call.
  static const MockConversationSeed repackingCheckpoint = MockConversationSeed(
    title: 'Repacking the 8B checkpoint',
    opening: MockSeedTurn(
      prompt: 'Use a tool to list the repacked 8B model directory',
      script: MockInferenceScript.toolUse,
    ),
  );

  /// Seeded conversations, newest first.
  static const List<MockConversationSeed> all = <MockConversationSeed>[
    sparseMoeDecodePath,
    vulkanCpuParityRun,
    repackingCheckpoint,
  ];

  /// Titles of the seeded conversations, newest first.
  static List<String> get titles =>
      all.map((MockConversationSeed seed) => seed.title).toList();

  /// Preset identifier assigned to every seeded conversation.
  static const String preset = 'default';
}

/// Scripted model catalogue replayed by `MockBackendService.listModels`.
abstract final class MockModelCatalogue {
  /// Identifier of the seeded installed multimodal checkpoint.
  static const String installedMultimodalId = 'mock-35b-multimodal';

  /// Identifier of the seeded installed text-only checkpoint.
  static const String installedTextOnlyId = 'mock-8b-text';

  /// Identifier of the seeded downloadable (not installed) checkpoint.
  static const String notInstalledId = 'mock-9b-hybrid';

  /// Hub repository reported for [notInstalledId].
  static const String notInstalledHubRepo = 'mock-org/mock-9b-hybrid';

  /// Disk footprint reported for each installed seed entry.
  static const int installedDiskUsageBytes = 1000000000;

  /// Layer count reported for installed seed entries.
  static const int installedHiddenLayers = 28;

  /// Architecture identifier reported for installed seed entries.
  static const String installedArchitecture = 'mock';

  /// Affine 4-bit quantization group size reported for installed seed entries.
  static const int installedQuantGroupSize = 64;
}

/// Fixed messages emitted by the mock when a turn cannot complete normally.
abstract final class MockTurnMessages {
  /// Error banner text shown when a required tool was refused.
  static const String toolDeniedFailure =
      'Tool authorization denied, so the turn was aborted.';
}
