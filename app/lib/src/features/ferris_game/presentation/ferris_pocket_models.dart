import 'package:flutter/material.dart';

import 'ferris_pocket_combat_types.dart';
export 'ferris_pocket_combat_types.dart';
export 'ferris_pocket_league_models.dart';

part 'ferris_pocket_species_moves.dart';

/// Canonical enumeration of all 12 Discoverable Species in the Crabdex
/// (8 Multiverse Crabs + 4 Non-Crab Tech/LLM Mascots: LLaMA, Dart, Tux, Gopher).
enum MultiverseFerrisId {
  primeFerris(
    wireName: 'prime_ferris',
    displayName: 'PRIME FERRIS',
    realityCode: 'R-001',
    specialtyTitle: 'SWIFT STRIKE • STAB +25%',
    type: MultiverseSpecialtyType.rustCore,
    archetype: CreatureArchetype.crab,
    evolutionChain: <String>[
      'PRIME FERRIS',
      'LIFETIME SENTINEL',
      'ZERO-COPY LEVIATHAN',
    ],
    lore:
        'Forged in the heart of cargo build --release. Rejects dangling pointers with a single snap of its borrow-checked pincers.',
    baseHp: 96,
    baseAtk: 28,
    baseDef: 26,
    baseSpc: 27,
    baseSpd: 24,
    baseXpYield: 45,
    evolveLv2: 7,
    evolveLv3: 12,
    isStarter: true,
    primaryColor: Color(0xFFFF6B35),
    secondaryColor: Color(0xFFFACC15),
    moves: _kPrimeFerrisMoves,
    ultimateMove: _kPrimeFerrisUltimate,
  ),
  mechaFerris(
    wireName: 'mecha_ferris',
    displayName: 'MECHA-FERRIS',
    realityCode: 'R-512',
    specialtyTitle: 'TURBO CORE • HIGH SPEC',
    type: MultiverseSpecialtyType.quantumSimd,
    archetype: CreatureArchetype.crab,
    evolutionChain: <String>[
      'MECHA-FERRIS',
      'TENSOR-CORE MANTIS',
      'NVLINK TITAN-CRAB',
    ],
    lore:
        'Twin shoulder-mounted AVX-512 railguns cooled by liquid helium. Computes fused Flash-Attention in a single clock cycle.',
    baseHp: 92,
    baseAtk: 29,
    baseDef: 26,
    baseSpc: 35,
    baseSpd: 27,
    baseXpYield: 48,
    evolveLv2: 7,
    evolveLv3: 12,
    isStarter: true,
    primaryColor: Color(0xFF38BDF8),
    secondaryColor: Color(0xFF94A3B8),
    moves: _kMechaFerrisMoves,
    ultimateMove: _kMechaFerrisUltimate,
  ),
  unsafeFerris(
    wireName: 'unsafe_ferris',
    displayName: 'UNSAFE KRAKEN',
    realityCode: 'R-0xDEAD',
    specialtyTitle: 'ABYSS FANG • PIERCES DEF',
    type: MultiverseSpecialtyType.unsafeAbyss,
    archetype: CreatureArchetype.crab,
    evolutionChain: <String>[
      'UNSAFE KRAKEN',
      'TRANSMUTE HYDRA',
      'RAW-PTR ELDER GOD',
    ],
    lore:
        'Dwells beneath unsafe { std::mem::transmute }. Its third eye gazes directly into uninitialized heap memory.',
    baseHp: 88,
    baseAtk: 36,
    baseDef: 19,
    baseSpc: 34,
    baseSpd: 30,
    baseXpYield: 58,
    evolveLv2: 8,
    evolveLv3: 13,
    isStarter: false,
    primaryColor: Color(0xFFA855F7),
    secondaryColor: Color(0xFFEC4899),
    moves: _kUnsafeFerrisMoves,
    ultimateMove: _kUnsafeFerrisUltimate,
  ),
  chronoFerris(
    wireName: 'chrono_ferris',
    displayName: 'CHRONO-FERRIS',
    realityCode: 'R-1970',
    specialtyTitle: 'TIME LEAP • FIRST STRIKE',
    type: MultiverseSpecialtyType.chronoBorrow,
    archetype: CreatureArchetype.crab,
    evolutionChain: <String>[
      'CHRONO-FERRIS',
      'EPOCH WARDEN',
      'STATIC ARCHON',
    ],
    lore:
        "Born at Unix Epoch 00:00:00 UTC. Its interlocking brass gears outlive every reference with a 'static lifetime.",
    baseHp: 90,
    baseAtk: 27,
    baseDef: 24,
    baseSpc: 31,
    baseSpd: 36,
    baseXpYield: 46,
    evolveLv2: 7,
    evolveLv3: 12,
    isStarter: true,
    primaryColor: Color(0xFFFACC15),
    secondaryColor: Color(0xFFD97706),
    moves: _kChronoFerrisMoves,
    ultimateMove: _kChronoFerrisUltimate,
  ),
  magmaFerris(
    wireName: 'magma_ferris',
    displayName: 'MAGMA BLACKSMITH',
    realityCode: 'R-4096',
    specialtyTitle: 'Molten Temper • Heavy Armor',
    type: MultiverseSpecialtyType.volcanicForge,
    archetype: CreatureArchetype.crab,
    evolutionChain: <String>[
      'MAGMA BLACKSMITH',
      'VULKAN ANVIL-LORD',
      'SHADER FORGEBEAST',
    ],
    lore:
        'Hammers raw WGSL compute shaders on a volcanic anvil claw. Every strike tempers its obsidian carapace hotter.',
    baseHp: 112,
    baseAtk: 35,
    baseDef: 32,
    baseSpc: 28,
    baseSpd: 17,
    baseXpYield: 56,
    evolveLv2: 8,
    evolveLv3: 13,
    isStarter: false,
    primaryColor: Color(0xFFEF4444),
    secondaryColor: Color(0xFFF97316),
    moves: _kMagmaFerrisMoves,
    ultimateMove: _kMagmaFerrisUltimate,
  ),
  cryoFerris(
    wireName: 'cryo_ferris',
    displayName: 'FROST-BYTE YETI',
    realityCode: 'R-273K',
    specialtyTitle: 'Superconduct • Zero-Kelvin',
    type: MultiverseSpecialtyType.cryoZeroCost,
    archetype: CreatureArchetype.crab,
    evolutionChain: <String>[
      'FROST-BYTE YETI',
      'CRYO-QUANTIZER KING',
      'ZERO-KELVIN COLOSSUS',
    ],
    lore:
        'Chilled to 0.01 Kelvin in a dilution refrigerator. Superconducts zero-cost abstractions without electrical resistance.',
    baseHp: 102,
    baseAtk: 26,
    baseDef: 31,
    baseSpc: 32,
    baseSpd: 21,
    baseXpYield: 52,
    evolveLv2: 7,
    evolveLv3: 12,
    isStarter: false,
    primaryColor: Color(0xFF2DD4BF),
    secondaryColor: Color(0xFF7DD3FC),
    moves: _kCryoFerrisMoves,
    ultimateMove: _kCryoFerrisUltimate,
  ),
  shogunFerris(
    wireName: 'shogun_ferris',
    displayName: 'SHOGUN HEIKEGANI',
    realityCode: 'R-1603',
    specialtyTitle: 'Iaijutsu Counter • +30% Crit',
    type: MultiverseSpecialtyType.bushidoBlade,
    archetype: CreatureArchetype.crab,
    evolutionChain: <String>[
      'SHOGUN HEIKEGANI',
      'RONIN BLADE-DAIMYO',
      'EMPEROR KENSEI-CRAB',
    ],
    lore:
        'Ancient samurai crab bearing a fierce warrior face on its shell. Slices slow locks in half with twin katana pincers.',
    baseHp: 94,
    baseAtk: 38,
    baseDef: 24,
    baseSpc: 26,
    baseSpd: 31,
    baseXpYield: 60,
    evolveLv2: 8,
    evolveLv3: 13,
    isStarter: false,
    primaryColor: Color(0xFFF43F5E),
    secondaryColor: Color(0xFFFDE047),
    moves: _kShogunFerrisMoves,
    ultimateMove: _kShogunFerrisUltimate,
  ),
  astralFerris(
    wireName: 'astral_ferris',
    displayName: 'NEBULA ALCHEMIST',
    realityCode: 'R-777',
    specialtyTitle: 'STARLIGHT WEAVE • HIGH SPEC',
    type: MultiverseSpecialtyType.astralMacro,
    archetype: CreatureArchetype.crab,
    evolutionChain: <String>[
      'NEBULA ALCHEMIST',
      'QUASAR WEAVER',
      'COSMIC SYNTAX-SERAPH',
    ],
    lore:
        'Expands procedural macros across Saturnian rings of token dust. Bends abstract syntax trees into starlight.',
    baseHp: 102,
    baseAtk: 26,
    baseDef: 28,
    baseSpc: 37,
    baseSpd: 27,
    baseXpYield: 62,
    evolveLv2: 8,
    evolveLv3: 13,
    isStarter: false,
    primaryColor: Color(0xFFC084FC),
    secondaryColor: Color(0xFF38BDF8),
    moves: _kAstralFerrisMoves,
    ultimateMove: _kAstralFerrisUltimate,
  ),
  tensorLlama(
    wireName: 'tensor_llama',
    displayName: 'TENSOR LLAMA',
    realityCode: 'R-70B',
    specialtyTitle: 'PRISM BEAM • HIGH SPEC',
    type: MultiverseSpecialtyType.chronoBorrow,
    archetype: CreatureArchetype.llama,
    evolutionChain: <String>[
      'TINY-LLAMA 7B',
      'TENSOR LLAMA 70B',
      'SOVEREIGN LLAMA 405B',
    ],
    lore:
        'A fluffy Andean camelid wearing neon RoPE goggles and saddlebags packed with Q4_K_M GGUF weights. Spits coherent 128k-context beams!',
    baseHp: 106,
    baseAtk: 31,
    baseDef: 27,
    baseSpc: 36,
    baseSpd: 29,
    baseXpYield: 68,
    evolveLv2: 8,
    evolveLv3: 14,
    isStarter: false,
    primaryColor: Color(0xFFF59E0B),
    secondaryColor: Color(0xFFEC4899),
    moves: _kTensorLlamaMoves,
    ultimateMove: _kTensorLlamaUltimate,
  ),
  dartRaptor(
    wireName: 'dart_raptor',
    displayName: 'DART HUMMING-DRAKE',
    realityCode: 'R-120FPS',
    specialtyTitle: 'GALE WING • HIGH SPEED',
    type: MultiverseSpecialtyType.astralMacro,
    archetype: CreatureArchetype.dartBird,
    evolutionChain: <String>[
      'ORIGAMI DASH-LING',
      'DART HUMMING-DRAKE',
      'IMPELLER SKY-PHOENIX',
    ],
    lore:
        'An aerodynamic cobalt-cyan origami hummingbird spirit. Flaps its folded Dart wings at 120Hz, showering foes in hot-reload sparks.',
    baseHp: 90,
    baseAtk: 33,
    baseDef: 22,
    baseSpc: 34,
    baseSpd: 39,
    baseXpYield: 55,
    evolveLv2: 7,
    evolveLv3: 12,
    isStarter: false,
    primaryColor: Color(0xFF0284C7),
    secondaryColor: Color(0xFF38BDF8),
    moves: _kDartRaptorMoves,
    ultimateMove: _kDartRaptorUltimate,
  ),
  kernelPenguin(
    wireName: 'kernel_penguin',
    displayName: 'EBPF TUX-EMPEROR',
    realityCode: 'R-RING0',
    specialtyTitle: 'IRON CITADEL • HIGH DEF',
    type: MultiverseSpecialtyType.cryoZeroCost,
    archetype: CreatureArchetype.penguin,
    evolutionChain: <String>[
      'PEBBLE TUX-CHICK',
      'EBPF TUX-EMPEROR',
      'MONOLITHIC LEVIATHAN',
    ],
    lore:
        'Waddles calmly in Ring-0 kernel space wearing a golden crown and wielding an eBPF verifier trident. Unstoppable uptime.',
    baseHp: 114,
    baseAtk: 30,
    baseDef: 34,
    baseSpc: 31,
    baseSpd: 20,
    baseXpYield: 64,
    evolveLv2: 8,
    evolveLv3: 13,
    isStarter: false,
    primaryColor: Color(0xFF1E293B),
    secondaryColor: Color(0xFFFACC15),
    moves: _kKernelPenguinMoves,
    ultimateMove: _kKernelPenguinUltimate,
  ),
  channelGopher(
    wireName: 'channel_gopher',
    displayName: 'ASYNC GOPHER-MECH',
    realityCode: 'R-CHAN',
    specialtyTitle: 'CURRENT DASH • BURROW BLITZ',
    type: MultiverseSpecialtyType.quantumSimd,
    archetype: CreatureArchetype.gopher,
    evolutionChain: <String>[
      'GOROUTINE PUP',
      'ASYNC GOPHER-MECH',
      'TOKIO DRILL-TITAN',
    ],
    lore:
        'A wide-eyed turquoise rodent piloting a pneumatic tunnel mech. Pops out of bounded mpsc channels to ambush foes.',
    baseHp: 96,
    baseAtk: 33,
    baseDef: 27,
    baseSpc: 30,
    baseSpd: 33,
    baseXpYield: 54,
    evolveLv2: 7,
    evolveLv3: 12,
    isStarter: false,
    primaryColor: Color(0xFF06B6D4),
    secondaryColor: Color(0xFFFDE047),
    moves: _kChannelGopherMoves,
    ultimateMove: _kChannelGopherUltimate,
  );

  final String wireName;
  final String displayName;
  final String realityCode;
  final String specialtyTitle;
  final MultiverseSpecialtyType type;
  final CreatureArchetype archetype;
  final List<String> evolutionChain;
  final String lore;
  final int baseHp;
  final int baseAtk;
  final int baseDef;
  final int baseSpc;
  final int baseSpd;
  final int baseXpYield;
  final int evolveLv2;
  final int evolveLv3;
  final bool isStarter;
  final Color primaryColor;
  final Color secondaryColor;
  final List<MultiverseMove> moves;
  final MultiverseMove ultimateMove;

  const MultiverseFerrisId({
    required this.wireName,
    required this.displayName,
    required this.realityCode,
    required this.specialtyTitle,
    required this.type,
    required this.archetype,
    required this.evolutionChain,
    required this.lore,
    required this.baseHp,
    required this.baseAtk,
    required this.baseDef,
    this.baseSpc = 30,
    required this.baseSpd,
    this.baseXpYield = 50,
    this.evolveLv2 = 7,
    this.evolveLv3 = 12,
    required this.isStarter,
    required this.primaryColor,
    required this.secondaryColor,
    required this.moves,
    required this.ultimateMove,
  });

  /// XP required to advance from [level] to `level + 1`.
  int xpForNextLevel(int level) => 35 + level.clamp(1, 99) * 10;

  /// Effective Attack stat at [level] and [stage].
  int atkAt(int level, int stage) =>
      baseAtk + (level * 2) + ((stage - 1).clamp(0, 2) * 7);

  /// Effective Defense stat at [level] and [stage].
  int defAt(int level, int stage) =>
      baseDef + (level * 2) + ((stage - 1).clamp(0, 2) * 6);

  /// Effective Special Attack stat at [level] and [stage].
  int spcAt(int level, int stage) =>
      baseSpc + (level * 2) + ((stage - 1).clamp(0, 2) * 8);

  /// Effective Speed stat at [level] and [stage].
  int spdAt(int level, int stage) =>
      baseSpd + level + ((stage - 1).clamp(0, 2) * 5);

  /// Returns the evolved display name for [stage] (1 = Base, 2 = Evolved, 3 = Sovereign).
  String stageNameFor(int stage) {
    final int idx = (stage - 1).clamp(0, evolutionChain.length - 1);
    return evolutionChain[idx];
  }

  /// Nullable wire-name lookup for safe save hydration without default fallback.
  static MultiverseFerrisId? tryParseWireName(String wireName) {
    for (final MultiverseFerrisId species in MultiverseFerrisId.values) {
      if (species.wireName == wireName) {
        return species;
      }
    }
    return null;
  }

  /// Returns all 4 signature moves (3 base moves + 4th Special Ultimate move).
  List<MultiverseMove> get allFourMoves =>
      <MultiverseMove>[...moves, ultimateMove];

  /// Returns the move list available at [stage] (Stage 3 unlocks the 4th Ultimate Move!).
  List<MultiverseMove> movesForStage(int stage,
      {bool hasUltimateSpec = false}) {
    if (stage >= 3 || hasUltimateSpec) {
      return <MultiverseMove>[...moves, ultimateMove];
    }
    return moves;
  }
}
