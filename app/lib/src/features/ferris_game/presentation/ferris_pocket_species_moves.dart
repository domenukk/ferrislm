part of 'ferris_pocket_models.dart';

const List<MultiverseMove> _kPrimeFerrisMoves = <MultiverseMove>[
  MultiverseMove(
    name: 'PINCH BORROW',
    type: MultiverseSpecialtyType.rustCore,
    category: MoveCategory.physical,
    power: 30,
    effectTag: 'STAB',
    animStyle: MoveAnimStyle.rustClawSlash,
    statusEffect: PocketStatusCondition.panic,
    statusChance: 0.25,
  ),
  MultiverseMove(
    name: 'MUTEX GUARD',
    type: MultiverseSpecialtyType.rustCore,
    category: MoveCategory.support,
    power: 0,
    healPercent: 20,
    effectTag: 'PARRY',
    animStyle: MoveAnimStyle.healPulse,
    isMutexGuard: true,
  ),
  MultiverseMove(
    name: 'FOCUS BEAM',
    type: MultiverseSpecialtyType.quantumSimd,
    category: MoveCategory.special,
    power: 42,
    atkBuff: 0.15,
    effectTag: '+ATK',
    animStyle: MoveAnimStyle.gpuMatrixWave,
    atkStageDelta: 1,
  ),
];

const MultiverseMove _kPrimeFerrisUltimate = MultiverseMove(
  name: 'FEARLESS MONOMORPH',
  type: MultiverseSpecialtyType.rustCore,
  category: MoveCategory.special,
  power: 60,
  atkBuff: 0.22,
  effectTag: 'SPECIAL',
  animStyle: MoveAnimStyle.rustClawSlash,
);

const List<MultiverseMove> _kMechaFerrisMoves = <MultiverseMove>[
  MultiverseMove(
    name: 'FLASH-ATTN V2',
    type: MultiverseSpecialtyType.quantumSimd,
    category: MoveCategory.physical,
    power: 32,
    effectTag: 'STAB',
    animStyle: MoveAnimStyle.gpuMatrixWave,
    statusEffect: PocketStatusCondition.lockup,
    statusChance: 0.25,
  ),
  MultiverseMove(
    name: 'DART SURGE',
    type: MultiverseSpecialtyType.astralMacro,
    category: MoveCategory.support,
    power: 18,
    healPercent: 20,
    atkBuff: 0.28,
    effectTag: '+10% ATK',
    animStyle: MoveAnimStyle.dartFeatherStorm,
  ),
  MultiverseMove(
    name: 'THERMAL MATRIX BEAM',
    type: MultiverseSpecialtyType.volcanicForge,
    category: MoveCategory.special,
    power: 44,
    effectTag: 'THERMAL',
    animStyle: MoveAnimStyle.gpuMatrixWave,
    statusEffect: PocketStatusCondition.thermal,
    statusChance: 0.30,
  ),
];

const MultiverseMove _kMechaFerrisUltimate = MultiverseMove(
  name: 'FP4 BLACKWELL BARRAGE',
  type: MultiverseSpecialtyType.quantumSimd,
  category: MoveCategory.special,
  power: 62,
  effectTag: 'SPECIAL',
  animStyle: MoveAnimStyle.gpuMatrixWave,
);

const List<MultiverseMove> _kUnsafeFerrisMoves = <MultiverseMove>[
  MultiverseMove(
    name: 'TRANSMUTE BITE',
    type: MultiverseSpecialtyType.unsafeAbyss,
    category: MoveCategory.physical,
    power: 34,
    effectTag: 'PIERCE',
    animStyle: MoveAnimStyle.voidOrbitalStrike,
  ),
  MultiverseMove(
    name: 'VOID SIPHON',
    type: MultiverseSpecialtyType.unsafeAbyss,
    category: MoveCategory.support,
    power: 22,
    healPercent: 30,
    effectTag: 'DRAIN',
    animStyle: MoveAnimStyle.healPulse,
  ),
  MultiverseMove(
    name: 'ABYSSAL UNWIND',
    type: MultiverseSpecialtyType.cryoZeroCost,
    category: MoveCategory.special,
    power: 46,
    effectTag: 'CHILL',
    animStyle: MoveAnimStyle.voidOrbitalStrike,
    statusEffect: PocketStatusCondition.frozen,
    statusChance: 0.25,
  ),
];

const MultiverseMove _kUnsafeFerrisUltimate = MultiverseMove(
  name: 'UB SINGULARITY COLLAPSE',
  type: MultiverseSpecialtyType.unsafeAbyss,
  category: MoveCategory.special,
  power: 65,
  effectTag: 'SPECIAL',
  animStyle: MoveAnimStyle.voidOrbitalStrike,
);

const List<MultiverseMove> _kChronoFerrisMoves = <MultiverseMove>[
  MultiverseMove(
    name: 'EPOCH SNAP',
    type: MultiverseSpecialtyType.chronoBorrow,
    category: MoveCategory.physical,
    power: 30,
    effectTag: 'FIRST',
    animStyle: MoveAnimStyle.rustClawSlash,
  ),
  MultiverseMove(
    name: 'REWIND MEND',
    type: MultiverseSpecialtyType.chronoBorrow,
    category: MoveCategory.support,
    power: 15,
    healPercent: 30,
    effectTag: 'REWIND',
    animStyle: MoveAnimStyle.healPulse,
  ),
  MultiverseMove(
    name: 'STATIC FREEZE',
    type: MultiverseSpecialtyType.cryoZeroCost,
    category: MoveCategory.special,
    power: 42,
    atkBuff: 0.20,
    effectTag: 'HASTE',
    animStyle: MoveAnimStyle.cryoGlacierSpike,
    statusEffect: PocketStatusCondition.frozen,
    statusChance: 0.25,
  ),
];

const MultiverseMove _kChronoFerrisUltimate = MultiverseMove(
  name: 'TEMPORAL BORROW STORM',
  type: MultiverseSpecialtyType.chronoBorrow,
  category: MoveCategory.special,
  power: 58,
  healPercent: 20,
  effectTag: 'SPECIAL',
  animStyle: MoveAnimStyle.llamaWoolBeam,
);

const List<MultiverseMove> _kMagmaFerrisMoves = <MultiverseMove>[
  MultiverseMove(
    name: 'ANVIL CRUSH',
    type: MultiverseSpecialtyType.volcanicForge,
    category: MoveCategory.physical,
    power: 35,
    effectTag: 'BURN',
    animStyle: MoveAnimStyle.rustClawSlash,
    statusEffect: PocketStatusCondition.thermal,
    statusChance: 0.35,
  ),
  MultiverseMove(
    name: 'FORGE TEMPER',
    type: MultiverseSpecialtyType.volcanicForge,
    category: MoveCategory.support,
    power: 18,
    healPercent: 24,
    atkBuff: 0.18,
    effectTag: '+24% HP',
    animStyle: MoveAnimStyle.healPulse,
  ),
  MultiverseMove(
    name: 'VULKAN ERUPT',
    type: MultiverseSpecialtyType.rustCore,
    category: MoveCategory.special,
    power: 46,
    effectTag: 'MELT',
    animStyle: MoveAnimStyle.rustClawSlash,
    statusEffect: PocketStatusCondition.thermal,
    statusChance: 0.30,
  ),
];

const MultiverseMove _kMagmaFerrisUltimate = MultiverseMove(
  name: 'SPIR-V TECTONIC SLAM',
  type: MultiverseSpecialtyType.volcanicForge,
  category: MoveCategory.special,
  power: 64,
  effectTag: 'SPECIAL',
  animStyle: MoveAnimStyle.rustClawSlash,
);

const List<MultiverseMove> _kCryoFerrisMoves = <MultiverseMove>[
  MultiverseMove(
    name: 'GLACIER CLAW',
    type: MultiverseSpecialtyType.cryoZeroCost,
    category: MoveCategory.physical,
    power: 31,
    effectTag: 'CHILL',
    animStyle: MoveAnimStyle.cryoGlacierSpike,
    statusEffect: PocketStatusCondition.frozen,
    statusChance: 0.30,
  ),
  MultiverseMove(
    name: 'ICEBERG SHELL',
    type: MultiverseSpecialtyType.cryoZeroCost,
    category: MoveCategory.support,
    power: 14,
    healPercent: 32,
    effectTag: '+32% HP',
    animStyle: MoveAnimStyle.healPulse,
  ),
  MultiverseMove(
    name: 'ZERO KELVIN',
    type: MultiverseSpecialtyType.astralMacro,
    category: MoveCategory.special,
    power: 44,
    effectTag: 'FREEZE',
    animStyle: MoveAnimStyle.cryoGlacierSpike,
    statusEffect: PocketStatusCondition.frozen,
    statusChance: 0.35,
  ),
];

const MultiverseMove _kCryoFerrisUltimate = MultiverseMove(
  name: 'QUBIT DECOHERENCE BLIZZARD',
  type: MultiverseSpecialtyType.cryoZeroCost,
  category: MoveCategory.special,
  power: 60,
  effectTag: 'SPECIAL',
  animStyle: MoveAnimStyle.cryoGlacierSpike,
);

const List<MultiverseMove> _kShogunFerrisMoves = <MultiverseMove>[
  MultiverseMove(
    name: 'KATANA PINCER',
    type: MultiverseSpecialtyType.bushidoBlade,
    category: MoveCategory.physical,
    power: 36,
    effectTag: 'SLASH',
    animStyle: MoveAnimStyle.rustClawSlash,
  ),
  MultiverseMove(
    name: 'BUSHIDO FOCUS',
    type: MultiverseSpecialtyType.bushidoBlade,
    category: MoveCategory.support,
    power: 18,
    healPercent: 18,
    atkBuff: 0.32,
    effectTag: '+11% ATK',
    animStyle: MoveAnimStyle.healPulse,
  ),
  MultiverseMove(
    name: 'SHOGUN JUDGEMENT',
    type: MultiverseSpecialtyType.volcanicForge,
    category: MoveCategory.special,
    power: 47,
    effectTag: 'CRIT',
    animStyle: MoveAnimStyle.rustClawSlash,
  ),
];

const MultiverseMove _kShogunFerrisUltimate = MultiverseMove(
  name: 'THOUSAND-CRATE IAIJUTSU',
  type: MultiverseSpecialtyType.bushidoBlade,
  category: MoveCategory.special,
  power: 64,
  atkBuff: 0.20,
  effectTag: 'SPECIAL',
  animStyle: MoveAnimStyle.rustClawSlash,
);

const List<MultiverseMove> _kAstralFerrisMoves = <MultiverseMove>[
  MultiverseMove(
    name: 'QUASAR PULSE',
    type: MultiverseSpecialtyType.astralMacro,
    category: MoveCategory.physical,
    power: 32,
    effectTag: 'STAR',
    animStyle: MoveAnimStyle.voidOrbitalStrike,
  ),
  MultiverseMove(
    name: 'NEBULA NECTAR',
    type: MultiverseSpecialtyType.astralMacro,
    category: MoveCategory.support,
    power: 16,
    healPercent: 35,
    effectTag: '+35% HP',
    animStyle: MoveAnimStyle.healPulse,
  ),
  MultiverseMove(
    name: 'SINGULARITY',
    type: MultiverseSpecialtyType.unsafeAbyss,
    category: MoveCategory.special,
    power: 45,
    effectTag: 'COSMIC',
    animStyle: MoveAnimStyle.voidOrbitalStrike,
  ),
];

const MultiverseMove _kAstralFerrisUltimate = MultiverseMove(
  name: 'SUPERNOVA TOKENSTREAM',
  type: MultiverseSpecialtyType.astralMacro,
  category: MoveCategory.special,
  power: 62,
  effectTag: 'SPECIAL',
  animStyle: MoveAnimStyle.voidOrbitalStrike,
);

const List<MultiverseMove> _kTensorLlamaMoves = <MultiverseMove>[
  MultiverseMove(
    name: 'GGUF SPIT BARRAGE',
    type: MultiverseSpecialtyType.chronoBorrow,
    category: MoveCategory.physical,
    power: 34,
    effectTag: 'Q4_K_M',
    animStyle: MoveAnimStyle.llamaWoolBeam,
  ),
  MultiverseMove(
    name: 'ALPACAN FLEECE NAP',
    type: MultiverseSpecialtyType.chronoBorrow,
    category: MoveCategory.support,
    power: 16,
    healPercent: 32,
    atkBuff: 0.15,
    effectTag: '+32% HP',
    animStyle: MoveAnimStyle.healPulse,
  ),
  MultiverseMove(
    name: 'ROPE 128K LASER',
    type: MultiverseSpecialtyType.astralMacro,
    category: MoveCategory.special,
    power: 47,
    effectTag: 'CONTEXT',
    animStyle: MoveAnimStyle.llamaWoolBeam,
  ),
];

const MultiverseMove _kTensorLlamaUltimate = MultiverseMove(
  name: 'SOVEREIGN 405B STAMPEDE',
  type: MultiverseSpecialtyType.chronoBorrow,
  category: MoveCategory.special,
  power: 66,
  atkBuff: 0.25,
  effectTag: 'SPECIAL',
  animStyle: MoveAnimStyle.llamaWoolBeam,
);

const List<MultiverseMove> _kDartRaptorMoves = <MultiverseMove>[
  MultiverseMove(
    name: 'ORIGAMI DART VOLLEY',
    type: MultiverseSpecialtyType.astralMacro,
    category: MoveCategory.physical,
    power: 33,
    effectTag: 'FIRST',
    animStyle: MoveAnimStyle.dartFeatherStorm,
  ),
  MultiverseMove(
    name: 'SUB-SECOND RELOAD',
    type: MultiverseSpecialtyType.astralMacro,
    category: MoveCategory.support,
    power: 18,
    healPercent: 28,
    atkBuff: 0.20,
    effectTag: '+28% HP',
    animStyle: MoveAnimStyle.healPulse,
  ),
  MultiverseMove(
    name: 'IMPELLER SKY-DIVE',
    type: MultiverseSpecialtyType.bushidoBlade,
    category: MoveCategory.special,
    power: 46,
    effectTag: 'AERO',
    animStyle: MoveAnimStyle.dartFeatherStorm,
  ),
];

const MultiverseMove _kDartRaptorUltimate = MultiverseMove(
  name: 'SEALED WIDGET TEMPEST',
  type: MultiverseSpecialtyType.astralMacro,
  category: MoveCategory.special,
  power: 61,
  effectTag: 'SPECIAL',
  animStyle: MoveAnimStyle.dartFeatherStorm,
);

const List<MultiverseMove> _kKernelPenguinMoves = <MultiverseMove>[
  MultiverseMove(
    name: 'EBPF TRIDENT JAB',
    type: MultiverseSpecialtyType.cryoZeroCost,
    category: MoveCategory.physical,
    power: 33,
    effectTag: 'RING-0',
    animStyle: MoveAnimStyle.cryoGlacierSpike,
    setsTracepoint: true,
  ),
  MultiverseMove(
    name: 'KERNEL PANIC GUARD',
    type: MultiverseSpecialtyType.cryoZeroCost,
    category: MoveCategory.support,
    power: 0,
    healPercent: 34,
    effectTag: 'PARRY',
    animStyle: MoveAnimStyle.healPulse,
    isMutexGuard: true,
  ),
  MultiverseMove(
    name: 'GLACIAL AVALANCHE',
    type: MultiverseSpecialtyType.rustCore,
    category: MoveCategory.special,
    power: 45,
    effectTag: 'ZERO-COPY',
    animStyle: MoveAnimStyle.cryoGlacierSpike,
  ),
];

const MultiverseMove _kKernelPenguinUltimate = MultiverseMove(
  name: 'CHMOD 777 GLACIAL WRATH',
  type: MultiverseSpecialtyType.cryoZeroCost,
  category: MoveCategory.special,
  power: 61,
  effectTag: 'SPECIAL',
  animStyle: MoveAnimStyle.cryoGlacierSpike,
);

const List<MultiverseMove> _kChannelGopherMoves = <MultiverseMove>[
  MultiverseMove(
    name: 'PIPE CANNON',
    type: MultiverseSpecialtyType.quantumSimd,
    category: MoveCategory.physical,
    power: 32,
    effectTag: 'MPSC',
    animStyle: MoveAnimStyle.gpuMatrixWave,
    statusEffect: PocketStatusCondition.lockup,
    statusChance: 0.30,
  ),
  MultiverseMove(
    name: 'WORK-STEAL BURROW',
    type: MultiverseSpecialtyType.quantumSimd,
    category: MoveCategory.support,
    power: 17,
    healPercent: 25,
    atkBuff: 0.22,
    effectTag: '+25% HP',
    animStyle: MoveAnimStyle.healPulse,
  ),
  MultiverseMove(
    name: 'HYPER DRILL SLAM',
    type: MultiverseSpecialtyType.volcanicForge,
    category: MoveCategory.special,
    power: 46,
    effectTag: 'ASYNC',
    animStyle: MoveAnimStyle.rustClawSlash,
    statusEffect: PocketStatusCondition.lockup,
    statusChance: 0.25,
  ),
];

const MultiverseMove _kChannelGopherUltimate = MultiverseMove(
  name: 'GREEN-THREAD GIGA-DRILL',
  type: MultiverseSpecialtyType.quantumSimd,
  category: MoveCategory.special,
  power: 62,
  effectTag: 'SPECIAL',
  animStyle: MoveAnimStyle.gpuMatrixWave,
);
