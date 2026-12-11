import 'package:flutter/material.dart';

/// Strongly-typed enhanced enum representing secret easter-egg animations
/// triggered by user interactions (taps, double-taps, or secret composer words).
enum FerrisSecretMode {
  /// Standard behavior for the active mood.
  none(wireName: 'none', durationSeconds: 0.0),

  /// Blazing Supernova Orb Glow: the apex 3D crystal & AI chain orb ignite
  /// with concentric plasma shockwaves, lightning arcs to Ferris's claws,
  /// and starry '✦ ✦' eyes.
  supernovaOrb(wireName: 'supernova_orb', durationSeconds: 4.5),

  /// Slinky Wave Cascade: Ferris tilts its claws like a ramp to roll the
  /// glowing AI orb down the catenary chain and flicks it into a high arc.
  slinkyCascade(wireName: 'slinky_cascade', durationSeconds: 4.0),

  /// Crab Rave Party: Ferris scuttles side-to-side, snapping both pincers
  /// to the beat while the AI chain forms an equalizer wave.
  crabRave(wireName: 'crab_rave', durationSeconds: 4.5);

  final String wireName;
  final double durationSeconds;

  const FerrisSecretMode({
    required this.wireName,
    required this.durationSeconds,
  });

  /// Whether this secret mode exhibits supernova orb cosmic radiance.
  bool get hasSupernovaGlow => this == FerrisSecretMode.supernovaOrb;
}

/// Strongly-typed enhanced enum representing the interactive emotional and
/// behavioral states of the FerrisLM mascot.
enum FerrisMood {
  /// Default idle state: Ferris gently breathes, blinks with open eyes, and
  /// rests the glowing token orb calmly at the apex once answers are done.
  idle(
    wireName: 'idle',
    displayName: 'Idle',
    clawWaveFrequency: 1.0,
    haloWaveSpeed: 0.0,
    bounceAmplitude: 6.0,
    hasHappyEyes: false,
    playsWithChain: false,
    isCelebratory: false,
    accentColor: Color(0xFF00D2FF),
  ),

  /// Triggered at meaningful moments while typing (e.g. punctuation or thought
  /// milestones): Ferris gets happy with joyful curved '^ ^' eyes, rosy blushes,
  /// and smooth claw tippy-taps that send standing waves through the AI chain.
  typing(
    wireName: 'typing',
    displayName: 'Typing',
    clawWaveFrequency: 3.0,
    haloWaveSpeed: 2.0,
    bounceAmplitude: 8.5,
    hasHappyEyes: true,
    playsWithChain: true,
    isCelebratory: false,
    accentColor: Color(0xFFFF6A26),
  ),

  /// Triggered during deep thinking / reasoning trace generation.
  thinking(
    wireName: 'thinking',
    displayName: 'Thinking',
    clawWaveFrequency: 2.0,
    haloWaveSpeed: 3.0,
    bounceAmplitude: 8.0,
    hasHappyEyes: false,
    playsWithChain: true,
    isCelebratory: false,
    accentColor: Color(0xFFA855F7),
  ),

  /// Triggered while response tokens are actively streaming in: Ferris keeps its
  /// glossy eyes wide open following the moving blue token orb along the chain.
  streaming(
    wireName: 'streaming',
    displayName: 'Streaming',
    clawWaveFrequency: 1.6,
    haloWaveSpeed: 1.5,
    bounceAmplitude: 5.0,
    hasHappyEyes: false,
    playsWithChain: true,
    isCelebratory: false,
    accentColor: Color(0xFF38BDF8),
  ),

  /// Triggered when a response arrives or completes: the blue orb comes to a
  /// stop while Ferris smiles warmly and opens its sparkly eyes.
  responseArrived(
    wireName: 'response_arrived',
    displayName: 'Happy',
    clawWaveFrequency: 2.5,
    haloWaveSpeed: 0.0,
    bounceAmplitude: 14.0,
    hasHappyEyes: true,
    playsWithChain: false,
    isCelebratory: true,
    accentColor: Color(0xFF10B981),
  ),

  /// Triggered when a tool call awaits user permission approval.
  toolApproval(
    wireName: 'tool_approval',
    displayName: 'Curious',
    clawWaveFrequency: 1.0,
    haloWaveSpeed: 1.0,
    bounceAmplitude: 4.0,
    hasHappyEyes: false,
    playsWithChain: true,
    isCelebratory: false,
    accentColor: Color(0xFFF59E0B),
  ),

  /// Secret Supernova Orb Mode: Ferris channels full cosmic attention with glowing eyes and supernova resonance.
  secretOrb(
    wireName: 'secret_orb',
    displayName: 'Supernova',
    clawWaveFrequency: 6.0,
    haloWaveSpeed: 4.0,
    bounceAmplitude: 16.0,
    hasHappyEyes: true,
    playsWithChain: true,
    isCelebratory: true,
    accentColor: Color(0xFFFF9E0B),
  );

  final String wireName;
  final String displayName;
  final double clawWaveFrequency;
  final double haloWaveSpeed;
  final double bounceAmplitude;
  final bool hasHappyEyes;
  final bool playsWithChain;
  final bool isCelebratory;
  final Color accentColor;

  const FerrisMood({
    required this.wireName,
    required this.displayName,
    required this.clawWaveFrequency,
    required this.haloWaveSpeed,
    required this.bounceAmplitude,
    required this.hasHappyEyes,
    required this.playsWithChain,
    required this.isCelebratory,
    required this.accentColor,
  });
}
