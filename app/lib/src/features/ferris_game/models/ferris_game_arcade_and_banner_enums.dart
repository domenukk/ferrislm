import 'package:flutter/material.dart';

/// One-tap strategic factory layout blueprints for the 6x4 Reef Foundry.
enum FoundryBlueprintPreset {
  starterPipeline(
    wireName: 'starter_pipeline',
    title: 'Shallow Tide Stream',
    subtitle: 'Pearl Clam => Sun Coral => Ocean Stream => Ferris Cove',
    icon: Icons.waves_rounded,
  ),
  quantizerLoop(
    wireName: 'quantizer_loop',
    title: 'Twin Coral Lagoon',
    subtitle: '2 Pearl Clams + Tide Fork + Dual Sun Corals',
    icon: Icons.water_rounded,
  ),
  moeTurretFortress(
    wireName: 'moe_turret_fortress',
    title: 'Deep Lagoon Sanctuary',
    subtitle: '3 Pearl Clams + 2 Sun Corals + Sea Anemone + Geyser Vent',
    icon: Icons.anchor_rounded,
  );

  final String wireName;
  final String title;
  final String subtitle;
  final IconData icon;

  const FoundryBlueprintPreset({
    required this.wireName,
    required this.title,
    required this.subtitle,
    required this.icon,
  });
}

/// Falling item variants in the Tide Dash & Parry arcade game.
enum FallingOrbKind {
  attentionOrb(
    wireName: 'attention_orb',
    label: 'Sea Pearl',
    tokenReward: 12,
    xpReward: 10,
    happinessDelta: 0.04,
    color: Color(0xFFD97757),
    isHazard: false,
  ),
  goldenTensor(
    wireName: 'golden_tensor',
    label: 'Amber Nautilus',
    tokenReward: 28,
    xpReward: 22,
    happinessDelta: 0.09,
    color: Color(0xFFD49B54),
    isHazard: false,
  ),
  moeStar(
    wireName: 'moe_star',
    label: 'Sunlit Sea Star',
    tokenReward: 45,
    xpReward: 35,
    happinessDelta: 0.15,
    color: Color(0xFFE58E6B),
    isHazard: false,
  ),
  magnetWhirlpool(
    wireName: 'magnet_whirlpool',
    label: 'Tide Whirlpool',
    tokenReward: 20,
    xpReward: 15,
    happinessDelta: 0.06,
    color: Color(0xFF38B2AC),
    isHazard: false,
  ),
  tidalSlowMo(
    wireName: 'tidal_slow_mo',
    label: 'Frosted Tide',
    tokenReward: 25,
    xpReward: 20,
    happinessDelta: 0.08,
    color: Color(0xFF60A5FA),
    isHazard: false,
  ),
  bubbleAegis(
    wireName: 'bubble_aegis',
    label: 'Bubble Aegis',
    tokenReward: 30,
    xpReward: 25,
    happinessDelta: 0.10,
    color: Color(0xFF38BDF8),
    isHazard: false,
  ),
  segfaultBomb(
    wireName: 'segfault_bomb',
    label: 'Spiky Sea Urchin',
    tokenReward: -10,
    xpReward: 0,
    happinessDelta: -0.10,
    color: Color(0xFFC25953),
    isHazard: true,
  );

  final String wireName;
  final String label;
  final int tokenReward;
  final int xpReward;
  final double happinessDelta;
  final Color color;
  final bool isHazard;

  const FallingOrbKind({
    required this.wireName,
    required this.label,
    required this.tokenReward,
    required this.xpReward,
    required this.happinessDelta,
    required this.color,
    required this.isHazard,
  });

  bool get isPowerUp =>
      this == FallingOrbKind.magnetWhirlpool ||
      this == FallingOrbKind.tidalSlowMo ||
      this == FallingOrbKind.bubbleAegis ||
      this == FallingOrbKind.moeStar;
}

/// Sealed class hierarchy representing the top inference notification banner
/// displayed inside the full-screen Ferris game while waiting for LLM results.
sealed class FerrisOverlayBannerState {
  const FerrisOverlayBannerState();
}

/// No active background inference or pending completion notification.
final class NoInferenceBanner extends FerrisOverlayBannerState {
  const NoInferenceBanner();
}

/// Inference is currently streaming tokens in the background while the user plays.
final class InferenceStreamingBanner extends FerrisOverlayBannerState {
  final String agentName;
  final int tokenCount;
  final String previewSnippet;

  const InferenceStreamingBanner({
    this.agentName = 'Ferris Agent',
    required this.tokenCount,
    required this.previewSnippet,
  });
}

/// Inference finished while the user was playing! Displays a prominent top banner.
final class InferenceCompletedBanner extends FerrisOverlayBannerState {
  final String agentName;
  final String previewSnippet;
  final int totalTokens;

  const InferenceCompletedBanner({
    this.agentName = 'Ferris Agent',
    required this.previewSnippet,
    required this.totalTokens,
  });
}

/// A tool approval or clarifying question requires user attention in chat.
final class InferenceAttentionBanner extends FerrisOverlayBannerState {
  final String agentName;
  final String title;
  final String subtitle;
  final bool isQuestion;

  const InferenceAttentionBanner({
    this.agentName = 'Ferris Agent',
    required this.title,
    required this.subtitle,
    this.isQuestion = false,
  });
}
