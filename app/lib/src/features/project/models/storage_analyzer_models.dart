import 'package:flutter/material.dart';

import '../../../rust/api/storage.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Centralized constants for the Storage & Space Analyzer Workbench.
abstract final class StorageAnalyzerConstants {
  static const String workbenchTitle = 'Storage & Space Analyzer';
  static const String searchHint =
      'Filter files, version history, conversations, media, caches, or models…';
  static const String searchHintCompact = 'Filter items…';
  static const String smartCleanLabel = 'Smart Clean (>30d & Orphans)';
  static const String smartCleanCompactLabel = 'Smart Clean';
  static const String compressTrajectoriesLabel = 'Compress Conversations';
  static const String compressTrajectoriesCompactLabel = 'Compress Chats';
  static const String gcJjReposLabel = 'Clean Version History';
  static const String gcJjReposCompactLabel = 'Clean History';
  static const String purgeOrphansLabel = 'Purge Orphaned Media';
  static const String deleteSelectedLabel = 'Delete Selected';
  static const int bytesPerMebibyte = 1024 * 1024;
  static const int defaultOldAgeDays = 30;
}

/// Strongly-typed enhanced enum for storage resource categories.
enum StorageAnalyzerCategory {
  all(
    id: 'all',
    label: 'All Storage',
    shortLabel: 'All',
    icon: Icons.pie_chart_outline_rounded,
    svgGlyph: OnboardingSvgGlyph.compass,
    accentColor: Color(0xFF6366F1),
  ),
  workspaceFile(
    id: 'workspace_file',
    label: 'Workspace Files',
    shortLabel: 'Files',
    icon: Icons.folder_copy_outlined,
    svgGlyph: OnboardingSvgGlyph.localFolder,
    accentColor: Color(0xFF3B82F6),
  ),
  jjRepository(
    id: 'jj_repository',
    label: 'Version History',
    shortLabel: 'Version History',
    icon: Icons.account_tree_rounded,
    svgGlyph: OnboardingSvgGlyph.moeRouter,
    accentColor: Color(0xFF06B6D4),
  ),
  trajectory(
    id: 'trajectory',
    label: 'Conversations',
    shortLabel: 'Conversations',
    icon: Icons.timeline_rounded,
    svgGlyph: OnboardingSvgGlyph.reasoningSpark,
    accentColor: Color(0xFF10B981),
  ),
  mediaAttachment(
    id: 'media_attachment',
    label: 'Media & Attachments',
    shortLabel: 'Media',
    icon: Icons.image_outlined,
    svgGlyph: OnboardingSvgGlyph.visionEye,
    accentColor: Color(0xFFF59E0B),
  ),
  database(
    id: 'database',
    label: 'Search & Prefix Caches',
    shortLabel: 'Caches',
    icon: Icons.storage_rounded,
    svgGlyph: OnboardingSvgGlyph.remoteServer,
    accentColor: Color(0xFF8B5CF6),
  ),
  modelCache(
    id: 'model_cache',
    label: 'Model Cache',
    shortLabel: 'Model Cache',
    icon: Icons.memory_rounded,
    svgGlyph: OnboardingSvgGlyph.modelsCube,
    accentColor: Color(0xFFEC4899),
  );

  final String id;
  final String label;
  final String shortLabel;
  final IconData icon;
  final OnboardingSvgGlyph svgGlyph;
  final Color accentColor;

  const StorageAnalyzerCategory({
    required this.id,
    required this.label,
    required this.shortLabel,
    required this.icon,
    required this.svgGlyph,
    required this.accentColor,
  });

  static StorageAnalyzerCategory fromFfiCategory(FfiStorageCategory category) {
    return switch (category) {
      FfiStorageCategory.models => StorageAnalyzerCategory.modelCache,
      FfiStorageCategory.prefixCaches => StorageAnalyzerCategory.database,
      FfiStorageCategory.conversations => StorageAnalyzerCategory.trajectory,
      FfiStorageCategory.jujutsuHistory => StorageAnalyzerCategory.jjRepository,
      FfiStorageCategory.workspaceFiles =>
        StorageAnalyzerCategory.workspaceFile,
      FfiStorageCategory.orphanedBlobs =>
        StorageAnalyzerCategory.mediaAttachment,
    };
  }
}

/// Strongly-typed enhanced enum for quick age & size filters.
enum StorageAnalyzerQuickFilter {
  all(label: 'All Items', minAgeDays: 0, minSizeBytes: 0, onlyOrphaned: false),
  largerThan1Mb(
    label: '> 1 MB',
    minAgeDays: 0,
    minSizeBytes: 1024 * 1024,
    onlyOrphaned: false,
  ),
  largerThan10Mb(
    label: '> 10 MB',
    minAgeDays: 0,
    minSizeBytes: 10 * 1024 * 1024,
    onlyOrphaned: false,
  ),
  olderThan7Days(
    label: 'Older than 7d',
    minAgeDays: 7,
    minSizeBytes: 0,
    onlyOrphaned: false,
  ),
  olderThan30Days(
    label: 'Older than 30d',
    minAgeDays: 30,
    minSizeBytes: 0,
    onlyOrphaned: false,
  ),
  orphanedOrReclaimable(
    label: 'Reclaimable / Orphans',
    minAgeDays: 0,
    minSizeBytes: 0,
    onlyOrphaned: true,
  );

  final String label;
  final int minAgeDays;
  final int minSizeBytes;
  final bool onlyOrphaned;

  const StorageAnalyzerQuickFilter({
    required this.label,
    required this.minAgeDays,
    required this.minSizeBytes,
    required this.onlyOrphaned,
  });

  /// Concise label for narrow phone viewports.
  String get compactLabel => switch (this) {
        StorageAnalyzerQuickFilter.all => 'All',
        StorageAnalyzerQuickFilter.largerThan1Mb => '> 1 MB',
        StorageAnalyzerQuickFilter.largerThan10Mb => '> 10 MB',
        StorageAnalyzerQuickFilter.olderThan7Days => '> 7d',
        StorageAnalyzerQuickFilter.olderThan30Days => '> 30d',
        StorageAnalyzerQuickFilter.orphanedOrReclaimable => 'Orphans',
      };
}

/// Strongly-typed enhanced enum for sorting storage entries.
enum StorageAnalyzerSortField {
  sizeDesc(label: 'Largest First', icon: Icons.sort_rounded),
  reclaimableDesc(
      label: 'Most Reclaimable', icon: Icons.cleaning_services_outlined),
  oldestFirst(label: 'Oldest First', icon: Icons.history_rounded),
  newestFirst(label: 'Newest First', icon: Icons.schedule_rounded),
  nameAsc(label: 'Name (A-Z)', icon: Icons.sort_by_alpha_rounded);

  final String label;
  final IconData icon;

  const StorageAnalyzerSortField({
    required this.label,
    required this.icon,
  });
}

/// Immutable item model representing a space-consuming entry surfaced by the analyzer.
class StorageSpaceItem {
  final String id;
  final StorageAnalyzerCategory category;
  final String title;
  final String subtitle;
  final int sizeBytes;
  final int reclaimableBytes;
  final int ageDays;
  final bool isOrphaned;
  final bool canCompress;
  final bool canDelete;
  final String? workspaceFilePath;
  final String? modelId;

  const StorageSpaceItem({
    required this.id,
    required this.category,
    required this.title,
    required this.subtitle,
    required this.sizeBytes,
    required this.reclaimableBytes,
    required this.ageDays,
    this.isOrphaned = false,
    this.canCompress = false,
    this.canDelete = true,
    this.workspaceFilePath,
    this.modelId,
  });

  factory StorageSpaceItem.fromFfiDto(StorageItemEntryDto dto) {
    final bool isOrphan = dto.isOrphaned ||
        dto.category == FfiStorageCategory.orphanedBlobs ||
        dto.id.startsWith('orphan:');
    final String cleanTitle = dto.label
        .replaceAll(RegExp(r'-k\d+-preview$', caseSensitive: false), '')
        .replaceAll(RegExp(r'-preview$', caseSensitive: false), '');
    return StorageSpaceItem(
      id: dto.id,
      category: StorageAnalyzerCategory.fromFfiCategory(dto.category),
      title: cleanTitle,
      subtitle: '${dto.path} • ${dto.detail}',
      sizeBytes: dto.bytes,
      reclaimableBytes: dto.reclaimableBytes,
      ageDays: dto.ageDays,
      isOrphaned: isOrphan,
      canCompress: dto.compressible,
      canDelete: dto.reclaimable && !dto.compressible,
      workspaceFilePath:
          dto.category == FfiStorageCategory.workspaceFiles ? dto.path : null,
      modelId: dto.id.startsWith('model:') ? dto.id.substring(6) : null,
    );
  }
}
