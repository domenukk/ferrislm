import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, layout metrics, and display strings
/// for [FilesAndScriptsScreen], [FilesWorkspaceSubTab], and project workspace sub-views.
@immutable
abstract final class FilesAndScriptsConstants {
  // Widget Keys
  static const String screenKey = 'files_and_scripts_screen';
  static const String openTasksButtonKey = 'files_open_tasks_button';
  static const String backToFilesButtonKey = 'files_back_to_files_button';
  static const String backToChangesButtonKey = 'files_back_to_changes_button';
  static const String artifactsGalleryAppBarKey =
      'files_artifacts_gallery_app_bar';
  static const String diffsAppBarKey = 'files_diffs_app_bar';
  static const String diffDetailContainerKey = 'files_diff_detail_container';

  // Titles & Labels
  static const String artifactsGalleryTitle = 'Project Artifacts Gallery';

  // Layout Metrics
  static const double appBarHeight = 44.0;
  static const double backIconSize = 18.0;
  static const double actionIconSize = 18.0;
  static const double buttonIconSize = 16.0;
  static const double dividerHeight = 1.0;
}
