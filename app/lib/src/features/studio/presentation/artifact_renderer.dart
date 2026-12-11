import 'package:flutter/material.dart';

import '../models/artifact.dart';
import 'code_snippet_view.dart';
import 'datasheet_view.dart';
import 'document_reader_view.dart';
import 'interactive_web_app_view.dart';
import 'study_deck_view.dart';
import 'visual_diagram_view.dart';

/// Dispatcher widget rendering the appropriate rich artifact UI based on ArtifactKind.
class ArtifactRenderer extends StatelessWidget {
  final ArtifactRecord artifact;
  final bool isDiffMode;
  final int baselineVersion;
  final bool embeddedInStudio;

  const ArtifactRenderer({
    super.key,
    required this.artifact,
    this.isDiffMode = false,
    this.baselineVersion = 1,
    this.embeddedInStudio = false,
  });

  @override
  Widget build(BuildContext context) {
    switch (artifact.kind) {
      case ArtifactKind.document:
        return DocumentReaderView(
          artifact: artifact,
          compareDiff: isDiffMode,
          compareOldVersion: baselineVersion,
        );
      case ArtifactKind.dataSheet:
        return DataSheetView(artifact: artifact);
      case ArtifactKind.visualDiagram:
        return VisualDiagramView(
          artifact: artifact,
          embeddedInStudio: embeddedInStudio,
        );
      case ArtifactKind.studyDeck:
        return StudyDeckView(artifact: artifact);
      case ArtifactKind.interactiveWebApp:
        return InteractiveWebAppView(artifact: artifact);
      case ArtifactKind.codeSnippet:
        return CodeSnippetView(
          artifact: artifact,
          isDiffMode: isDiffMode,
          baselineVersion: baselineVersion,
        );
    }
  }
}
