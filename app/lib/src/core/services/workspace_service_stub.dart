import 'workspace_service.dart';

/// Targets with neither `dart:io` nor a browser runtime have no filesystem access.
WorkspaceService createLocalWorkspaceService() =>
    const UnavailableWorkspaceService(
      WorkspaceUnavailableReason.platformStubOnly,
    );
