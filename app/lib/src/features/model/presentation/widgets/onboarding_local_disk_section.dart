import 'dart:async' show unawaited;

import 'package:file_picker/file_picker.dart'
    show FilePicker, FileType, PlatformFile;
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart'
    show MissingPluginException, PlatformException;

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';

/// Optional callback picking a local model file or directory path from host storage.
typedef OnboardingPickLocalPathCallback = Future<String?> Function();

/// Local Disk pathway controls inside `OnboardingWizardModal` (`L181.D`).
///
/// Renders a dedicated path [TextField] plus native file and directory picker
/// triggers (`.safetensors`, `.gguf`, or a checkpoint directory).
class OnboardingLocalDiskSection extends StatefulWidget {
  static const Key pathFieldKey = Key('onboarding_local_disk_path_field');
  static const Key browseFileButtonKey =
      Key('onboarding_local_disk_browse_file_button');
  static const Key browseFolderButtonKey =
      Key('onboarding_local_disk_browse_folder_button');
  static const Key pickerErrorKey = Key('onboarding_local_disk_picker_error');

  static const List<String> allowedWeightExtensions = <String>[
    'safetensors',
    'gguf',
  ];

  static final RegExp _windowsDrivePrefix = RegExp(r'^[a-zA-Z]:[\\/]');
  static final RegExp _windowsUncPrefix = RegExp(r'^\\\\[^\\/\s]+[\\/]');
  static final RegExp _androidSafPrefix =
      RegExp(r'^content://[^\s]+', caseSensitive: false);
  static final RegExp _fileUriPrefix =
      RegExp(r'^file://[^\s]+', caseSensitive: false);

  /// Returns `true` when [rawPath] is a syntactically valid local model path,
  /// Windows drive (`A:\`–`Z:\`), UNC share (`\\host\share`), `file://` URI,
  /// or Android SAF (`content://`) URI, excluding unsupported `.bin` files.
  static bool isValidLocalModelPath(String rawPath) {
    final String trimmed = rawPath.trim();
    if (trimmed.isEmpty || trimmed.contains('\u0000')) {
      return false;
    }
    final String lower = trimmed.toLowerCase();
    if (lower.endsWith('.bin')) {
      return false;
    }
    if (lower.endsWith('.gguf') && lower.contains('mmproj')) {
      return false;
    }
    return lower.endsWith('.gguf') ||
        lower.endsWith('.safetensors') ||
        lower.contains('/models') ||
        lower.contains(r'\models') ||
        trimmed.startsWith('/') ||
        _windowsDrivePrefix.hasMatch(trimmed) ||
        _windowsUncPrefix.hasMatch(trimmed) ||
        _fileUriPrefix.hasMatch(trimmed) ||
        _androidSafPrefix.hasMatch(trimmed);
  }

  const OnboardingLocalDiskSection({
    required this.controller,
    this.onPickFile,
    this.onPickFolder,
    this.validationError,
    super.key,
  });

  final TextEditingController controller;
  final OnboardingPickLocalPathCallback? onPickFile;
  final OnboardingPickLocalPathCallback? onPickFolder;
  final String? validationError;

  @override
  State<OnboardingLocalDiskSection> createState() =>
      _OnboardingLocalDiskSectionState();
}

class _OnboardingLocalDiskSectionState
    extends State<OnboardingLocalDiskSection> {
  static const String _hintText = '/path/to/model-dir or model.gguf';
  static const String _browseFileLabel = 'Choose file';
  static const String _browseFolderLabel = 'Choose folder';
  static const String _dialogTitleFile = 'Select local model checkpoint';
  static const String _dialogTitleFolder = 'Select local model folder';

  bool _isPicking = false;
  String? _pickerError;

  static Future<String?> _defaultPickModelFile() async {
    if (kIsWeb) return null;
    final PlatformFile? picked = await FilePicker.pickFile(
      dialogTitle: _dialogTitleFile,
      type: FileType.custom,
      allowedExtensions: OnboardingLocalDiskSection.allowedWeightExtensions,
    );
    final String? path = picked?.path?.trim();
    return (path != null && path.isNotEmpty) ? path : null;
  }

  static Future<String?> _defaultPickModelFolder() async {
    if (kIsWeb) return null;
    final Uri? pickedUri = await FilePicker.pickDirectory(
      dialogTitle: _dialogTitleFolder,
    );
    if (pickedUri == null) return null;
    final String path = pickedUri.scheme == 'file'
        ? pickedUri.toFilePath()
        : pickedUri.toString();
    final String trimmed = path.trim();
    return trimmed.isNotEmpty ? trimmed : null;
  }

  Future<void> _runPicker(OnboardingPickLocalPathCallback picker) async {
    if (_isPicking) return;
    setState(() {
      _isPicking = true;
      _pickerError = null;
    });
    try {
      final String? chosen = await picker();
      if (!mounted) return;
      if (chosen != null && chosen.trim().isNotEmpty) {
        widget.controller.text = chosen.trim();
      }
    } on MissingPluginException catch (err, stackTrace) {
      debugPrint(
        '[OnboardingLocalDiskSection] Native picker unavailable: $err\n$stackTrace',
      );
      if (mounted) {
        setState(() {
          _pickerError =
              'File dialog unavailable on this host; enter the path directly.';
        });
      }
    } on PlatformException catch (err, stackTrace) {
      debugPrint(
        '[OnboardingLocalDiskSection] Native picker error (${err.code}): $err\n$stackTrace',
      );
      if (mounted) {
        setState(() {
          _pickerError = err.message ?? 'Could not open file dialog.';
        });
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[OnboardingLocalDiskSection] Picker failed: $err\n$stackTrace',
      );
      if (mounted) {
        setState(() {
          _pickerError = err.toString();
        });
      }
    } finally {
      if (mounted) {
        setState(() {
          _isPicking = false;
        });
      } else {
        _isPicking = false;
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        TextField(
          key: OnboardingLocalDiskSection.pathFieldKey,
          controller: widget.controller,
          decoration: const InputDecoration(
            labelText: StringConstants.onboardingPathwayLocalDisk,
            hintText: _hintText,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingTiny,
          children: <Widget>[
            FilledButton.tonalIcon(
              key: OnboardingLocalDiskSection.browseFolderButtonKey,
              onPressed: _isPicking
                  ? null
                  : () => unawaited(
                        _runPicker(
                          widget.onPickFolder ?? _defaultPickModelFolder,
                        ),
                      ),
              icon: const Icon(
                Icons.folder_open_outlined,
                size: LayoutConstants.iconSizeSmall,
              ),
              label: const Text(_browseFolderLabel),
            ),
            TextButton.icon(
              key: OnboardingLocalDiskSection.browseFileButtonKey,
              onPressed: _isPicking
                  ? null
                  : () => unawaited(
                        _runPicker(
                          widget.onPickFile ?? _defaultPickModelFile,
                        ),
                      ),
              icon: const Icon(
                Icons.insert_drive_file_outlined,
                size: LayoutConstants.iconSizeSmall,
              ),
              label: const Text(_browseFileLabel),
            ),
          ],
        ),
        if ((widget.validationError ?? _pickerError) != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            (widget.validationError ?? _pickerError)!,
            key: OnboardingLocalDiskSection.pickerErrorKey,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.error,
              fontWeight: FontWeight.w600,
            ),
          ),
        ],
      ],
    );
  }
}
