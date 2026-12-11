import '../../features/composer/models/attachment_item.dart';
import 'file_picker_service.dart';

class _StubFilePickerService implements FilePickerService {
  @override
  Future<List<AttachmentItem>> pickFiles({String? accept}) async {
    if (FilePickerService.debugOverrideFiles != null) {
      return FilePickerService.debugOverrideFiles!;
    }
    return <AttachmentItem>[];
  }
}

FilePickerService createFilePickerService() => _StubFilePickerService();
