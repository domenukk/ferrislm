import '../services/script_runner_service.dart'
    show ScriptRunnerUnavailableReason;
import 'scheduled_script_wakeups.dart';

/// Web has no Rust scheduler, so no wake-ups can exist.
ScheduledScriptWakeups createPlatformScheduledScriptWakeups() =>
    const UnavailableScheduledScriptWakeups(
      ScriptRunnerUnavailableReason.webBuild,
    );
