#if canImport(ActivityKit)
import ActivityKit
#endif
import AVFoundation
import Flutter
#if canImport(FoundationModels)
import FoundationModels
#endif
import Speech
import UIKit
import UserNotifications
import Vision

/// Vision OCR, Shortcuts, Live Activities, FoundationModels, SFSpeechRecognizer STT, and
/// notification handlers for [`HostDeviceBridgePlugin`] (`L181.D`).
extension HostDeviceBridgePlugin {
  // MARK: - Media & OCR

  func handleMediaOcr(args: [String: Any], result: @escaping FlutterResult) {
    let pathOrUri = (args["path_or_uri"] as? String) ?? (args["image_source"] as? String) ?? ""
    guard !pathOrUri.isEmpty, let image = UIImage(contentsOfFile: pathOrUri)?.cgImage else {
      result(FlutterError(code: "OCR_UNAVAILABLE", message: "Unable to load image file for Vision VNRecognizeTextRequest", details: pathOrUri))
      return
    }
    let startTime = CFAbsoluteTimeGetCurrent()
    let request = VNRecognizeTextRequest { req, err in
      if let err = err {
        DispatchQueue.main.async {
          result(FlutterError(code: "OCR_FAILED", message: err.localizedDescription, details: pathOrUri))
        }
        return
      }
      var extractedText = ""
      var blocks: [[String: Any]] = []
      if let observations = req.results as? [VNRecognizedTextObservation] {
        for obs in observations {
          guard let candidate = obs.topCandidates(1).first else { continue }
          extractedText += candidate.string + "\n"
          blocks.append([
            "text": candidate.string,
            "confidence": Double(candidate.confidence),
            "bounding_box": [
              "x": Double(obs.boundingBox.origin.x),
              "y": Double(obs.boundingBox.origin.y),
              "width": Double(obs.boundingBox.size.width),
              "height": Double(obs.boundingBox.size.height),
            ],
          ])
        }
      }
      let elapsedMs = Int((CFAbsoluteTimeGetCurrent() - startTime) * 1000.0)
      DispatchQueue.main.async {
        result([
          "text": extractedText.trimmingCharacters(in: .whitespacesAndNewlines),
          "engine_name": "VNRecognizeTextRequest",
          "latency_ms": max(1, elapsedMs),
          "blocks": blocks,
        ])
      }
    }
    request.recognitionLevel = .accurate
    let handler = VNImageRequestHandler(cgImage: image, options: [:])
    DispatchQueue.global(qos: .userInitiated).async {
      do {
        try handler.perform([request])
      } catch {
        DispatchQueue.main.async {
          result(FlutterError(code: "OCR_FAILED", message: error.localizedDescription, details: pathOrUri))
        }
      }
    }
  }

  // MARK: - App Intent, Apple Shortcuts, Live Activities & Notifications

  func handleAppOpenIntent(args: [String: Any], result: @escaping FlutterResult) {
    guard let uriStr = args["uri"] as? String, let url = URL(string: uriStr) else {
      result(false)
      return
    }
    UIApplication.shared.open(url, options: [:]) { success in
      result(success)
    }
  }

  func handleIosShortcut(args: [String: Any], result: @escaping FlutterResult) {
    guard let name = args["name"] as? String, !name.isEmpty else {
      result(FlutterError(code: "invalid_argument", message: "Shortcut name required", details: nil))
      return
    }
    let passedId = (args["intent_id"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    let intentId: String
    if passedId.isEmpty {
      Self.intentSeq += 1
      intentId = String(format: "int_%04d", Self.intentSeq)
    } else {
      intentId = passedId
    }
    let encodedName = name.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? name
    var urlString = "shortcuts://x-callback-url/run-shortcut?name=\(encodedName)&x-success=ferrislm://intent-result/\(intentId)"
    if let inputMap = args["input"] as? [String: Any], !inputMap.isEmpty {
      do {
        let jsonData = try JSONSerialization.data(withJSONObject: inputMap)
        if let jsonStr = String(data: jsonData, encoding: .utf8),
           let encodedInput = jsonStr.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) {
          urlString += "&input=text&text=\(encodedInput)"
        }
      } catch {
        result(FlutterError(code: "invalid_argument", message: error.localizedDescription, details: nil))
        return
      }
    }
    guard let url = URL(string: urlString) else {
      result(FlutterError(code: "invalid_url", message: "Failed building shortcuts:// URL", details: nil))
      return
    }
    UIApplication.shared.open(url, options: [:]) { success in
      let statusStr: String
      if !success {
        statusStr = "completed"
      } else if !passedId.isEmpty {
        statusStr = "pending_async"
      } else {
        statusStr = "dispatched"
      }
      result([
        "status": statusStr,
        "intent_id": intentId,
        "resolved_handler": "shortcuts://\(name)",
        "result_code": success ? 0 : 1,
      ])
    }
  }

  func handleIosLiveActivity(args: [String: Any], result: @escaping FlutterResult) {
    let activityId = (args["activity_id"] as? String) ?? "live_activity_01"
    let operation = (args["operation"] as? String) ?? "start"
    let title = (args["title"] as? String) ?? "ferrisLM Active Run"
    let subtitle = args["subtitle"] as? String
    let progress = args["progress"] as? Double
    let badgeText = args["badge_text"] as? String
    let isActive = (operation != "end")

    var state: [String: Any] = [
      "activity_id": activityId,
      "operation": operation,
      "title": title,
      "subtitle": subtitle ?? "",
      "progress": progress ?? 0.0,
      "badge_text": badgeText ?? "",
      "active": isActive,
    ]

    #if canImport(ActivityKit)
    if #available(iOS 16.2, *) {
      let contentState = FerrisTurnAttributes.ContentState(
        title: title,
        subtitle: subtitle ?? "",
        progress: progress ?? 0.0,
        badgeText: badgeText ?? ""
      )
      let activityContent = ActivityContent(state: contentState, staleDate: nil)
      let existing = Activity<FerrisTurnAttributes>.activities.first(where: {
        $0.attributes.activityId == activityId
      }) ?? Activity<FerrisTurnAttributes>.activities.first

      if operation == "end" {
        Self.liveActivities.removeValue(forKey: activityId)
        UNUserNotificationCenter.current().removeDeliveredNotifications(withIdentifiers: ["live_act_\(activityId)"])
        if let active = existing {
          state["system_activity_id"] = active.id
          Task {
            await active.end(activityContent, dismissalPolicy: .immediate)
          }
        }
        result(state)
        return
      } else if operation == "update", let active = existing {
        state["system_activity_id"] = active.id
        Self.liveActivities[activityId] = state
        Task {
          await active.update(activityContent)
        }
        result(state)
        return
      } else if ActivityAuthorizationInfo().areActivitiesEnabled {
        do {
          let requested = try Activity<FerrisTurnAttributes>.request(
            attributes: FerrisTurnAttributes(activityId: activityId),
            content: activityContent,
            pushType: nil
          )
          state["system_activity_id"] = requested.id
          Self.liveActivities[activityId] = state
          result(state)
          return
        } catch {
          state["activitykit_error"] = error.localizedDescription
        }
      }
    }
    #endif

    if isActive {
      Self.liveActivities[activityId] = state
      let content = UNMutableNotificationContent()
      content.title = title
      let pctText = progress != nil ? String(format: " (%d%%)", Int((progress ?? 0.0) * 100.0)) : ""
      let badgeSuffix = (badgeText != nil && !(badgeText?.isEmpty ?? true)) ? " · \(badgeText!)" : ""
      content.body = "\(subtitle ?? "Running in background")\(pctText)\(badgeSuffix)"
      let req = UNNotificationRequest(identifier: "live_act_\(activityId)", content: content, trigger: nil)
      UNUserNotificationCenter.current().add(req, withCompletionHandler: nil)
    } else {
      Self.liveActivities.removeValue(forKey: activityId)
      UNUserNotificationCenter.current().removeDeliveredNotifications(withIdentifiers: ["live_act_\(activityId)"])
    }
    result(state)
  }

  func handleDrainShareSheetIntents(result: @escaping FlutterResult) {
    let shareIntents = Self.pendingAiIntents.filter { ($0["kind"] as? String) == "share_sheet_payload" }
    Self.pendingAiIntents.removeAll { ($0["kind"] as? String) == "share_sheet_payload" }
    result([
      "broadcast_events": [[String: Any]](),
      "pending_ai_intents": shareIntents,
      "live_activities": [[String: Any]](),
      "tainted": !shareIntents.isEmpty,
    ])
  }

  func handleMobileEventsPoll(args: [String: Any], result: @escaping FlutterResult) {
    if (args["drain_share_only"] as? Bool) == true {
      handleDrainShareSheetIntents(result: result)
      return
    }
    let drain = (args["drain"] as? Bool) ?? true
    let excludeShare = (args["exclude_share_sheet"] as? Bool) ?? false
    let aiIntents = excludeShare
      ? Self.pendingAiIntents.filter { ($0["kind"] as? String) != "share_sheet_payload" }
      : Self.pendingAiIntents
    let completedResults = Self.completedIntentResults
    if drain {
      Self.completedIntentResults.removeAll()
      if excludeShare {
        Self.pendingAiIntents.removeAll { ($0["kind"] as? String) != "share_sheet_payload" }
      } else {
        Self.pendingAiIntents.removeAll()
      }
    }
    result([
      "broadcast_events": [[String: Any]](),
      "pending_ai_intents": aiIntents,
      "completed_intent_results": completedResults,
      "live_activities": Array(Self.liveActivities.values),
      "tainted": !aiIntents.isEmpty || !completedResults.isEmpty,
    ])
  }

  func handleAiIntentReply(args: [String: Any], result: @escaping FlutterResult) {
    let intentId = (args["intent_id"] as? String) ?? "int_0001"
    let replacementText = args["replacement_text"] as? String
    if let text = replacementText, !text.isEmpty {
      UIPasteboard.general.string = text
    }
    result([
      "intent_id": intentId,
      "delivered_to": "com.apple.shortcuts",
      "replacement_text": replacementText ?? "",
    ])
  }

  func handleDeviceCaptureMedia(args: [String: Any], result: @escaping FlutterResult) {
    let outPath = (NSTemporaryDirectory() as NSString).appendingPathComponent("capture.png")
    let renderer = UIGraphicsImageRenderer(size: CGSize(width: 390, height: 844))
    let img = renderer.image { ctx in
      UIColor.black.setFill()
      ctx.fill(CGRect(x: 0, y: 0, width: 390, height: 844))
      if let scene = UIApplication.shared.connectedScenes.first as? UIWindowScene,
         let window = scene.windows.first {
        window.drawHierarchy(in: window.bounds, afterScreenUpdates: false)
      }
    }
    guard let pngData = img.pngData() else {
      result(FlutterError(code: "CAPTURE_FAILED", message: "Failed encoding screenshot PNG", details: outPath))
      return
    }
    do {
      try pngData.write(to: URL(fileURLWithPath: outPath))
      result(outPath)
    } catch {
      result(FlutterError(code: "CAPTURE_FAILED", message: error.localizedDescription, details: outPath))
    }
  }

  // MARK: - Apple FoundationModels

  private static func mapFoundationModelsReason(_ rawDesc: String) -> String {
    let lower = rawDesc.lowercased()
    if lower.contains("noteligible") {
      return "hardware_not_eligible"
    }
    if lower.contains("notenabled") || lower.contains("disabled") {
      return "system_setting_disabled"
    }
    if lower.contains("notready") || lower.contains("download") {
      return "model_assets_not_downloaded"
    }
    return "hardware_not_eligible"
  }

  func handleOsLocalModelAvailability(result: @escaping FlutterResult) {
    #if canImport(FoundationModels)
    if #available(iOS 26.0, *) {
      let systemModel = SystemLanguageModel.default
      switch systemModel.availability {
      case .available:
        result([
          "status": "available",
          "runtime_kind": "ios_foundation_models",
          "model_id": "apple.foundation-models.system-default",
          "max_context_tokens": Self.foundationModelsDefaultContextTokens,
          "supports_guided_json": true,
        ])
      case .unavailable(let reason):
        result([
          "status": "unavailable",
          "runtime_kind": "ios_foundation_models",
          "reason": Self.mapFoundationModelsReason(String(describing: reason)),
          "detail": "SystemLanguageModel.default is unavailable: \(reason)",
        ])
      @unknown default:
        result([
          "status": "unavailable",
          "runtime_kind": "ios_foundation_models",
          "reason": "hardware_not_eligible",
          "detail": "Unknown SystemLanguageModel availability state",
        ])
      }
      return
    }
    #endif
    result([
      "status": "unavailable",
      "runtime_kind": "ios_foundation_models",
      "reason": "unsupported_os_version",
      "detail": "Requires iOS 26.0+ with FoundationModels.framework",
    ])
  }

  func handleOsLocalModelGenerate(args: [String: Any], result: @escaping FlutterResult) {
    let promptId = (args["prompt_id"] as? String) ?? "prompt_0"
    let requestId = (args["request_id"] as? String) ?? promptId
    guard let userPrompt = args["user_prompt"] as? String, !userPrompt.isEmpty else {
      result(FlutterError(code: "invalid_args", message: "user_prompt is required", details: nil))
      return
    }
    let systemInstructions = args["system_instructions"] as? String

    #if canImport(FoundationModels)
    if #available(iOS 26.0, *) {
      let systemModel = SystemLanguageModel.default
      guard case .available = systemModel.availability else {
        result(
          FlutterError(
            code: "runtime_unavailable",
            message: "SystemLanguageModel.default is not available on this device",
            details: promptId
          )
        )
        return
      }
      Task { @MainActor [weak self] in
        do {
          let session: LanguageModelSession
          if let sys = systemInstructions, !sys.isEmpty {
            session = LanguageModelSession(instructions: sys)
          } else {
            session = LanguageModelSession()
          }
          var accumulated = ""
          var chunkCount = 0
          let stream = session.streamResponse(to: userPrompt)
          for try await snapshot in stream {
            let currentText = snapshot.content
            if currentText.count > accumulated.count {
              let delta = String(currentText.dropFirst(accumulated.count))
              accumulated = currentText
              chunkCount += 1
              self?.canonicalChannel?.invokeMethod(
                "onOsModelStreamDelta",
                arguments: [
                  "event": "delta",
                  "request_id": requestId,
                  "prompt_id": promptId,
                  "delta": delta,
                  "accumulated": accumulated,
                  "runtime_kind": "ios_foundation_models",
                  "model_id": "apple.foundation-models.system-default",
                ]
              )
            }
          }
          if accumulated.isEmpty {
            let response = try await session.respond(to: userPrompt)
            accumulated = response.content
          }
          self?.canonicalChannel?.invokeMethod(
            "onOsModelStreamComplete",
            arguments: [
              "event": "complete",
              "request_id": requestId,
              "prompt_id": promptId,
              "final_text": accumulated,
              "runtime_kind": "ios_foundation_models",
              "model_id": "apple.foundation-models.system-default",
            ]
          )
          result([
            "request_id": requestId,
            "prompt_id": promptId,
            "completion_text": accumulated,
            "runtime_kind": "ios_foundation_models",
            "model_id": "apple.foundation-models.system-default",
            "streamed_chunks": chunkCount,
          ])
        } catch {
          self?.canonicalChannel?.invokeMethod(
            "onOsModelStreamError",
            arguments: [
              "event": "error",
              "request_id": requestId,
              "prompt_id": promptId,
              "message": error.localizedDescription,
            ]
          )
          result(
            FlutterError(
              code: "generation_failed",
              message: error.localizedDescription,
              details: promptId
            )
          )
        }
      }
      return
    }
    #endif
    result(
      FlutterError(
        code: "unsupported_os_version",
        message: "Requires iOS 26.0+ with FoundationModels.framework",
        details: promptId
      )
    )
  }

  // MARK: - On-Device Speech-to-Text (SFSpeechRecognizer)

  func handleStartSpeechRecording(result: @escaping FlutterResult) {
    guard let recognizer = speechRecognizer, recognizer.isAvailable else {
      result(FlutterError(code: "STT_UNAVAILABLE", message: "SFSpeechRecognizer is not available for the current locale", details: nil))
      return
    }
    recognitionTask?.cancel()
    recognitionTask = nil
    latestTranscript = ""
    recordedPcmBytes.removeAll(keepingCapacity: false)

    do {
      let audioSession = AVAudioSession.sharedInstance()
      try audioSession.setCategory(.record, mode: .measurement, options: .duckOthers)
      try audioSession.setActive(true, options: .notifyOthersOnDeactivation)
      let req = SFSpeechAudioBufferRecognitionRequest()
      req.shouldReportPartialResults = true
      if #available(iOS 13.0, *) {
        req.requiresOnDeviceRecognition = recognizer.supportsOnDeviceRecognition
      }
      recognitionRequest = req

      let inputNode = audioEngine.inputNode
      let recordingFormat = inputNode.outputFormat(forBus: 0)
      inputNode.removeTap(onBus: 0)
      inputNode.installTap(onBus: 0, bufferSize: 1024, format: recordingFormat) { [weak self] buffer, _ in
        guard let self = self else { return }
        self.recognitionRequest?.append(buffer)
        if let channelData = buffer.floatChannelData?[0] {
          let frameLen = Int(buffer.frameLength)
          var pcmFrame = Data(capacity: frameLen * 2)
          for i in 0..<frameLen {
            let clamped = max(-1.0, min(1.0, channelData[i]))
            var sample = Int16(clamped * 32767.0).littleEndian
            withUnsafeBytes(of: &sample) { rawBuf in
              pcmFrame.append(contentsOf: rawBuf)
            }
          }
          self.recordedPcmBytes.append(pcmFrame)
          DispatchQueue.main.async {
            self.voiceDictationChannel?.invokeMethod(
              "onPcmFrame",
              arguments: FlutterStandardTypedData(bytes: pcmFrame)
            )
          }
        }
      }
      audioEngine.prepare()
      try audioEngine.start()

      recognitionTask = recognizer.recognitionTask(with: req) { [weak self] speechResult, error in
        guard let self = self else { return }
        if let speechResult = speechResult {
          let text = speechResult.bestTranscription.formattedString
          self.latestTranscript = text
          DispatchQueue.main.async {
            self.voiceDictationChannel?.invokeMethod("onTranscriptDelta", arguments: text)
          }
        }
        if error != nil || (speechResult?.isFinal ?? false) {
          self.audioEngine.stop()
          inputNode.removeTap(onBus: 0)
        }
      }
      result(true)
    } catch {
      result(FlutterError(code: "STT_START_FAILED", message: error.localizedDescription, details: nil))
    }
  }

  func handleStopSpeechRecording(result: @escaping FlutterResult) {
    if audioEngine.isRunning {
      audioEngine.stop()
      audioEngine.inputNode.removeTap(onBus: 0)
    }
    recognitionRequest?.endAudio()
    recognitionTask?.cancel()
    recognitionRequest = nil
    recognitionTask = nil
    let wavData = Self.encodePcm16MonoWav(pcmBytes: recordedPcmBytes, sampleRate: 16000)
    result(["transcript": latestTranscript, "wavBytes": FlutterStandardTypedData(bytes: wavData), "filename": "voice_recording.wav"])
  }

  func handleTranscribeWav(args: [String: Any], result: @escaping FlutterResult) {
    guard let wavPath = args["wavPath"] as? String, !wavPath.isEmpty else {
      result(FlutterError(code: "STT_INVALID_ARGS", message: "wavPath is required", details: nil))
      return
    }
    guard let recognizer = speechRecognizer, recognizer.isAvailable else {
      result(FlutterError(code: "STT_UNAVAILABLE", message: "SFSpeechRecognizer is not available on this device", details: wavPath))
      return
    }
    let url = URL(fileURLWithPath: wavPath)
    let req = SFSpeechURLRecognitionRequest(url: url)
    req.shouldReportPartialResults = false
    recognizer.recognitionTask(with: req) { speechResult, error in
      if let error = error {
        DispatchQueue.main.async {
          result(FlutterError(code: "STT_FAILED", message: error.localizedDescription, details: wavPath))
        }
        return
      }
      if let speechResult = speechResult, speechResult.isFinal {
        DispatchQueue.main.async {
          result(speechResult.bestTranscription.formattedString)
        }
      }
    }
  }

  static func encodePcm16MonoWav(pcmBytes: Data, sampleRate: UInt32) -> Data {
    var header = Data(capacity: 44 + pcmBytes.count)
    let dataSize = UInt32(pcmBytes.count)
    let riffSize = UInt32(36) &+ dataSize
    let byteRate = sampleRate * 2
    header.append(contentsOf: [0x52, 0x49, 0x46, 0x46])
    withUnsafeBytes(of: riffSize.littleEndian) { header.append(contentsOf: $0) }
    header.append(contentsOf: [0x57, 0x41, 0x56, 0x45, 0x66, 0x6D, 0x74, 0x20])
    withUnsafeBytes(of: UInt32(16).littleEndian) { header.append(contentsOf: $0) }
    withUnsafeBytes(of: UInt16(1).littleEndian) { header.append(contentsOf: $0) }
    withUnsafeBytes(of: UInt16(1).littleEndian) { header.append(contentsOf: $0) }
    withUnsafeBytes(of: sampleRate.littleEndian) { header.append(contentsOf: $0) }
    withUnsafeBytes(of: byteRate.littleEndian) { header.append(contentsOf: $0) }
    withUnsafeBytes(of: UInt16(2).littleEndian) { header.append(contentsOf: $0) }
    withUnsafeBytes(of: UInt16(16).littleEndian) { header.append(contentsOf: $0) }
    header.append(contentsOf: [0x64, 0x61, 0x74, 0x61])
    withUnsafeBytes(of: dataSize.littleEndian) { header.append(contentsOf: $0) }
    header.append(pcmBytes)
    return header
  }

  func handleDeviceScheduleNotification(args: [String: Any], result: @escaping FlutterResult) {
    let title = (args["title"] as? String) ?? "ferrisLM Notification"
    let body = (args["body"] as? String) ?? ""
    let content = UNMutableNotificationContent()
    content.title = title
    content.body = body
    content.sound = .default
    let trigger = UNTimeIntervalNotificationTrigger(timeInterval: 1, repeats: false)
    let request = UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: trigger)
    UNUserNotificationCenter.current().add(request) { _ in
      DispatchQueue.main.async {
        result(true)
      }
    }
  }
}
