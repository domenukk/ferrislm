package com.ferrislm.app.receiver

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Process
import android.util.Log
import com.ferrislm.app.bridge.HostDeviceBridgePlugin
import com.ferrislm.app.service.FerrislmAlarmReceiver
import com.ferrislm.app.service.FerrislmForegroundService

/**
 * Shared broadcast constants for manifest-registered receivers (`BootCompletedReceiver` and
 * `AiAutomationBroadcastReceiver`).
 */
object FerrislmBroadcastReceivers {
    const val ACTION_AI_INTENT = "com.ferrislm.action.AI_INTENT"
    const val PERMISSION_AI_AUTOMATION = "com.ferrislm.app.permission.AI_AUTOMATION"
    const val EXTRA_PROMPT = "prompt"
    const val EXTRA_INSTRUCTION = "instruction"
    const val EXTRA_REQUEST_ID = "request_id"
    const val DEFAULT_AUTOMATION_INSTRUCTION = "automation_trigger"
    const val UNKNOWN_SOURCE_PACKAGE = "unknown"
    const val REQUEST_ID_PREFIX = "ai_req_"
    const val MAX_PROMPT_LENGTH = 16_384
    const val MAX_REQUEST_ID_LENGTH = 128
}

/**
 * Manifest-registered receiver (`com.ferrislm.app.receiver.BootCompletedReceiver`) for
 * AOSP protected broadcasts `BOOT_COMPLETED` and `MY_PACKAGE_REPLACED`.
 *
 * Delegates a fresh zero-extra [Intent] to [FerrislmAlarmReceiver] so persisted
 * `TimerWheelService` exact alarms and `WorkManager` scheduled script wake-ups re-arm
 * strictly from `MODE_PRIVATE` `SharedPreferences` after device reboot or app update.
 */
class BootCompletedReceiver : BroadcastReceiver() {
    companion object {
        private const val LOG_TAG = "FerrislmBootReceiver"
    }

    override fun onReceive(context: Context, intent: Intent?) {
        val action = intent?.action ?: return
        if (action != Intent.ACTION_BOOT_COMPLETED &&
            action != Intent.ACTION_MY_PACKAGE_REPLACED
        ) {
            Log.w(LOG_TAG, "Rejected unexpected broadcast action: $action")
            return
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val senderUid = sentFromUid
            if (senderUid != Process.SYSTEM_UID) {
                Log.w(LOG_TAG, "Rejected $action from non-system UID=$senderUid")
                return
            }
        }
        FerrislmAlarmReceiver().onReceive(context, Intent(action))
    }
}

/**
 * Manifest-registered receiver (`com.ferrislm.app.receiver.AiAutomationBroadcastReceiver`) for
 * `com.ferrislm.action.AI_INTENT`, restricted to internal / same-signature callers (`[M-AND-01]`).
 *
 * Fails closed on unexpected actions, mismatched target packages, untrusted sender UIDs,
 * or empty/oversized prompts and instructions before buffering the inbound automation
 * trigger or promoting [FerrislmForegroundService].
 */
class AiAutomationBroadcastReceiver : BroadcastReceiver() {
    companion object {
        private const val LOG_TAG = "FerrislmAiReceiver"
        private const val SHELL_UID = 2000
        const val ACTION_AI_INTENT = FerrislmBroadcastReceivers.ACTION_AI_INTENT
    }

    override fun onReceive(context: Context, intent: Intent?) {
        if (intent == null || intent.action != ACTION_AI_INTENT) {
            Log.w(LOG_TAG, "Rejected unexpected intent action: ${intent?.action}")
            return
        }
        val targetPkg = intent.`package`
        if (!targetPkg.isNullOrEmpty() && targetPkg != context.packageName) {
            Log.w(LOG_TAG, "Rejected broadcast targeting foreign package: $targetPkg")
            return
        }
        // Manifest `android:exported="false"` plus signature-level `android:permission`
        // (`com.ferrislm.app.permission.AI_AUTOMATION`) enforces caller identity via
        // ActivityManagerService on API < 34; `sentFromUid` below adds runtime sender-UID
        // defense-in-depth on Android 14+ (API >= 34).
        val sourcePackage: String
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val senderUid = sentFromUid
            val ownUid = Process.myUid()
            if (senderUid != Process.INVALID_UID &&
                senderUid != ownUid &&
                senderUid != Process.SYSTEM_UID &&
                senderUid != SHELL_UID &&
                context.packageManager.checkSignatures(ownUid, senderUid) !=
                PackageManager.SIGNATURE_MATCH
            ) {
                Log.w(LOG_TAG, "Rejected AI_INTENT from untrusted sender UID=$senderUid")
                return
            }
            sourcePackage = sentFromPackage?.takeIf { it.isNotBlank() }
                ?: if (senderUid == ownUid) {
                    context.packageName
                } else {
                    FerrislmBroadcastReceivers.UNKNOWN_SOURCE_PACKAGE
                }
        } else {
            sourcePackage = context.packageName
        }

        val rawPrompt = intent.getStringExtra(FerrislmBroadcastReceivers.EXTRA_PROMPT)
            ?: intent.getStringExtra(Intent.EXTRA_TEXT)
        val prompt = rawPrompt?.trim() ?: ""
        if (prompt.isEmpty() || prompt.length > FerrislmBroadcastReceivers.MAX_PROMPT_LENGTH) {
            Log.w(LOG_TAG, "Rejected AI_INTENT with invalid prompt length=${prompt.length}")
            return
        }

        val rawInstruction = intent
            .getStringExtra(FerrislmBroadcastReceivers.EXTRA_INSTRUCTION)
            ?.trim()
        if (rawInstruction != null &&
            rawInstruction.length > FerrislmBroadcastReceivers.MAX_PROMPT_LENGTH
        ) {
            Log.w(
                LOG_TAG,
                "Rejected AI_INTENT with oversized instruction length=${rawInstruction.length}"
            )
            return
        }
        val instruction = if (!rawInstruction.isNullOrEmpty()) {
            rawInstruction
        } else {
            FerrislmBroadcastReceivers.DEFAULT_AUTOMATION_INSTRUCTION
        }

        val rawRequestId = intent
            .getStringExtra(FerrislmBroadcastReceivers.EXTRA_REQUEST_ID)
            ?.trim()
        if (rawRequestId != null &&
            rawRequestId.length > FerrislmBroadcastReceivers.MAX_REQUEST_ID_LENGTH
        ) {
            Log.w(
                LOG_TAG,
                "Rejected AI_INTENT with oversized request_id length=${rawRequestId.length}"
            )
            return
        }
        val requestId = if (!rawRequestId.isNullOrEmpty()) {
            rawRequestId
        } else {
            "${FerrislmBroadcastReceivers.REQUEST_ID_PREFIX}${System.currentTimeMillis()}"
        }

        Log.i(LOG_TAG, "Accepted authorized AI_INTENT request_id=$requestId (prompt_len=${prompt.length})")
        HostDeviceBridgePlugin.recordInboundBroadcastAiIntent(
            requestId = requestId,
            prompt = prompt,
            instruction = instruction,
            sourcePackage = sourcePackage
        )

        val fgsIntent = Intent(context, FerrislmForegroundService::class.java).apply {
            action = FerrislmForegroundService.ACTION_START
            putExtra(FerrislmForegroundService.EXTRA_TURN_ID, requestId)
        }
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(fgsIntent)
            } else {
                context.startService(fgsIntent)
            }
        } catch (err: IllegalStateException) {
            Log.w(LOG_TAG, "startForegroundService from AiAutomationBroadcastReceiver deferred", err)
        }
    }
}
