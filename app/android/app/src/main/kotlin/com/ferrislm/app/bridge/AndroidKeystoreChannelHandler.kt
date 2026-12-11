package com.ferrislm.app.bridge

import android.content.Context
import android.content.SharedPreferences
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * Hardware-backed AndroidKeyStore (`AES/GCM/NoPadding` 256-bit) MethodChannel handler
 * for `plugins.it_nomads.com/flutter_secure_storage` and `com.ferrislm.app/secure_storage`.
 */
class AndroidKeystoreChannelHandler(
    private val context: Context,
) : MethodChannel.MethodCallHandler {
    private var flutterSecureStorageChannel: MethodChannel? = null
    private var ferrislmSecureStorageChannel: MethodChannel? = null

    fun attach(messenger: BinaryMessenger) {
        flutterSecureStorageChannel = MethodChannel(messenger, FLUTTER_SECURE_STORAGE_CHANNEL).also {
            it.setMethodCallHandler(this)
        }
        ferrislmSecureStorageChannel = MethodChannel(messenger, FERRISLM_SECURE_STORAGE_CHANNEL).also {
            it.setMethodCallHandler(this)
        }
    }

    fun detach() {
        flutterSecureStorageChannel?.setMethodCallHandler(null)
        flutterSecureStorageChannel = null
        ferrislmSecureStorageChannel?.setMethodCallHandler(null)
        ferrislmSecureStorageChannel = null
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        try {
            val prefs = openPrefs()
            when (KeystoreMethod.fromWire(call.method)) {
                KeystoreMethod.WRITE -> handleWrite(prefs, call, result)
                KeystoreMethod.READ -> handleRead(prefs, call, result)
                KeystoreMethod.DELETE -> handleDelete(prefs, call, result)
                KeystoreMethod.DELETE_ALL -> {
                    prefs.edit().clear().apply()
                    result.success(null)
                }
                KeystoreMethod.CONTAINS_KEY -> {
                    val key = call.argument<String>(BridgeWireProtocol.KEYSTORE_ARG_KEY) ?: ""
                    result.success(prefs.contains(key))
                }
                KeystoreMethod.READ_ALL -> handleReadAll(prefs, result)
                null -> result.notImplemented()
            }
        } catch (err: Exception) {
            result.error(
                BridgeWireProtocol.KEYSTORE_ERR_OPERATION,
                err.message ?: "AndroidKeyStore operation failed",
                null
            )
        }
    }

    private fun openPrefs(): SharedPreferences {
        return context.getSharedPreferences(PREFS_FILE_NAME, Context.MODE_PRIVATE)
    }

    private fun handleWrite(prefs: SharedPreferences, call: MethodCall, result: MethodChannel.Result) {
        val key = call.argument<String>(BridgeWireProtocol.KEYSTORE_ARG_KEY) ?: ""
        val value = call.argument<String>(BridgeWireProtocol.KEYSTORE_ARG_VALUE)
        if (key.isEmpty()) {
            result.error(
                BridgeWireProtocol.KEYSTORE_ERR_INVALID_KEY,
                "Secure storage key must not be empty",
                null
            )
            return
        }
        if (value == null) {
            prefs.edit().remove(key).apply()
            result.success(null)
            return
        }
        val cipher = Cipher.getInstance(AES_GCM_TRANSFORMATION)
        cipher.init(Cipher.ENCRYPT_MODE, getOrCreateMasterKey())
        cipher.updateAAD(key.toByteArray(Charsets.UTF_8))
        val cipherBytes = cipher.doFinal(value.toByteArray(Charsets.UTF_8))
        val ivB64 = Base64.encodeToString(cipher.iv, Base64.NO_WRAP)
        val ctB64 = Base64.encodeToString(cipherBytes, Base64.NO_WRAP)
        prefs.edit().putString(key, "$AAD_V2_PREFIX$ivB64:$ctB64").apply()
        result.success(null)
    }

    private fun handleRead(prefs: SharedPreferences, call: MethodCall, result: MethodChannel.Result) {
        val key = call.argument<String>(BridgeWireProtocol.KEYSTORE_ARG_KEY) ?: ""
        val stored = prefs.getString(key, null)
        if (stored == null) {
            result.success(null)
            return
        }
        result.success(decryptEntry(key, stored))
    }

    private fun handleDelete(prefs: SharedPreferences, call: MethodCall, result: MethodChannel.Result) {
        val key = call.argument<String>(BridgeWireProtocol.KEYSTORE_ARG_KEY) ?: ""
        prefs.edit().remove(key).apply()
        result.success(null)
    }

    private fun handleReadAll(prefs: SharedPreferences, result: MethodChannel.Result) {
        val out = LinkedHashMap<String, String>()
        for ((k, rawVal) in prefs.all) {
            if (rawVal is String) {
                try {
                    val decrypted = decryptEntry(k, rawVal)
                    if (decrypted != null) {
                        out[k] = decrypted
                    }
                } catch (err: Exception) {
                    android.util.Log.w(
                        BridgeWireProtocol.KEYSTORE_LOG_TAG,
                        "Skipping unreadable keystore entry for key '$k'",
                        err
                    )
                }
            }
        }
        result.success(out)
    }

    private fun decryptEntry(key: String, stored: String): String? {
        val hasAad = stored.startsWith(AAD_V2_PREFIX)
        val payload = if (hasAad) stored.substring(AAD_V2_PREFIX.length) else stored
        val sep = payload.indexOf(':')
        if (sep <= 0) return null
        val iv = Base64.decode(payload.substring(0, sep), Base64.NO_WRAP)
        val ct = Base64.decode(payload.substring(sep + 1), Base64.NO_WRAP)
        val cipher = Cipher.getInstance(AES_GCM_TRANSFORMATION)
        cipher.init(Cipher.DECRYPT_MODE, getOrCreateMasterKey(), GCMParameterSpec(GCM_TAG_BITS, iv))
        if (hasAad) {
            cipher.updateAAD(key.toByteArray(Charsets.UTF_8))
        }
        val plainBytes = cipher.doFinal(ct)
        return String(plainBytes, Charsets.UTF_8)
    }

    @Synchronized
    private fun getOrCreateMasterKey(): SecretKey {
        val ks = KeyStore.getInstance(ANDROID_KEYSTORE_PROVIDER).apply { load(null) }
        val existing = ks.getEntry(MASTER_KEY_ALIAS, null) as? KeyStore.SecretKeyEntry
        if (existing != null) {
            return existing.secretKey
        }
        val keyGenerator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, ANDROID_KEYSTORE_PROVIDER)
        val spec = KeyGenParameterSpec.Builder(
            MASTER_KEY_ALIAS,
            KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
        )
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(AES_KEY_BITS)
            .build()
        keyGenerator.init(spec)
        return keyGenerator.generateKey()
    }

    companion object {
        const val FLUTTER_SECURE_STORAGE_CHANNEL = "plugins.it_nomads.com/flutter_secure_storage"
        const val FERRISLM_SECURE_STORAGE_CHANNEL = "com.ferrislm.app/secure_storage"
        private const val ANDROID_KEYSTORE_PROVIDER = "AndroidKeyStore"
        private const val MASTER_KEY_ALIAS = "com.ferrislm.app.master_key_v1"
        private const val PREFS_FILE_NAME = "ferrislm_secure_keystore"
        private const val AES_GCM_TRANSFORMATION = "AES/GCM/NoPadding"
        private const val AAD_V2_PREFIX = "v2:"
        private const val GCM_TAG_BITS = 128
        private const val AES_KEY_BITS = 256
    }
}
