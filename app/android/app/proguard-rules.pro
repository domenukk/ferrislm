# ProGuard / R8 Full Mode Rules for ferrisLM Android Release Build (L43.1)

# Keep Flutter wrapper & engine JNI entry points
-keep class io.flutter.app.** { *; }
-keep class io.flutter.plugin.** { *; }
-keep class io.flutter.util.** { *; }
-keep class io.flutter.view.** { *; }
-keep class io.flutter.** { *; }
-keep class io.flutter.plugins.** { *; }

# Keep ferrisLM application classes and services
-keep class com.ferrislm.app.** { *; }

# Keep all classes containing JNI native methods (flutter_rust_bridge / flm-ffi)
-keepclasseswithmembernames class * {
    native <methods>;
}

# Preserve annotation metadata for reflection & Android 15+ ProfilingManager
-keepattributes *Annotation*,Signature,InnerClasses,EnclosingMethod

# Keep AndroidX WorkManager and RoomDatabase generated classes
-keep class androidx.work.** { *; }
-keep class * extends androidx.work.Worker { *; }
-keep class * extends androidx.work.ListenableWorker { *; }
-keep class * extends androidx.room.RoomDatabase { *; }
-keep class androidx.room.RoomDatabase$* { *; }

# Suppress optional Play Core deferred component references in io.flutter.embedding
-dontwarn com.google.android.play.core.**
