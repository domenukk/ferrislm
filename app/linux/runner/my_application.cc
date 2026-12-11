#include "my_application.h"

#include <flutter_linux/flutter_linux.h>
#ifdef GDK_WINDOWING_X11
#include <gdk/gdkx.h>
#endif

#include "flutter/generated_plugin_registrant.h"

namespace {
constexpr const char* kApplicationWindowTitle = "ferrisLM";
constexpr const char* kGnomeShellWindowManager = "GNOME Shell";
constexpr const char* kClipboardChannelName = "com.ferrislm.app/clipboard";
constexpr const char* kClipboardGetImageMethod = "getClipboardImage";
constexpr const char* kClipboardPngFormat = "png";
constexpr int kDefaultWindowWidth = 1280;
constexpr int kDefaultWindowHeight = 720;
}  // namespace

struct _MyApplication {
  GtkApplication parent_instance;
  char** dart_entrypoint_arguments;
};

G_DEFINE_TYPE(MyApplication, my_application, GTK_TYPE_APPLICATION)

// Handles `com.ferrislm.app/clipboard` MethodChannel requests on Linux via GTK Clipboard.
static void clipboard_method_call_cb(FlMethodChannel* channel,
                                     FlMethodCall* method_call,
                                     gpointer user_data) {
  const gchar* method = fl_method_call_get_name(method_call);
  if (g_strcmp0(method, kClipboardGetImageMethod) == 0) {
    GtkClipboard* clipboard = gtk_clipboard_get(GDK_SELECTION_CLIPBOARD);
    GdkPixbuf* pixbuf =
        clipboard != nullptr ? gtk_clipboard_wait_for_image(clipboard) : nullptr;
    if (pixbuf != nullptr) {
      gchar* buffer = nullptr;
      gsize buffer_size = 0;
      GError* error = nullptr;
      if (gdk_pixbuf_save_to_buffer(pixbuf, &buffer, &buffer_size,
                                    kClipboardPngFormat, &error, nullptr) &&
          buffer != nullptr && buffer_size > 0) {
        g_autoptr(FlValue) value = fl_value_new_uint8_list(
            reinterpret_cast<const uint8_t*>(buffer), buffer_size);
        g_free(buffer);
        g_object_unref(pixbuf);
        fl_method_call_respond_success(method_call, value, nullptr);
        return;
      }
      if (error != nullptr) {
        g_error_free(error);
      }
      g_free(buffer);
      g_object_unref(pixbuf);
    }
    fl_method_call_respond_success(method_call, nullptr, nullptr);
    return;
  }
  fl_method_call_respond_not_implemented(method_call, nullptr);
}

// Implements GApplication::activate.
static void my_application_activate(GApplication* application) {
  MyApplication* self = MY_APPLICATION(application);
  GtkWindow* window =
      GTK_WINDOW(gtk_application_window_new(GTK_APPLICATION(application)));

  // Use a header bar when running in GNOME as this is the common style used
  // by applications and is the setup most users will be using (e.g. Ubuntu
  // desktop).
  // If running on X and not using GNOME then just use a traditional title bar
  // in case the window manager does more exotic layout, e.g. tiling.
  // If running on Wayland assume the header bar will work (may need changing
  // if future cases occur).
  gboolean use_header_bar = TRUE;
#ifdef GDK_WINDOWING_X11
  GdkScreen* screen = gtk_window_get_screen(window);
  if (GDK_IS_X11_SCREEN(screen)) {
    const gchar* wm_name = gdk_x11_screen_get_window_manager_name(screen);
    if (g_strcmp0(wm_name, kGnomeShellWindowManager) != 0) {
      use_header_bar = FALSE;
    }
  }
#endif

  gtk_window_set_title(window, kApplicationWindowTitle);
  if (use_header_bar) {
    GtkHeaderBar* header_bar = GTK_HEADER_BAR(gtk_header_bar_new());
    gtk_widget_show(GTK_WIDGET(header_bar));
    gtk_header_bar_set_title(header_bar, kApplicationWindowTitle);
    gtk_header_bar_set_show_close_button(header_bar, TRUE);
    gtk_window_set_titlebar(window, GTK_WIDGET(header_bar));
  }

  gtk_window_set_default_size(window, kDefaultWindowWidth, kDefaultWindowHeight);
  gtk_widget_show(GTK_WIDGET(window));

  g_autoptr(FlDartProject) project = fl_dart_project_new();
  fl_dart_project_set_dart_entrypoint_arguments(project, self->dart_entrypoint_arguments);

  FlView* view = fl_view_new(project);
  gtk_widget_show(GTK_WIDGET(view));
  gtk_container_add(GTK_CONTAINER(window), GTK_WIDGET(view));

  fl_register_plugins(FL_PLUGIN_REGISTRY(view));

  FlBinaryMessenger* messenger =
      fl_engine_get_binary_messenger(fl_view_get_engine(view));
  g_autoptr(FlStandardMethodCodec) codec = fl_standard_method_codec_new();
  g_autoptr(FlMethodChannel) clipboard_channel = fl_method_channel_new(
      messenger, kClipboardChannelName, FL_METHOD_CODEC(codec));
  fl_method_channel_set_method_call_handler(
      clipboard_channel, clipboard_method_call_cb, nullptr, nullptr);

  gtk_widget_grab_focus(GTK_WIDGET(view));
}

// Implements GApplication::local_command_line.
static gboolean my_application_local_command_line(GApplication* application, gchar*** arguments, int* exit_status) {
  MyApplication* self = MY_APPLICATION(application);
  // Strip out the first argument as it is the binary name.
  self->dart_entrypoint_arguments = g_strdupv(*arguments + 1);

  return G_APPLICATION_CLASS(my_application_parent_class)->local_command_line(application, arguments, exit_status);
}

// Implements GObject::dispose.
static void my_application_dispose(GObject* object) {
  MyApplication* self = MY_APPLICATION(object);
  g_clear_pointer(&self->dart_entrypoint_arguments, g_strfreev);
  G_OBJECT_CLASS(my_application_parent_class)->dispose(object);
}

static void my_application_class_init(MyApplicationClass* klass) {
  G_APPLICATION_CLASS(klass)->activate = my_application_activate;
  G_APPLICATION_CLASS(klass)->local_command_line = my_application_local_command_line;
  G_OBJECT_CLASS(klass)->dispose = my_application_dispose;
}

static void my_application_init(MyApplication* self) {}

MyApplication* my_application_new() {
  // Set the program name to the application ID, which helps various systems
  // like GTK and desktop environments map this running application to its
  // corresponding .desktop file. This ensures better integration by allowing
  // the application to be recognized beyond its binary name.
  g_set_prgname(APPLICATION_ID);

  // Preserve G_APPLICATION_NON_UNIQUE so concurrent desktop windows and automated
  // E2E test harnesses launch isolated instances instead of exiting via D-Bus handoff.
  return MY_APPLICATION(g_object_new(my_application_get_type(),
                                     "application-id", APPLICATION_ID,
                                     "flags", G_APPLICATION_NON_UNIQUE,
                                     nullptr));
}
