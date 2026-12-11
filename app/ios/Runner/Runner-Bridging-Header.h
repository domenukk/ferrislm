#import "GeneratedPluginRegistrant.h"
#include <stddef.h>
#include <stdint.h>

typedef int32_t (*FlmNativeWebViewInvokeFn)(
    const uint8_t * _Nullable req_ptr,
    size_t req_len,
    uint8_t * _Nullable * _Nullable out_ptr,
    size_t * _Nullable out_len);

typedef void (*FlmNativeWebViewFreeFn)(
    uint8_t * _Nullable ptr,
    size_t len);

void flm_ffi_register_native_webview_bridge(
    FlmNativeWebViewInvokeFn _Nullable invoke,
    FlmNativeWebViewFreeFn _Nullable free_fn);
