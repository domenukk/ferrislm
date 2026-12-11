//! Cooperative event-loop yielding for the browser and host executor (`L67.1.4`, `docs/design/web_engine.md` §13.3).
//!
//! On `wasm32`, yields to the browser macrotask queue via `setTimeout(0)` so that incoming
//! event loop messages (e.g. `postMessage`, UI input, Web Worker RPCs) are served mid-step.
//! On native targets, cooperatively yields to the current async task executor.

use core::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};

/// Default timeout duration in milliseconds for macrotask yielding (`0.0 ms`).
#[cfg(target_arch = "wasm32")]
const MACROTASK_TIMEOUT_MS: f64 = 0.0;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = setTimeout)]
    fn set_timeout_internal(
        handler: &wasm_bindgen::JsValue,
        timeout_ms: f64,
    ) -> wasm_bindgen::JsValue;
}

/// A zero-cost future that yields to the cooperative executor or browser event loop once.
#[derive(Debug, Default)]
pub struct EventLoopYield {
    yielded: bool,
    #[cfg(target_arch = "wasm32")]
    scheduled: bool,
}

impl EventLoopYield {
    /// Construct a new single-turn event loop yield future.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            yielded: false,
            #[cfg(target_arch = "wasm32")]
            scheduled: false,
        }
    }
}

impl Future for EventLoopYield {
    type Output = ();

    #[cfg(not(target_arch = "wasm32"))]
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.yielded {
            Poll::Ready(())
        } else {
            self.yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.yielded {
            Poll::Ready(())
        } else if self.scheduled {
            self.yielded = true;
            Poll::Ready(())
        } else {
            self.scheduled = true;
            let waker = cx.waker().clone();
            let closure = wasm_bindgen::closure::Closure::once_into_js(move || {
                waker.wake();
            });
            let timer_handle = set_timeout_internal(&closure, MACROTASK_TIMEOUT_MS);
            drop(timer_handle);
            drop(closure);
            Poll::Pending
        }
    }
}

/// Asynchronously yield to the browser macrotask event loop or host async executor (`L67.1.4`).
#[must_use]
pub const fn yield_to_event_loop() -> EventLoopYield {
    EventLoopYield::new()
}
