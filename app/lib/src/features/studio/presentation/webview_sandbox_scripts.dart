// Web sandbox scripts, meta tags, and observer shims (L136.A.1).

/// Virtual asset scheme for iOS / macOS WKURLSchemeHandler.
const String kSandboxCustomScheme = 'flm-sandbox';

/// Android WebViewAssetLoader mapped domain.
const String kAndroidSandboxHost = 'flm-sandbox.local';

/// Mobile viewport meta tag injected automatically into HTML payloads.
const String kViewportMetaTag =
    '<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">';

/// Touch-action normalization CSS injected automatically into HTML payloads.
const String kTouchActionCss =
    '<style id="flm-touch-action">html, body { touch-action: manipulation; box-sizing: border-box; margin: 0; padding: 0; }</style>';

/// DOM `<script>` element id marking the injected opaque-origin Storage polyfill.
const String kOpaqueStoragePolyfillId = 'flm-opaque-storage-polyfill';

/// In-memory `localStorage` / `sessionStorage` polyfill for opaque-origin sandboxes
/// (`<iframe sandbox="allow-scripts">` and Android `loadDataWithBaseURL(null, ...)`).
///
/// Leaves native Web Storage untouched when allowed (e.g. loopback HTTP previews),
/// preventing uncaught `SecurityError` crashes in games that read/write high scores.
const String kOpaqueStoragePolyfillJs = r'''(function() {
  function makeMemoryStorage() {
    var store = Object.create(null);
    return {
      get length() { return Object.keys(store).length; },
      key: function(i) { var ks = Object.keys(store); return (i >= 0 && i < ks.length) ? ks[i] : null; },
      getItem: function(k) { var key = String(k); return Object.prototype.hasOwnProperty.call(store, key) ? store[key] : null; },
      setItem: function(k, v) { store[String(k)] = String(v); },
      removeItem: function(k) { delete store[String(k)]; },
      clear: function() { store = Object.create(null); }
    };
  }
  function ensureStorage(name) {
    var needsShim = true;
    try {
      var probe = '__flm_storage_probe__';
      var existing = window[name];
      if (existing && typeof existing.getItem === 'function') {
        existing.setItem(probe, '1');
        existing.removeItem(probe);
        needsShim = false;
      }
    } catch (securityErr) {
      needsShim = Boolean(securityErr || true);
    }
    if (!needsShim) return;
    try {
      var mem = makeMemoryStorage();
      Object.defineProperty(window, name, {
        configurable: true,
        enumerable: true,
        get: function() { return mem; }
      });
    } catch (_defineErr) {
      if (window.console && typeof console.warn === 'function') {
        console.warn('Unable to install volatile ' + name + ' shim:', _defineErr);
      }
    }
  }
  ensureStorage('localStorage');
  ensureStorage('sessionStorage');
})();''';

/// Telemetry shim JavaScript injected into the sandbox before app scripts execute.
const String kObserverShimJs = r'''(function() {
  if (window.__flm_observer) return;
  var events = [];
  function postTelemetry(eventType, payload) {
    var ev = Object.assign({
      event_type: eventType,
      timestamp_ms: Date.now()
    }, payload);
    events.push(ev);
    try {
      if (window.flmObserverChannel && typeof window.flmObserverChannel.postMessage === 'function') {
        window.flmObserverChannel.postMessage(JSON.stringify(ev));
      } else if (window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.flmObserver) {
        window.webkit.messageHandlers.flmObserver.postMessage(JSON.stringify(ev));
      } else if (window.parent && window.parent !== window) {
        window.parent.postMessage({ flm_event: ev }, '*');
      }
    } catch (e) {
      if (typeof origError === 'function') {
        origError.call(console, 'Telemetry dispatch error:', e);
      }
    }
  }

  var origLog = console.log, origInfo = console.info, origWarn = console.warn, origError = console.error;
  console.log = function() {
    var msg = Array.prototype.slice.call(arguments).map(String).join(' ');
    postTelemetry('console_log', { level: 'log', message: msg });
    origLog.apply(console, arguments);
  };
  console.info = function() {
    var msg = Array.prototype.slice.call(arguments).map(String).join(' ');
    postTelemetry('console_log', { level: 'info', message: msg });
    origInfo.apply(console, arguments);
  };
  console.warn = function() {
    var msg = Array.prototype.slice.call(arguments).map(String).join(' ');
    postTelemetry('console_log', { level: 'warn', message: msg });
    origWarn.apply(console, arguments);
  };
  console.error = function() {
    var msg = Array.prototype.slice.call(arguments).map(String).join(' ');
    postTelemetry('console_log', { level: 'error', message: msg });
    origError.apply(console, arguments);
  };

  window.onerror = function(msg, src, lineno, colno, err) {
    postTelemetry('runtime_error', {
      message: String(msg),
      source_line: lineno || 0,
      source_column: colno || 0,
      source_url: src || '',
      stack_trace: (err && err.stack) ? String(err.stack) : ((src || '') + ':' + (lineno || 0))
    });
    return false;
  };

  window.addEventListener('unhandledrejection', function(e) {
    var reason = e.reason;
    postTelemetry('unhandled_rejection', {
      message: reason ? (reason.message || String(reason)) : 'Unhandled Promise Rejection',
      stack_trace: (reason && reason.stack) ? String(reason.stack) : String(reason)
    });
  });

  function inspectDom() {
    var doc = document.documentElement;
    var body = document.body;
    var vpWidth = window.innerWidth || (doc ? doc.clientWidth : 0);
    var vpHeight = window.innerHeight || (doc ? doc.clientHeight : 0);
    var scWidth = Math.max(doc ? doc.scrollWidth : 0, body ? body.scrollWidth : 0);
    var scHeight = Math.max(doc ? doc.scrollHeight : 0, body ? body.scrollHeight : 0);
    var overflow = scWidth > vpWidth + 2 || scHeight > vpHeight + 2;

    var elems = [];
    var nodes = document.querySelectorAll('button, a, input, select, textarea, [role="button"], [onclick]');
    for (var i = 0; i < nodes.length && i < 100; i++) {
      var el = nodes[i];
      var rect = el.getBoundingClientRect();
      elems.push({
        tag: el.tagName.toLowerCase(),
        id: el.id || null,
        text: (el.innerText || el.value || '').substring(0, 80).trim(),
        bounding_box: { x: rect.x, y: rect.y, width: rect.width, height: rect.height },
        is_interactive: true,
        is_visible: rect.width > 0 && rect.height > 0
      });
    }

    var snapshot = {
      title: document.title || '',
      visible_text_summary: (body ? body.innerText : '').substring(0, 1000).trim(),
      computed_viewport: { width: vpWidth, height: vpHeight },
      overflow_detected: overflow,
      interactive_elements: elems
    };

    if (overflow) {
      postTelemetry('layout_overflow', {
        viewport_width: vpWidth,
        scroll_width: scWidth,
        viewport_height: vpHeight,
        scroll_height: scHeight
      });
    }
    return snapshot;
  }

  var pendingRpcs = {};
  var nextRpcId = 1;
  var customHooks = {};

  function invokeHostApi(apiName, args) {
    var normalizedArgs = (args === undefined || args === null) ? {} : args;
    return new Promise(function(resolve, reject) {
      var rpcId = nextRpcId++;
      pendingRpcs[rpcId] = { resolve: resolve, reject: reject };
      var req = { rpc_id: rpcId, api: String(apiName), args: normalizedArgs };
      if (window.flmHostChannel && typeof window.flmHostChannel.postMessage === 'function') {
        window.flmHostChannel.postMessage(JSON.stringify(req));
      } else if (window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.flmHost) {
        window.webkit.messageHandlers.flmHost.postMessage(JSON.stringify(req));
      } else if (window.parent && window.parent !== window) {
        window.parent.postMessage({ flm_host_rpc: req }, '*');
      } else {
        delete pendingRpcs[rpcId];
        reject(new Error('No FLM host RPC transport available for ' + apiName));
      }
    });
  }

  window.flmHost = {
    invoke: invokeHostApi,
    registerHook: function(apiName, fn) {
      customHooks[apiName] = fn || function(args) { return invokeHostApi(apiName, args); };
    },
    hooks: customHooks,
    lastResult: null
  };

  window.__flm_observer = {
    getEvents: function() { return events; },
    _resolveRpc: function(rpcId, ok, payload) {
      var entry = pendingRpcs[rpcId];
      if (!entry) return;
      delete pendingRpcs[rpcId];
      if (ok) {
        window.flmHost.lastResult = payload;
        entry.resolve(payload);
      } else {
        entry.reject(new Error(String(payload || 'Host RPC error')));
      }
    },
    inspectDom: function() {
      var snap = inspectDom();
      postTelemetry('dom_snapshot', snap);
      return snap;
    },
    captureScreenshot: function() {
      var vpWidth = window.innerWidth || 390;
      var vpHeight = window.innerHeight || 844;
      var serialized = new XMLSerializer().serializeToString(document.documentElement);
      var svg = '<svg xmlns="http://www.w3.org/2000/svg" width="' + vpWidth + '" height="' + vpHeight + '">' +
        '<foreignObject width="100%" height="100%">' + serialized + '</foreignObject></svg>';
      var dataUrl = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg);
      postTelemetry('screenshot_captured', {
        data_url: dataUrl,
        width: vpWidth,
        height: vpHeight
      });
      return dataUrl;
    },
    triggerClick: function(sel) {
      var el = document.querySelector(sel);
      if (el) { el.click(); return true; }
      return false;
    },
    setInputValue: function(sel, val) {
      var el = document.querySelector(sel);
      if (el) {
        el.value = val;
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
        return true;
      }
      return false;
    }
  };

  window.addEventListener('message', function(ev) {
    var data = ev && ev.data;
    if (!data || typeof data !== 'object') return;
    if (data.flm_host_rpc_result) {
      var r = data.flm_host_rpc_result;
      window.__flm_observer._resolveRpc(r.rpc_id, r.ok !== false, r.ok !== false ? r.result : r.error);
      return;
    }
    if (!data.flm_cmd) return;
    if (data.flm_cmd === 'click' && data.selector) {
      var clicked = window.__flm_observer.triggerClick(String(data.selector));
      postTelemetry('console_log', {
        level: 'log',
        message: 'Dispatched click on ' + data.selector + ' (' + clicked + ')'
      });
      window.__flm_observer.inspectDom();
    } else if (data.flm_cmd === 'input' && data.selector) {
      var inputted = window.__flm_observer.setInputValue(
        String(data.selector),
        String(data.value || '')
      );
      postTelemetry('console_log', {
        level: 'log',
        message: 'Dispatched input on ' + data.selector + ' (' + inputted + ')'
      });
      window.__flm_observer.inspectDom();
    } else if (data.flm_cmd === 'inspect_dom') {
      window.__flm_observer.inspectDom();
    } else if (data.flm_cmd === 'screenshot') {
      window.__flm_observer.captureScreenshot();
      window.__flm_observer.inspectDom();
    } else if (data.flm_cmd === 'eval' && data.script) {
      try {
        var res = (0, eval)(String(data.script));
        postTelemetry('console_log', { level: 'log', message: String(res) });
      } catch (e) {
        postTelemetry('runtime_error', {
          message: e && e.message ? String(e.message) : String(e),
          source_line: 0,
          source_column: 0,
          source_url: 'eval',
          stack_trace: e && e.stack ? String(e.stack) : null
        });
      }
      window.__flm_observer.inspectDom();
    }
  });

  document.addEventListener('click', function(ev) {
    var target = ev.target;
    while (target && target.tagName && target.tagName.toLowerCase() !== 'a') {
      target = target.parentElement;
    }
    if (target && target.tagName && target.tagName.toLowerCase() === 'a') {
      var href = target.getAttribute('href');
      if (href && !href.startsWith('#') && !href.startsWith('javascript:') && !href.startsWith('mailto:') && !href.startsWith('tel:')) {
        ev.preventDefault();
        postTelemetry('navigate', { href: href });
      }
    }
  }, true);

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function() {
      setTimeout(function() { window.__flm_observer.inspectDom(); }, 50);
    });
  } else {
    setTimeout(function() { window.__flm_observer.inspectDom(); }, 50);
  }
})();''';
