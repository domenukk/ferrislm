// Injected JavaScript runtime and DOM action scripts for macOS HeadlessWebViewBridge.
enum HeadlessWebViewScripts {

  static let bootstrapHookScript = """
  (() => {
    if (window.__flmNativeBridgeInstalled) return;
    Object.defineProperty(window, '__flmNativeBridgeInstalled', { value: true, enumerable: false });
    const MAX = 200;
    const state = { logs: [], errors: [], rejections: [] };
    const formatArg = (v) => {
      if (v === null) return 'null';
      if (v === undefined) return 'undefined';
      if (typeof v === 'string') return v;
      if (v instanceof Error) return v.stack || v.message || String(v);
      try { return JSON.stringify(v); } catch (_) { return String(v); }
    };
    const pushBounded = (arr, item) => {
      if (arr.length >= MAX) arr.shift();
      arr.push(item);
    };
    ['log', 'info', 'warn', 'error', 'debug'].forEach((lvl) => {
      const orig = typeof console[lvl] === 'function' ? console[lvl].bind(console) : null;
      console[lvl] = function(...args) {
        pushBounded(state.logs, {
          level: lvl === 'debug' ? 'log' : lvl,
          message: args.map(formatArg).join(' ').slice(0, 4096),
          timestamp_ms: Date.now()
        });
        if (orig) orig(...args);
      };
    });
    window.addEventListener('error', (ev) => {
      pushBounded(state.errors, {
        message: String(ev.message || (ev.error && ev.error.message) || 'Script error').slice(0, 2048),
        source_line: Number(ev.lineno || 0),
        source_column: Number(ev.colno || 0),
        source_url: String(ev.filename || '').slice(0, 512),
        stack_trace: String((ev.error && ev.error.stack) || '').slice(0, 2048),
        timestamp_ms: Date.now()
      });
    });
    window.addEventListener('unhandledrejection', (ev) => {
      const reason = ev.reason;
      pushBounded(state.rejections, {
        message: String(reason && reason.message ? reason.message : reason || 'Unhandled rejection').slice(0, 2048),
        source_line: 0,
        source_column: 0,
        source_url: '',
        stack_trace: String(reason && reason.stack ? reason.stack : '').slice(0, 2048),
        timestamp_ms: Date.now()
      });
    });
    const collectVisibleText = () => {
      const body = document.body || document.documentElement;
      if (!body) return '';
      let raw = '';
      try { raw = body.innerText || ''; } catch (_) { raw = ''; }
      if (!raw || !raw.trim()) {
        const clone = body.cloneNode(true);
        clone.querySelectorAll('script,style,noscript,template').forEach((n) => n.remove());
        raw = clone.textContent || '';
      }
      return raw.replace(/\\s+/g, ' ').trim().slice(0, 8192);
    };
    const buildSnapshot = (urlHint, extra) => {
      const vw = window.innerWidth || 1280;
      const vh = window.innerHeight || 800;
      const docEl = document.documentElement;
      const body = document.body;
      const scrollW = Math.max(docEl ? docEl.scrollWidth : 0, body ? body.scrollWidth : 0);
      const q = 'button, a[href], input, select, textarea, summary, [role="button"], [role="link"], [role="tab"], [role="menuitem"], [onclick], [tabindex]:not([tabindex="-1"])';
      const nodes = Array.from(document.querySelectorAll(q)).slice(0, 128);
      const elements = [];
      const ariaRefs = [];
      nodes.forEach((el, idx) => {
        const refId = 'e' + (idx + 1);
        el.setAttribute('data-flm-ref', refId);
        const tag = (el.tagName || '').toLowerCase();
        const idAttr = el.id ? String(el.id) : null;
        const classes = typeof el.className === 'string'
          ? el.className.split(/\\s+/).filter(Boolean).slice(0, 8)
          : [];
        const selector = idAttr
          ? '#' + idAttr
          : (classes.length > 0 ? tag + '.' + classes[0] : tag + '[data-flm-ref="' + refId + '"]');
        let label = '';
        if (tag === 'input' || tag === 'textarea') {
          label = el.value || el.getAttribute('placeholder') || el.getAttribute('aria-label') || '';
        } else if (tag === 'select') {
          const opt = el.options && el.options[el.selectedIndex];
          label = (opt ? opt.text : '') || el.value || '';
        } else {
          label = (el.innerText || el.textContent || el.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim();
        }
        label = String(label).slice(0, 200);
        const rect = el.getBoundingClientRect ? el.getBoundingClientRect() : { left: 0, top: 0, width: 0, height: 0 };
        const style = window.getComputedStyle ? window.getComputedStyle(el) : null;
        const hiddenByCss = style && (style.display === 'none' || style.visibility === 'hidden');
        const isVisible = !hiddenByCss && !el.hidden;
        elements.push({
          ref_id: refId,
          tag: tag,
          id: idAttr,
          classes: classes,
          selector: selector,
          text: label,
          x: Math.round((rect.left || 0) * 10) / 10,
          y: Math.round((rect.top || 0) * 10) / 10,
          width: Math.round((rect.width || 0) * 10) / 10,
          height: Math.round((rect.height || 0) * 10) / 10,
          is_interactive: true,
          is_visible: isVisible
        });
        ariaRefs.push('[' + refId + '] ' + tag + (selector ? ' (' + selector + ')' : '') + (label ? ' "' + label + '"' : ''));
      });
      const drainedLogs = state.logs.splice(0, state.logs.length);
      const drainedErrors = state.errors.splice(0, state.errors.length);
      const drainedRejections = state.rejections.splice(0, state.rejections.length);
      const payload = Object.assign({
        ok: true,
        title: String(document.title || ''),
        url: String(urlHint || window.location.href || ''),
        visible_text_summary: collectVisibleText(),
        viewport_width: vw,
        viewport_height: vh,
        overflow_detected: scrollW > vw + 1,
        timestamp_ms: Date.now(),
        interactive_elements: elements,
        aria_ref_summary: ariaRefs,
        console_logs: drainedLogs,
        runtime_errors: drainedErrors,
        unhandled_rejections: drainedRejections,
        scroll_x: window.scrollX || 0,
        scroll_y: window.scrollY || 0
      }, extra || {});
      return JSON.stringify(payload);
    };
    const resolveElement = (sel, x, y) => {
      if (typeof sel === 'string' && sel.trim().length > 0) {
        const s = sel.trim();
        const refMatch = s.match(/^@?(e\\d+)$/i);
        if (refMatch) {
          const refEl = document.querySelector('[data-flm-ref="' + refMatch[1].toLowerCase() + '"]');
          if (refEl) return refEl;
        }
        try {
          const byCss = document.querySelector(s);
          if (byCss) return byCss;
        } catch (_) {}
        if (!/^[#.\\[]/.test(s)) {
          const byId = document.getElementById(s);
          if (byId) return byId;
        }
      }
      if (typeof x === 'number' && typeof y === 'number' && Number.isFinite(x) && Number.isFinite(y)) {
        return document.elementFromPoint(x, y);
      }
      return null;
    };
    const settleTick = () => new Promise((r) => setTimeout(r, 20));
    Object.defineProperty(window, '__flmRuntime', {
      value: { buildSnapshot, resolveElement, settleTick },
      enumerable: false,
      configurable: false,
      writable: false
    });
  })();
  """

  static let snapshotActionScript = """
  if (!window.__flmRuntime) {
    return JSON.stringify({
      ok: true,
      title: String(document.title || ''),
      url: String(urlHint || window.location.href || ''),
      visible_text_summary: String((document.body && (document.body.innerText || document.body.textContent)) || '').replace(/\\s+/g, ' ').trim().slice(0, 8192),
      viewport_width: window.innerWidth || 1280,
      viewport_height: window.innerHeight || 800,
      overflow_detected: false,
      timestamp_ms: Date.now(),
      interactive_elements: [],
      aria_ref_summary: [],
      console_logs: [],
      runtime_errors: [],
      unhandled_rejections: [],
      scroll_x: window.scrollX || 0,
      scroll_y: window.scrollY || 0
    });
  }
  return window.__flmRuntime.buildSnapshot(urlHint);
  """

  static let clickActionScript = """
  const rt = window.__flmRuntime;
  const el = rt.resolveElement(selector, x, y);
  if (!el) {
    return JSON.stringify({ ok: false, error: 'click target not found: ' + String(selector || (x + ',' + y)) });
  }
  if (typeof el.focus === 'function') { try { el.focus(); } catch (_) {} }
  const evOpts = { bubbles: true, cancelable: true, view: window };
  try {
    el.dispatchEvent(new MouseEvent('mousedown', evOpts));
    el.dispatchEvent(new MouseEvent('mouseup', evOpts));
  } catch (_) {}
  if (typeof el.click === 'function') {
    el.click();
  } else {
    el.dispatchEvent(new MouseEvent('click', evOpts));
  }
  await rt.settleTick();
  return rt.buildSnapshot(urlHint);
  """

  static let inputActionScript = """
  const rt = window.__flmRuntime;
  const el = rt.resolveElement(selector, null, null);
  if (!el) {
    return JSON.stringify({ ok: false, error: 'input target not found: ' + String(selector) });
  }
  if (typeof el.focus === 'function') { try { el.focus(); } catch (_) {} }
  const proto = el.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
  const setter = proto && Object.getOwnPropertyDescriptor(proto, 'value') && Object.getOwnPropertyDescriptor(proto, 'value').set;
  if (setter && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA')) {
    setter.call(el, String(value));
  } else if ('value' in el) {
    el.value = String(value);
  } else {
    el.textContent = String(value);
  }
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
  await rt.settleTick();
  return rt.buildSnapshot(urlHint);
  """

  static let selectActionScript = """
  const rt = window.__flmRuntime;
  const el = rt.resolveElement(selector, null, null);
  if (!el) {
    return JSON.stringify({ ok: false, error: 'select target not found: ' + String(selector) });
  }
  const wanted = String(value).trim();
  const wantedLower = wanted.toLowerCase();
  if (el.options) {
    let matchedIndex = -1;
    for (let i = 0; i < el.options.length; i++) {
      const opt = el.options[i];
      if (opt.value === wanted || opt.text.trim() === wanted || opt.text.trim().toLowerCase() === wantedLower) {
        matchedIndex = i;
        break;
      }
    }
    if (matchedIndex >= 0) {
      el.selectedIndex = matchedIndex;
    } else {
      el.value = wanted;
    }
  } else {
    el.value = wanted;
  }
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
  await rt.settleTick();
  return rt.buildSnapshot(urlHint);
  """

  static let scrollActionScript = """
  const rt = window.__flmRuntime;
  const target = selector ? rt.resolveElement(selector, null, null) : null;
  if (target && typeof target.scrollBy === 'function') {
    target.scrollBy(deltaX, deltaY);
  } else {
    window.scrollBy(deltaX, deltaY);
  }
  await rt.settleTick();
  return rt.buildSnapshot(urlHint);
  """

  static let pressKeyActionScript = """
  const rt = window.__flmRuntime;
  const target = selector ? rt.resolveElement(selector, null, null) : (document.activeElement || document.body);
  if (target) {
    if (typeof target.focus === 'function') { try { target.focus(); } catch (_) {} }
    target.dispatchEvent(new KeyboardEvent('keydown', { key: String(key), bubbles: true, cancelable: true }));
    target.dispatchEvent(new KeyboardEvent('keyup', { key: String(key), bubbles: true, cancelable: true }));
    if (String(key).toLowerCase() === 'enter' && target.form) {
      if (typeof target.form.requestSubmit === 'function') {
        target.form.requestSubmit();
      } else {
        target.form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
      }
    }
  }
  await rt.settleTick();
  return rt.buildSnapshot(urlHint);
  """

  static let hoverActionScript = """
  const rt = window.__flmRuntime;
  const el = rt.resolveElement(selector, null, null);
  if (!el) {
    return JSON.stringify({ ok: false, error: 'hover target not found: ' + String(selector) });
  }
  const opts = { bubbles: true, cancelable: true, view: window };
  el.dispatchEvent(new MouseEvent('mouseover', opts));
  el.dispatchEvent(new MouseEvent('mouseenter', { bubbles: false, cancelable: false, view: window }));
  el.dispatchEvent(new MouseEvent('mousemove', opts));
  await rt.settleTick();
  return rt.buildSnapshot(urlHint);
  """

  static let evaluateActionScript = """
  const rt = window.__flmRuntime;
  let evalResult;
  try {
    evalResult = (0, eval)(String(script));
    if (evalResult && typeof evalResult.then === 'function') {
      evalResult = await evalResult;
    }
  } catch (err) {
    return JSON.stringify({ ok: false, error: String(err && err.message ? err.message : err) });
  }
  await rt.settleTick();
  let formatted;
  if (evalResult === undefined) {
    formatted = 'undefined';
  } else if (typeof evalResult === 'string') {
    formatted = evalResult;
  } else {
    try { formatted = JSON.stringify(evalResult); } catch (_) { formatted = String(evalResult); }
  }
  return rt.buildSnapshot(urlHint, { result: formatted });
  """
}
