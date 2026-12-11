#![forbid(unsafe_code)]
//! JavaScript DOM/Window/Document host bootstrap installed inside each `boa_engine::Context`
//! under the `dom-js` feature flag (`L188.G(4)`).

/// Global native Rust bridge function name registered on `boa_engine::Context`.
pub(crate) const HOST_DISPATCH_FN_NAME: &str = "__flmHostDispatch";

/// Pure ECMAScript DOM runtime shim backed by [`HOST_DISPATCH_FN_NAME`].
pub(crate) const BOA_DOM_BOOTSTRAP_JS: &str = r"(function(global) {
  if (global.__flmBoaDomBootstrapped) return;
  global.__flmBoaDomBootstrapped = true;

  const host = (op, payload) => {
    const raw = global.__flmHostDispatch(op, JSON.stringify(payload || {}));
    const parsed = JSON.parse(raw);
    if (!parsed.ok) {
      throw new Error(parsed.error || ('DOM host op failed: ' + op));
    }
    return parsed;
  };

  const nodeCache = new Map();
  const listenerMap = new Map();
  const docListeners = new Map();
  const winListeners = new Map();
  const pendingTimers = [];
  const cancelledTimers = new Set();
  let nextTimerId = 1;
  const MAX_TIMERS = 64;

  const formatConsoleArg = (v) => {
    if (v === null) return 'null';
    if (v === undefined) return 'undefined';
    if (typeof v === 'string') return v;
    if (v instanceof Error) return v.message || String(v);
    if (typeof v === 'object') {
      try { return JSON.stringify(v); } catch (_) { return String(v); }
    }
    return String(v);
  };

  class DomEvent {
    constructor(type, init) {
      const opts = init || {};
      this.type = String(type);
      this.bubbles = opts.bubbles !== undefined ? Boolean(opts.bubbles) : true;
      this.cancelable = opts.cancelable !== undefined ? Boolean(opts.cancelable) : true;
      this.defaultPrevented = false;
      this.propagationStopped = false;
      this.target = null;
      this.currentTarget = null;
      this.key = opts.key !== undefined ? String(opts.key) : '';
      this.detail = opts.detail !== undefined ? opts.detail : null;
    }
    preventDefault() {
      if (this.cancelable) this.defaultPrevented = true;
    }
    stopPropagation() {
      this.propagationStopped = true;
    }
  }

  const addListenerTo = (bucket, type, fn) => {
    if (typeof fn !== 'function') return;
    const key = String(type).toLowerCase();
    let list = bucket.get(key);
    if (!list) {
      list = [];
      bucket.set(key, list);
    }
    if (!list.includes(fn)) list.push(fn);
  };

  const removeListenerFrom = (bucket, type, fn) => {
    const key = String(type).toLowerCase();
    const list = bucket.get(key);
    if (!list) return;
    const idx = list.indexOf(fn);
    if (idx >= 0) list.splice(idx, 1);
  };

  const runInlineHandler = (el, eventType, eventObj) => {
    const attrName = 'on' + String(eventType).toLowerCase();
    const code = el.getAttribute(attrName);
    if (!code || !code.trim()) return;
    const runner = new Function('event', code);
    runner.call(el, eventObj);
  };

  class DomElement {
    constructor(nodeId) {
      this.__nodeId = nodeId;
    }
    get tagName() {
      return String(host('get_tag', { node_id: this.__nodeId }).str || '').toUpperCase();
    }
    get nodeName() {
      return this.tagName;
    }
    get id() {
      return this.getAttribute('id') || '';
    }
    set id(v) {
      this.setAttribute('id', String(v));
    }
    get className() {
      return this.getAttribute('class') || '';
    }
    set className(v) {
      this.setAttribute('class', String(v));
    }
    get textContent() {
      return String(host('get_text', { node_id: this.__nodeId }).str || '');
    }
    set textContent(v) {
      host('set_text', { node_id: this.__nodeId, value: v === null || v === undefined ? '' : String(v) });
    }
    get innerText() {
      return this.textContent;
    }
    set innerText(v) {
      this.textContent = v;
    }
    get innerHTML() {
      return String(host('get_inner_html', { node_id: this.__nodeId }).str || '');
    }
    set innerHTML(v) {
      host('set_inner_html', { node_id: this.__nodeId, value: v === null || v === undefined ? '' : String(v) });
    }
    get value() {
      return String(host('get_value', { node_id: this.__nodeId }).str || '');
    }
    set value(v) {
      host('set_value', { node_id: this.__nodeId, value: v === null || v === undefined ? '' : String(v) });
    }
    get href() { return this.getAttribute('href') || ''; }
    set href(v) { this.setAttribute('href', String(v)); }
    get src() { return this.getAttribute('src') || ''; }
    set src(v) { this.setAttribute('src', String(v)); }
    get type() { return this.getAttribute('type') || ''; }
    set type(v) { this.setAttribute('type', String(v)); }
    get placeholder() { return this.getAttribute('placeholder') || ''; }
    set placeholder(v) { this.setAttribute('placeholder', String(v)); }
    get disabled() { return this.hasAttribute('disabled'); }
    set disabled(v) {
      if (v) this.setAttribute('disabled', '');
      else this.removeAttribute('disabled');
    }
    get hidden() { return this.hasAttribute('hidden'); }
    set hidden(v) {
      if (v) this.setAttribute('hidden', '');
      else this.removeAttribute('hidden');
    }
    get checked() { return this.hasAttribute('checked'); }
    set checked(v) {
      if (v) this.setAttribute('checked', '');
      else this.removeAttribute('checked');
    }
    get classList() {
      const nodeId = this.__nodeId;
      return {
        add(...tokens) {
          for (const t of tokens) host('class_list', { node_id: nodeId, sub_op: 'add', value: String(t) });
        },
        remove(...tokens) {
          for (const t of tokens) host('class_list', { node_id: nodeId, sub_op: 'remove', value: String(t) });
        },
        toggle(token) {
          return Boolean(host('class_list', { node_id: nodeId, sub_op: 'toggle', value: String(token) }).flag);
        },
        contains(token) {
          return Boolean(host('class_list', { node_id: nodeId, sub_op: 'contains', value: String(token) }).flag);
        }
      };
    }
    get style() {
      const nodeId = this.__nodeId;
      return new Proxy({}, {
        get(_t, prop) {
          if (typeof prop !== 'string') return undefined;
          return String(host('get_style', { node_id: nodeId, name: prop }).str || '');
        },
        set(_t, prop, val) {
          if (typeof prop !== 'string') return false;
          host('set_style', { node_id: nodeId, name: prop, value: val === null || val === undefined ? '' : String(val) });
          return true;
        }
      });
    }
    getAttribute(name) {
      const res = host('get_attr', { node_id: this.__nodeId, name: String(name) });
      return res.str === undefined ? null : res.str;
    }
    setAttribute(name, val) {
      host('set_attr', { node_id: this.__nodeId, name: String(name), value: String(val) });
    }
    removeAttribute(name) {
      host('remove_attr', { node_id: this.__nodeId, name: String(name) });
    }
    hasAttribute(name) {
      return this.getAttribute(name) !== null;
    }
    appendChild(child) {
      if (!child || typeof child.__nodeId !== 'number') {
        throw new TypeError('appendChild requires a DOM node');
      }
      host('append_child', { node_id: this.__nodeId, child_id: child.__nodeId });
      return child;
    }
    removeChild(child) {
      if (!child || typeof child.__nodeId !== 'number') {
        throw new TypeError('removeChild requires a DOM node');
      }
      host('remove_child', { node_id: this.__nodeId, child_id: child.__nodeId });
      return child;
    }
    remove() {
      host('remove_node', { node_id: this.__nodeId });
    }
    get parentElement() {
      const pid = host('get_parent', { node_id: this.__nodeId }).node_id;
      return typeof pid === 'number' && pid > 0 ? wrapNode(pid) : null;
    }
    get children() {
      const ids = host('get_children', { node_id: this.__nodeId }).node_ids || [];
      return ids.map(wrapNode);
    }
    get childElementCount() {
      return this.children.length;
    }
    get firstElementChild() {
      const kids = this.children;
      return kids.length > 0 ? kids[0] : null;
    }
    get lastElementChild() {
      const kids = this.children;
      return kids.length > 0 ? kids[kids.length - 1] : null;
    }
    querySelector(sel) {
      const nid = host('query_selector', { node_id: this.__nodeId, selector: String(sel) }).node_id;
      return typeof nid === 'number' ? wrapNode(nid) : null;
    }
    querySelectorAll(sel) {
      const ids = host('query_selector_all', { node_id: this.__nodeId, selector: String(sel) }).node_ids || [];
      return ids.map(wrapNode);
    }
    addEventListener(type, fn) {
      let bucket = listenerMap.get(this.__nodeId);
      if (!bucket) {
        bucket = new Map();
        listenerMap.set(this.__nodeId, bucket);
      }
      addListenerTo(bucket, type, fn);
    }
    removeEventListener(type, fn) {
      const bucket = listenerMap.get(this.__nodeId);
      if (bucket) removeListenerFrom(bucket, type, fn);
    }
    dispatchEvent(eventObj) {
      const ev = eventObj instanceof DomEvent ? eventObj : new DomEvent(eventObj && eventObj.type ? eventObj.type : 'event', eventObj);
      ev.target = this;
      const key = ev.type.toLowerCase();
      let cur = this;
      let hops = 0;
      while (cur && hops < 64) {
        ev.currentTarget = cur;
        runInlineHandler(cur, key, ev);
        const bucket = listenerMap.get(cur.__nodeId);
        const list = bucket ? bucket.get(key) : null;
        if (list) {
          for (const fn of list.slice()) {
            fn.call(cur, ev);
          }
        }
        if (!ev.bubbles || ev.propagationStopped) break;
        cur = cur.parentElement;
        hops += 1;
      }
      if (ev.bubbles && !ev.propagationStopped) {
        const dList = docListeners.get(key);
        if (dList) {
          for (const fn of dList.slice()) fn.call(global.document, ev);
        }
        const wList = winListeners.get(key);
        if (wList) {
          for (const fn of wList.slice()) fn.call(global, ev);
        }
      }
      return !ev.defaultPrevented;
    }
    click() {
      this.dispatchEvent(new DomEvent('click', { bubbles: true, cancelable: true }));
    }
    focus() {}
  }

  const wrapNode = (nodeId) => {
    let existing = nodeCache.get(nodeId);
    if (!existing) {
      existing = new DomElement(nodeId);
      nodeCache.set(nodeId, existing);
    }
    return existing;
  };

  const documentObj = {
    get title() {
      return String(host('get_title', {}).str || '');
    },
    set title(v) {
      host('set_title', { value: v === null || v === undefined ? '' : String(v) });
    },
    get cookie() {
      return String(host('get_cookie', {}).str || '');
    },
    set cookie(v) {
      host('set_cookie', { value: String(v) });
    },
    get body() {
      const nid = host('get_body', {}).node_id;
      return typeof nid === 'number' ? wrapNode(nid) : null;
    },
    get documentElement() {
      const nid = host('get_doc_element', {}).node_id;
      return typeof nid === 'number' ? wrapNode(nid) : null;
    },
    getElementById(id) {
      const nid = host('get_by_id', { value: String(id) }).node_id;
      return typeof nid === 'number' ? wrapNode(nid) : null;
    },
    querySelector(sel) {
      const nid = host('query_selector', { node_id: 0, selector: String(sel) }).node_id;
      return typeof nid === 'number' ? wrapNode(nid) : null;
    },
    querySelectorAll(sel) {
      const ids = host('query_selector_all', { node_id: 0, selector: String(sel) }).node_ids || [];
      return ids.map(wrapNode);
    },
    getElementsByTagName(tag) {
      return this.querySelectorAll(String(tag));
    },
    getElementsByClassName(cls) {
      return this.querySelectorAll('.' + String(cls).trim());
    },
    createElement(tag) {
      const nid = host('create_element', { value: String(tag) }).node_id;
      return wrapNode(nid);
    },
    createTextNode(text) {
      const nid = host('create_text', { value: String(text) }).node_id;
      return wrapNode(nid);
    },
    addEventListener(type, fn) {
      addListenerTo(docListeners, type, fn);
    },
    removeEventListener(type, fn) {
      removeListenerFrom(docListeners, type, fn);
    },
    dispatchEvent(ev) {
      const key = String(ev && ev.type ? ev.type : '').toLowerCase();
      const list = docListeners.get(key);
      if (list) {
        for (const fn of list.slice()) fn.call(documentObj, ev);
      }
      return true;
    }
  };

  const consoleObj = {};
  for (const lvl of ['log', 'info', 'warn', 'error', 'debug']) {
    consoleObj[lvl] = (...args) => {
      const msg = args.map(formatConsoleArg).join(' ');
      host('console_log', { name: lvl === 'debug' ? 'log' : lvl, value: msg });
    };
  }

  const localStorageObj = {
    getItem(k) {
      const res = host('storage_get', { name: String(k) });
      return res.str === undefined ? null : res.str;
    },
    setItem(k, v) {
      host('storage_set', { name: String(k), value: String(v) });
    },
    removeItem(k) {
      host('storage_remove', { name: String(k) });
    },
    clear() {
      host('storage_clear', {});
    }
  };

  const customHooks = Object.create(null);
  const flmHostObj = {
    lastResult: null,
    registerHook(name, fn) {
      customHooks[String(name)] = fn;
    },
    invoke(apiName, args) {
      const name = String(apiName);
      const normArgs = args === undefined || args === null ? {} : args;
      if (typeof customHooks[name] === 'function') {
        const localOut = customHooks[name](normArgs);
        flmHostObj.lastResult = localOut;
        return localOut;
      }
      const res = host('flm_host_invoke', { name, value: JSON.stringify(normArgs) });
      const val = res.str !== undefined ? JSON.parse(res.str) : null;
      flmHostObj.lastResult = val;
      return val;
    }
  };

  global.window = global;
  global.self = global;
  global.document = documentObj;
  global.console = consoleObj;
  global.localStorage = localStorageObj;
  global.flmHost = flmHostObj;
  global.Event = DomEvent;
  global.MouseEvent = DomEvent;
  global.KeyboardEvent = DomEvent;
  global.CustomEvent = DomEvent;
  global.innerWidth = 1280;
  global.innerHeight = 800;

  Object.defineProperty(global, 'scrollX', {
    get() { return Number(host('get_scroll_x', {}).num || 0); },
    configurable: true
  });
  Object.defineProperty(global, 'scrollY', {
    get() { return Number(host('get_scroll_y', {}).num || 0); },
    configurable: true
  });
  global.scrollBy = (dx, dy) => { host('scroll_by', { x: Number(dx || 0), y: Number(dy || 0) }); };
  global.scrollTo = (x, y) => { host('scroll_to', { x: Number(x || 0), y: Number(y || 0) }); };
  global.open = (url) => String(host('window_open', { value: String(url || '') }).str || '');
  global.fetch = (url, init) => {
    try {
      const opts = init || {};
      const method = opts.method ? String(opts.method).toUpperCase() : 'GET';
      let contentType = null;
      const extraHeaders = [];
      if (opts.headers && typeof opts.headers === 'object') {
        for (const k of Object.keys(opts.headers)) {
          const v = String(opts.headers[k]);
          if (k.toLowerCase() === 'content-type') {
            contentType = v;
          } else {
            extraHeaders.push([String(k), v]);
          }
        }
      }
      const body = opts.body !== undefined && opts.body !== null ? String(opts.body) : null;
      const res = host('loopback_fetch', {
        value: String(url || ''),
        method,
        content_type: contentType,
        headers: extraHeaders,
        body
      });
      const parsed = JSON.parse(res.str || '{}');
      const status = Number(parsed.status || 200);
      const bodyText = String(parsed.body || '');
      return Promise.resolve({
        ok: status >= 200 && status < 300,
        status,
        text() { return Promise.resolve(bodyText); },
        json() { return Promise.resolve(JSON.parse(bodyText)); }
      });
    } catch (err) {
      return Promise.reject(err);
    }
  };
  global.addEventListener = (type, fn) => { addListenerTo(winListeners, type, fn); };
  global.removeEventListener = (type, fn) => { removeListenerFrom(winListeners, type, fn); };
  global.setTimeout = (fn) => {
    if (typeof fn !== 'function' || pendingTimers.length >= MAX_TIMERS) return 0;
    const id = nextTimerId++;
    pendingTimers.push({ id, fn });
    return id;
  };
  global.clearTimeout = (id) => { cancelledTimers.add(id); };

  global.__flmFlushTimers = () => {
    const batch = pendingTimers.splice(0, pendingTimers.length);
    for (const item of batch) {
      if (!cancelledTimers.has(item.id)) {
        item.fn();
      }
    }
    cancelledTimers.clear();
  };

  global.__flmDispatchClick = (selector) => {
    const el = selector ? documentObj.querySelector(String(selector)) : documentObj.body;
    if (!el) return false;
    el.click();
    global.__flmFlushTimers();
    return true;
  };

  global.__flmDispatchInput = (selector, val) => {
    const el = documentObj.querySelector(String(selector));
    if (!el) return false;
    el.value = String(val);
    el.dispatchEvent(new DomEvent('input', { bubbles: true }));
    el.dispatchEvent(new DomEvent('change', { bubbles: true }));
    global.__flmFlushTimers();
    return true;
  };

  global.__flmFormatValue = (v) => {
    if (v === undefined) return 'undefined';
    if (v === null) return 'null';
    if (typeof v === 'string') return v;
    if (typeof v === 'number' || typeof v === 'boolean') return String(v);
    try { return JSON.stringify(v); } catch (_) { return String(v); }
  };
})(globalThis);
";
