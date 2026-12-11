# Virtualized http.server, socketserver, threading, and urllib shims for embedded Monty Python.
# Uses zero class inheritance so Monty's parser compiles every class cleanly.

__FLM_STATIC_FALLTHROUGH_SENTINEL = "__flm_http_static_fallthrough__"
__FLM_HTTP_HANDLER_REGISTRY = []


class __FlmHttpHeaders:
    def __init__(self, pairs=None):
        self._pairs = []
        self._lower = {}
        if isinstance(pairs, dict):
            for k in pairs:
                self.add_header(k, pairs[k])
        elif pairs is not None:
            for item in pairs:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    self.add_header(item[0], item[1])

    def add_header(self, key, value):
        ks = str(key)
        vs = str(value)
        self._pairs.append((ks, vs))
        self._lower[ks.lower()] = vs

    def get(self, name, default=None):
        return self._lower.get(str(name).lower(), default)

    def get_all(self, name, failobj=None):
        target = str(name).lower()
        vals = [v for (k, v) in self._pairs if k.lower() == target]
        return vals if len(vals) > 0 else failobj

    def __getitem__(self, name):
        lk = str(name).lower()
        if lk in self._lower:
            return self._lower[lk]
        return None

    def __contains__(self, name):
        return str(name).lower() in self._lower

    def keys(self):
        return [k for (k, _v) in self._pairs]

    def values(self):
        return [v for (_k, v) in self._pairs]

    def items(self):
        return list(self._pairs)

    def __len__(self):
        return len(self._pairs)


class __FlmRFile:
    def __init__(self, data=b""):
        if isinstance(data, bytes):
            self._buf = data
        elif isinstance(data, str):
            self._buf = data.encode("utf-8")
        else:
            self._buf = bytes(data)
        self._pos = 0

    def read(self, length=None):
        if length is None or int(length) < 0:
            chunk = self._buf[self._pos:]
            self._pos = len(self._buf)
            return chunk
        n = int(length)
        end = self._pos + n
        if end > len(self._buf):
            end = len(self._buf)
        chunk = self._buf[self._pos:end]
        self._pos = end
        return chunk

    def readline(self, limit=-1):
        rem = self._buf[self._pos:]
        nl = rem.find(b"\n")
        end = (nl + 1) if nl >= 0 else len(rem)
        if limit is not None and int(limit) >= 0 and end > int(limit):
            end = int(limit)
        chunk = rem[:end]
        self._pos = self._pos + end
        return chunk


class __FlmWFile:
    def __init__(self):
        self._chunks = []

    def write(self, data):
        if data is None:
            return 0
        if isinstance(data, bytes):
            raw = data
        elif isinstance(data, str):
            raw = data.encode("utf-8")
        elif hasattr(data, "_data") and hasattr(data, "__bytes__"):
            raw = bytes(data._data)
        else:
            raw = bytes(data)
        self._chunks.append(raw)
        return len(raw)

    def flush(self):
        return None

    def getvalue(self):
        if len(self._chunks) == 0:
            return b""
        return b"".join(self._chunks)


def __flm_handler_send_response(h, code, message=None):
    h._flm_status = int(code)
    h._flm_message = str(message) if message is not None else ""


def __flm_handler_send_header(h, key, value):
    h._flm_resp_headers.append([str(key), str(value)])


def __flm_handler_end_headers(h):
    h._flm_headers_ended = True


def __flm_handler_send_error(h, code, message=None, explain=None):
    status = int(code)
    msg = str(message) if message is not None else "Error"
    detail = (": " + str(explain)) if explain is not None else ""
    payload = (str(status) + " " + msg + detail).encode("utf-8")
    __flm_handler_send_response(h, status, msg)
    has_ct = False
    for pair in h._flm_resp_headers:
        if str(pair[0]).lower() == "content-type":
            has_ct = True
    if not has_ct:
        __flm_handler_send_header(h, "Content-Type", "text/plain; charset=utf-8")
    __flm_handler_send_header(h, "Content-Length", str(len(payload)))
    __flm_handler_end_headers(h)
    h.wfile.write(payload)


def __flm_handler_static_fallthrough(h):
    h._flm_static_fallthrough = True
    return __FLM_STATIC_FALLTHROUGH_SENTINEL


def __flm_init_handler_request(h, method, path, headers, body):
    h.protocol_version = "HTTP/1.1"
    h.command = str(method).upper()
    h.path = str(path)
    h.request_version = "HTTP/1.1"
    h.requestline = h.command + " " + h.path + " HTTP/1.1"
    h.client_address = ("127.0.0.1", 0)
    h.headers = __FlmHttpHeaders(headers)
    h.rfile = __FlmRFile(body)
    h.wfile = __FlmWFile()
    h.close_connection = True
    h._flm_status = None
    h._flm_message = ""
    h._flm_resp_headers = []
    h._flm_headers_ended = False
    h._flm_static_fallthrough = False
    if not hasattr(h, "send_response"):
        h.send_response = lambda code, message=None: __flm_handler_send_response(h, code, message)
    if not hasattr(h, "send_response_only"):
        h.send_response_only = lambda code, message=None: __flm_handler_send_response(h, code, message)
    if not hasattr(h, "send_header"):
        h.send_header = lambda key, value: __flm_handler_send_header(h, key, value)
    if not hasattr(h, "end_headers"):
        h.end_headers = lambda: __flm_handler_end_headers(h)
    if not hasattr(h, "send_error"):
        h.send_error = lambda code, message=None, explain=None: __flm_handler_send_error(h, code, message, explain)
    if not hasattr(h, "address_string"):
        h.address_string = lambda: "127.0.0.1"
    if not hasattr(h, "log_message"):
        h.log_message = lambda *args: None
    if not hasattr(h, "log_request"):
        h.log_request = lambda *args: None
    if not hasattr(h, "log_error"):
        h.log_error = lambda *args: None
    is_simple = hasattr(h, "__flm_http_base__") and h.__flm_http_base__ == "simple"
    if is_simple and not hasattr(h, "extensions_map"):
        h.extensions_map = dict(SimpleHTTPRequestHandler.extensions_map)
    if is_simple and not hasattr(h, "guess_type"):
        h.guess_type = lambda target_path: __flm_guess_mime_type(h.extensions_map, target_path)


def __flm_guess_mime_type(ext_map, path):
    clean = str(path).split("?", 1)[0].split("#", 1)[0]
    slash_idx = clean.rfind("/")
    leaf = clean[slash_idx + 1:] if slash_idx >= 0 else clean
    dot_idx = leaf.rfind(".")
    if dot_idx >= 0:
        ext = leaf[dot_idx:].lower()
        if ext in ext_map:
            return ext_map[ext]
    return ext_map.get("", "application/octet-stream")


class BaseHTTPRequestHandler:
    def __init__(self, *args, **kwargs):
        self.directory = str(kwargs.get("directory")) if "directory" in kwargs and kwargs.get("directory") is not None else "."
        __flm_init_handler_request(self, "GET", "/", [], b"")

    def _flm_super_init(self, *args, **kwargs):
        if "directory" in kwargs and kwargs.get("directory") is not None:
            self.directory = str(kwargs.get("directory"))
        return None

    def translate_path(self, path):
        raw = str(path).split("?", 1)[0].split("#", 1)[0]
        clean = raw.lstrip("/")
        base = getattr(self, "directory", ".")
        if not clean:
            return base
        return base.rstrip("/") + "/" + clean

    def send_response(self, code, message=None):
        __flm_handler_send_response(self, code, message)

    def send_response_only(self, code, message=None):
        __flm_handler_send_response(self, code, message)

    def send_header(self, key, value):
        __flm_handler_send_header(self, key, value)

    def end_headers(self):
        __flm_handler_end_headers(self)

    def send_error(self, code, message=None, explain=None):
        __flm_handler_send_error(self, code, message, explain)

    def address_string(self):
        return "127.0.0.1"

    def log_message(self, format, *args):
        return None

    def log_request(self, code="-", size="-"):
        return None

    def log_error(self, format, *args):
        return None


class SimpleHTTPRequestHandler:
    extensions_map = {
        "": "application/octet-stream",
        ".html": "text/html",
        ".htm": "text/html",
        ".css": "text/css",
        ".scss": "text/scss",
        ".js": "application/javascript",
        ".mjs": "application/javascript",
        ".ts": "text/typescript",
        ".tsx": "text/tsx",
        ".mts": "text/typescript",
        ".json": "application/json",
        ".map": "application/json",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".ico": "image/x-icon",
        ".wasm": "application/wasm",
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".csv": "text/csv",
        ".xml": "application/xml",
        ".woff": "font/woff",
        ".woff2": "font/woff2",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".mp4": "video/mp4",
        ".pdf": "application/pdf",
        ".py": "text/plain",
    }

    def __init__(self, *args, **kwargs):
        self.directory = str(kwargs.get("directory")) if "directory" in kwargs and kwargs.get("directory") is not None else "."
        __flm_init_handler_request(self, "GET", "/", [], b"")

    def _flm_super_init(self, *args, **kwargs):
        if "directory" in kwargs and kwargs.get("directory") is not None:
            self.directory = str(kwargs.get("directory"))
        return None

    def translate_path(self, path):
        raw = str(path).split("?", 1)[0].split("#", 1)[0]
        clean = raw.lstrip("/")
        base = getattr(self, "directory", ".")
        if not clean:
            return base
        return base.rstrip("/") + "/" + clean

    def guess_type(self, path):
        return __flm_guess_mime_type(self.extensions_map, path)

    def send_response(self, code, message=None):
        __flm_handler_send_response(self, code, message)

    def send_response_only(self, code, message=None):
        __flm_handler_send_response(self, code, message)

    def send_header(self, key, value):
        __flm_handler_send_header(self, key, value)

    def end_headers(self):
        __flm_handler_end_headers(self)

    def send_error(self, code, message=None, explain=None):
        __flm_handler_send_error(self, code, message, explain)

    def address_string(self):
        return "127.0.0.1"

    def log_message(self, format, *args):
        return None

    def log_request(self, code="-", size="-"):
        return None

    def log_error(self, format, *args):
        return None

    def do_GET(self):
        return __flm_handler_static_fallthrough(self)

    def do_HEAD(self):
        return __flm_handler_static_fallthrough(self)


def __flm_is_custom_http_handler(cls):
    if cls is None or cls is SimpleHTTPRequestHandler or cls is BaseHTTPRequestHandler:
        return False
    for m in ("do_GET", "do_POST", "do_PUT", "do_DELETE", "do_PATCH", "do_HEAD", "do_OPTIONS"):
        if hasattr(cls, m):
            return True
    return False


def __flm_dispatch_registered_http_request(req):
    idx = int(req.get("handler_index", len(__FLM_HTTP_HANDLER_REGISTRY) - 1))
    cls = __FLM_HTTP_HANDLER_REGISTRY[idx]
    try:
        h = cls()
    except TypeError:
        h = cls(None, ("127.0.0.1", 0), None)
    method = str(req.get("method", "GET")).upper()
    __flm_init_handler_request(
        h, method, req.get("path", "/"), req.get("headers", []), req.get("body", b"")
    )
    method_attr = "do_" + method
    if not hasattr(h, method_attr):
        is_simple = hasattr(h, "__flm_http_base__") and h.__flm_http_base__ == "simple"
        if method in ("GET", "HEAD") and is_simple:
            return {"fallthrough": True}
        msg = ("501 Unsupported method (" + method + ")").encode("utf-8")
        return {
            "fallthrough": False,
            "status": 501,
            "headers": [["Content-Type", "text/plain; charset=utf-8"]],
            "body": msg,
        }
    fn = getattr(h, method_attr)
    ret = fn()
    if h._flm_static_fallthrough or ret == __FLM_STATIC_FALLTHROUGH_SENTINEL:
        return {"fallthrough": True}
    status = int(h._flm_status) if h._flm_status is not None else 200
    return {
        "fallthrough": False,
        "status": status,
        "headers": h._flm_resp_headers,
        "body": h.wfile.getvalue(),
    }


class HTTPServer:
    def __init__(self, server_address, RequestHandlerClass=None, directory=None):
        host = "127.0.0.1"
        port = 0
        if isinstance(server_address, (list, tuple)) and len(server_address) >= 2:
            host = str(server_address[0])
            port = int(server_address[1])
        elif isinstance(server_address, int):
            port = int(server_address)
        if directory is None and RequestHandlerClass is not None:
            if hasattr(RequestHandlerClass, "keywords") and isinstance(RequestHandlerClass.keywords, dict):
                kw_dir = RequestHandlerClass.keywords.get("directory")
                if kw_dir is not None:
                    directory = kw_dir
                if hasattr(RequestHandlerClass, "func"):
                    RequestHandlerClass = RequestHandlerClass.func
            elif hasattr(RequestHandlerClass, "directory") and RequestHandlerClass.directory is not None:
                directory = RequestHandlerClass.directory
        self.directory = str(directory) if directory is not None else "."
        self.host = host
        self.RequestHandlerClass = RequestHandlerClass
        handler_index = -1
        if __flm_is_custom_http_handler(RequestHandlerClass):
            handler_index = len(__FLM_HTTP_HANDLER_REGISTRY)
            __FLM_HTTP_HANDLER_REGISTRY.append(RequestHandlerClass)
        res = __flm_http_server_start(host, port, self.directory, handler_index)
        if isinstance(res, dict):
            self._server_id = str(res.get("server_id", ""))
            self.server_port = int(res.get("port", port))
            self.server_address = ("127.0.0.1", self.server_port)
            self.server_name = "127.0.0.1"
            self.url = str(res.get("url", "http://127.0.0.1:" + str(self.server_port)))
            self.base_url = str(res.get("base_url", "http://127.0.0.1:" + str(self.server_port)))
            self.is_serving = bool(res.get("is_serving", True))
            root_hint = res.get("root_hint")
            if root_hint:
                print(str(root_hint))
        else:
            self._server_id = ""
            self.server_port = port
            self.server_address = ("127.0.0.1", port)
            self.server_name = "127.0.0.1"
            self.url = "http://127.0.0.1:" + str(port)
            self.base_url = "http://127.0.0.1:" + str(port)
            self.is_serving = True
        self._serve_forever_called = False

    def serve_forever(self, poll_interval=0.5):
        self._serve_forever_called = True
        return self.url

    def serve(self):
        self._serve_forever_called = True
        return self.url

    def handle_request(self):
        return None

    def server_close(self):
        if self._server_id:
            __flm_http_server_stop(self._server_id)
            self.is_serving = False

    def shutdown(self):
        self.server_close()

    def close(self):
        self.server_close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if not self._serve_forever_called:
            self.server_close()
        return None


ThreadingHTTPServer = HTTPServer


def __flm_http_server_test(
    HandlerClass=SimpleHTTPRequestHandler,
    ServerClass=HTTPServer,
    protocol="HTTP/1.0",
    port=8000,
    bind="127.0.0.1",
    directory=None,
):
    srv = ServerClass((bind, port), HandlerClass, directory=directory)
    print(
        "Serving HTTP on "
        + str(srv.server_address[0])
        + " port "
        + str(srv.server_address[1])
        + " ("
        + str(srv.url)
        + ") ..."
    )
    return srv


def __flm_http_server_serve(port=8000, directory="."):
    return HTTPServer(("127.0.0.1", port), SimpleHTTPRequestHandler, directory=directory)


class __FlmHttpServerModule:
    def __init__(self):
        self.HTTPServer = HTTPServer
        self.ThreadingHTTPServer = ThreadingHTTPServer
        self.SimpleHTTPRequestHandler = SimpleHTTPRequestHandler
        self.BaseHTTPRequestHandler = BaseHTTPRequestHandler

    def test(
        self,
        HandlerClass=SimpleHTTPRequestHandler,
        ServerClass=HTTPServer,
        protocol="HTTP/1.0",
        port=8000,
        bind="127.0.0.1",
        directory=None,
    ):
        return __flm_http_server_test(
            HandlerClass=HandlerClass,
            ServerClass=ServerClass,
            protocol=protocol,
            port=port,
            bind=bind,
            directory=directory,
        )

    def serve(self, port=8000, directory="."):
        return __flm_http_server_serve(port=port, directory=directory)


class __FlmHttpModule:
    def __init__(self):
        self.server = __FlmHttpServerModule()
        self.client = None


http = __FlmHttpModule()
http_server = http.server


class __FlmSocketModule:
    def __init__(self):
        self.AF_INET = 2
        self.AF_INET6 = 10
        self.SOCK_STREAM = 1
        self.SOCK_DGRAM = 2
        self.SOL_SOCKET = 1
        self.SO_REUSEADDR = 2

    def gethostname(self):
        return "localhost"

    def gethostbyname(self, host):
        return "127.0.0.1"


socket = __FlmSocketModule()


class __FlmSocketserverModule:
    def __init__(self):
        self.TCPServer = HTTPServer
        self.ThreadingTCPServer = HTTPServer
        self.BaseServer = HTTPServer
        self.BaseRequestHandler = SimpleHTTPRequestHandler
        self.StreamRequestHandler = SimpleHTTPRequestHandler


socketserver = __FlmSocketserverModule()


class __FlmThread:
    def __init__(self, group=None, target=None, name=None, args=(), kwargs=None, daemon=None):
        self._target = target
        self._args = tuple(args) if args is not None else ()
        self._kwargs = dict(kwargs) if kwargs is not None else {}
        self.name = str(name) if name is not None else "Thread-1"
        self.daemon = bool(daemon) if daemon is not None else False
        self._alive = False

    def start(self):
        self._alive = True
        if self._target is not None:
            self._target(*self._args, **self._kwargs)
        self._alive = False

    def run(self):
        self.start()

    def join(self, timeout=None):
        return None

    def is_alive(self):
        return self._alive


class __FlmLock:
    def __init__(self):
        self._held = False

    def acquire(self, blocking=True, timeout=-1):
        self._held = True
        return True

    def release(self):
        self._held = False

    def locked(self):
        return self._held

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()
        return None


class __FlmEvent:
    def __init__(self):
        self._flag = False

    def set(self):
        self._flag = True

    def clear(self):
        self._flag = False

    def is_set(self):
        return self._flag

    def wait(self, timeout=None):
        return self._flag


class __FlmThreadingModule:
    def __init__(self):
        self.Thread = __FlmThread
        self.Lock = __FlmLock
        self.RLock = __FlmLock
        self.Event = __FlmEvent


threading = __FlmThreadingModule()


class __FlmUrlopenResponse:
    def __init__(self, resp):
        self.status = int(resp.status_code)
        self.code = self.status
        self.url = str(resp.url)
        self.headers = resp.headers
        self._body = resp.content
        self._pos = 0

    def read(self, amt=None):
        if amt is None or int(amt) < 0:
            chunk = self._body[self._pos:]
            self._pos = len(self._body)
            return chunk
        n = int(amt)
        end = self._pos + n
        if end > len(self._body):
            end = len(self._body)
        chunk = self._body[self._pos:end]
        self._pos = end
        return chunk

    def getcode(self):
        return self.status

    def geturl(self):
        return self.url

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


class __FlmUrllibRequest:
    def __init__(self, url, data=None, headers=None, method=None):
        self.full_url = str(url)
        self.data = data
        self.headers = dict(headers) if headers is not None else {}
        self.method = method


def __flm_urlopen(url, data=None, timeout=None):
    target = str(url)
    body = data
    req_headers = None
    req_method = None
    if hasattr(url, "full_url"):
        target = url.full_url
        if body is None:
            body = url.data
        if hasattr(url, "headers") and url.headers:
            req_headers = dict(url.headers)
        if hasattr(url, "method") and url.method:
            req_method = str(url.method).upper()
    if req_method is not None or req_headers is not None:
        method = req_method if req_method is not None else ("POST" if body is not None else "GET")
        if body is not None and req_headers is not None:
            resp = __virtual_requests_request(method, target, data=body, headers=req_headers)
        elif body is not None:
            resp = __virtual_requests_request(method, target, data=body)
        elif req_headers is not None:
            resp = __virtual_requests_request(method, target, headers=req_headers)
        else:
            resp = __virtual_requests_request(method, target)
    elif body is None:
        resp = __virtual_requests_get(target)
    else:
        resp = __virtual_requests_post(target, data=body)
    return __FlmUrlopenResponse(resp)


class __FlmUrllibRequestModule:
    def __init__(self):
        self.urlopen = __flm_urlopen
        self.Request = __FlmUrllibRequest


class __FlmParsedUrl:
    def __init__(self, scheme, netloc, path, params, query, fragment):
        self.scheme = scheme
        self.netloc = netloc
        self.path = path
        self.params = params
        self.query = query
        self.fragment = fragment
        self.username = None
        self.password = None
        self.hostname = None
        self.port = None
        hostport = netloc
        if "@" in hostport:
            auth_parts = hostport.rsplit("@", 1)
            userinfo = auth_parts[0]
            hostport = auth_parts[1]
            if ":" in userinfo:
                up = userinfo.split(":", 1)
                self.username = up[0]
                self.password = up[1]
            else:
                self.username = userinfo
        if hostport.startswith("["):
            end_b = hostport.find("]")
            if end_b > 0:
                self.hostname = hostport[1:end_b].lower()
                rest_p = hostport[end_b + 1:]
                if rest_p.startswith(":") and rest_p[1:].isdigit():
                    self.port = int(rest_p[1:])
        elif ":" in hostport:
            hp = hostport.rsplit(":", 1)
            self.hostname = hp[0].lower() if len(hp[0]) > 0 else None
            if hp[1].isdigit():
                self.port = int(hp[1])
        elif len(hostport) > 0:
            self.hostname = hostport.lower()

    def geturl(self):
        out = ""
        if self.scheme:
            out = self.scheme + "://" + self.netloc
        out = out + self.path
        if self.params:
            out = out + ";" + self.params
        if self.query:
            out = out + "?" + self.query
        if self.fragment:
            out = out + "#" + self.fragment
        return out


def __flm_unquote(s, plus_as_space=False):
    text = str(s)
    if plus_as_space:
        text = text.replace("+", " ")
    if "%" not in text:
        return text
    out = []
    i = 0
    n = len(text)
    hex_chars = "0123456789abcdefABCDEF"
    while i < n:
        if text[i] == "%" and i + 2 < n and text[i + 1] in hex_chars and text[i + 2] in hex_chars:
            raw = []
            while i < n and text[i] == "%" and i + 2 < n and text[i + 1] in hex_chars and text[i + 2] in hex_chars:
                raw.append(int(text[i + 1:i + 3], 16))
                i = i + 3
            out.append(bytes(raw).decode("utf-8", "replace"))
        else:
            out.append(text[i])
            i = i + 1
    return "".join(out)


def __flm_urlparse(url):
    s = str(url)
    fragment = ""
    if "#" in s:
        parts = s.split("#", 1)
        s = parts[0]
        fragment = parts[1]
    query = ""
    if "?" in s:
        parts = s.split("?", 1)
        s = parts[0]
        query = parts[1]
    scheme = ""
    netloc = ""
    if "://" in s:
        sp = s.split("://", 1)
        scheme = sp[0].lower()
        rest = sp[1]
        if "/" in rest:
            np = rest.split("/", 1)
            netloc = np[0]
            s = "/" + np[1]
        else:
            netloc = rest
            s = ""
    return __FlmParsedUrl(scheme, netloc, s, "", query, fragment)


def __flm_parse_qs(qs, keep_blank_values=False):
    res = {}
    raw = str(qs)
    if raw.startswith("?"):
        raw = raw[1:]
    if len(raw) == 0:
        return res
    for pair in raw.split("&"):
        if len(pair) == 0:
            continue
        if "=" in pair:
            kv = pair.split("=", 1)
            k = __flm_unquote(kv[0], True)
            v = __flm_unquote(kv[1], True)
        else:
            if not keep_blank_values:
                continue
            k = __flm_unquote(pair, True)
            v = ""
        if len(v) == 0 and not keep_blank_values:
            continue
        if k not in res:
            res[k] = []
        res[k].append(v)
    return res


__FLM_URL_ALWAYS_SAFE = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-~"
__FLM_HEX_UPPER = "0123456789ABCDEF"


def __flm_quote(s, safe="/", plus_for_space=False):
    raw = s if isinstance(s, bytes) else str(s).encode("utf-8")
    safe_str = __FLM_URL_ALWAYS_SAFE + (str(safe) if safe is not None else "")
    out = []
    for b in raw:
        ch = chr(b) if b < 128 else ""
        if plus_for_space and b == 32:
            out.append("+")
        elif len(ch) == 1 and ch in safe_str:
            out.append(ch)
        else:
            out.append("%" + __FLM_HEX_UPPER[(b >> 4) & 0xF] + __FLM_HEX_UPPER[b & 0xF])
    return "".join(out)


def __flm_urlencode(query, doseq=False):
    pairs = []
    if isinstance(query, dict):
        for k in query:
            pairs.append((k, query[k]))
    else:
        for item in query:
            pairs.append((item[0], item[1]))
    encoded = []
    for (k, v) in pairs:
        ek = __flm_quote(k, safe="", plus_for_space=True)
        if doseq and isinstance(v, (list, tuple)):
            for elem in v:
                encoded.append(ek + "=" + __flm_quote(elem, safe="", plus_for_space=True))
        else:
            encoded.append(ek + "=" + __flm_quote(v, safe="", plus_for_space=True))
    return "&".join(encoded)


def __flm_parse_qsl(qs, keep_blank_values=False):
    out = []
    raw = str(qs)
    if raw.startswith("?"):
        raw = raw[1:]
    if len(raw) == 0:
        return out
    for pair in raw.split("&"):
        if len(pair) == 0:
            continue
        if "=" in pair:
            kv = pair.split("=", 1)
            k = __flm_unquote(kv[0], True)
            v = __flm_unquote(kv[1], True)
        else:
            if not keep_blank_values:
                continue
            k = __flm_unquote(pair, True)
            v = ""
        if len(v) == 0 and not keep_blank_values:
            continue
        out.append((k, v))
    return out


class __FlmUrllibParseModule:
    def __init__(self):
        self.urlparse = __flm_urlparse
        self.urlsplit = __flm_urlparse
        self.parse_qs = __flm_parse_qs
        self.parse_qsl = __flm_parse_qsl
        self.unquote = __flm_unquote
        self.unquote_plus = lambda s: __flm_unquote(s, True)
        self.quote = lambda s, safe="/": __flm_quote(s, safe=safe, plus_for_space=False)
        self.quote_plus = lambda s, safe="": __flm_quote(s, safe=safe, plus_for_space=True)
        self.urlencode = __flm_urlencode


class __FlmUrllibModule:
    def __init__(self):
        self.request = __FlmUrllibRequestModule()
        self.parse = __FlmUrllibParseModule()


urllib = __FlmUrllibModule()


class __FlmHttpClientConnection:
    def __init__(self, host, port=None, timeout=None, scheme="http"):
        raw_host = str(host).strip()
        if ":" in raw_host and port is None:
            parts = raw_host.rsplit(":", 1)
            self.host = parts[0]
            self.port = int(parts[1])
        else:
            self.host = raw_host
            self.port = int(port) if port is not None else (443 if scheme == "https" else 80)
        self.scheme = scheme
        self.timeout = timeout
        self._last_response = None

    def request(self, method, url, body=None, headers=None):
        path = str(url) if str(url).startswith("/") else ("/" + str(url))
        target = self.scheme + "://" + self.host + ":" + str(self.port) + path
        hdrs = dict(headers) if headers is not None else {}
        req = __FlmUrllibRequest(target, data=body, headers=hdrs, method=str(method).upper())
        self._last_response = __flm_urlopen(req, timeout=self.timeout)

    def getresponse(self):
        if self._last_response is None:
            raise RuntimeError("ResponseNotReady: call request() before getresponse()")
        resp = self._last_response
        self._last_response = None
        return resp

    def close(self):
        self._last_response = None


def __flm_https_connection(host, port=None, timeout=None, **kwargs):
    return __FlmHttpClientConnection(host, port=port, timeout=timeout, scheme="https")


class __FlmHttpClientModule:
    def __init__(self):
        self.HTTPConnection = __FlmHttpClientConnection
        self.HTTPSConnection = __flm_https_connection
        self.HTTPResponse = __FlmUrlopenResponse


http.client = __FlmHttpClientModule()
http_client = http.client

