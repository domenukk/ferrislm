# Sandboxed builtin compatibility shims (`bytearray`, `len`, `__flm_bool`, `callable`, `globals`)
# concatenated into `PYTHON_STDLIB_RUNTIME_SOURCE` for the embedded Monty Python runtime.


def __flm_coerce_byte(val):
    iv = int(val)
    if iv < 0 or iv > 255:
        raise ValueError("byte must be in range(0, 256)")
    return iv


try:
    __flm_builtin_len
except NameError:
    __flm_builtin_len = len
try:
    __flm_builtin_bool
except NameError:
    __flm_builtin_bool = bool
try:
    __flm_host_callable
except NameError:
    __flm_host_callable = callable
__FLM_BOOL_MISSING = object
globals = locals


def __flm_to_byte_list(val):
    if isinstance(val, bytearray):
        return list(val._data)
    if isinstance(val, bytes):
        return [b for b in val]
    return [__flm_coerce_byte(x) for x in val]


class bytearray:
    def __init__(self, source=b"", encoding=None):
        if isinstance(source, int):
            if source < 0:
                raise ValueError("negative count")
            self._data = [0] * source
        elif isinstance(source, str):
            self._data = [b for b in source.encode(encoding if encoding is not None else "utf-8")]
        else:
            self._data = __flm_to_byte_list(source)

    def fromhex(first, second=None):
        return bytearray(bytes.fromhex(first if second is None else second))

    def __len__(self):
        return __flm_builtin_len(self._data)

    def __bool__(self):
        return __flm_builtin_len(self._data) > 0

    def __getitem__(self, idx):
        return bytearray(self._data[idx]) if isinstance(idx, slice) else self._data[idx]

    def __setitem__(self, idx, val):
        if isinstance(idx, slice):
            self._data[idx] = __flm_to_byte_list(val)
        else:
            self._data[idx] = __flm_coerce_byte(val)

    def __delitem__(self, idx):
        if isinstance(idx, slice):
            self._data[idx] = []
        else:
            self._data.pop(int(idx))

    def __iter__(self):
        return iter(self._data)

    def __bytes__(self):
        return bytes(self._data)

    def __contains__(self, sub):
        if isinstance(sub, int):
            return __flm_coerce_byte(sub) in self._data
        if isinstance(sub, (bytes, bytearray)):
            needle = bytes(sub._data) if isinstance(sub, bytearray) else sub
            return needle in bytes(self._data)
        raise TypeError("a bytes-like object or int is required")

    def __add__(self, other):
        if isinstance(other, (bytes, bytearray)):
            return bytearray(self._data + __flm_to_byte_list(other))
        raise TypeError("can't concat to bytearray")

    def __radd__(self, other):
        if isinstance(other, bytes):
            return other + bytes(self._data)
        if isinstance(other, bytearray):
            return bytearray(other._data + self._data)
        raise TypeError("can't concat to bytearray")

    def __iadd__(self, other):
        self.extend(other)
        return self

    def __mul__(self, count):
        return bytearray(self._data * max(0, int(count)))

    def __rmul__(self, count):
        return bytearray(self._data * max(0, int(count)))

    def __imul__(self, count):
        self._data = self._data * max(0, int(count))
        return self

    def __eq__(self, other):
        if isinstance(other, bytearray):
            return self._data == other._data
        if isinstance(other, bytes):
            return bytes(self._data) == other
        return False

    def __repr__(self):
        return "bytearray(" + repr(bytes(self._data)) + ")"

    def append(self, val):
        self._data.append(__flm_coerce_byte(val))

    def insert(self, idx, val):
        self._data.insert(int(idx), __flm_coerce_byte(val))

    def pop(self, idx=-1):
        return self._data.pop(int(idx))

    def remove(self, val):
        self._data.remove(__flm_coerce_byte(val))

    def reverse(self):
        self._data.reverse()

    def extend(self, iterable):
        self._data.extend(__flm_to_byte_list(iterable))

    def clear(self):
        self._data = []

    def copy(self):
        return bytearray(self._data)

    def decode(self, encoding="utf-8", errors="strict"):
        return bytes(self._data).decode(encoding, errors)

    def hex(self):
        return bytes(self._data).hex()

    def startswith(self, prefix):
        p = bytes(prefix._data) if isinstance(prefix, bytearray) else prefix
        return bytes(self._data).startswith(p)

    def endswith(self, suffix):
        s = bytes(suffix._data) if isinstance(suffix, bytearray) else suffix
        return bytes(self._data).endswith(s)

    def find(self, sub, start=0):
        needle = (
            bytes(sub._data)
            if isinstance(sub, bytearray)
            else (bytes([sub]) if isinstance(sub, int) else sub)
        )
        return bytes(self._data).find(needle, start)

    def count(self, sub):
        needle = (
            bytes(sub._data)
            if isinstance(sub, bytearray)
            else (bytes([sub]) if isinstance(sub, int) else sub)
        )
        return bytes(self._data).count(needle)

    def replace(self, old, new, count=-1):
        o = bytes(old._data) if isinstance(old, bytearray) else old
        n = bytes(new._data) if isinstance(new, bytearray) else new
        return bytearray(bytes(self._data).replace(o, n, count))

    def split(self, sep=None, maxsplit=-1):
        s = bytes(sep._data) if isinstance(sep, bytearray) else sep
        return [bytearray(part) for part in bytes(self._data).split(s, maxsplit)]

    def strip(self, chars=None):
        c = bytes(chars._data) if isinstance(chars, bytearray) else chars
        return bytearray(bytes(self._data).strip(c))


def len(obj):
    if isinstance(obj, bytearray):
        return __flm_builtin_len(obj._data)
    try:
        return __flm_builtin_len(obj)
    except TypeError:
        if hasattr(obj, "__len__"):
            return obj.__len__()
        raise


def __flm_bool(obj=__FLM_BOOL_MISSING):
    if obj is __FLM_BOOL_MISSING:
        return False
    if hasattr(obj, "__bool__"):
        res = obj.__bool__()
        if not isinstance(res, bool):
            raise TypeError(f"__bool__ should return bool, returned {type(res).__name__}")
        return res
    if hasattr(obj, "__len__"):
        return len(obj) > 0
    return __flm_builtin_bool(obj)


def callable(obj):
    if isinstance(obj, type) or hasattr(obj, "__call__"):
        return True
    return __flm_host_callable(obj)
