# Sandboxed standard library module definitions for the embedded Monty Python runtime.
# Loaded at compile time via `include_str!("python_stdlib_runtime.py")` when imported by a script.


class __FlmHashObj:
    def __init__(self, algo, data=b""):
        self._algo = algo
        self.name = algo
        self.block_size = 64
        if algo == "md5":
            self.digest_size = 16
        elif algo == "sha1":
            self.digest_size = 20
        else:
            self.digest_size = 32
        self._buf = self._coerce_bytes(data)

    def _coerce_bytes(self, data):
        if isinstance(data, bytes):
            return data
        if data is None:
            return b""
        if isinstance(data, str):
            return data.encode("utf-8")
        if isinstance(data, bytearray):
            return bytes(data._data)
        return bytes(data)

    def update(self, more):
        self._buf = self._buf + self._coerce_bytes(more)

    def copy(self):
        return __FlmHashObj(self._algo, self._buf)

    def hexdigest(self):
        if self._algo == "md5":
            return __hashlib_md5_hex(self._buf)
        if self._algo == "sha1":
            return __hashlib_sha1_hex(self._buf)
        return __hashlib_sha256_hex(self._buf)

    def digest(self):
        return bytes.fromhex(self.hexdigest())


def sha256(data=b""):
    return __FlmHashObj("sha256", data)


def md5(data=b""):
    return __FlmHashObj("md5", data)


def sha1(data=b""):
    return __FlmHashObj("sha1", data)


class __FlmHashlibModule:
    def sha256(self, data=b""):
        return __FlmHashObj("sha256", data)

    def md5(self, data=b""):
        return __FlmHashObj("md5", data)

    def sha1(self, data=b""):
        return __FlmHashObj("sha1", data)


hashlib = __FlmHashlibModule()


def __flm_parse_csv_line(line, delimiter=","):
    out = []
    cur = []
    in_quotes = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == '"':
            if in_quotes and i + 1 < n and line[i + 1] == '"':
                cur.append('"')
                i = i + 2
                continue
            in_quotes = not in_quotes
        elif ch == delimiter and not in_quotes:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i = i + 1
    out.append("".join(cur))
    return out


def __flm_csv_lines(source):
    if isinstance(source, list) or isinstance(source, tuple):
        return [str(l).rstrip("\r\n") for l in source if len(str(l).rstrip("\r\n")) > 0]
    if isinstance(source, str):
        return [l for l in source.splitlines() if len(l) > 0]
    text = source.read()
    return [l for l in text.splitlines() if len(l) > 0]


def reader(source, delimiter=","):
    rows = []
    for line in __flm_csv_lines(source):
        rows.append(__flm_parse_csv_line(line, delimiter))
    return rows


def DictReader(source, fieldnames=None, restkey=None, restval=None, delimiter=","):
    lines = __flm_csv_lines(source)
    if len(lines) == 0:
        return []
    start_idx = 0
    if fieldnames is None:
        fieldnames = __flm_parse_csv_line(lines[0], delimiter)
        start_idx = 1
    rows = []
    field_len = len(fieldnames)
    for line in lines[start_idx:]:
        vals = __flm_parse_csv_line(line, delimiter)
        row = {}
        for idx in range(field_len):
            row[fieldnames[idx]] = vals[idx] if idx < len(vals) else restval
        if len(vals) > field_len:
            row[restkey] = vals[field_len:]
        rows.append(row)
    return rows


class __FlmCsvWriter:
    def __init__(self, fp, delimiter=","):
        self._fp = fp
        self._delim = delimiter

    def _fmt(self, val):
        s = "" if val is None else str(val)
        if self._delim in s or '"' in s or "\n" in s or "\r" in s:
            return '"' + s.replace('"', '""') + '"'
        return s

    def writerow(self, row):
        line = self._delim.join([self._fmt(v) for v in row]) + "\n"
        self._fp.write(line)

    def writerows(self, rows):
        for r in rows:
            self.writerow(r)


class __FlmCsvDictWriter:
    def __init__(self, fp, fieldnames, delimiter=","):
        self._writer = __FlmCsvWriter(fp, delimiter)
        self.fieldnames = list(fieldnames)

    def writeheader(self):
        self._writer.writerow(self.fieldnames)

    def writerow(self, row_dict):
        self._writer.writerow([row_dict.get(k, "") for k in self.fieldnames])

    def writerows(self, row_dicts):
        for d in row_dicts:
            self.writerow(d)


def writer(fp, delimiter=","):
    return __FlmCsvWriter(fp, delimiter)


def DictWriter(fp, fieldnames, delimiter=","):
    return __FlmCsvDictWriter(fp, fieldnames, delimiter)


class __FlmCsvModule:
    def reader(self, source, delimiter=","):
        return reader(source, delimiter)

    def DictReader(self, source, fieldnames=None, restkey=None, restval=None, delimiter=","):
        return DictReader(
            source,
            fieldnames=fieldnames,
            restkey=restkey,
            restval=restval,
            delimiter=delimiter,
        )

    def writer(self, fp, delimiter=","):
        return writer(fp, delimiter)

    def DictWriter(self, fp, fieldnames, delimiter=","):
        return DictWriter(fp, fieldnames, delimiter)


csv = __FlmCsvModule()


class __FlmRandomModule:
    def __init__(self):
        self._state = 123456789

    def seed(self, val=None):
        if val is None:
            self._state = 123456789
        elif isinstance(val, int):
            self._state = (val & 0x7FFFFFFF) or 1
        else:
            acc = 2166136261
            raw = val if isinstance(val, bytes) else str(val).encode("utf-8")
            for b in raw:
                acc = ((acc ^ b) * 16777619) & 0x7FFFFFFF
            self._state = acc or 1

    def _next_u31(self):
        self._state = (1103515245 * self._state + 12345) & 0x7FFFFFFF
        return self._state

    def random(self):
        return self._next_u31() / 2147483648.0

    def uniform(self, a, b):
        return a + (b - a) * self.random()

    def randrange(self, start, stop=None, step=1):
        if stop is None:
            if start <= 0:
                raise ValueError("empty range for randrange()")
            return self._next_u31() % start
        if step == 0:
            raise ValueError("zero step for randrange()")
        width = stop - start
        if step > 0:
            n = (width + step - 1) // step
        else:
            n = (width + step + 1) // step
        if n <= 0:
            raise ValueError("empty range for randrange()")
        return start + step * (self._next_u31() % n)

    def randint(self, a, b):
        if a > b:
            raise ValueError("empty range for randrange()")
        span = (b - a) + 1
        if span == 1:
            return a
        return a + (self._next_u31() % span)

    def choice(self, seq):
        items = list(seq)
        if len(items) == 0:
            raise IndexError("Cannot choose from an empty sequence")
        return items[self.randint(0, len(items) - 1)]

    def shuffle(self, seq):
        n = len(seq)
        for i in range(n - 1, 0, -1):
            j = self.randint(0, i)
            tmp = seq[i]
            seq[i] = seq[j]
            seq[j] = tmp

    def sample(self, population, k):
        items = list(population)
        if k < 0 or k > len(items):
            raise ValueError("Sample larger than population or is negative")
        self.shuffle(items)
        return items[:k]


random = __FlmRandomModule()
randint = random.randint
randrange = random.randrange
uniform = random.uniform
choice = random.choice
shuffle = random.shuffle
sample = random.sample
seed = random.seed


def mean(data):
    xs = list(data)
    if len(xs) == 0:
        raise ValueError("mean requires at least one data point")
    return sum(xs) / float(len(xs))


def median(data):
    xs = sorted(list(data))
    n = len(xs)
    if n == 0:
        raise ValueError("no median for empty data")
    mid = n // 2
    if n % 2 == 1:
        return xs[mid]
    return (xs[mid - 1] + xs[mid]) / 2.0


def pvariance(data):
    xs = list(data)
    if len(xs) == 0:
        raise ValueError("pvariance requires at least one data point")
    m = mean(xs)
    return sum([(x - m) * (x - m) for x in xs]) / float(len(xs))


def pstdev(data):
    return pvariance(data) ** 0.5


def variance(data):
    xs = list(data)
    if len(xs) < 2:
        raise ValueError("variance requires at least two data points")
    m = mean(xs)
    return sum([(x - m) * (x - m) for x in xs]) / float(len(xs) - 1)


def stdev(data):
    return variance(data) ** 0.5


class __FlmStatsModule:
    def mean(self, data):
        return mean(data)

    def median(self, data):
        return median(data)

    def pvariance(self, data):
        return pvariance(data)

    def pstdev(self, data):
        return pstdev(data)

    def variance(self, data):
        return variance(data)

    def stdev(self, data):
        return stdev(data)


statistics = __FlmStatsModule()


class __FlmStdin:
    def __init__(self, initial_text):
        self._text = initial_text
        self._lines = None

    def _ensure_lines(self):
        if self._lines is None:
            if self._text == "":
                self._lines = []
            else:
                parts = self._text.split("\n")
                res = []
                n = len(parts)
                for i in range(n):
                    if i < n - 1:
                        res.append(parts[i] + "\n")
                    elif parts[i] != "":
                        res.append(parts[i])
                self._lines = res
        return self._lines

    def read(self):
        return self._text

    def readlines(self):
        return list(self._ensure_lines())

    def readline(self):
        lines = self._ensure_lines()
        if len(lines) == 0:
            return ""
        first = lines[0]
        self._lines = lines[1:]
        return first

    def __iter__(self):
        return iter(self._ensure_lines())


class __FlmStdout:
    def write(self, text):
        s = str(text)
        print(s, end="")
        return len(s)

    def flush(self):
        return None


__FLM_CLEAN_EXIT_MARKER = "__flm_clean_exit__:0"


class __FlmSysModule:
    def __init__(self):
        try:
            _raw_argv = inputs.get("argv") if isinstance(inputs, dict) else None
        except NameError:
            _raw_argv = None
        if isinstance(_raw_argv, list) and len(_raw_argv) > 0:
            self.argv = [str(a) for a in _raw_argv]
        else:
            self.argv = [""]
        self.path = [".", "/workspace", "/app"]
        self.stdin = __FlmStdin("")
        self.stdout = __FlmStdout()
        self.stderr = __FlmStdout()
        self.platform = "linux"
        self.version = "3.12.0 (monty)"

    def exit(self, code=0):
        if code is None or code == 0:
            raise SystemExit(__FLM_CLEAN_EXIT_MARKER)
        raise SystemExit(str(code))


sys = __FlmSysModule()



def __os_path_expanduser(path):
    s = str(path)
    if s == "~":
        return "/workspace"
    if s.startswith("~/"):
        return "/workspace/" + s[2:]
    return s


def __os_path_relpath(path, start="."):
    abs_target = __os_path_abspath(str(path))
    abs_start = __os_path_abspath(str(start))
    t_parts = [p for p in abs_target.split("/") if len(p) > 0]
    s_parts = [p for p in abs_start.split("/") if len(p) > 0]
    common = 0
    while common < len(t_parts) and common < len(s_parts) and t_parts[common] == s_parts[common]:
        common = common + 1
    up_count = len(s_parts) - common
    rel_parts = [".."] * up_count + t_parts[common:]
    if len(rel_parts) == 0:
        return "."
    return "/".join(rel_parts)


class __FlmTimedelta:
    def __init__(self, days=0, seconds=0, microseconds=0, milliseconds=0, minutes=0, hours=0, weeks=0):
        total = (
            float(weeks) * 604800.0
            + float(days) * 86400.0
            + float(hours) * 3600.0
            + float(minutes) * 60.0
            + float(seconds)
            + float(milliseconds) / 1000.0
            + float(microseconds) / 1000000.0
        )
        self._total_seconds = total
        self.days = int(total // 86400.0)
        rem = total - (self.days * 86400.0)
        self.seconds = int(rem)
        self.microseconds = int((rem - self.seconds) * 1000000.0)

    def total_seconds(self):
        return self._total_seconds

    def __str__(self):
        return str(self.days) + " days, " + str(self.seconds) + "s"


class __FlmTimezoneObj:
    def __init__(self, name="UTC"):
        self.name = name

    def tzname(self, dt=None):
        return self.name


class __FlmTimezoneNamespace:
    def __init__(self):
        self.utc = __FlmTimezoneObj("UTC")


timezone = __FlmTimezoneNamespace()


def timedelta(days=0, seconds=0, microseconds=0, milliseconds=0, minutes=0, hours=0, weeks=0):
    return __FlmTimedelta(days, seconds, microseconds, milliseconds, minutes, hours, weeks)


class __FlmDatetimeObj:
    def __init__(self, ts=None, iso_str=None):
        if ts is None:
            ts = __time_time()
        self._ts = float(ts)
        if iso_str is None:
            iso_str = __time_strftime("%Y-%m-%dT%H:%M:%SZ", self._ts)
        self._iso = str(iso_str)
        # Parse YYYY-MM-DDTHH:MM:SSZ components
        s = self._iso.replace("Z", "")
        date_part = s.split("T")[0] if "T" in s else s.split(" ")[0]
        time_part = s.split("T")[1] if "T" in s else (s.split(" ")[1] if " " in s else "00:00:00")
        d_tokens = date_part.split("-")
        t_tokens = time_part.split(":")
        self.year = int(d_tokens[0]) if len(d_tokens) > 0 and d_tokens[0].isdigit() else 1970
        self.month = int(d_tokens[1]) if len(d_tokens) > 1 and d_tokens[1].isdigit() else 1
        self.day = int(d_tokens[2]) if len(d_tokens) > 2 and d_tokens[2].isdigit() else 1
        self.hour = int(t_tokens[0]) if len(t_tokens) > 0 and t_tokens[0].isdigit() else 0
        self.minute = int(t_tokens[1]) if len(t_tokens) > 1 and t_tokens[1].isdigit() else 0
        sec_str = t_tokens[2].split(".")[0] if len(t_tokens) > 2 else "0"
        self.second = int(sec_str) if sec_str.isdigit() else 0

    def timestamp(self):
        return self._ts

    def isoformat(self):
        return self._iso

    def strftime(self, fmt="%Y-%m-%dT%H:%M:%SZ"):
        return __time_strftime(fmt, self._ts)

    def date(self):
        return self._iso.split("T")[0]

    def __add__(self, delta):
        if hasattr(delta, "total_seconds"):
            return __FlmDatetimeObj(self._ts + delta.total_seconds())
        return self

    def __sub__(self, other):
        if hasattr(other, "total_seconds"):
            return __FlmDatetimeObj(self._ts - other.total_seconds())
        if hasattr(other, "timestamp"):
            return __FlmTimedelta(seconds=self._ts - other.timestamp())
        return self

    def __lt__(self, other):
        return self._ts < other._ts if hasattr(other, "_ts") else False

    def __le__(self, other):
        return self._ts <= other._ts if hasattr(other, "_ts") else False

    def __gt__(self, other):
        return self._ts > other._ts if hasattr(other, "_ts") else False

    def __ge__(self, other):
        return self._ts >= other._ts if hasattr(other, "_ts") else False

    def __eq__(self, other):
        return self._ts == other._ts if hasattr(other, "_ts") else False

    def __ne__(self, other):
        return self._ts != other._ts if hasattr(other, "_ts") else True

    def __str__(self):
        return self._iso


def __flm_make_datetime(year, month, day, hour=0, minute=0, second=0, microsecond=0, tzinfo=None):
    iso = (
        str(int(year)).zfill(4) + "-" + str(int(month)).zfill(2) + "-" + str(int(day)).zfill(2)
        + "T" + str(int(hour)).zfill(2) + ":" + str(int(minute)).zfill(2) + ":" + str(int(second)).zfill(2) + "Z"
    )
    ts = __time_parse_iso(iso) + (float(microsecond) / 1000000.0)
    return __FlmDatetimeObj(ts, iso)


class __FlmDatetimeClassNamespace:
    def __call__(self, year, month, day, hour=0, minute=0, second=0, microsecond=0, tzinfo=None):
        return __flm_make_datetime(year, month, day, hour, minute, second, microsecond, tzinfo)

    def now(self, tz=None):
        return __FlmDatetimeObj(__time_time())

    def utcnow(self):
        return __FlmDatetimeObj(__time_time())

    def fromtimestamp(self, ts, tz=None):
        return __FlmDatetimeObj(float(ts))

    def fromisoformat(self, iso_string):
        raw = str(iso_string)
        parsed_ts = __time_parse_iso(raw)
        return __FlmDatetimeObj(parsed_ts, raw)


__FlmDatetimeClass = __FlmDatetimeClassNamespace()


class __FlmDateClassNamespace:
    def __call__(self, year, month, day):
        return __flm_make_datetime(year, month, day)

    def today(self):
        return __FlmDatetimeObj(__time_time())

    def fromisoformat(self, iso_string):
        raw = str(iso_string)
        parsed_ts = __time_parse_iso(raw)
        return __FlmDatetimeObj(parsed_ts, raw)


__FlmDateClass = __FlmDateClassNamespace()


class __FlmDatetimeModule:
    def __init__(self):
        self.datetime = __FlmDatetimeClass
        self.date = __FlmDateClass
        self.timezone = timezone
        self.timedelta = timedelta

    def __call__(self, year, month, day, hour=0, minute=0, second=0, microsecond=0, tzinfo=None):
        return __flm_make_datetime(year, month, day, hour, minute, second, microsecond, tzinfo)

    def now(self, tz=None):
        return __FlmDatetimeClass.now(tz)

    def utcnow(self):
        return __FlmDatetimeClass.utcnow()

    def fromtimestamp(self, ts, tz=None):
        return __FlmDatetimeClass.fromtimestamp(ts, tz)

    def fromisoformat(self, iso_string):
        return __FlmDatetimeClass.fromisoformat(iso_string)


datetime = __FlmDatetimeModule()


PIPE = -1
STDOUT = -2
DEVNULL = -3


__FLM_SHELL_UNSAFE_CHARS = " \t\r\n\"'\\;|&$()<>`*?[]#~!{}="


def __flm_format_shell_cmd(cmd):
    if isinstance(cmd, list) or isinstance(cmd, tuple):
        parts = []
        for item in cmd:
            s = str(item)
            if len(s) == 0:
                parts.append("''")
            else:
                needs_quote = False
                for ch in s:
                    if ch in __FLM_SHELL_UNSAFE_CHARS:
                        needs_quote = True
                        break
                if needs_quote:
                    parts.append("'" + s.replace("'", "'\"'\"'") + "'")
                else:
                    parts.append(s)
        return " ".join(parts)
    return str(cmd)


def __flm_subprocess_exec(cmd, cwd=None, timeout=None):
    cmd_str = __flm_format_shell_cmd(cmd)
    if cwd is not None and timeout is not None:
        res = shell(command=cmd_str, cwd=str(cwd), timeout_secs=int(timeout))
    elif cwd is not None:
        res = shell(command=cmd_str, cwd=str(cwd))
    elif timeout is not None:
        res = shell(command=cmd_str, timeout_secs=int(timeout))
    else:
        res = shell(command=cmd_str)
    if isinstance(res, dict):
        return res
    return {"exit_code": 0, "stdout": str(res), "stderr": ""}


class CompletedProcess:
    def __init__(self, args, returncode, stdout="", stderr=""):
        self.args = args
        self.returncode = int(returncode)
        self.stdout = stdout
        self.stderr = stderr

    def check_returncode(self):
        if self.returncode != 0:
            raise RuntimeError(
                "Command '"
                + str(self.args)
                + "' returned non-zero exit status "
                + str(self.returncode)
                + (": " + str(self.stderr) if self.stderr else "")
            )


class __FlmPopenPipe:
    def __init__(self, text):
        self._text = str(text)

    def read(self):
        return self._text

    def readlines(self):
        if self._text == "":
            return []
        lines = self._text.split("\n")
        if len(lines) > 0 and lines[-1] == "":
            lines = lines[:-1]
        return [l + "\n" for l in lines]

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


class __FlmPopen:
    def __init__(self, args, shell=False, cwd=None, text=True, **kwargs):
        self.args = args
        res = __flm_subprocess_exec(args, cwd=cwd)
        self.returncode = int(res.get("exit_code", 0))
        out_str = str(res.get("stdout", ""))
        err_str = str(res.get("stderr", ""))
        self._stdout_val = out_str if text else out_str.encode("utf-8")
        self._stderr_val = err_str if text else err_str.encode("utf-8")
        self.stdout = __FlmPopenPipe(out_str)
        self.stderr = __FlmPopenPipe(err_str)

    def communicate(self, input=None, timeout=None):
        return (self._stdout_val, self._stderr_val)

    def wait(self, timeout=None):
        return self.returncode

    def poll(self):
        return self.returncode

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


def __flm_subprocess_run(
    args,
    capture_output=True,
    text=True,
    check=False,
    cwd=None,
    timeout=None,
    shell=False,
    **kwargs,
):
    res = __flm_subprocess_exec(args, cwd=cwd, timeout=timeout)
    code = int(res.get("exit_code", 0))
    out_str = str(res.get("stdout", ""))
    err_str = str(res.get("stderr", ""))
    out_val = out_str if text else out_str.encode("utf-8")
    err_val = err_str if text else err_str.encode("utf-8")
    cp = CompletedProcess(args, code, out_val, err_val)
    if check:
        cp.check_returncode()
    return cp


def __flm_subprocess_check_output(args, cwd=None, timeout=None, text=True, shell=False, **kwargs):
    cp = __flm_subprocess_run(
        args,
        capture_output=True,
        text=text,
        check=True,
        cwd=cwd,
        timeout=timeout,
        shell=shell,
    )
    return cp.stdout


def __flm_subprocess_check_call(args, cwd=None, timeout=None, shell=False, **kwargs):
    __flm_subprocess_run(args, check=True, cwd=cwd, timeout=timeout, shell=shell)
    return 0


def __flm_subprocess_call(args, cwd=None, timeout=None, shell=False, **kwargs):
    cp = __flm_subprocess_run(args, check=False, cwd=cwd, timeout=timeout, shell=shell)
    return cp.returncode


def __flm_subprocess_getstatusoutput(cmd):
    cp = __flm_subprocess_run(cmd, capture_output=True, text=True, check=False, shell=True)
    combined = cp.stdout
    if cp.stderr:
        combined = (combined + "\n" + cp.stderr) if combined else cp.stderr
    if combined.endswith("\n"):
        combined = combined[:-1]
    return (cp.returncode, combined)


def __flm_subprocess_getoutput(cmd):
    pair = __flm_subprocess_getstatusoutput(cmd)
    return pair[1]


def __flm_os_system(cmd):
    res = __flm_subprocess_exec(cmd)
    out_str = str(res.get("stdout", ""))
    if len(out_str) > 0:
        print(out_str, end="" if out_str.endswith("\n") else "\n")
    return int(res.get("exit_code", 0))


def __flm_os_popen(cmd, mode="r", buffering=-1):
    res = __flm_subprocess_exec(cmd)
    return __FlmPopenPipe(str(res.get("stdout", "")))


class __FlmSubprocessModule:
    def __init__(self):
        self.PIPE = PIPE
        self.STDOUT = STDOUT
        self.DEVNULL = DEVNULL
        self.CompletedProcess = CompletedProcess
        self.Popen = __FlmPopen

    def run(
        self,
        args,
        capture_output=True,
        text=True,
        check=False,
        cwd=None,
        timeout=None,
        shell=False,
        **kwargs,
    ):
        return __flm_subprocess_run(
            args,
            capture_output=capture_output,
            text=text,
            check=check,
            cwd=cwd,
            timeout=timeout,
            shell=shell,
        )

    def check_output(self, args, cwd=None, timeout=None, text=True, shell=False, **kwargs):
        return __flm_subprocess_check_output(
            args, cwd=cwd, timeout=timeout, text=text, shell=shell
        )

    def check_call(self, args, cwd=None, timeout=None, shell=False, **kwargs):
        return __flm_subprocess_check_call(args, cwd=cwd, timeout=timeout, shell=shell)

    def call(self, args, cwd=None, timeout=None, shell=False, **kwargs):
        return __flm_subprocess_call(args, cwd=cwd, timeout=timeout, shell=shell)

    def getstatusoutput(self, cmd):
        return __flm_subprocess_getstatusoutput(cmd)

    def getoutput(self, cmd):
        return __flm_subprocess_getoutput(cmd)


subprocess = __FlmSubprocessModule()


class __FlmStringIO:
    def __init__(self, initial_value=""):
        self._buf = str(initial_value) if initial_value is not None else ""
        self._pos = 0
        self.closed = False

    def write(self, s):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        text = str(s)
        head = self._buf[:self._pos]
        tail = self._buf[self._pos + len(text):]
        self._buf = head + text + tail
        self._pos = self._pos + len(text)
        return len(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def getvalue(self):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        return self._buf

    def read(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if size is None or size < 0:
            out = self._buf[self._pos:]
            self._pos = len(self._buf)
            return out
        out = self._buf[self._pos:self._pos + size]
        self._pos = self._pos + len(out)
        return out

    def readline(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if self._pos >= len(self._buf):
            return ""
        nl = self._buf.find("\n", self._pos)
        end = len(self._buf) if nl < 0 else nl + 1
        if size is not None and size >= 0 and end - self._pos > size:
            end = self._pos + size
        out = self._buf[self._pos:end]
        self._pos = end
        return out

    def readlines(self):
        lines = []
        while True:
            ln = self.readline()
            if ln == "":
                break
            lines.append(ln)
        return lines

    def seek(self, offset, whence=0):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if whence == 0:
            target = offset
        elif whence == 1:
            target = self._pos + offset
        elif whence == 2:
            target = len(self._buf) + offset
        else:
            raise ValueError("invalid whence")
        if target < 0:
            raise ValueError("negative seek position")
        self._pos = target
        return self._pos

    def tell(self):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        return self._pos

    def truncate(self, size=None):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        target = self._pos if size is None else size
        if target < 0:
            raise ValueError("negative size value")
        self._buf = self._buf[:target]
        return len(self._buf)

    def flush(self):
        pass

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class __FlmBytesIO:
    def __init__(self, initial_bytes=b""):
        if isinstance(initial_bytes, bytes):
            self._buf = initial_bytes
        elif isinstance(initial_bytes, str):
            self._buf = initial_bytes.encode("utf-8")
        elif isinstance(initial_bytes, bytearray):
            self._buf = bytes(initial_bytes._data)
        else:
            self._buf = bytes(initial_bytes)
        self._pos = 0
        self.closed = False

    def write(self, b):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if isinstance(b, bytes):
            chunk = b
        elif isinstance(b, bytearray):
            chunk = bytes(b._data)
        else:
            chunk = bytes(b)
        head = self._buf[:self._pos]
        tail = self._buf[self._pos + len(chunk):]
        self._buf = head + chunk + tail
        self._pos = self._pos + len(chunk)
        return len(chunk)

    def getvalue(self):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        return self._buf

    def read(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if size is None or size < 0:
            out = self._buf[self._pos:]
            self._pos = len(self._buf)
            return out
        out = self._buf[self._pos:self._pos + size]
        self._pos = self._pos + len(out)
        return out

    def seek(self, offset, whence=0):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if whence == 0:
            target = offset
        elif whence == 1:
            target = self._pos + offset
        elif whence == 2:
            target = len(self._buf) + offset
        else:
            raise ValueError("invalid whence")
        if target < 0:
            raise ValueError("negative seek position")
        self._pos = target
        return self._pos

    def tell(self):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        return self._pos

    def flush(self):
        pass

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class __FlmIoModule:
    def StringIO(self, initial_value=""):
        return __FlmStringIO(initial_value)

    def BytesIO(self, initial_bytes=b""):
        return __FlmBytesIO(initial_bytes)


io = __FlmIoModule()


class __FlmMobileModule:
    def poll_events(self, *args, **kwargs):
        return __flm_mobile_poll_events(*args, **kwargs)

    def emit_action(self, *args, **kwargs):
        return __flm_mobile_emit_action(*args, **kwargs)

    def device_info(self, *args, **kwargs):
        return __flm_mobile_device_info(*args, **kwargs)


mobile = __FlmMobileModule()


class __FlmOsPathModule:
    def join(self, a, *rest):
        return __os_path_join(a, *rest)

    def basename(self, p):
        return __os_path_basename(p)

    def dirname(self, p):
        return __os_path_dirname(p)

    def splitext(self, p):
        return __os_path_splitext(p)

    def getsize(self, p):
        return __os_path_getsize(p)

    def abspath(self, p):
        return __os_path_abspath(p)

    def normpath(self, p):
        return __os_path_abspath(p)

    def exists(self, p):
        return __os_path_exists(p)

    def isfile(self, p):
        return __os_path_isfile(p)

    def isdir(self, p):
        return __os_path_isdir(p)

    def relpath(self, p, start="."):
        return __os_path_relpath(p, start)

    def expanduser(self, p):
        return __os_path_expanduser(p)


class __FlmOsModule:
    def __init__(self):
        self.name = "posix"
        self.sep = "/"
        self.linesep = "\n"
        self.environ = {}
        self.path = __FlmOsPathModule()

    def getcwd(self):
        return __os_getcwd()

    def chdir(self, p):
        return __os_chdir(p)

    def listdir(self, p="."):
        return __os_listdir(p)

    def remove(self, p):
        return __os_remove(p)

    def unlink(self, p):
        return __os_remove(p)

    def mkdir(self, p, mode=511):
        return __os_mkdir(p)

    def makedirs(self, p, mode=511, exist_ok=True):
        return __os_mkdir(p)

    def walk(self, top="."):
        return __os_walk(top)

    def rename(self, src, dst):
        return __os_rename(src, dst)

    def replace(self, src, dst):
        return __os_rename(src, dst)

    def getenv(self, key, default=None):
        return __os_getenv(key, default)

    def system(self, cmd):
        return __flm_os_system(cmd)

    def popen(self, cmd, mode="r"):
        return __flm_os_popen(cmd, mode)


os = __FlmOsModule()
posixpath = os.path


class __FlmPartial:
    def __init__(self, func, *args, **kwargs):
        self.func = func
        self.args = tuple(args)
        self.keywords = dict(kwargs) if kwargs is not None else {}

    def __call__(self, *more_args, **more_kwargs):
        merged = dict(self.keywords)
        if more_kwargs:
            for k in more_kwargs:
                merged[k] = more_kwargs[k]
        return self.func(*(self.args + tuple(more_args)), **merged)


class __FlmFunctoolsModule:
    def __init__(self):
        self.partial = __FlmPartial


functools = __FlmFunctoolsModule()


