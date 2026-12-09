"""Candidate generation on the user's own subscriptions (design spec 6.4, "LLM channel"): Claude Code headless on the
Claude subscription until a usage window reaches 80%, then the OpenAI Codex CLI on the ChatGPT account; when neither
can answer, the run stops cleanly and resumes later from its records.

Both providers implement ``GenerationProvider`` (``alphalab.search.generation``): ``generate(request)`` sends
``request.prompt()`` on stdin to the CLI session the user signed in to, asks for ``request.schema`` as structured
output and returns the answer, which ``generation.generate`` checks like any provider's (``parse_response``, then
``check_template``): nothing either CLI writes is trusted without those checks. Each call runs in a fresh empty
folder outside any checkout, with a clean configuration, and without an API key in its environment (``clean_env``
drops every ``ANTHROPIC_*`` and ``OPENAI_*`` variable, ``CODEX_API_KEY`` and the ``CLAUDE_CODE_USE_*`` switches to
other clouds), so a call can only use the signed-in subscription.

Before the prompt is sent, each call asks the CLI for its login under the same environment and folder, and refuses
(``ProviderUnavailable``, nothing sent) any login but the subscription one, including one it cannot read:

- ``ClaudeCli``: ``claude auth status --json`` must say ``loggedIn`` true, ``authMethod`` "claude.ai" and
  ``apiProvider`` "firstParty", with no ``apiKeySource`` other than "none". The call is then ``claude -p
  --output-format stream-json --verbose --max-turns 1 --no-session-persistence --json-schema <schema> --tools ""
  --safe-mode --strict-mcp-config --disable-slash-commands --system-prompt <short>`` (never ``--bare``, which ignores
  the subscription login). Its stream must also hold an init event on the subscription login
  (``apiKeySource`` "none"), else the answer is refused; each ``rate_limit_event`` gives the usage windows'
  utilization (0 to 1), reset time and status.
- ``CodexCli``: ``codex -c cli_auth_credentials_store="file" login status`` must print exactly "Logged in using
  ChatGPT" (Codex can keep a cached API-key login whatever the config). The call is then ``codex -c
  cli_auth_credentials_store="file" exec --json --output-schema <file> -o <file> --ephemeral --skip-git-repo-check
  --sandbox read-only --ignore-user-config --ignore-rules --color never -C <folder> -``. Both name the same
  credential store, so the check reads the login the call will use: the call skips the user's config, where another
  store may be chosen, and the check cannot. Its stream carries no usage windows, so only its limit messages close
  it.

After each call a provider leaves a ``CallReport`` in ``last_report`` (usage windows, token counts, exit status, a
short redacted note). A call that gives no answer raises ``ProviderLimit`` on a limit message ("You've hit your
session limit", "usage limit", "rate limit", "You've used 100% of ...") or a closed window, with the reset time when
known; ``ProviderUnavailable`` when the CLI cannot start, is not signed in, or reports a login other than the
subscription; ``ProviderError`` otherwise (exit status, timeout, no result).

``SubscriptionRouter.generate_for_run`` routes one generation of a run (a saved generation is returned without a
call):

1. Providers are asked in order (Claude, then Codex), skipping a closed one. The gate is checked before the login
   check and again just before the prompt is sent, after the login check and the call's preparation, so a provider
   another router closed meanwhile gets no prompt (and no log entry: it is skipped like a closed one).
2. The gate: a window a provider reported at or above ``gate`` (80%), or closed, closes that provider until the
   window resets (the latest reset when several are over; for the rest of the router's life when one has no reset
   time). The answer of the call that saw it is still used.
3. ``ProviderLimit`` and ``ProviderUnavailable`` close the provider the same way (until the reset they give, else for
   the router's life) and pass the request on; ``ProviderError`` passes it on and leaves the provider open.
4. An answer that is not schema-valid or fails the candidate checks (``InvalidResponse``, ``InvalidCandidate``) is
   refused: nothing is saved, no other provider is asked, and the error propagates with the same type but a fixed
   message naming only the provider and what was wrong (``InvalidResponse.field``, or the number of failed checks),
   and with no error chained to it, since the checks' own messages quote the answer. Those go, redacted, only to the
   provider log. Neither the refusal nor a failed write of its log entry is chained to an error the caller is
   handling either (it may quote the same answer).
5. When no provider answered and every provider is closed, the run is stopped (``RunState.stop``) and
   ``ProvidersExhausted`` names the earliest known reopening. When some provider is still open (it failed, or the
   reset it gave has already passed), a ``ProviderError`` naming each failure propagates and the run goes on.

PRIVATE: every call (provider, outcome, usage windows, tokens, cost, the gate after it, a redacted note) and the stop
go to the run's provider log (``RunState.record_provider_call``), which lives with the run's private records. An
accepted generation is saved together with its log entry in one transaction, and a stop with its entry, so a saved
generation never loses the closure its call reported. When an overlapping call (another router on the run) already
saved the same answer, the later call's entry is logged as ``duplicate``, so a saved generation has one ``accepted``
entry. Before asking each provider, and again just before sending it the prompt, a router reads the log and closes
each provider until the latest reset still ahead that any of its entries gave, so neither a resumed run nor an
overlapping router sends a prompt to a provider another call closed, whatever order the calls were logged in. (A
prompt already sent when another call logs the closure still finishes.) Exception messages name the provider and
what happened, never what a CLI printed or a provider answered; a note keeps at most ``NOTE_CHARS`` of it, with
anything that looks like a key or token replaced.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

from alphalab.search.generation import (
    Generation,
    GenerationError,
    GenerationProvider,
    GenerationRequest,
    InvalidCandidate,
    InvalidResponse,
    VariantGrid,
    build_request,
    generate,
    generate_for_run,
)
from alphalab.search.run_state import ProviderCall, RunClosed, RunState
from alphalab.utils.private import private_temp_base

GATE = 0.80  # utilization of a usage window at which the router stops using a provider until the window resets
CLAUDE = "claude"
CODEX = "codex"
ROUTER = "router"  # the provider log's name for the router's own entries (a stop)
DEFAULT_TIMEOUT = 600.0  # seconds per call
LOGIN_TIMEOUT = 60.0  # seconds for the login check before a call
NOTE_CHARS = 300  # what a log note keeps of a CLI's output
SUBSCRIPTION_LOGIN = "none"  # Claude's apiKeySource when the session uses the subscription login, not an API key
CLAUDE_LOGIN = {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty"}  # claude auth status --json
CODEX_LOGIN = "Logged in using ChatGPT"  # codex login status, the whole output
# The credential store both Codex commands read, named on both: `exec --ignore-user-config` skips a store chosen in
# the user's config, which `login status` (no such flag) would read, so the check could see one login and the call
# use another. "file" is Codex's default store, $CODEX_HOME/auth.json.
CODEX_AUTH_STORE = ("-c", 'cli_auth_credentials_store="file"')
NOT_SUBSCRIPTION = "is not on the subscription login (a call could bill an API key)"
SYSTEM_PROMPT = ("You write WorldQuant BRAIN FASTEXPR expressions for research hypotheses. Answer with the requested "
                 "JSON object only.")
CODEX_PREAMBLE = ("Answer from this message alone: do not run commands, read files or browse. Reply with the JSON "
                  "object only.\n\n")
_ENV_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_OPENAI_", "CLAUDE_CODE_USE_")
_ENV_NAMES = frozenset({"CODEX_API_KEY", "CLAUDECODE"})


# -- errors --------------------------------------------------------------------------------------------------------


class ProviderError(GenerationError):
    """The provider gave no answer. The message names the provider and what happened, never what its CLI printed."""

    def __init__(self, provider: str, message: str):
        self.provider = provider
        super().__init__(f"{provider}: {message}")


class ProviderUnavailable(ProviderError):
    """The provider cannot take requests until ``until`` (None: not again in this router's life)."""

    def __init__(self, provider: str, message: str, until: datetime | None = None):
        self.until = until
        super().__init__(provider, message)


class ProviderLimit(ProviderUnavailable):
    """The provider reported a usage limit or a closed usage window."""


class ProvidersExhausted(Exception):
    """No provider can answer; the run was stopped and resumes from its records. ``reopens_at`` is the earliest known
    time a provider reopens (None: unknown); ``closures`` says why and until when each provider is closed."""

    def __init__(self, run_id: str, reopens_at: datetime | None, closures: Mapping[str, Closure]):
        self.run_id = run_id
        self.reopens_at = reopens_at
        self.closures = dict(closures)
        when = f"the first reopens at {reopens_at.isoformat()}" if reopens_at else "no reopening time is known"
        super().__init__(f"run {run_id} stopped: no provider can answer ({', '.join(self.closures)}); {when}. "
                         f"Resume the run later.")


# -- reading what a CLI printed --------------------------------------------------------------------------------------


def _utc(value: Any) -> datetime | None:
    """A time as UTC: epoch seconds or milliseconds (a number or digits), or ISO-8601 text (UTC when it names no
    zone); None when unreadable. Never raises."""
    try:
        if isinstance(value, str):
            text = value.strip()
            if not re.fullmatch(r"\d{1,16}(?:\.\d+)?", text):
                t = datetime.fromisoformat(text)
                return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
            value = float(text)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            return None
        if value > 1e11:  # milliseconds
            value = value / 1000
        return datetime.fromtimestamp(value, tz=timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


def _iso(t: datetime | None) -> str | None:
    return None if t is None else t.isoformat()


def _fraction(value: Any) -> float | None:
    """A non-negative finite number as float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        v = float(value)
    except OverflowError:
        return None
    return v if math.isfinite(v) and v >= 0 else None


def _word(value: Any, limit: int = 40) -> str:
    return value[:limit] if isinstance(value, str) else ""


def _mode(value: Any) -> str:
    """A login field's value for the log: a flag, a short mode name, else only its type."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, str) and _WINDOW_NAME.fullmatch(value):
        return value
    return "absent" if value is None else f"<{type(value).__name__}>"


def json_lines(text: str) -> list[dict]:
    """The JSON objects in ``text``, one per line; any other line is skipped. Never raises."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def token_counts(usage: Any) -> dict[str, int]:
    """The whole non-negative counts of a usage object (input, output, cached tokens ...)."""
    if not isinstance(usage, Mapping):
        return {}
    return {k[:60]: v for k, v in list(usage.items())[:40] if isinstance(k, str) and type(v) is int and v >= 0}


@dataclass(frozen=True)
class UsageWindow:
    """A usage window a provider reported: its name (``five_hour``, ``seven_day`` ...), utilization (0 to 1, None
    when not given), reset time and status (``allowed``, ``allowed_warning``, ``rejected``)."""

    name: str
    utilization: float | None = None
    resets_at: datetime | None = None
    status: str = ""

    @property
    def closed(self) -> bool:
        """The provider refuses calls in this window."""
        return self.status == "rejected" or (self.utilization is not None and self.utilization >= 1.0)

    def over(self, gate: float) -> bool:
        return self.closed or (self.utilization is not None and self.utilization >= gate)

    def to_dict(self) -> dict:
        return {"name": self.name, "utilization": self.utilization, "resets_at": _iso(self.resets_at),
                "status": self.status}


_WINDOW_NAME = re.compile(r"[A-Za-z0-9_.-]{1,40}")


def usage_windows(info: Any) -> list[UsageWindow]:
    """The usage windows in a Claude ``rate_limit_event``'s ``rate_limit_info``: each of ``unifiedWindows``, and the
    top-level one (``rateLimitType``, ``utilization``, ``resetsAt``, ``status``) when it is not among them or closes
    it. Anything unreadable is left out, and a window name other than 1-40 letters, digits, ``_``, ``.`` or ``-`` is
    dropped (names reach closure reasons); never raises."""
    if not isinstance(info, Mapping):
        return []
    out: dict[str, UsageWindow] = {}
    unified = info.get("unifiedWindows")
    if isinstance(unified, Mapping):
        for name, w in unified.items():
            if isinstance(name, str) and _WINDOW_NAME.fullmatch(name) and isinstance(w, Mapping):
                out[name] = UsageWindow(name, _fraction(w.get("utilization")), _utc(w.get("resetsAt")),
                                        _word(w.get("status")))
    name = info.get("rateLimitType")
    name = name if isinstance(name, str) and _WINDOW_NAME.fullmatch(name) else "unified"
    top = UsageWindow(name, _fraction(info.get("utilization")), _utc(info.get("resetsAt")), _word(info.get("status")))
    if name not in out:
        if top.utilization is not None or top.status:
            out[name] = top
    elif top.closed and not out[name].closed:
        w = out[name]
        out[name] = UsageWindow(name, w.utilization, w.resets_at or top.resets_at, "rejected")
    return list(out.values())


_LIMIT = re.compile(
    r"you've hit your\b[^.\n]{0,40}?\blimit"
    r"|\busage limit\b"
    r"|\b(?:session|weekly|daily|monthly|5-hour|five-hour|opus|sonnet) limit\b"
    r"|\brate[ _-]?limit(?:ed|_error| reached| exceeded)"
    r"|\b429\b[^\n]{0,20}too many requests"
    r"|\bout of (?:extra )?usage\b",
    re.I)
_USED = re.compile(r"you've used (\d{1,3}(?:\.\d+)?)\s?% of your\b", re.I)
_RESET_EPOCH = re.compile(r"limit reached\|(\d{9,13})\b", re.I)
_LOGIN = re.compile(r"/login\b|not logged in|please log ?in|log ?in again|invalid api key"
                    r"|authentication (?:failed|error|required)|\bunauthori[sz]ed\b", re.I)


@dataclass(frozen=True)
class LimitSignal:
    """What a CLI's messages say about its limits: a limit message, a reported share used (0 to 1), a reset time, a
    missing login."""

    limited: bool = False
    used: float | None = None
    resets_at: datetime | None = None
    login: bool = False


def scan_messages(text: str) -> LimitSignal:
    """Read limit and login messages in ``text`` (a CLI's error output). Never raises."""
    text = text.replace("’", "'").replace("‘", "'")
    used = [float(m.group(1)) / 100 for m in _USED.finditer(text)]
    resets = [_utc(m.group(1)) for m in _RESET_EPOCH.finditer(text)]
    resets = [t for t in resets if t is not None]
    return LimitSignal(limited=_LIMIT.search(text) is not None, used=max(used) if used else None,
                       resets_at=max(resets) if resets else None, login=_LOGIN.search(text) is not None)


_SECRET_VALUE = re.compile(r"(?i)(\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|id[_-]?token|token|secret"
                           r"|password|passwd|authorization|cookie)\b[\"']?\s*[:=]\s*[\"']?)[^\s\"',;}]+")
_SECRET = re.compile(r"sk-[A-Za-z0-9_-]{8,}|\bbearer\s+[^\s\"',;}]+|\beyJ[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]+)*"
                     r"|[A-Za-z0-9+_=-]{40,}", re.I)


def redact(text: str, limit: int = NOTE_CHARS) -> str:
    """``text`` on one line with anything that looks like a key, token or password replaced, cut to its last
    ``limit`` characters (redacted before it is cut, so no part of a secret is left)."""
    text = _SECRET_VALUE.sub(lambda m: m.group(1) + "[redacted]", text)
    text = " ".join(_SECRET.sub("[redacted]", text).split())
    return text if len(text) <= limit else "..." + text[-(limit - 3):]


_FENCE = re.compile(r"\A```(?:json)?[ \t]*\n?(.*?)\n?```\Z", re.S | re.I)


def _unfence(text: str) -> str:
    """The text inside one Markdown code fence around the whole answer, else the text."""
    m = _FENCE.match(text.strip())
    return m.group(1) if m else text


# -- running a CLI ---------------------------------------------------------------------------------------------------


def clean_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """``env`` (default: this process's) without API keys, API endpoints or switches to other clouds, so a CLI can only
    use the subscription it is signed in to."""
    src = os.environ if env is None else env
    return {k: v for k, v in src.items() if not k.upper().startswith(_ENV_PREFIXES) and k.upper() not in _ENV_NAMES}


@dataclass(frozen=True)
class CliResult:
    returncode: int
    stdout: str
    stderr: str


Runner = Callable[[Sequence[str], str, Path, Mapping[str, str], float], CliResult]


def run_cli(argv: Sequence[str], stdin: str, cwd: Path, env: Mapping[str, str], timeout: float) -> CliResult:
    """Run ``argv`` (its program found on PATH) in ``cwd`` with ``env``, ``stdin`` as UTF-8 input, for at most
    ``timeout`` seconds; raises ``subprocess.TimeoutExpired`` or ``OSError``."""
    argv = list(argv)
    argv[0] = shutil.which(argv[0]) or argv[0]
    p = subprocess.run(argv, input=stdin, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       cwd=cwd, env=dict(env), timeout=timeout)
    return CliResult(p.returncode, p.stdout or "", p.stderr or "")


@dataclass
class CallReport:
    """What a provider saw on its last call. PRIVATE: it goes only to the run's provider log."""

    provider: str
    windows: tuple[UsageWindow, ...] = ()
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float | None = None
    exit_code: int | None = None
    seconds: float | None = None
    note: str = ""

    def to_dict(self) -> dict:
        return {"windows": [w.to_dict() for w in self.windows], "usage": dict(self.usage), "cost_usd": self.cost_usd,
                "exit_code": self.exit_code, "seconds": self.seconds, "note": self.note}


class _CliProvider:
    """A generation provider behind a CLI signed in to the user's subscription (see the module docstring)."""

    def __init__(self, name: str, command: Sequence[str], *, model: str | None = None,
                 timeout: float = DEFAULT_TIMEOUT, runner: Runner | None = None, env: Mapping[str, str] | None = None):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("provider name is empty")
        command = tuple(command)
        if not command or any(not isinstance(c, str) or not c for c in command):
            raise ValueError(f"{name}: command must be non-empty strings, got {command!r}")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout < math.inf:
            raise ValueError(f"{name}: timeout must be a positive number of seconds, got {timeout!r}")
        self.name = name
        self.command = command
        self.model = model
        self.timeout = float(timeout)
        self.runner = runner or run_cli
        self.env = env  # None: this process's environment at each call, cleaned
        self.last_report: CallReport | None = None

    def _args(self, request: GenerationRequest, folder: Path) -> list[str]:
        raise NotImplementedError

    def _stdin(self, request: GenerationRequest) -> str:
        return request.prompt()

    def _read(self, result: CliResult, folder: Path, report: CallReport) -> Mapping[str, Any] | str:
        raise NotImplementedError

    def _login_args(self) -> list[str]:
        raise NotImplementedError

    def _login_ok(self, result: CliResult) -> tuple[bool, str]:
        """Whether the login check's output shows the subscription login, and a short summary of it for the log
        (fixed words and the CLI's own mode names, never an account, email or key)."""
        raise NotImplementedError

    def check_login(self, folder: Path, env: Mapping[str, str], report: CallReport) -> None:
        """Ask the CLI for its login (no prompt is sent); raise ``ProviderUnavailable`` unless it is the
        subscription login."""
        try:
            result = self.runner([*self.command, *self._login_args()], "", folder, env, min(self.timeout,
                                                                                            LOGIN_TIMEOUT))
        except subprocess.TimeoutExpired:
            report.note = "login check timed out"
            raise ProviderUnavailable(self.name, "could not confirm its subscription login") from None
        except OSError as e:
            report.note = redact(f"{type(e).__name__}: {e}")
            raise ProviderUnavailable(self.name, f"could not start {self.command[0]!r}") from None
        ok, summary = self._login_ok(result)
        if not ok:
            report.note = redact(f"login check: {summary}")
            raise ProviderUnavailable(self.name, NOT_SUBSCRIPTION)

    def generate(self, request: GenerationRequest, *,
                 before_send: Callable[[], None] | None = None) -> Mapping[str, Any] | str:
        """Check the login, prepare the call, run ``before_send`` (the router's gate: it raises to stop the call),
        then send the prompt and read the answer."""
        report = self.last_report = CallReport(self.name)
        base = private_temp_base("the provider's working files")
        with tempfile.TemporaryDirectory(dir=base, prefix="alphalab-gen-", ignore_cleanup_errors=True) as td:
            folder = Path(td)
            env = clean_env(self.env)
            self.check_login(folder, env, report)  # before anything is sent
            argv = [*self.command, *self._args(request, folder)]
            stdin = self._stdin(request)
            if before_send is not None:  # after the login check and the preparation: nothing left but the send
                before_send()
            start = time.monotonic()
            try:
                result = self.runner(argv, stdin, folder, env, self.timeout)
            except subprocess.TimeoutExpired:
                report.seconds = round(time.monotonic() - start, 3)
                raise ProviderError(self.name, f"gave no answer within {self.timeout:g} s") from None
            except OSError as e:
                report.note = redact(f"{type(e).__name__}: {e}")
                raise ProviderUnavailable(self.name, f"could not start {self.command[0]!r}") from None
            report.seconds = round(time.monotonic() - start, 3)
            report.exit_code = result.returncode
            return self._read(result, folder, report)

    def _no_answer(self, report: CallReport, text: str, what: str, *, limited: bool = False) -> NoReturn:
        """Raise for a call without an answer: a limit, a missing login, or another failure."""
        signal = scan_messages(text)
        if signal.used is not None:
            report.windows = (*report.windows, UsageWindow("reported", signal.used, signal.resets_at))
        report.note = redact(f"{what}: {text}" if text.strip() else what)
        if signal.login:
            raise ProviderUnavailable(self.name, "is not signed in")
        closed = [w for w in report.windows if w.closed]
        if limited or signal.limited or closed:
            resets = [w.resets_at for w in closed]
            until = max(resets) if resets and None not in resets else signal.resets_at
            raise ProviderLimit(self.name, "reported its usage limit" + (f"; resets {until.isoformat()}" if until
                                                                          else ""), until)
        raise ProviderError(self.name, what)

    @staticmethod
    def _reported(report: CallReport, stderr: str) -> None:
        """On an answered call, a share used that the CLI printed counts as a usage window."""
        signal = scan_messages(stderr)
        if signal.used is not None:
            report.windows = (*report.windows, UsageWindow("reported", signal.used, signal.resets_at))


class ClaudeCli(_CliProvider):
    """Claude Code headless on the user's Claude subscription (see the module docstring)."""

    def __init__(self, *, name: str = CLAUDE, command: Sequence[str] = ("claude",), **kw: Any):
        super().__init__(name, command, **kw)

    def _args(self, request: GenerationRequest, folder: Path) -> list[str]:
        args = ["-p", "--output-format", "stream-json", "--verbose", "--max-turns", "1", "--no-session-persistence",
                "--json-schema", json.dumps(request.schema, separators=(",", ":")), "--tools", "", "--safe-mode",
                "--strict-mcp-config", "--disable-slash-commands", "--system-prompt", SYSTEM_PROMPT]
        return args + (["--model", self.model] if self.model else [])

    def _login_args(self) -> list[str]:
        return ["auth", "status", "--json"]

    def _login_ok(self, result: CliResult) -> tuple[bool, str]:
        try:
            status = json.loads(result.stdout)
        except (ValueError, RecursionError):
            return False, f"exit status {result.returncode}, not JSON"
        if not isinstance(status, Mapping):
            return False, f"exit status {result.returncode}, not a JSON object"
        seen = {k: status.get(k) for k in (*CLAUDE_LOGIN, "apiKeySource")}
        ok = (result.returncode == 0 and all(type(seen[k]) is type(v) and seen[k] == v for k, v in CLAUDE_LOGIN.items())
              and seen["apiKeySource"] in (None, SUBSCRIPTION_LOGIN))
        return ok, f"exit status {result.returncode}, " + ", ".join(f"{k} {_mode(v)}" for k, v in seen.items())

    def _read(self, result: CliResult, folder: Path, report: CallReport) -> Mapping[str, Any] | str:
        events = json_lines(result.stdout)
        windows: dict[str, UsageWindow] = {}
        for e in events:
            if e.get("type") == "rate_limit_event":
                windows.update((w.name, w) for w in usage_windows(e.get("rate_limit_info")))
        report.windows = tuple(windows.values())
        final = next((e for e in reversed(events) if e.get("type") == "result"), None) or {}
        report.usage = token_counts(final.get("usage"))
        report.cost_usd = _fraction(final.get("total_cost_usd"))
        init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), None)
        if init is not None and init.get("apiKeySource") != SUBSCRIPTION_LOGIN:
            report.note = f"init apiKeySource {_mode(init.get('apiKeySource'))}"
            raise ProviderUnavailable(self.name, NOT_SUBSCRIPTION)
        answer: Mapping[str, Any] | str | None = None
        if result.returncode == 0 and final.get("subtype") == "success" and final.get("is_error") in (False, None):
            structured, text = final.get("structured_output"), final.get("result")
            if isinstance(structured, Mapping):
                answer = structured
            elif isinstance(text, str) and text.strip():
                answer = _unfence(text)
        if answer is None:
            text = final.get("result")
            failure = "\n".join([result.stderr, text if isinstance(text, str) else ""])
            what = f"gave no answer (exit status {result.returncode}, {'an error result' if final else 'no result'})"
            self._no_answer(report, failure, what, limited=final.get("api_error_status") == 429)
        if init is None:  # an answer from a session whose login the stream never showed: refused
            report.note = "no init event"
            raise ProviderUnavailable(self.name, NOT_SUBSCRIPTION)
        self._reported(report, result.stderr)
        return answer


class CodexCli(_CliProvider):
    """The OpenAI Codex CLI on the user's ChatGPT account (see the module docstring)."""

    def __init__(self, *, name: str = CODEX, command: Sequence[str] = ("codex",), **kw: Any):
        super().__init__(name, command, **kw)

    def _args(self, request: GenerationRequest, folder: Path) -> list[str]:
        schema = folder / "schema.json"
        schema.write_text(json.dumps(request.schema), encoding="utf-8")
        args = [*CODEX_AUTH_STORE, "exec", "--json", "--output-schema", str(schema), "-o", str(folder / "answer.json"),
                "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only", "--ignore-user-config",
                "--ignore-rules", "--color", "never", "-C", str(folder)]
        return args + (["-m", self.model] if self.model else []) + ["-"]

    def _login_args(self) -> list[str]:
        return [*CODEX_AUTH_STORE, "login", "status"]  # the store the call reads, whatever the user's config says

    def _login_ok(self, result: CliResult) -> tuple[bool, str]:
        text = "\n".join(t.strip() for t in (result.stdout, result.stderr) if t.strip())
        ok = result.returncode == 0 and text == CODEX_LOGIN
        if ok:
            summary = CODEX_LOGIN
        elif "api key" in text.lower():
            summary = "logged in with an API key"  # the CLI prints part of the key: never kept
        elif "not logged in" in text.lower():
            summary = "not logged in"
        else:
            summary = "another or unreadable login"
        return ok, f"exit status {result.returncode}, {summary}"

    def _stdin(self, request: GenerationRequest) -> str:
        return CODEX_PREAMBLE + request.prompt()

    def _read(self, result: CliResult, folder: Path, report: CallReport) -> Mapping[str, Any] | str:
        errors: list[str] = []
        failed = result.returncode != 0
        message = ""
        for e in json_lines(result.stdout):
            kind = e.get("type")
            if kind == "turn.completed":
                report.usage = token_counts(e.get("usage"))
            elif kind in ("turn.failed", "error"):
                failed = failed or kind == "turn.failed"
                err = e.get("error")
                msg = err.get("message") if isinstance(err, Mapping) else e.get("message")
                if isinstance(msg, str):
                    errors.append(msg)
            elif kind == "item.completed":
                item = e.get("item")
                if isinstance(item, Mapping) and item.get("type") == "agent_message" and isinstance(item.get("text"),
                                                                                                    str):
                    message = item["text"]
        out = folder / "answer.json"
        try:
            written = out.read_text(encoding="utf-8") if out.is_file() else ""
        except (OSError, UnicodeDecodeError):
            written = ""
        answer = written.strip() or message.strip()
        if failed or not answer:
            self._no_answer(report, "\n".join([result.stderr, *errors]),
                            f"gave no answer (exit status {result.returncode})")
        self._reported(report, result.stderr)
        return _unfence(answer)


# -- routing ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Closure:
    """Why a provider is closed, and until when (None: for the rest of the router's life)."""

    until: datetime | None
    reason: str

    def to_dict(self) -> dict:
        return {"until": _iso(self.until), "reason": self.reason}


def _later(a: Closure, b: Closure) -> Closure:
    """The closure that ends later (one without an end wins)."""
    if a.until is None:
        return a
    if b.until is None or b.until > a.until:
        return b
    return a


def _now() -> datetime:
    return datetime.now(timezone.utc)


class _ClosedMeanwhile(Exception):
    """The run's log closed the provider after the router chose it and before its prompt was sent."""


class _Gated:
    """``provider`` with ``check`` run just before its prompt is sent: after a CLI's login check and the call's
    preparation, else first."""

    def __init__(self, provider: GenerationProvider, check: Callable[[], None]):
        self.provider, self.check, self.name = provider, check, provider.name

    def generate(self, request: GenerationRequest) -> Mapping[str, Any] | str:
        if isinstance(self.provider, _CliProvider):
            return self.provider.generate(request, before_send=self.check)
        self.check()
        return self.provider.generate(request)


def _unlink(error: BaseException, outer: BaseException) -> None:
    """Remove every link to ``outer`` from ``error``'s chain (its causes and contexts, recursively)."""
    seen: list[BaseException] = []
    todo: list[BaseException | None] = [error]
    while todo:
        x = todo.pop()
        if x is None or x is outer or any(x is y for y in seen):
            continue
        seen.append(x)
        if x.__context__ is outer:
            x.__context__ = None
        if x.__cause__ is outer:
            x.__cause__ = None
        todo += [x.__cause__, x.__context__, *getattr(x, "exceptions", ())]


class _Apart:
    """A block whose escaping exception carries no link to the exception the caller is handling, if any (Python
    chains that one as ``__context__`` to whatever is raised meanwhile, even in a function the handler calls). A
    refusal leaves apart from the caller's errors, which may quote the answer: a caller that ran ``parse_response``
    on it itself, say."""

    def __enter__(self) -> None:
        self.outer = sys.exc_info()[1]

    def __exit__(self, kind: Any, error: BaseException | None, tb: Any) -> bool:
        if error is not None and self.outer is not None:
            _unlink(error, self.outer)
        return False


class SubscriptionRouter:
    """Routes generations across providers within their usage limits (see the module docstring). ``providers``
    default to ``ClaudeCli()`` then ``CodexCli()``; ``clock`` returns the time (UTC)."""

    def __init__(self, providers: Sequence[GenerationProvider] | None = None, *, gate: float = GATE,
                 clock: Callable[[], datetime] | None = None):
        self.providers = tuple(providers) if providers is not None else (ClaudeCli(), CodexCli())
        names = [getattr(p, "name", None) for p in self.providers]
        if not names or any(not isinstance(n, str) or not n.strip() for n in names):
            raise ValueError("every provider needs a name")
        if len(set(names)) != len(names) or ROUTER in names:
            raise ValueError(f"provider names must be distinct and not {ROUTER!r}, got {names}")
        if isinstance(gate, bool) or not isinstance(gate, (int, float)) or not 0 < gate <= 1:
            raise ValueError(f"gate must be in (0, 1], got {gate!r}")
        self.gate = float(gate)
        self.clock = clock or _now
        self._closed: dict[str, Closure] = {}

    def closure(self, name: str) -> Closure | None:
        """Why and until when provider ``name`` is closed, or None when it is open (a closure whose time has come is
        lifted)."""
        c = self._closed.get(name)
        if c is not None and c.until is not None and c.until <= self.clock():
            del self._closed[name]
            return None
        return c

    def _close(self, name: str, closure: Closure) -> None:
        old = self.closure(name)
        self._closed[name] = closure if old is None else _later(old, closure)

    def restore(self, state: RunState) -> None:
        """Close each provider until the latest time still ahead that any entry in the run's provider log closed it
        to. Every entry counts, not only the last: overlapping calls (another router on the run) log in the order
        they finish, so a later entry may not have seen a window an earlier one did."""
        names = {p.name for p in self.providers}
        now = self.clock()
        for call in state.provider_calls():
            detail = call["detail"] if isinstance(call["detail"], Mapping) else {}
            until = _utc(detail.get("closed_until"))
            if call["provider"] in names and until is not None and until > now:
                self._close(call["provider"],
                            Closure(until, _word(detail.get("reason"), 200) or "closed earlier in this run"))

    def _still_open(self, state: RunState, name: str) -> Callable[[], None]:
        """The gate just before a prompt is sent: read the run's log again and raise ``_ClosedMeanwhile`` when
        provider ``name`` is closed (another router on the run may have closed it while its login was checked or its
        call prepared)."""
        def check() -> None:
            self.restore(state)
            if self.closure(name) is not None:
                raise _ClosedMeanwhile(name)
        return check

    def generate_for_run(
        self,
        state: RunState,
        hypothesis_id: str,
        *,
        catalog: Mapping[str, Any] | None = None,
        operators: Sequence[str] | None = None,
        extra_fields: Sequence[str] = (),
        grid: VariantGrid = VariantGrid(),
        limit: int | None = None,
        attempt: int = 0,
        feedback: str = "",
    ) -> Generation:
        """The saved generation ``attempt`` of ``hypothesis_id`` when the run has one (no provider is asked), else a
        new one from the first open provider that answers, saved with that provider's name and its log entry in one
        transaction; raises ``InvalidResponse`` or ``InvalidCandidate`` (fixed messages) for a refused answer,
        ``ProvidersExhausted`` after stopping the run when every provider is closed, ``ProviderError`` when an open
        provider failed."""
        if state.generation(hypothesis_id, attempt) is not None:  # the saved one, checked: no call
            return generate_for_run(state, hypothesis_id, self.providers[0], catalog=catalog, operators=operators,
                                    extra_fields=extra_fields, grid=grid, limit=limit, attempt=attempt,
                                    feedback=feedback)
        if state.status == "finished":
            raise RunClosed(f"run {state.config.run_id} is finished")
        # a bad hypothesis, field or operator list raises here, before any provider is asked
        request = build_request(state.config.hypothesis(hypothesis_id), state.config.snapshot.fields,
                                catalog=catalog, operators=operators, extra_fields=extra_fields, grid=grid,
                                feedback=feedback)
        failures: list[ProviderError] = []
        for p in self.providers:
            self.restore(state)  # before each provider: another router on the run may have closed it meanwhile
            if self.closure(p.name) is not None:
                continue
            if hasattr(p, "last_report"):
                p.last_report = None
            refusal: InvalidResponse | InvalidCandidate | None = None
            try:
                gen = generate(request, _Gated(p, self._still_open(state, p.name)), state.config.settings,
                               state.config.snapshot, limit=limit, attempt=attempt)
            except _ClosedMeanwhile:  # closed since it was chosen: no prompt sent, skipped like a closed one
                continue
            except ProviderError as e:
                outcome = ("limit" if isinstance(e, ProviderLimit) else
                           "unavailable" if isinstance(e, ProviderUnavailable) else "error")
                self._log(state, p, hypothesis_id, attempt, outcome, e)
                failures.append(e)
                continue
            except (InvalidResponse, InvalidCandidate) as e:
                outcome = "invalid_response" if isinstance(e, InvalidResponse) else "invalid_candidate"
                detail, refusal = self._gate(p, e), refused(p.name, e)
            except BaseException as e:
                self._log(state, p, hypothesis_id, attempt, "error", e)
                raise
            if refusal is not None:  # logged and raised after the except block has ended, and apart from any error
                # the caller is handling, so neither the refusal nor a failed write of its entry carries an error
                # that quotes the answer (the checks' own, or the caller's) as __context__
                with _Apart():
                    state.record_provider_call(hypothesis_id, attempt, p.name, outcome, detail)
                    raise refusal
            call = ProviderCall(hypothesis_id, attempt, p.name, "accepted", self._gate(p))
            try:  # "duplicate" instead when an overlapping call already saved the same answer
                state.save_generation(hypothesis_id, attempt, gen.provider, gen.to_dict(), call=call)
            except BaseException as e:  # not saved: still log the call and its closure when the log can be written
                with contextlib.suppress(Exception):
                    state.record_provider_call(hypothesis_id, attempt, p.name, "unsaved",
                                               {**(call.detail or {}), "error": redact(f"{type(e).__name__}: {e}")})
                raise
            return gen
        closures = {p.name: self.closure(p.name) for p in self.providers}
        if all(c is not None for c in closures.values()):
            raise self._stop(state, hypothesis_id, attempt, closures)
        raise ProviderError(ROUTER, "no provider answered: " + ("; ".join(str(e) for e in failures) or
                                                                 "none was open when asked"))

    def _log(self, state: RunState, provider: Any, hypothesis_id: str, attempt: int, outcome: str,
             error: BaseException | None = None) -> None:
        """Apply the gate to what the call reported, then append the call to the run's provider log."""
        state.record_provider_call(hypothesis_id, attempt, provider.name, outcome, self._gate(provider, error))

    def _gate(self, provider: Any, error: BaseException | None = None) -> dict:
        """Apply the gate to what the call reported (and to an unavailable provider's error); the log entry's
        detail: the report, the gate and the closure after the call."""
        report = getattr(provider, "last_report", None)
        report = report if isinstance(report, CallReport) else None
        over = [w for w in (report.windows if report else ()) if w.over(self.gate)]
        if over:
            resets = [w.resets_at for w in over]
            names = ", ".join(w.name for w in over)
            self._close(provider.name, Closure(None if None in resets else max(resets),
                                               f"usage window {names} at or above {self.gate:.0%}"))
        if isinstance(error, ProviderUnavailable):
            self._close(provider.name, Closure(error.until, str(error)))
        now = self.closure(provider.name)
        detail = {**(report.to_dict() if report else {}), "gate": self.gate, "closed": now is not None,
                  "closed_until": _iso(now.until) if now else None, "reason": now.reason if now else ""}
        if error is not None:
            detail["error"] = redact(f"{type(error).__name__}: {error}")
        return detail

    def _stop(self, state: RunState, hypothesis_id: str, attempt: int,
              closures: Mapping[str, Closure]) -> ProvidersExhausted:
        """Every provider is closed: stop the run with its log entry (one transaction) and return the
        ``ProvidersExhausted`` to raise."""
        known = [c.until for c in closures.values() if c.until is not None]
        reopens = min(known) if known else None
        state.stop(ProviderCall(hypothesis_id, attempt, ROUTER, "stopped",
                                {"reopens_at": _iso(reopens),
                                 "providers": {n: c.to_dict() for n, c in closures.items()}}))
        return ProvidersExhausted(state.config.run_id, reopens, closures)


_REFUSED = {
    "json": "the answer is not readable JSON",
    "object": "the answer is not a JSON object",
    "keys": "the answer's keys are not the schema's",
    "expression": "expression is not a non-empty string within the length limit",
    "rationale": "rationale is not a non-empty string within the length limit",
    "expected_sign": "expected_sign is not 1 or -1",
    "window": "window is not null or one of the grid's windows, or does not fit the expression",
}


def refused(provider: str, error: InvalidResponse | InvalidCandidate) -> InvalidResponse | InvalidCandidate:
    """The refusal to show a caller: the same type, with a fixed message naming the provider and what was wrong
    (the field, or how many checks failed), never the answer. The checks' own messages quote it; they go, redacted,
    only to the provider log."""
    if isinstance(error, InvalidCandidate):
        n = len(error.problems)
        return InvalidCandidate([f"{provider}: answer refused: the expression failed {n} candidate check"
                                 f"{'' if n == 1 else 's'} (details in the run's provider log)"])
    field = error.field if error.field in _REFUSED else ""
    return InvalidResponse(f"{provider}: answer refused: {_REFUSED.get(field, 'it does not match the schema')}",
                           field)
