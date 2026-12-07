"""Routing candidate generation across the user's subscriptions: Claude Code first, Codex when Claude is at its
limits, a clean stop when neither can answer.

Synthetic fixture only: made-up fields, expressions and citations, and fake CLI output. No real CLI is run."""
from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pytest
from hypothesis import HealthCheck, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from alphalab.search.generation import (
    InvalidCandidate,
    InvalidResponse,
    VariantGrid,
    build_request,
    parse_response,
    response_schema,
)
from alphalab.search.providers import (
    CODEX_PREAMBLE,
    GATE,
    NOT_SUBSCRIPTION,
    NOTE_CHARS,
    ROUTER,
    SYSTEM_PROMPT,
    CallReport,
    ClaudeCli,
    CliResult,
    CodexCli,
    ProviderError,
    ProviderLimit,
    ProvidersExhausted,
    ProviderUnavailable,
    SubscriptionRouter,
    UsageWindow,
    _REFUSED,
    _utc,
    redact,
    scan_messages,
    usage_windows,
)
from alphalab.search.run_state import Hypothesis, RunClosed, RunConfig, RunState, SnapshotRef
from alphalab.sim.settings import SimSettings

REPO = Path(__file__).resolve().parents[3]
BASE = SimSettings(decay=0, neutralization="MARKET", truncation=0.05, startDate="2014-01-01", endDate="2023-12-31")
SNAP = SnapshotRef("synthetic-2026-12", {f: f"etag-{f}" for f in ("syn_ret", "syn_px")})
GOOD = {"expression": "-rank(ts_sum(syn_ret, WINDOW))", "window": 5, "rationale": "Sells recent winners.",
        "expected_sign": 1}
FLAT = {"expression": "rank(syn_ret)", "window": None, "rationale": "Ranks the synthetic return.", "expected_sign": 1}
ONE = VariantGrid(windows=(5,), decays=(0,), neutralizations=("MARKET",), cap=1)  # one candidate, a short dry run
T0 = datetime(2026, 12, 8, 1, 0, tzinfo=timezone.utc)
PROPERTY = hyp_settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _hyp(hid: str) -> Hypothesis:
    return Hypothesis(hypothesis_id=hid, statement="Synthetic reversal over short horizons.",
                      source="Doe and Roe (2001), Journal of Synthetic Finance 1(1)",
                      rationale="Liquidity providers are paid to absorb temporary order imbalances.",
                      expected_sign=-1, horizon_days=5, fields=("syn_ret",), family="price:reversal")


def _config(run_id: str = "run-route-001") -> RunConfig:
    return RunConfig(run_id=run_id, snapshot=SNAP, hypotheses=tuple(_hyp(f"H{i}") for i in range(1, 5)),
                     settings=BASE, budget=200)


def _request(hid: str = "H1", grid: VariantGrid = VariantGrid()):
    return build_request(_hyp(hid), SNAP.fields, grid=grid)


class Clock:
    def __init__(self, t: datetime = T0):
        self.t = t

    def __call__(self) -> datetime:
        return self.t

    def advance(self, **kw) -> None:
        self.t += timedelta(**kw)


CLAUDE_LOGIN_OK = CliResult(0, json.dumps({"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty",
                                           "email": "someone@example.com", "orgName": "Synthetic Org",
                                           "subscriptionType": "max"}), "")
CODEX_LOGIN_OK = CliResult(0, "", "Logged in using ChatGPT\n")
_LOGIN_ARGS = (("auth", "status", "--json"), ("login", "status"))


def _is_login(argv) -> bool:
    return any(tuple(argv[-len(a):]) == a for a in _LOGIN_ARGS)


class FakeCli:
    """Plays a CLI: each generation call takes the next reply (a ``CliResult``, an exception to raise, or a callable
    given the argv and folder that returns one) and records argv, stdin, folder and environment; a call with no reply
    left fails the test. A login check gets ``login`` (default: the subscription login of the CLI it is asked as)
    and is recorded in ``logins``; ``order`` lists both kinds in order."""

    def __init__(self, *replies, login=None):
        self.replies = list(replies)
        self.login = login
        self.calls: list[dict] = []
        self.logins: list[dict] = []
        self.order: list[str] = []

    def __call__(self, argv, stdin, cwd, env, timeout):
        seen = {"argv": list(argv), "stdin": stdin, "cwd": Path(cwd), "env": dict(env), "timeout": timeout,
                "folder_was_empty": not any(f.name != "schema.json" for f in Path(cwd).iterdir())}
        if _is_login(argv):
            self.logins.append(seen)
            self.order.append("login")
            r = self.login or (CODEX_LOGIN_OK if tuple(argv[-2:]) == ("login", "status") else CLAUDE_LOGIN_OK)
        else:
            self.calls.append(seen)
            self.order.append("call")
            if not self.replies:
                raise AssertionError("CLI called with no reply left")
            r = self.replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r(list(argv), Path(cwd)) if callable(r) else r


def _epoch(t: datetime) -> int:
    return int(t.timestamp())


def claude_reply(answer=GOOD, *, windows=None, status="allowed", auth="none", error=None, stderr="", rc=0,
                 api_status=None, subtype=None) -> CliResult:
    """Claude Code's stream-json for one call: init, the answer, a rate_limit_event, the result. ``windows`` maps a
    window to (utilization, reset); ``error`` makes the result an error with that text."""
    windows = {"five_hour": (0.06, T0 + timedelta(hours=4))} if windows is None else windows
    first = next(iter(windows.values()), (None, T0 + timedelta(hours=4)))
    info = {"status": status, "resetsAt": _epoch(first[1]), "rateLimitType": next(iter(windows), "five_hour"),
            "overageStatus": "rejected", "overageDisabledReason": "org_level_disabled", "isUsingOverage": False,
            "unifiedWindows": {n: {"utilization": u, "resetsAt": _epoch(r), "status": status}
                               for n, (u, r) in windows.items()}}
    events: list[dict] = [{"type": "system", "subtype": "init", "apiKeySource": auth, "session_id": "synthetic"}]
    if error is None:
        text = answer if isinstance(answer, str) else json.dumps(answer)
        events += [
            {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "StructuredOutput",
                                                           "input": answer}]}},
            {"type": "rate_limit_event", "rate_limit_info": info},
            {"type": "result", "subtype": subtype or "success", "is_error": False, "num_turns": 2, "result": text,
             "structured_output": answer if isinstance(answer, dict) else None,
             "usage": {"input_tokens": 900, "output_tokens": 60}, "total_cost_usd": 0.005}]
    else:
        events += [{"type": "rate_limit_event", "rate_limit_info": info},
                   {"type": "result", "subtype": subtype or "success", "is_error": True, "result": error,
                    "api_error_status": api_status, "usage": {"input_tokens": 0, "output_tokens": 0}}]
    return CliResult(rc, "\n".join(json.dumps(e) for e in events), stderr)


def codex_reply(answer=GOOD, *, error=None, stderr="", seen: list | None = None):
    """Codex's --json events for one call; on success it writes the answer to the -o file like Codex does.
    ``seen`` collects the output schema the call was given."""

    def reply(argv: list[str], cwd: Path) -> CliResult:
        if seen is not None:
            seen.append(json.loads(Path(argv[argv.index("--output-schema") + 1]).read_text(encoding="utf-8")))
        events: list[dict] = [{"type": "thread.started", "thread_id": "synthetic"}, {"type": "turn.started"}]
        if error is None:
            text = answer if isinstance(answer, str) else json.dumps(answer)
            Path(argv[argv.index("-o") + 1]).write_text(text, encoding="utf-8")
            events += [{"type": "item.completed", "item": {"id": "item_0", "type": "agent_message", "text": text}},
                       {"type": "turn.completed", "usage": {"input_tokens": 20000, "cached_input_tokens": 0,
                                                            "output_tokens": 40}}]
            return CliResult(0, "\n".join(json.dumps(e) for e in events), stderr)
        events += [{"type": "error", "message": error}, {"type": "turn.failed", "error": {"message": error}}]
        return CliResult(1, "\n".join(json.dumps(e) for e in events), stderr)

    return reply


def _router(claude: FakeCli, codex: FakeCli, clock: Clock | None = None, **kw) -> SubscriptionRouter:
    return SubscriptionRouter([ClaudeCli(runner=claude, **kw), CodexCli(runner=codex, **kw)], clock=clock or Clock())


def _outcomes(state: RunState) -> list[tuple[str, str]]:
    return [(c["provider"], c["outcome"]) for c in state.provider_calls()]


# -- a normal result -------------------------------------------------------------------------------------------------


def test_claude_answers_through_its_subscription_session_with_structured_output(tmp_path):
    state = RunState.open(_config(), tmp_path)
    claude, codex = FakeCli(claude_reply()), FakeCli()
    env = {"PATH": "/bin", "HOME": "/home/u", "ANTHROPIC_API_KEY": "sk-ant-test", "anthropic_base_url": "http://x",
           "ANTHROPIC_AUTH_TOKEN": "t", "OPENAI_API_KEY": "sk-test", "CODEX_API_KEY": "c",
           "CLAUDE_CODE_USE_BEDROCK": "1", "CLAUDECODE": "1", "CLAUDE_CODE_OAUTH_TOKEN": "subscription-login"}
    gen = _router(claude, codex, env=env).generate_for_run(state, "H1")

    assert gen.provider == "claude" and {c.provider for c in gen.candidates} == {"claude"}
    assert gen.base.expression == "-rank(ts_sum(syn_ret, 5))" and len(gen.candidates) == 24
    assert [(g["hypothesis_id"], g["provider"]) for g in state.generations()] == [("H1", "claude")]
    assert codex.calls == []

    call = claude.calls[0]
    argv = call["argv"]
    assert argv[:2] == ["claude", "-p"] and "--bare" not in argv
    for flag, value in (("--output-format", "stream-json"), ("--max-turns", "1"), ("--tools", ""),
                        ("--system-prompt", SYSTEM_PROMPT)):
        assert argv[argv.index(flag) + 1] == value
    for flag in ("--verbose", "--no-session-persistence", "--safe-mode", "--strict-mcp-config",
                 "--disable-slash-commands"):
        assert flag in argv
    assert json.loads(argv[argv.index("--json-schema") + 1]) == response_schema(VariantGrid())
    assert call["stdin"] == _request().prompt()
    assert call["folder_was_empty"] and REPO not in call["cwd"].resolve().parents and not call["cwd"].exists()
    assert set(call["env"]) == {"PATH", "HOME", "CLAUDE_CODE_OAUTH_TOKEN"}  # no API key, endpoint or other cloud
    # the login was checked first, in the same folder and environment, with nothing sent
    [login] = claude.logins
    assert claude.order == ["login", "call"] and login["argv"] == ["claude", "auth", "status", "--json"]
    assert login["stdin"] == "" and login["cwd"] == call["cwd"] and login["env"] == call["env"]

    [logged] = state.provider_calls()
    assert (logged["provider"], logged["outcome"], logged["hypothesis_id"], logged["attempt"]) == \
        ("claude", "accepted", "H1", 0)
    d = logged["detail"]
    assert d["windows"] == [{"name": "five_hour", "utilization": 0.06,
                             "resets_at": (T0 + timedelta(hours=4)).isoformat(), "status": "allowed"}]
    assert d["usage"] == {"input_tokens": 900, "output_tokens": 60} and d["cost_usd"] == 0.005
    assert d["gate"] == GATE and d["closed"] is False and d["closed_until"] is None
    assert state.summary()["providers"] == {"claude": {"accepted": 1}}


def test_codex_answers_through_its_signed_in_session_with_the_same_schema(tmp_path):
    state = RunState.open(_config(), tmp_path)
    seen: list = []
    codex = FakeCli(codex_reply(seen=seen))
    gen = SubscriptionRouter([CodexCli(runner=codex)], clock=Clock()).generate_for_run(state, "H1")

    assert gen.provider == "codex" and state.generations()[0]["provider"] == "codex"
    argv = codex.calls[0]["argv"]
    store = ["-c", 'cli_auth_credentials_store="file"']  # the login check and the call read the same store
    assert argv[:5] == ["codex", *store, "exec", "--json"] and argv[-1] == "-"
    for flag, value in (("--sandbox", "read-only"), ("--color", "never"), ("-C", str(codex.calls[0]["cwd"]))):
        assert argv[argv.index(flag) + 1] == value
    for flag in ("--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules", "-o"):
        assert flag in argv
    assert seen == [response_schema(VariantGrid())]
    assert codex.calls[0]["stdin"] == CODEX_PREAMBLE + _request().prompt()
    assert codex.order == ["login", "call"] and codex.logins[0]["argv"] == ["codex", *store, "login", "status"]
    assert _outcomes(state) == [("codex", "accepted")]
    assert state.provider_calls()[0]["detail"]["usage"]["output_tokens"] == 40


def test_a_json_answer_in_a_code_fence_is_read_and_still_checked(tmp_path):
    state = RunState.open(_config(), tmp_path)
    fenced = "```json\n" + json.dumps(GOOD) + "\n```"
    reply = claude_reply(GOOD)
    events = [json.loads(line) for line in reply.stdout.splitlines()]
    events[-1].update(structured_output=None, result=fenced)
    claude = FakeCli(CliResult(0, "\n".join(map(json.dumps, events)), ""))
    assert _router(claude, FakeCli()).generate_for_run(state, "H1").provider == "claude"


def test_a_saved_generation_is_returned_without_asking_any_provider(tmp_path):
    state = RunState.open(_config(), tmp_path)
    gen = _router(FakeCli(claude_reply()), FakeCli()).generate_for_run(state, "H1")
    state.stop()
    resumed = RunState.open(_config(), tmp_path)
    assert _router(FakeCli(), FakeCli()).generate_for_run(resumed, "H1") == gen  # no reply scripted
    assert _outcomes(resumed) == [("claude", "accepted")]


# -- malformed output ------------------------------------------------------------------------------------------------


def _claude_text(text: str) -> CliResult:
    reply = claude_reply(GOOD)
    events = [json.loads(line) for line in reply.stdout.splitlines()]
    events[-1].update(structured_output=None, result=text)
    return CliResult(0, "\n".join(map(json.dumps, events)), "")


_REFUSAL = re.compile(r"(claude|codex): answer refused: ("  # the fixed messages and nothing else
                      + "|".join(map(re.escape, [*_REFUSED.values(), "it does not match the schema"]))
                      + r"|the expression failed \d+ candidate checks? \(details in the run's provider log\))")


def _chain(e: BaseException) -> list[BaseException]:
    """``e`` and every exception chained to it (cause, context, group members, recursively), each once."""
    out: list[BaseException] = []
    todo: list = [e]
    while todo:
        x = todo.pop()
        if x is not None and not any(x is y for y in out):
            out.append(x)
            todo += [x.__cause__, x.__context__, *getattr(x, "exceptions", ())]
    return out


def _shown(e: BaseException) -> list[str]:
    """All a caller, a traceback or a logger can show of ``e`` and of what is chained to it, even when suppressed."""
    texts = ["".join(traceback.format_exception(e))]
    for x in _chain(e):
        texts += [str(x), repr(x), *map(repr, x.args), *map(repr, vars(x).values()), *getattr(x, "__notes__", [])]
    return texts


@pytest.mark.parametrize("reply, error, field", [
    (_claude_text("Here is my idea: rank the returns."), InvalidResponse, "json"),
    (_claude_text('{"expression": "rank(syn_ret)"'), InvalidResponse, "json"),
    (claude_reply({**GOOD, "window": 7}), InvalidResponse, "window"),
    (claude_reply({**GOOD, "note": "extra"}), InvalidResponse, "keys"),
    (claude_reply({**GOOD, "expected_sign": 0}), InvalidResponse, "expected_sign"),
    (claude_reply({**GOOD, "expected_sign": f"Bearer {'Q' * 30}"}), InvalidResponse, "expected_sign"),
    (claude_reply({**GOOD, "expression": "rank(not_a_field)", "window": None}), InvalidCandidate, None),
    (claude_reply({**GOOD, "expression": "rank(ts_delay(syn_ret, -1))", "window": None}), InvalidCandidate, None),
])
def test_an_answer_off_the_schema_or_failing_the_checks_is_refused_and_no_one_else_is_asked(tmp_path, reply, error,
                                                                                              field):
    state = RunState.open(_config(), tmp_path)
    router = _router(FakeCli(reply), codex := FakeCli())
    with pytest.raises(error) as info:
        router.generate_for_run(state, "H1")
    message = str(info.value)
    assert _REFUSAL.fullmatch(message), message  # fixed words: nothing the answer held
    for content in ("idea", "rank", "not_a_field", "extra", "note", "QQQQ", "7"):
        assert content not in message
    if field is not None:
        assert info.value.field == field
    assert _chain(info.value) == [info.value]  # the checks' own error, which quotes the answer, is not chained
    for content in ("idea", "not_a_field", "extra", "QQQQ"):
        assert not any(content in s for s in _shown(info.value))
    assert state.generations() == [] and codex.calls == [] and codex.logins == []
    outcome = "invalid_response" if error is InvalidResponse else "invalid_candidate"
    assert _outcomes(state) == [("claude", outcome)]
    assert "QQQQ" not in json.dumps(state.provider_calls())  # the log keeps the details, keys redacted
    assert router.closure("claude") is None  # a bad answer is not a limit
    assert state.status == "running"


@pytest.mark.parametrize("write", ["ok", "fails", "fails_twice"])
def test_a_refusal_raised_while_the_caller_handles_the_parsers_error_carries_none_of_it(tmp_path, write):
    """The review's reproduction: the caller parses an answer with an unexpected key holding a marker and, from its
    ``except InvalidResponse`` handler, asks the router, whose CLI returns the same answer. Neither the refusal nor a
    failed write of its log entry (one error, or a failed cleanup chained to it) is chained to the caller's error,
    so no traceback prints the marker."""
    answer = {**GOOD, "QZMARKERXYZ": "QZMARKERXYZ"}
    state = RunState.open(_config(), tmp_path)
    router = _router(FakeCli(claude_reply(answer)), FakeCli())
    escaping = InvalidResponse if write == "ok" else sqlite3.OperationalError
    with (FailingWrites(at=() if write == "ok" else {1}, chained=write == "fails_twice"),
          pytest.raises(escaping) as info):
        try:
            parse_response(answer, VariantGrid())
        except InvalidResponse:
            router.generate_for_run(state, "H1")
    assert len(_chain(info.value)) == (2 if write == "fails_twice" else 1)  # its own errors, not the caller's
    assert not any("QZMARKERXYZ" in s for s in _shown(info.value))


def test_a_bad_codex_answer_is_refused_too(tmp_path):
    state = RunState.open(_config(), tmp_path)
    router = SubscriptionRouter([CodexCli(runner=FakeCli(codex_reply("not json")))], clock=Clock())
    with pytest.raises(InvalidResponse):
        router.generate_for_run(state, "H1")
    assert state.generations() == [] and _outcomes(state) == [("codex", "invalid_response")]


@pytest.mark.parametrize("reply", [
    CliResult(0, "garbage\n{not json\n", ""),  # no events at all
    CliResult(0, json.dumps({"type": "system", "subtype": "init", "apiKeySource": "none"}), ""),  # no result
    claude_reply(error="Error: Reached max turns (1)", subtype="error_max_turns"),
    CliResult(1, "", "Segmentation fault"),
])
def test_a_cli_that_prints_no_answer_passes_the_request_on_and_stays_open(tmp_path, reply):
    state = RunState.open(_config(), tmp_path)
    router = _router(FakeCli(reply, claude_reply()), FakeCli(codex_reply()))
    assert router.generate_for_run(state, "H1").provider == "codex"
    assert router.closure("claude") is None
    assert router.generate_for_run(state, "H2").provider == "claude"  # asked again
    assert _outcomes(state) == [("claude", "error"), ("codex", "accepted"), ("claude", "accepted")]


# -- the 80% gate ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("utilization, closed", [(0.79, False), (GATE, True), (0.95, True), (1.0, True)])
def test_the_gate_closes_claude_from_80_percent_until_the_window_resets(tmp_path, utilization, closed):
    state, clock = RunState.open(_config(), tmp_path), Clock()
    reset = T0 + timedelta(hours=2)
    claude = FakeCli(claude_reply(windows={"five_hour": (utilization, reset)}), claude_reply())
    router = _router(claude, FakeCli(codex_reply(), codex_reply()), clock)

    assert router.generate_for_run(state, "H1").provider == "claude"  # the call that saw it is still used
    assert router.generate_for_run(state, "H2").provider == ("codex" if closed else "claude")
    if closed:
        clock.advance(hours=2)
        assert router.generate_for_run(state, "H3").provider == "claude"  # reopened at the reset
        assert state.provider_calls()[0]["detail"]["closed_until"] == reset.isoformat()
    assert len(claude.calls) == 2


def test_with_several_windows_over_the_gate_claude_waits_for_the_last_reset(tmp_path):
    state, clock = RunState.open(_config(), tmp_path), Clock()
    week = T0 + timedelta(days=3)
    windows = {"five_hour": (0.85, T0 + timedelta(hours=2)), "seven_day": (0.81, week),
               "seven_day_opus": (0.2, T0 + timedelta(days=5))}
    router = _router(FakeCli(claude_reply(windows=windows)), FakeCli(codex_reply(), codex_reply()), clock)
    router.generate_for_run(state, "H1")
    clock.advance(hours=3)
    assert router.generate_for_run(state, "H2").provider == "codex"
    assert router.closure("claude").until == week
    assert "five_hour, seven_day" in router.closure("claude").reason


def test_a_share_used_printed_by_the_cli_counts_as_a_window(tmp_path):
    state = RunState.open(_config(), tmp_path)
    reply = claude_reply()
    reply = CliResult(0, reply.stdout, "You’ve used 91% of your weekly limit · resets Dec 10")
    router = _router(FakeCli(reply), FakeCli(codex_reply()))
    assert router.generate_for_run(state, "H1").provider == "claude"
    assert router.generate_for_run(state, "H2").provider == "codex"
    assert router.closure("claude").until is None  # no reset time it can read: closed for this router's life


# -- limit messages and failover --------------------------------------------------------------------------------------


@pytest.mark.parametrize("reply, until", [
    (claude_reply(error="You've hit your session limit · resets 3am (America/Chicago)"), None),
    (claude_reply(error="You’ve hit your weekly limit · resets Dec 12"), None),
    (claude_reply(error=f"Claude AI usage limit reached|{_epoch(T0 + timedelta(hours=3))}"),
     T0 + timedelta(hours=3)),
    (claude_reply(error="Request refused", status="rejected",
                  windows={"five_hour": (1.0, T0 + timedelta(hours=5))}), T0 + timedelta(hours=5)),
    (claude_reply(error='API Error: 429 {"type":"error","error":{"type":"rate_limit_error"}}', api_status=429),
     None),
    (CliResult(1, "", "Error: You've used 100% of your session limit"), None),
])
def test_a_limit_message_or_a_closed_window_fails_over_to_codex(tmp_path, reply, until):
    state, clock = RunState.open(_config(), tmp_path), Clock()
    router = _router(FakeCli(reply), FakeCli(codex_reply(), codex_reply()), clock)

    gen = router.generate_for_run(state, "H1")
    assert gen.provider == "codex" and state.generations()[0]["provider"] == "codex"
    assert _outcomes(state) == [("claude", "limit"), ("codex", "accepted")]
    assert router.closure("claude").until == until
    assert state.provider_calls()[0]["detail"]["closed_until"] == (until.isoformat() if until else None)
    clock.advance(minutes=30)
    assert router.generate_for_run(state, "H2").provider == "codex"  # Claude is not asked while closed


def test_a_cli_that_cannot_start_or_is_not_on_the_subscription_login_is_closed(tmp_path):
    state = RunState.open(_config(), tmp_path)
    for i, reply in enumerate([FileNotFoundError(2, "No such file"), claude_reply(auth="ANTHROPIC_API_KEY"),
                               claude_reply(error="Invalid API key · Please run /login")]):
        router = _router(claude := FakeCli(reply), FakeCli(codex_reply(), codex_reply()))
        assert router.generate_for_run(state, "H1", attempt=2 * i).provider == "codex"
        assert router.generate_for_run(state, "H1", attempt=2 * i + 1).provider == "codex"
        assert len(claude.calls) == 1 and router.closure("claude").until is None
    assert [o for p, o in _outcomes(state) if p == "claude"] == ["unavailable"] * 3
    assert "bill an API key" in state.provider_calls("claude")[1]["detail"]["error"]


def _claude_login(**changes) -> CliResult:
    status = {**json.loads(CLAUDE_LOGIN_OK.stdout), **changes}
    return CliResult(0, json.dumps({k: v for k, v in status.items() if v is not ...}), "")


KEY = "sk-proj-" + "K" * 32


@pytest.mark.parametrize("login", [
    _claude_login(authMethod="api_key"), _claude_login(authMethod="console"), _claude_login(loggedIn=False),
    _claude_login(loggedIn=1), _claude_login(apiProvider="bedrock"), _claude_login(apiProvider=...),
    _claude_login(authMethod=...), _claude_login(apiKeySource="ANTHROPIC_API_KEY"),
    _claude_login(apiKeySource="apiKeyHelper"), CliResult(1, CLAUDE_LOGIN_OK.stdout, ""),
    CliResult(0, "Login method: Claude account", ""), CliResult(0, "[]", ""),
    subprocess.TimeoutExpired(["claude"], 60),
])
def test_claude_on_any_login_but_the_subscription_is_refused_before_the_prompt_is_sent(tmp_path, login):
    state = RunState.open(_config(), tmp_path)
    claude = FakeCli(claude_reply(), login=login)
    router = _router(claude, FakeCli(codex_reply()))
    assert router.generate_for_run(state, "H1").provider == "codex"
    assert claude.order == ["login"] and claude.calls == []  # the prompt never went out
    assert router.closure("claude").until is None and _outcomes(state)[0] == ("claude", "unavailable")
    log = json.dumps(state.provider_calls())
    assert "someone@example.com" not in log and "Synthetic Org" not in log  # the account stays out of the log


@pytest.mark.parametrize("login", [
    CliResult(0, "", f"Logged in using an API key - {KEY[:8]}***{KEY[-4:]}\n"),
    CliResult(0, f"Logged in using an API key - {KEY}\n", ""), CliResult(1, "", "Not logged in\n"),
    CliResult(1, "", "Logged in using ChatGPT\n"), CliResult(0, "", "Logged in using ChatGPT\nbut also something\n"),
    CliResult(0, "", ""), subprocess.TimeoutExpired(["codex"], 60), FileNotFoundError(2, "No such file"),
])
def test_codex_on_a_cached_api_key_or_any_other_login_is_refused_before_the_prompt_is_sent(tmp_path, login):
    state = RunState.open(_config(), tmp_path)
    codex = FakeCli(codex_reply(), login=login)
    router = SubscriptionRouter([CodexCli(runner=codex)], clock=Clock())
    with pytest.raises(ProvidersExhausted):
        router.generate_for_run(state, "H1")
    assert codex.order == ["login"] and codex.calls == []
    assert _outcomes(state) == [("codex", "unavailable"), (ROUTER, "stopped")]
    log = json.dumps(state.provider_calls())
    assert KEY not in log and "KKKK" not in log and "sk-proj" not in log


def test_an_answer_whose_stream_never_shows_the_subscription_login_is_refused(tmp_path):
    state = RunState.open(_config(), tmp_path)
    reply = claude_reply()
    no_init = CliResult(0, "\n".join(line for line in reply.stdout.splitlines() if '"init"' not in line), "")
    router = _router(claude := FakeCli(no_init), FakeCli(codex_reply()))
    assert router.generate_for_run(state, "H1").provider == "codex"
    assert len(claude.calls) == 1 and router.closure("claude").until is None
    assert state.provider_calls("claude")[0]["detail"]["note"] == "no init event"


def test_a_timeout_passes_the_request_on(tmp_path):
    state = RunState.open(_config(), tmp_path)
    claude = FakeCli(subprocess.TimeoutExpired(["claude"], 5), claude_reply())
    router = _router(claude, FakeCli(codex_reply()), timeout=5)
    assert router.generate_for_run(state, "H1").provider == "codex"
    assert router.generate_for_run(state, "H2").provider == "claude"
    assert claude.calls[0]["timeout"] == 5.0
    assert "within 5 s" in state.provider_calls("claude")[0]["detail"]["error"]


# -- a clean stop --------------------------------------------------------------------------------------------------


def test_when_neither_provider_can_continue_the_run_stops_cleanly_and_resumes_later(tmp_path):
    state, clock = RunState.open(_config(), tmp_path), Clock()
    reopen = T0 + timedelta(hours=3)
    router = _router(FakeCli(claude_reply(error=f"Claude AI usage limit reached|{_epoch(reopen)}")),
                     FakeCli(codex_reply(error="You've hit your usage limit. Upgrade to Pro or try again at 3:05 PM.")),
                     clock)
    with pytest.raises(ProvidersExhausted) as info:
        router.generate_for_run(state, "H1")
    assert info.value.reopens_at == reopen and set(info.value.closures) == {"claude", "codex"}
    assert state.status == "stopped" and state.generations() == []
    assert _outcomes(state) == [("claude", "limit"), ("codex", "limit"), (ROUTER, "stopped")]
    stop = state.provider_calls()[-1]["detail"]
    assert stop["reopens_at"] == reopen.isoformat() and stop["providers"]["codex"]["until"] is None
    assert state.summary()["providers"] == {"claude": {"limit": 1}, "codex": {"limit": 1}, ROUTER: {"stopped": 1}}

    # a closed router asks nobody and stops the run again
    with pytest.raises(ProvidersExhausted):
        router.generate_for_run(state, "H2")
    assert _outcomes(state)[-1] == (ROUTER, "stopped")

    # the next session: Claude's closure is restored from the log, Codex's (no reset time) is not
    resumed = RunState.open(_config(), tmp_path)
    clock.advance(hours=1)
    claude, codex = FakeCli(claude_reply()), FakeCli(codex_reply())
    later = _router(claude, codex, clock)
    assert later.generate_for_run(resumed, "H1").provider == "codex" and claude.calls == []
    clock.advance(hours=2)
    assert later.generate_for_run(resumed, "H2").provider == "claude"
    assert resumed.status == "running"


def test_when_an_open_provider_failed_the_error_propagates_and_the_run_goes_on(tmp_path):
    state = RunState.open(_config(), tmp_path)
    router = _router(FakeCli(CliResult(1, "", "boom")), FakeCli(codex_reply(error="You've hit your usage limit")))
    with pytest.raises(ProviderError, match="no provider answered") as info:
        router.generate_for_run(state, "H1")
    assert not isinstance(info.value, ProviderUnavailable)
    assert state.status == "running" and _outcomes(state) == [("claude", "error"), ("codex", "limit")]


def test_a_limit_whose_reset_has_passed_leaves_the_provider_open_and_does_not_stop_the_run(tmp_path):
    state, clock = RunState.open(_config(), tmp_path), Clock()
    past = T0 - timedelta(minutes=10)
    router = _router(FakeCli(claude_reply(error=f"Claude AI usage limit reached|{_epoch(past)}"), claude_reply()),
                     FakeCli(FileNotFoundError(2, "No such file")), clock)
    with pytest.raises(ProviderError, match="no provider answered") as info:
        router.generate_for_run(state, "H1")
    assert not isinstance(info.value, ProvidersExhausted) and state.status == "running"
    assert router.closure("claude") is None and router.closure("codex").until is None
    assert router.generate_for_run(state, "H1").provider == "claude"  # asked again


def test_a_finished_run_or_a_bad_request_asks_no_provider(tmp_path):
    state = RunState.open(_config(), tmp_path)
    router = _router(FakeCli(), FakeCli())
    with pytest.raises(ValueError, match="not in the snapshot"):
        router.generate_for_run(state, "H1", extra_fields=("missing_field",))
    with pytest.raises(KeyError):
        router.generate_for_run(state, "H9")
    state.finish()
    with pytest.raises(RunClosed):
        router.generate_for_run(state, "H1")
    assert state.provider_calls() == []


def test_router_and_providers_refuse_bad_settings():
    with pytest.raises(ValueError, match="distinct"):
        SubscriptionRouter([ClaudeCli(), ClaudeCli()])
    with pytest.raises(ValueError, match="distinct"):
        SubscriptionRouter([ClaudeCli(name=ROUTER)])
    for gate in (0, 1.5, True, "0.8"):
        with pytest.raises(ValueError, match="gate"):
            SubscriptionRouter(gate=gate)
    with pytest.raises(ValueError, match="timeout"):
        ClaudeCli(timeout=0)
    with pytest.raises(ValueError, match="command"):
        CodexCli(command=())
    assert [p.name for p in SubscriptionRouter().providers] == ["claude", "codex"]


# -- provider diagnostics stay private ---------------------------------------------------------------------------------


SECRET = "sk-ant-api03-" + "Q" * 40


def test_what_a_cli_printed_stays_out_of_errors_and_keys_out_of_the_log(tmp_path):
    state = RunState.open(_config(), tmp_path)
    stderr = f"fatal: auth header Authorization: Bearer {SECRET}; api_key={SECRET} at C:/Users/someone/x.js"
    router = _router(FakeCli(CliResult(1, "", stderr)), FakeCli(codex_reply(error=f"stream error {SECRET}")))
    with pytest.raises(ProviderError) as info:
        router.generate_for_run(state, "H1")
    message = str(info.value)
    assert "fatal" not in message and "someone" not in message and SECRET not in message
    log = json.dumps(state.provider_calls())
    assert SECRET not in log and "Q" * 20 not in log
    assert "fatal: auth header" in state.provider_calls("claude")[0]["detail"]["note"]  # the rest is kept, privately


def test_the_log_lives_with_the_private_run_records():
    with pytest.raises(ValueError, match="private"):
        RunState.open(_config(), REPO / "tmp-runs")


# -- a saved generation keeps its log entry --------------------------------------------------------------------------


class FailingWrites:
    """Makes the run's write transactions numbered in ``at`` (1 = the first while active) fail after their writes,
    so they roll back, as a full disk or a lost file lock would. With ``chained``, the error raised is a second one
    raised while handling the first (a failed cleanup), so a chain of two leaves the run's code."""

    def __init__(self, at=(), chained=False):
        self.at, self.count, self.active, self.chained = set(at), 0, True, chained
        self._tx = RunState._tx

    def __enter__(self):
        outer = self

        @contextlib.contextmanager
        def tx(state):
            with outer._tx(state) as c:
                yield c
                if outer.active:
                    outer.count += 1
                    if outer.count in outer.at:
                        if outer.chained:
                            try:
                                raise sqlite3.OperationalError("injected write failure")
                            except sqlite3.OperationalError:
                                raise sqlite3.OperationalError("injected cleanup failure")  # noqa: B904
                        raise sqlite3.OperationalError("injected write failure")

        self._patch = mock.patch.object(RunState, "_tx", tx)
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()


@pytest.mark.parametrize("failing", [1, 2])
def test_a_failed_write_after_a_reply_at_85_percent_leaves_no_generation_without_its_closure(tmp_path, failing):
    """The review's reproduction: a write after Claude's reply at 85% fails (the first: the save; the second: what
    came after it, the log entry when the two were apart). A generation is kept only with its entry, the closure is
    logged either way, and a resumed run does not ask Claude before the reset."""
    state, clock = RunState.open(_config(), tmp_path), Clock()
    reset = T0 + timedelta(hours=2)
    router = _router(FakeCli(claude_reply(windows={"five_hour": (0.85, reset)})), FakeCli(), clock)
    with FailingWrites(at={failing}), contextlib.suppress(sqlite3.OperationalError):
        router.generate_for_run(state, "H1")
    resumed = RunState.open(_config(), tmp_path)
    [logged] = resumed.provider_calls()
    saved = [(g["hypothesis_id"], g["attempt"], g["provider"]) for g in resumed.generations()]
    if logged["outcome"] == "accepted":
        assert saved == [(logged["hypothesis_id"], logged["attempt"], logged["provider"])] == [("H1", 0, "claude")]
    else:
        assert (logged["provider"], logged["outcome"], saved) == ("claude", "unsaved", [])
    assert logged["detail"]["closed_until"] == reset.isoformat()
    claude, codex = FakeCli(), FakeCli(codex_reply())
    assert _router(claude, codex, clock).generate_for_run(resumed, "H2").provider == "codex"
    assert claude.order == []  # not even its login was checked: it is closed until the reset


def test_when_every_write_fails_nothing_is_kept_half_written(tmp_path):
    state = RunState.open(_config(), tmp_path)
    router = _router(FakeCli(claude_reply(windows={"five_hour": (0.85, T0 + timedelta(hours=2))})), FakeCli())
    with FailingWrites(at={1, 2}), pytest.raises(sqlite3.OperationalError):
        router.generate_for_run(state, "H1")
    resumed = RunState.open(_config(), tmp_path)
    assert resumed.generations() == [] and resumed.provider_calls() == []  # asked again next time: the call repeats

    # a stop and its reason are written together too
    stopping = SubscriptionRouter([CodexCli(runner=FakeCli(login=CliResult(1, "", "Not logged in")))], clock=Clock())
    with FailingWrites(at={2}), pytest.raises(sqlite3.OperationalError):  # 1: the unavailable entry, 2: the stop
        stopping.generate_for_run(resumed, "H1")
    assert resumed.status == "running" and _outcomes(resumed) == [("codex", "unavailable")]


def test_an_overlapping_call_with_the_same_answer_keeps_one_accepted_entry_and_the_closure(tmp_path):
    """The review's reproduction: two routers on the same run and attempt both ask Claude before either saves. The
    first reply (85%, reset ahead) is saved first; the second (no usage window) brings the same answer after it."""
    state, clock = RunState.open(_config(), tmp_path), Clock()
    reset = T0 + timedelta(hours=2)
    first = _router(FakeCli(claude_reply(windows={"five_hour": (0.85, reset)})), FakeCli(), clock)
    no_window = CliResult(0, "\n".join(line for line in claude_reply().stdout.splitlines()
                                       if "rate_limit_event" not in line), "")

    def overlapped(argv, cwd):  # the second call is in flight while the first one answers and is saved
        assert first.generate_for_run(state, "H1").provider == "claude"
        return no_window

    second_claude, second_codex = FakeCli(overlapped), FakeCli(codex_reply())
    second = _router(second_claude, second_codex, clock)
    assert second.generate_for_run(state, "H1").provider == "claude"

    assert [(g["attempt"], g["provider"]) for g in state.generations()] == [(0, "claude")]
    assert _outcomes(state) == [("claude", "accepted"), ("claude", "duplicate")]  # one accepted entry
    assert state.provider_calls()[1]["detail"]["closed"] is False  # the second call saw no window itself
    # neither the second router nor a fresh one asks Claude again before the reset
    assert second.generate_for_run(state, "H2").provider == "codex" and len(second_claude.calls) == 1
    fresh_claude = FakeCli()
    assert _router(fresh_claude, FakeCli(codex_reply()), clock).generate_for_run(state, "H3").provider == "codex"
    assert fresh_claude.order == []
    clock.t = reset  # Claude is asked again once the window has reset
    assert _router(FakeCli(claude_reply()), FakeCli(), clock).generate_for_run(state, "H4").provider == "claude"


def test_a_provider_another_router_closed_during_the_request_is_not_asked(tmp_path):
    """While the first router waits on Claude, a second router on the run finds Codex at its limit. Claude then
    fails, and the first router does not ask Codex: it reads the log before each provider, not once per request."""
    state, clock = RunState.open(_config(), tmp_path), Clock()
    reset = T0 + timedelta(hours=3)
    second = _router(FakeCli(claude_reply(error="Internal server error", rc=1)),
                     FakeCli(codex_reply(error=f"You've hit your usage limit|limit reached|{_epoch(reset)}")), clock)

    def overlapped(argv, cwd):
        with pytest.raises(ProviderError):  # Claude failed, Codex closed: the run goes on
            second.generate_for_run(state, "H1")
        return claude_reply(error="Internal server error", rc=1)

    first_codex = FakeCli(codex_reply())
    with pytest.raises(ProviderError):
        _router(FakeCli(overlapped), first_codex, clock).generate_for_run(state, "H1")
    assert first_codex.order == []  # not even its login was checked
    assert _outcomes(state) == [("claude", "error"), ("codex", "limit"), ("claude", "error")]
    assert _closed_until(state.provider_calls("codex")[0]) == reset


def test_a_closure_logged_while_the_login_is_checked_stops_the_prompt(tmp_path):
    """The review's reproduction: while router A waits for ``claude auth status``, router B answers another
    hypothesis with Claude at 85% and a reset ahead. A's login check then succeeds, but A sends Claude no prompt:
    it reads the log again just before sending, and asks Codex instead."""
    state, clock = RunState.open(_config(), tmp_path), Clock()
    reset = T0 + timedelta(hours=2)
    b = _router(FakeCli(claude_reply(windows={"five_hour": (0.85, reset)})), FakeCli(), clock)

    def login_meanwhile(argv, cwd):
        assert b.generate_for_run(state, "H2").provider == "claude"
        return CLAUDE_LOGIN_OK

    a_claude, a_codex = FakeCli(login=login_meanwhile), FakeCli(codex_reply())
    assert _router(a_claude, a_codex, clock).generate_for_run(state, "H1").provider == "codex"
    assert a_claude.order == ["login"]  # its login was checked, then no prompt was sent
    assert _outcomes(state) == [("claude", "accepted"), ("codex", "accepted")]  # B's Claude, then A's Codex
    assert _closed_until(state.provider_calls("claude")[0]) == reset


@pytest.mark.parametrize("step", ["arguments", "prompt"])
def test_a_closure_logged_while_the_call_is_prepared_stops_the_prompt(tmp_path, step):
    """The second review's reproduction: router A has passed Codex's login check and is preparing the call (writing
    its schema file, or building its prompt) when router B, on another hypothesis, hits Codex's limit with a reset
    two hours ahead and gets its answer from Claude. A sends Codex no prompt: it falls through to Claude, and only
    B's call is in Codex's log. ``_pausing`` is defined with the property below."""
    state, clock = RunState.open(_config(), tmp_path), Clock()
    reset = T0 + timedelta(hours=2)
    limit = codex_reply(error=f"You've hit your usage limit|limit reached|{_epoch(reset)}")
    b = SubscriptionRouter([CodexCli(runner=FakeCli(limit)), ClaudeCli(runner=FakeCli(claude_reply()))], clock=clock)

    def meanwhile(at):
        if at == step:
            assert b.generate_for_run(state, "H2").provider == "claude"

    a_codex = FakeCli(codex_reply())
    a = SubscriptionRouter([_pausing(CodexCli(runner=a_codex), meanwhile), ClaudeCli(runner=FakeCli(claude_reply()))],
                           clock=clock)
    assert a.generate_for_run(state, "H1").provider == "claude"
    assert a_codex.order == ["login"]  # its login was checked and its call prepared, then no prompt was sent
    assert [(c["hypothesis_id"], c["outcome"]) for c in state.provider_calls("codex")] == [("H2", "limit")]
    assert _closed_until(state.provider_calls("codex")[0]) == reset


# -- a real subprocess -----------------------------------------------------------------------------------------------


_FAKE_CLI = r'''
import json, os, sys, time
if sys.argv[-3:] == ["auth", "status", "--json"]:
    print(json.dumps({"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty",
                      "keys_seen": sorted(k for k in os.environ if k.upper().endswith("API_KEY"))}))
    sys.exit(0)
if "--sleep" in sys.argv:
    time.sleep(30)
prompt = sys.stdin.read()
with open(os.environ["FAKE_REPORT"], "w", encoding="utf-8") as f:
    json.dump({"argv": sys.argv[1:], "cwd": os.getcwd(), "env": sorted(os.environ), "stdin": prompt}, f)
sys.stdout.write(open(os.environ["FAKE_STREAM"], encoding="utf-8").read())
'''


def test_a_real_subprocess_gets_the_prompt_on_stdin_without_api_keys(tmp_path, monkeypatch):
    script, stream, report = tmp_path / "fake_claude.py", tmp_path / "stream.jsonl", tmp_path / "report.json"
    script.write_text(_FAKE_CLI, encoding="utf-8")
    stream.write_text(claude_reply().stdout, encoding="utf-8")
    monkeypatch.setenv("FAKE_STREAM", str(stream))
    monkeypatch.setenv("FAKE_REPORT", str(report))
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    state = RunState.open(_config(), tmp_path / "runs")
    claude = ClaudeCli(command=(sys.executable, str(script)), timeout=60)
    gen = SubscriptionRouter([claude], clock=Clock()).generate_for_run(state, "H1", grid=ONE)
    assert gen.provider == "claude"
    seen = json.loads(report.read_text(encoding="utf-8"))
    assert seen["stdin"] == _request(grid=ONE).prompt()
    assert not {"ANTHROPIC_API_KEY", "OPENAI_API_KEY"} & {k.upper() for k in seen["env"]}
    assert seen["argv"][0] == "-p" and seen["argv"][seen["argv"].index("--tools") + 1] == ""
    assert REPO not in Path(seen["cwd"]).resolve().parents

    slow = ClaudeCli(command=(sys.executable, str(script), "--sleep"), timeout=1)
    with pytest.raises(ProviderError, match="within 1 s"):
        slow.generate(_request(grid=ONE))


# -- properties ------------------------------------------------------------------------------------------------------


_JSON = st.recursive(
    st.none() | st.booleans() | st.integers(-10**30, 10**30) | st.floats() | st.text(max_size=20),
    lambda kids: st.lists(kids, max_size=4) | st.dictionaries(st.text(max_size=12), kids, max_size=4),
    max_leaves=20)
_WINDOW_INFO = st.fixed_dictionaries({}, optional={
    "status": st.sampled_from(["allowed", "allowed_warning", "rejected", 3, None]),
    "rateLimitType": st.sampled_from(["five_hour", "seven_day", "", None, 7]),
    "utilization": _JSON, "resetsAt": _JSON,
    "unifiedWindows": st.dictionaries(st.sampled_from(["five_hour", "seven_day", "", "x" * 60]),
                                      st.fixed_dictionaries({}, optional={"utilization": _JSON, "resetsAt": _JSON,
                                                                          "status": _JSON}) | _JSON, max_size=3)
                      | _JSON})


@PROPERTY
@given(info=_WINDOW_INFO | _JSON)
def test_property_any_rate_limit_info_reads_as_windows_never_a_crash(info):
    for w in usage_windows(info):
        assert isinstance(w, UsageWindow) and w.name and len(w.name) <= 40
        assert w.utilization is None or (w.utilization >= 0 and w.utilization < float("inf"))
        assert w.resets_at is None or w.resets_at.tzinfo is not None
        json.dumps(w.to_dict())


@PROPERTY
@given(value=_JSON | st.text() | st.integers())
def test_property_any_time_value_reads_as_utc_or_none(value):
    t = _utc(value)
    assert t is None or t.utcoffset() == timedelta(0)


_EVENT_TYPES = ["system", "assistant", "rate_limit_event", "result", "user", "turn.completed", "turn.failed",
                "error", "item.completed", "thread.started"]
_EVENT = st.fixed_dictionaries({"type": st.sampled_from(_EVENT_TYPES)}, optional={
    "subtype": st.sampled_from(["init", "success", "error_max_turns"]) | _JSON,
    "apiKeySource": st.sampled_from(["none", "ANTHROPIC_API_KEY"]) | _JSON, "is_error": _JSON, "result": _JSON,
    "structured_output": _JSON | st.just(FLAT), "usage": _JSON, "total_cost_usd": _JSON,
    "rate_limit_info": _WINDOW_INFO, "api_error_status": _JSON, "message": _JSON, "error": _JSON,
    "item": st.fixed_dictionaries({"type": st.just("agent_message"), "text": st.text(max_size=30)}) | _JSON})
_LINE = _EVENT.map(json.dumps) | st.text(max_size=40) | _JSON.map(json.dumps)


_MESSAGE = re.compile(r"(claude|codex): (gave no answer \(exit status -?\d+(, an error result|, no result)?\)"
                      r"|reported its usage limit(; resets [0-9T:+-]+)?|is not signed in"
                      r"|is not on the subscription login \(a call could bill an API key\)"
                      r"|could not confirm its subscription login|could not start '[^']*')")


def _subscription_init(lines):
    """Whether a Claude stream's first init event shows the subscription login."""
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict) and e.get("type") == "system" and e.get("subtype") == "init":
            return e.get("apiKeySource") == "none"
    return False


@PROPERTY
@given(lines=st.lists(_LINE, max_size=8), stderr=st.text(max_size=80), rc=st.sampled_from([0, 1, -9]),
       codex=st.booleans())
def test_property_any_cli_output_is_an_answer_or_a_provider_error_never_a_crash(lines, stderr, rc, codex):
    result = CliResult(rc, "\n".join(lines), stderr)
    provider = (CodexCli if codex else ClaudeCli)(runner=FakeCli(result))
    try:
        answer = provider.generate(_request(grid=ONE))
    except ProviderError as e:
        assert _MESSAGE.fullmatch(str(e)), str(e)  # built from fixed words, never from what the CLI printed
    else:
        assert isinstance(answer, (str, dict))
        assert codex or _subscription_init(lines)  # Claude: only from a session that showed the subscription
    assert isinstance(provider.last_report, CallReport)
    json.dumps(provider.last_report.to_dict())
    assert len(provider.last_report.note) <= NOTE_CHARS


_LOGIN_TEXT = st.sampled_from(["Logged in using ChatGPT", "Logged in using an API key - " + KEY[:8] + "***",
                               "Not logged in", "", "Logged in using ChatGPT\nLogged in using an API key"]) | st.text(
    max_size=40)
_LOGIN_JSON = st.fixed_dictionaries({}, optional={
    "loggedIn": st.sampled_from([True, False, 1, "true", None]), "authMethod": st.sampled_from(
        ["claude.ai", "api_key", "oauth_token", "", None, 0]), "apiProvider": st.sampled_from(
        ["firstParty", "bedrock", "vertex", None]), "apiKeySource": st.sampled_from(
        ["none", "ANTHROPIC_API_KEY", "apiKeyHelper", None, False]), "email": st.just("someone@example.com"),
    "apiKey": st.just(KEY), "extra": _JSON})


@PROPERTY
@given(data=st.data(), rc=st.sampled_from([0, 0, 1, -9]), codex=st.booleans())
def test_property_the_prompt_is_sent_only_after_the_subscription_login_is_confirmed(data, rc, codex):
    if codex:
        out, err = data.draw(st.sampled_from([("", "x"), ("x", ""), ("x", "x")]), label="where")
        text = data.draw(_LOGIN_TEXT, label="login text")
        login = CliResult(rc, text if out else "", text if err else "")
        subscription = rc == 0 and text.strip() == "Logged in using ChatGPT" and not (out and err)  # one line only
    else:
        status = data.draw(_LOGIN_JSON | _JSON, label="login json")
        raw = json.dumps(status) if data.draw(st.booleans(), label="as json") else data.draw(st.text(max_size=30))
        login = CliResult(rc, raw, "")
        subscription = (rc == 0 and isinstance(status, dict) and raw == json.dumps(status)
                        and status.get("loggedIn") is True and status.get("authMethod") == "claude.ai"
                        and status.get("apiProvider") == "firstParty" and status.get("apiKeySource") in (None, "none"))
    cli = FakeCli(codex_reply() if codex else claude_reply(), login=login)
    provider = (CodexCli if codex else ClaudeCli)(runner=cli)
    try:
        provider.generate(_request(grid=ONE))
    except ProviderUnavailable as e:
        assert not subscription and str(e) == f"{provider.name}: {NOT_SUBSCRIPTION}"
        assert cli.calls == []  # refused before the prompt was sent
    else:
        assert subscription and len(cli.calls) == 1
    assert cli.order[0] == "login" and len(cli.logins) == 1
    note = json.dumps(provider.last_report.to_dict())
    assert KEY not in note and KEY[:8] not in note and "someone@example.com" not in note


class CodexHome:
    """Plays Codex's credential stores. The user's config may choose a store (None: it does not, and Codex's default
    "file" applies); each store holds a ChatGPT login, an API-key login or none. A command reads the store a
    ``-c cli_auth_credentials_store=`` override names, else the config's (not loaded under ``--ignore-user-config``),
    else "file"; "auto" reads the OS keyring. ``login status`` reports that login; ``exec`` records in ``used`` the
    login it called the model with, and answers."""

    _STATUS = {"chatgpt": "Logged in using ChatGPT", "api_key": f"Logged in using an API key - {KEY[:8]}***{KEY[-4:]}",
               None: "Not logged in"}

    def __init__(self, config_store: str | None, file: str | None, keyring: str | None):
        self.config_store, self.stores = config_store, {"file": file, "keyring": keyring}
        self.used: list[str] = []

    def login(self, argv: list[str]) -> str | None:
        chosen = None if "--ignore-user-config" in argv else self.config_store
        for flag, value in zip(argv, argv[1:]):
            if flag in ("-c", "--config") and value.startswith("cli_auth_credentials_store="):
                chosen = value.split("=", 1)[1].strip("\"'")
        chosen = chosen or "file"
        return self.stores["keyring" if chosen == "auto" else chosen]

    def __call__(self, argv, stdin, cwd, env, timeout):
        argv, login = list(argv), self.login(list(argv))
        if argv[-2:] == ["login", "status"]:
            return CliResult(0 if login else 1, "", self._STATUS[login] + "\n")
        if login is None:
            return CliResult(1, "", "Not logged in. Run codex login.\n")
        self.used.append(login)
        return codex_reply()(argv, Path(cwd))


@PROPERTY
@given(config_store=st.sampled_from([None, "file", "keyring", "auto"]),
       file=st.sampled_from(["chatgpt", "api_key", None]), keyring=st.sampled_from(["chatgpt", "api_key", None]))
def test_property_codex_checks_the_login_its_call_will_use(config_store, file, keyring):
    """Whatever store the user's config chooses and whatever each store holds (they may disagree), the prompt goes
    out only on the ChatGPT login, and is refused only when the call would not have used it."""
    home = CodexHome(config_store, file, keyring)
    provider = CodexCli(runner=home)
    with tempfile.TemporaryDirectory() as td:
        call_login = home.login([*provider.command, *provider._args(_request(grid=ONE), Path(td))])
    try:
        provider.generate(_request(grid=ONE))
    except ProviderUnavailable as e:
        assert str(e) == f"codex: {NOT_SUBSCRIPTION}" and home.used == []  # refused before the prompt went out
    assert home.used in ([], ["chatgpt"])  # never sent on an API-key login
    assert (home.used == ["chatgpt"]) == (call_login == "chatgpt")  # and refused only when it would have been



_BODY = st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-", min_size=12, max_size=40)
_PAD = st.text(alphabet=" .,:;()!?\n", max_size=30)


@PROPERTY
@given(body=_BODY, form=st.sampled_from(["sk-ant-api03-{}", "sk-proj-{}", "Bearer {}", "bearer {}", "api_key={}",
                                         "API-KEY: {}", "token: '{}'", "password={}", '"access_token": "{}"',
                                         "eyJ{}.payload.sig"]),
       before=_PAD, after=_PAD, limit=st.integers(10, 400))
def test_property_a_key_or_token_never_survives_redaction(body, form, before, after, limit):
    out = redact(f"{before} {form.format(body)} {after}", limit)
    assert body not in out and len(out) <= limit


@PROPERTY
@given(text=st.text(max_size=60), share=st.integers(0, 150), apostrophe=st.sampled_from(["'", "’"]))
def test_property_a_reported_share_is_read_whatever_surrounds_it(text, share, apostrophe):
    signal = scan_messages(f"{text}\nYou{apostrophe}ve used {share}% of your weekly limit")
    assert signal.used is not None and signal.used >= share / 100 - 1e-12


_ANSWERED = st.tuples(st.just("answer"), st.sampled_from([None, 0.1, 0.79, GATE, 0.95, 1.0, 1.3]),
                      st.sampled_from(["allowed", "allowed_warning", "rejected"]),
                      st.sampled_from([None, -60, 60, 300, 6000]))
_OUTCOMES = st.one_of(
    _ANSWERED,
    st.tuples(st.just("limit"), st.sampled_from([None, -10, 60, 300])),
    st.just(("error",)), st.just(("unavailable",)), st.just(("invalid",)))
_LOGGED = {"answer": "accepted", "limit": "limit", "error": "error", "unavailable": "unavailable",
           "invalid": "invalid_response"}
_OPEN = datetime.min.replace(tzinfo=timezone.utc)


class Scripted:
    """A provider whose every call draws its outcome: an answer with a usage window, a limit, an error, a lost
    login or a bad answer. Records (name, time, outcome) per call. ``during``, when given, runs with the provider
    while its call is in flight, after the outcome is drawn and before it is returned."""

    def __init__(self, name: str, data, clock: Clock, calls: list, outcomes=_OUTCOMES, during=None):
        self.name, self.data, self.clock, self.calls, self.outcomes = name, data, clock, calls, outcomes
        self.during = during
        self.last_report: CallReport | None = None

    def generate(self, request):
        outcome = self.data.draw(self.outcomes, label=f"{self.name} call")
        self.calls.append((self.name, self.clock(), outcome))
        if self.during is not None:
            self.during(self)
        kind, now = outcome[0], self.clock()
        if kind == "answer":
            _, u, status, minutes = outcome
            reset = None if minutes is None else now + timedelta(minutes=minutes)
            self.last_report = CallReport(self.name, windows=(UsageWindow("five_hour", u, reset, status),))
            return FLAT
        if kind == "limit":
            raise ProviderLimit(self.name, "limit", None if outcome[1] is None else now + timedelta(minutes=outcome[1]))
        if kind == "error":
            raise ProviderError(self.name, "failed")
        if kind == "unavailable":
            raise ProviderUnavailable(self.name, "not signed in")
        return {"expression": "rank(syn_ret)"}


def _later(a: datetime | None, b: datetime | None) -> datetime | None:
    return None if a is None or b is None else max(a, b)


@hyp_settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=st.data(), requests=st.integers(1, 8))
def test_property_the_router_asks_in_order_never_a_closed_provider_and_stops_only_when_all_are_closed(data, requests):
    """Against a model: per provider, the time it reopens (``_OPEN`` when open, None when not in this router's life).
    An answer whose window is at or above the gate or closed, a limit and a lost login close it (the later end wins);
    a new router keeps only closures with a reset time still ahead."""
    clock, calls = Clock(), []
    providers = [Scripted("claude", data, clock, calls), Scripted("codex", data, clock, calls)]
    reopen = {p.name: _OPEN for p in providers}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        state = RunState.open(_config(), td)
        router = SubscriptionRouter(providers, clock=clock)
        for attempt in range(requests):
            clock.advance(minutes=data.draw(st.sampled_from([0, 30, 90, 400, 7000]), label="minutes"))
            if data.draw(st.booleans(), label="new router"):
                router = SubscriptionRouter(providers, clock=clock)
                reopen = {n: (_OPEN if t is None else t) for n, t in reopen.items()}
            now, before, logged, status = clock(), len(calls), len(state.provider_calls()), state.status
            try:
                result = router.generate_for_run(state, "H1", attempt=attempt, grid=ONE)
            except Exception as e:  # noqa: BLE001 - checked against the model below
                result = e
            made = calls[before:]

            expected_calls, expect = [], None
            for p in providers:
                if reopen[p.name] is not None and reopen[p.name] <= now:
                    expected_calls.append(p.name)
                    assert len(made) >= len(expected_calls), f"{p.name} was open but not asked"
                    name, _, outcome = made[len(expected_calls) - 1]
                    assert name == p.name, f"asked {name} before {p.name}"
                    kind = outcome[0]
                    closes = []
                    if kind == "answer":
                        _, u, status, minutes = outcome
                        if status == "rejected" or (u is not None and u >= GATE):
                            closes.append(None if minutes is None else now + timedelta(minutes=minutes))
                    elif kind == "limit":
                        closes.append(None if outcome[1] is None else now + timedelta(minutes=outcome[1]))
                    elif kind == "unavailable":
                        closes.append(None)
                    for c in closes:
                        reopen[p.name] = _later(reopen[p.name], c)
                    if kind in ("answer", "invalid"):
                        expect = kind
                        break
            assert [n for n, _, _ in made] == expected_calls  # never a closed provider, never past an answer

            rows = state.provider_calls()[logged:]
            assert [(r["provider"], r["outcome"]) for r in rows[:len(made)]] == \
                [(n, _LOGGED[o[0]]) for n, _, o in made]
            if expect == "answer":
                assert result.provider == expected_calls[-1] and len(rows) == len(made)
                assert state.generation("H1", attempt)["provider"] == expected_calls[-1]
            elif expect == "invalid":
                assert isinstance(result, InvalidResponse) and state.generation("H1", attempt) is None
            elif any(t is not None and t <= now for t in reopen.values()):  # someone is still open: no stop
                assert type(result) is ProviderError and len(rows) == len(made) and state.status == status
            else:
                assert isinstance(result, ProvidersExhausted) and state.status == "stopped"
                assert (rows[-1]["provider"], rows[-1]["outcome"]) == (ROUTER, "stopped")
                known = [t for t in reopen.values() if t is not None]
                assert result.reopens_at == (min(known) if known else None)
            for p in providers:  # the router's view matches the model's
                c = router.closure(p.name)
                is_open = reopen[p.name] is not None and reopen[p.name] <= now
                assert (c is None) == is_open and (c is None or c.until == reopen[p.name])


# -- properties: a refusal shows none of the answer ------------------------------------------------------------------


_MARK = st.text(alphabet="ABCDEFGHJKLMNPRSTUVWXYZ", min_size=6, max_size=16).map(lambda s: "QZ" + s)


def _bad_answer(shape: str, m: str):
    """An answer off the schema or failing the checks, with the marker ``m`` wherever the shape puts it."""
    low = m.lower()
    return {
        "text": f"Here is my idea {m}: rank the returns.",
        "cut": json.dumps({**GOOD, "rationale": m})[:-3],
        "list": json.dumps([m, GOOD]),
        "extra_key": {**GOOD, m: m},
        "missing": {"expression": m, "rationale": m},
        "sign": {**GOOD, "expected_sign": m},
        "sign_object": {**GOOD, "expected_sign": {m: [m]}},
        "window": {**GOOD, "window": m},
        "window_value": {**GOOD, "window": 7, "rationale": m},
        "expression_type": {**GOOD, "expression": [m]},
        "rationale_type": {**GOOD, "rationale": {m: 1}},
        "too_long": {**GOOD, "rationale": m * 400},
        "field": {**GOOD, "expression": f"rank({low})", "window": None, "rationale": m},
        "operator": {**GOOD, "expression": f"{low}(syn_ret)", "window": None},
        "syntax": {**GOOD, "expression": f"rank(syn_ret)) {m}", "window": None},
        "forward": {**GOOD, "expression": f"rank(ts_delay(syn_ret, -1)) + 0 * rank({low})", "window": None},
    }[shape]


_SHAPES = ["text", "cut", "list", "extra_key", "missing", "sign", "sign_object", "window", "window_value",
           "expression_type", "rationale_type", "too_long", "field", "operator", "syntax", "forward"]


def _while_handling(error: BaseException, call):
    """Run ``call`` from the handler of ``error``, as a caller handling its own error would."""
    try:
        raise error
    except type(error):
        call()


@PROPERTY
@given(m=_MARK, shape=st.sampled_from(_SHAPES), first=st.sampled_from(["claude", "codex"]),
       write=st.sampled_from(["ok", "fails", "fails_twice"]), in_handler=st.booleans())
def test_property_a_refused_answer_keeps_its_type_and_shows_none_of_its_content(m, shape, first, write, in_handler):
    """Whatever escapes the router for a refused answer (the refusal, or the error of a failed write of its log
    entry, alone or with a failed cleanup chained to it) shows nothing of the answer: not in its message, arguments,
    attributes or notes, nor in any exception chained to it, also when the router is called while the caller
    handles an error that quotes the answer."""
    answer = _bad_answer(shape, m)
    try:  # what the checks themselves say: the type and field the refusal must keep
        parse_response(answer, ONE)
    except InvalidResponse as e:
        expected, field = InvalidResponse, e.field
    else:
        expected, field = InvalidCandidate, None
    asked = FakeCli(claude_reply(answer) if first == "claude" else codex_reply(answer))
    other = FakeCli()
    pair = (ClaudeCli(runner=asked), CodexCli(runner=other)) if first == "claude" else \
        (CodexCli(runner=asked), ClaudeCli(runner=other))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        state = RunState.open(_config(), td)
        write_fails = write != "ok"
        escaping = sqlite3.OperationalError if write_fails else (InvalidResponse, InvalidCandidate)

        def call():
            SubscriptionRouter(pair, clock=Clock()).generate_for_run(state, "H1", grid=ONE)

        with (FailingWrites(at={1} if write_fails else (), chained=write == "fails_twice"),
              pytest.raises(escaping) as info):
            if in_handler:  # the caller's own error quotes the answer, as a caller that checked it itself would
                _while_handling(LookupError(f"the caller's own error about {answer!r}"), call)
            else:
                call()
        e = info.value
        shown = _shown(e)
        assert not any(m in s or m.lower() in s for s in shown), shown  # the whole chain, even a suppressed link
        assert state.generations() == [] and other.order == []  # nothing saved, no fallback
        if write_fails:  # the entry was not written either, and the write's error carried none of the answer
            assert state.provider_calls() == []
            return
        assert type(e) is expected and _chain(e) == [e]  # nothing chained to the refusal
        if field is not None:
            assert e.field == field
        assert _REFUSAL.fullmatch(str(e)), str(e)
        assert [o for _, o in _outcomes(state)] == ["invalid_response" if expected is InvalidResponse
                                                     else "invalid_candidate"]


# -- properties: failed writes and overlapping calls never split a generation from its entry or lose a closure ------


_MOSTLY_ANSWERS = st.one_of(_ANSWERED, _ANSWERED, _OUTCOMES)


def _closed_until(call: dict) -> datetime | None:
    return _utc(call["detail"].get("closed_until"))


def _log_closes(state: RunState, name: str, now: datetime) -> list[datetime]:
    """The resets still ahead that the run's log gives provider ``name``: non-empty while the log closes it."""
    return [u for c in state.provider_calls(name) if (u := _closed_until(c)) is not None and u > now]


@hyp_settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=st.data(), requests=st.integers(1, 6), failing=st.sets(st.integers(1, 10), max_size=3))
def test_property_after_failed_writes_and_overlapping_calls_each_generation_has_one_entry_and_closures_hold(
        data, requests, failing):
    """Two routers answer requests on the same run, with attempt numbers that repeat. While the first router's call
    is in flight, the second may make a whole request (the same attempt or another): both calls enter a provider
    before either saves, and the second saves first. Writes numbered in ``failing`` fail and roll back. Then:

    - no router asks a provider while the run's log says it is closed;
    - after the run is reopened, every saved generation has exactly one ``accepted`` entry, for the same call, and
      every ``accepted`` entry a saved generation; an overlapping call that brought the same answer is ``duplicate``;
    - a new router keeps each provider closed until the latest reset still ahead that any of its entries gave."""
    clock, calls, names = Clock(), [], ("claude", "codex")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        state = RunState.open(_config(), td)
        current = [0]  # the first router's attempt in flight
        asked_while_closed: list = []  # checked after the routers ran: an assertion in a call would be suppressed

        def asked(provider):
            if closes := _log_closes(state, provider.name, clock()):
                asked_while_closed.append((provider.name, closes))

        def overlapping(provider):
            asked(provider)
            if data.draw(st.booleans(), label="overlap"):
                attempt = data.draw(st.sampled_from([current[0], current[0], 0, 1, 2]), label="overlapping attempt")
                with contextlib.suppress(Exception):
                    second.generate_for_run(state, "H1", attempt=attempt, grid=ONE)

        second = SubscriptionRouter([Scripted(n, data, clock, calls, _MOSTLY_ANSWERS, during=asked) for n in names],
                                    clock=clock)
        first = SubscriptionRouter([Scripted(n, data, clock, calls, _MOSTLY_ANSWERS, during=overlapping)
                                    for n in names], clock=clock)
        with FailingWrites(at=failing):
            for _ in range(requests):
                clock.advance(minutes=data.draw(st.sampled_from([0, 30, 400]), label="minutes"))
                current[0] = data.draw(st.integers(0, 2), label="attempt")
                with contextlib.suppress(Exception):
                    first.generate_for_run(state, "H1", attempt=current[0], grid=ONE)
        assert asked_while_closed == []  # no provider asked while the log closed it

        resumed = RunState.open(_config(), td)
        log = resumed.provider_calls()

        def entries(outcome: str) -> list[tuple]:
            return sorted((c["hypothesis_id"], c["attempt"], c["provider"]) for c in log if c["outcome"] == outcome)

        saved = sorted((g["hypothesis_id"], g["attempt"], g["provider"]) for g in resumed.generations())
        assert saved == entries("accepted")
        assert set(entries("duplicate")) <= set(saved)  # the same answer, from the provider that saved it
        assert all(c["detail"]["gate"] == GATE for c in log if c["outcome"] in ("accepted", "duplicate"))

        fresh = SubscriptionRouter([Scripted(n, data, clock, calls) for n in names], clock=clock)
        fresh.restore(resumed)
        now = clock()
        for name in names:
            ahead = [u for c in resumed.provider_calls(name) if (u := _closed_until(c)) is not None and u > now]
            c = fresh.closure(name)
            assert (c.until if c else None) == (max(ahead) if ahead else None), name


# -- property: a closure logged while a login is checked or a call prepared stops the prompt ------------------------


_DRAWN = {"claude": st.sampled_from(["answer", "over_gate", "closed", "limit", "error"]),
          "codex": st.sampled_from(["answer", "limit", "error"])}


def _drawn_reply(name: str, kind: str, reset: datetime):
    """A reply of CLI ``name``: an answer (for Claude below the gate, over it, or with its window closed), a limit
    message with ``reset``, or a failure."""
    if name == "codex":
        if kind == "answer":
            return codex_reply()
        return codex_reply(error=f"You've hit your usage limit|limit reached|{_epoch(reset)}" if kind == "limit"
                           else "stream disconnected")
    if kind in ("answer", "over_gate"):
        return claude_reply(windows={"five_hour": (0.1 if kind == "answer" else 0.85, reset)})
    if kind == "closed":
        return claude_reply(windows={"five_hour": (1.0, reset)}, status="rejected")
    if kind == "limit":
        return claude_reply(error="You've hit your session limit", windows={"five_hour": (1.0, reset)},
                            status="rejected", rc=1)
    return claude_reply(error="Internal server error", rc=1)


def _pausing(provider, during):
    """``provider`` running ``during(step)`` as it prepares its call: before it builds its arguments (Codex writes
    the schema file then) and before it builds the prompt, both after its login check."""
    args, stdin = provider._args, provider._stdin

    def _args(request, folder):
        during("arguments")
        return args(request, folder)

    def _stdin(request):
        during("prompt")
        return stdin(request)

    provider._args, provider._stdin = _args, _stdin
    return provider


class DrawnCli:
    """CLI ``name`` for one router. Its login check first runs ``during("login")`` (when given), then succeeds;
    each prompt draws its reply. Every prompt sent is recorded in ``sends`` with the resets the run's log still held
    for ``name`` at that moment (non-empty: sent while the log closed it)."""

    def __init__(self, name, router, data, state, clock, sends, during=None):
        self.name, self.router, self.data, self.state, self.clock = name, router, data, state, clock
        self.sends, self.during = sends, during

    def __call__(self, argv, stdin, cwd, env, timeout):
        if _is_login(argv):
            if self.during is not None:
                self.during("login")
            return CODEX_LOGIN_OK if self.name == "codex" else CLAUDE_LOGIN_OK
        now = self.clock()
        self.sends.append((self.router, self.name, _log_closes(self.state, self.name, now)))
        kind = self.data.draw(_DRAWN[self.name], label=f"{self.router} {self.name} reply")
        reset = now + timedelta(minutes=self.data.draw(st.sampled_from([30, 120]), label="reset in"))
        r = _drawn_reply(self.name, kind, reset)
        return r(list(argv), Path(cwd)) if callable(r) else r


@hyp_settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=st.data(), requests=st.integers(1, 6))
def test_property_no_prompt_is_sent_while_the_log_closes_its_provider_even_one_closed_since_it_was_chosen(
        data, requests):
    """Two routers with Claude and Codex CLIs, in a drawn order, answer requests on the same run. While the first
    router checks a CLI's login or prepares its call (its arguments, its prompt), the second may make a whole
    request, whose reply may put Claude over the gate, close its window, or hit a limit of either. No router sends a
    prompt to a provider while the run's log closes it. Sends are checked after the routers ran, outside the blocks
    that suppress their errors."""
    clock, sends = Clock(), []
    names = data.draw(st.permutations(["claude", "codex"]), label="order")
    cli = {"claude": ClaudeCli, "codex": CodexCli}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        state = RunState.open(_config(), td)

        def meanwhile(step):
            if data.draw(st.booleans(), label=f"request during the {step} step"):
                with contextlib.suppress(Exception):
                    second.generate_for_run(state, "H1", attempt=data.draw(st.integers(0, 3), label="attempt"),
                                            grid=ONE)

        second = SubscriptionRouter([cli[n](runner=DrawnCli(n, "second", data, state, clock, sends)) for n in names],
                                    clock=clock)
        first = SubscriptionRouter(
            [_pausing(cli[n](runner=DrawnCli(n, "first", data, state, clock, sends, meanwhile)), meanwhile)
             for n in names], clock=clock)
        for _ in range(requests):
            clock.advance(minutes=data.draw(st.sampled_from([0, 0, 45, 150]), label="minutes"))
            with contextlib.suppress(Exception):
                first.generate_for_run(state, "H1", attempt=data.draw(st.integers(0, 3), label="attempt"), grid=ONE)
    assert [s for s in sends if s[2]] == [], sends
