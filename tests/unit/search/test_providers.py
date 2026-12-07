"""Routing candidate generation across the user's subscriptions: Claude Code first, Codex when Claude is at its
limits, a clean stop when neither can answer.

Synthetic fixture only: made-up fields, expressions and citations, and fake CLI output. No real CLI is run."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from alphalab.search.generation import InvalidCandidate, InvalidResponse, VariantGrid, build_request, response_schema
from alphalab.search.providers import (
    CODEX_PREAMBLE,
    GATE,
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


class FakeCli:
    """Plays a CLI: each call takes the next reply (a ``CliResult``, an exception to raise, or a callable given the
    argv and folder that returns one) and records argv, stdin, folder and environment. A call with no reply left
    fails the test."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def __call__(self, argv, stdin, cwd, env, timeout):
        self.calls.append({"argv": list(argv), "stdin": stdin, "cwd": Path(cwd), "env": dict(env), "timeout": timeout,
                           "folder_was_empty": not any(f.name != "schema.json" for f in Path(cwd).iterdir())})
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
    assert argv[:3] == ["codex", "exec", "--json"] and argv[-1] == "-"
    for flag, value in (("--sandbox", "read-only"), ("--color", "never"), ("-C", str(codex.calls[0]["cwd"]))):
        assert argv[argv.index(flag) + 1] == value
    for flag in ("--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules", "-o"):
        assert flag in argv
    assert seen == [response_schema(VariantGrid())]
    assert codex.calls[0]["stdin"] == CODEX_PREAMBLE + _request().prompt()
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


@pytest.mark.parametrize("reply, error, outcome", [
    (_claude_text("Here is my idea: rank the returns."), InvalidResponse, "invalid_response"),
    (_claude_text('{"expression": "rank(syn_ret)"'), InvalidResponse, "invalid_response"),
    (claude_reply({**GOOD, "window": 7}), InvalidResponse, "invalid_response"),
    (claude_reply({**GOOD, "note": "extra"}), InvalidResponse, "invalid_response"),
    (claude_reply({**GOOD, "expected_sign": 0}), InvalidResponse, "invalid_response"),
    (claude_reply({**GOOD, "expression": "rank(not_a_field)", "window": None}), InvalidCandidate,
     "invalid_candidate"),
    (claude_reply({**GOOD, "expression": "rank(ts_delay(syn_ret, -1))", "window": None}), InvalidCandidate,
     "invalid_candidate"),
])
def test_an_answer_off_the_schema_or_failing_the_checks_is_refused_and_no_one_else_is_asked(tmp_path, reply, error,
                                                                                              outcome):
    state = RunState.open(_config(), tmp_path)
    router = _router(FakeCli(reply), codex := FakeCli())
    with pytest.raises(error):
        router.generate_for_run(state, "H1")
    assert state.generations() == [] and codex.calls == []
    assert _outcomes(state) == [("claude", outcome)]
    assert router.closure("claude") is None  # a bad answer is not a limit
    assert state.status == "running"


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


# -- a real subprocess -----------------------------------------------------------------------------------------------


_FAKE_CLI = r'''
import json, os, sys, time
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
                      r"|is not on the subscription login \(the call would bill an API key\))")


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
    assert isinstance(provider.last_report, CallReport)
    json.dumps(provider.last_report.to_dict())
    assert len(provider.last_report.note) <= NOTE_CHARS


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


_OUTCOMES = st.one_of(
    st.tuples(st.just("answer"), st.sampled_from([None, 0.1, 0.79, GATE, 0.95, 1.0, 1.3]),
              st.sampled_from(["allowed", "allowed_warning", "rejected"]), st.sampled_from([None, -60, 60, 300, 6000])),
    st.tuples(st.just("limit"), st.sampled_from([None, -10, 60, 300])),
    st.just(("error",)), st.just(("unavailable",)), st.just(("invalid",)))
_LOGGED = {"answer": "accepted", "limit": "limit", "error": "error", "unavailable": "unavailable",
           "invalid": "invalid_response"}
_OPEN = datetime.min.replace(tzinfo=timezone.utc)


class Scripted:
    """A provider whose every call draws its outcome: an answer with a usage window, a limit, an error, a lost
    login or a bad answer. Records (name, time, outcome) per call."""

    def __init__(self, name: str, data, clock: Clock, calls: list):
        self.name, self.data, self.clock, self.calls = name, data, clock, calls
        self.last_report: CallReport | None = None

    def generate(self, request):
        outcome = self.data.draw(_OUTCOMES, label=f"{self.name} call")
        self.calls.append((self.name, self.clock(), outcome))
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
