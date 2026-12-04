import dataclasses
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest
from conftest import (
    CLAUDE_CODE_MODEL_USAGE,
    FAKE_CLAUDE_SUBAGENT,
    TOY_TASKS,
    claude_code_result,
)

from demo_evals.config import REPO
from demo_evals.core import Endpoint, Task, safe_name
from demo_evals.methods.claude_code import claude_code as method

MODEL = "claude-opus-5-5"
ENDPOINT = Endpoint(MODEL)
DOCUMENTS_SENTENCE = "The documents are the files in the current folder."
LONG_TITLE = ("A very long article title " * 12)[:300]
TASK = Task(
    id="students",
    question="How many students are enrolled across both universities?",
    instructions="Reply with the number only.",
    documents={
        "Part 1": "Alpha University has 100 students.\n",
        "a/b": "  Beta University\r\nhas 200 students.  ",
        "Café": "Ünïcode text.",
        LONG_TITLE: "An article with a 300-character title.",
    },
    gold="300",
    metadata={},
)
SECRET_VALUE = "a-secret-value-never-recorded"


def task_folder(tmp_path):
    """A task folder where ``run`` puts one: ``<runs>/<benchmark>/<method>/<model>/
    <task>``."""
    return tmp_path / "runs" / "toy" / "claude-code" / MODEL / "students"


def assistant(*blocks, parent=None, message_id=None, usage=None):
    message = {"role": "assistant", "content": list(blocks)}
    if message_id is not None:
        message |= {"id": message_id, "model": MODEL, "usage": usage}
    return {"type": "assistant", "message": message, "parent_tool_use_id": parent}


def tool_use(name, tool_input, call_id):
    return {"type": "tool_use", "id": call_id, "name": name, "input": tool_input}


def tool_result(call_id, content, parent=None):
    return {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": call_id, "content": content}
            ],
        },
        "parent_tool_use_id": parent,
    }


def message_usage(read, created, output):
    return {
        "input_tokens": 2,
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": created,
        "output_tokens": output,
    }


def test_documents_are_files_named_safely_holding_their_exact_text(
    fake_claude, tmp_path
):
    fake_claude()

    answer = method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    (call,) = fake_claude.calls()
    assert answer.error is None
    assert call["files"] == {
        f"{safe_name(name)}.txt": text for name, text in TASK.documents.items()
    }
    assert Path(call["cwd"]).name == "work"


def test_a_300_character_title_gets_a_file_name_well_under_255_bytes(
    fake_claude, tmp_path
):
    fake_claude()

    method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    (call,) = fake_claude.calls()
    (long_name,) = [name for name in call["files"] if name.startswith("A_very")]
    assert len(LONG_TITLE) == 300
    assert len(long_name.encode()) <= 220
    assert call["files"][long_name] == TASK.documents[LONG_TITLE]


def test_the_settings_are_outside_work_and_sandbox_the_question_folder(
    fake_claude, tmp_path
):
    fake_claude()

    method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    (call,) = fake_claude.calls()
    question = Path(call["cwd"]).parent
    sandbox = call["settings"]["sandbox"]
    assert Path(call["settings_path"]) == question / "settings.json"
    assert {k: v for k, v in sandbox.items() if k != "filesystem"} == {
        "enabled": True,
        "failIfUnavailable": True,
        "allowUnsandboxedCommands": False,
        "autoAllowBashIfSandboxed": True,
        "network": {"allowedDomains": []},
    }
    assert sandbox["filesystem"]["allowRead"] == [
        str(question / "work"),
        str(question / "tmp"),
    ]
    assert call["settings"]["permissions"]["blockReadsOutsideWorkingDirectories"]


def test_reads_are_denied_of_the_real_paths_that_matter(
    fake_claude, tmp_path, monkeypatch
):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    fake_claude()

    method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    (call,) = fake_claude.calls()
    home = tmp_path / "home"
    claude_tmp = Path(tempfile.gettempdir()) / f"claude-{os.getuid()}"
    hidden = ["/root", "/home", "/tmp", "/mnt", REPO, tmp_path / "runs"]
    hidden += [home, home / ".cache", tmp_path / "hf", claude_tmp]
    denied_reads = call["settings"]["sandbox"]["filesystem"]["denyRead"]
    assert {str(path) for path in hidden} <= set(denied_reads)
    assert "/" not in denied_reads
    rules = call["settings"]["permissions"]["deny"]
    for path in ["/root", "/home", "/mnt", REPO, tmp_path / "runs", home, claude_tmp]:
        assert f"Read(/{path}/**)" in rules


def test_no_read_rule_denies_the_folder_holding_the_documents(fake_claude, tmp_path):
    fake_claude()

    method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    (call,) = fake_claude.calls()
    work = Path(call["cwd"])
    rules = call["settings"]["permissions"]["deny"]
    denied = [Path(rule.removeprefix("Read(/").removesuffix("/**)")) for rule in rules]
    assert denied
    assert not any(work.is_relative_to(path) for path in denied)


def test_claude_runs_with_the_exact_flags_in_work_with_its_own_tmpdir(
    fake_claude, tmp_path
):
    fake_claude()

    method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    (call,) = fake_claude.calls()
    question = Path(call["cwd"]).parent
    assert question.parent == tmp_path / "ccbase"
    session = call["argv"][call["argv"].index("--session-id") + 1]
    assert uuid.UUID(session).version == 4
    assert call["argv"] == [
        fake_claude.path,
        "-p",
        method.asked(TASK),
        "--model",
        MODEL,
        "--session-id",
        session,
        "--settings",
        str(question / "settings.json"),
        "--safe-mode",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--tools",
        "Read,Grep,Glob,Bash,Write,Edit,Agent",
        "--disallowedTools",
        "WebFetch",
        "WebSearch",
        "mcp__*",
        "--max-turns",
        "100",
        "--output-format",
        "stream-json",
        "--verbose",
        "--forward-subagent-text",
    ]
    assert call["cwd"] == str(question / "work")
    assert call["tmpdir"] == str(question / "tmp")
    assert call["stdin_is_dev_null"]


def test_an_effort_is_passed_to_claude_after_the_model(fake_claude, tmp_path):
    fake_claude()

    method.answer(TASK, ENDPOINT, task_folder(tmp_path), effort="max")

    (call,) = fake_claude.calls()
    model_at = call["argv"].index("--model")
    assert call["argv"][model_at : model_at + 4] == [
        "--model",
        MODEL,
        "--effort",
        "max",
    ]
    assert call["argv"].count("--effort") == 1


def test_claude_gets_no_dotenv_variable_and_no_secret_named_one(
    fake_claude, tmp_path, monkeypatch
):
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(f"FROM_DOTENV={SECRET_VALUE}\n")
    monkeypatch.setattr(method, "DOTENV", dotenv_file)
    secrets = ["FROM_DOTENV", "ANTHROPIC_API_KEY", "DEMO_API_KEY", "GH_TOKEN"]
    secrets += ["APP_SECRET", "DB_PASSWORD", "lower_key"]
    for name in secrets:
        monkeypatch.setenv(name, SECRET_VALUE)
    monkeypatch.setenv("PLAIN_SETTING", "kept")
    fake_claude()
    folder = task_folder(tmp_path)

    method.answer(TASK, ENDPOINT, folder)

    (call,) = fake_claude.calls()
    assert not set(secrets) & set(call["environment"])
    assert {"PLAIN_SETTING", "PATH", "HOME", "TMPDIR"} <= set(call["environment"])
    recorded = (folder / "claude-code" / "1" / "command.json").read_text()
    environment = json.loads(recorded)["environment"]
    assert set(secrets) <= set(environment["dropped"])
    assert environment["kept"] == call["environment"]
    assert SECRET_VALUE not in recorded


def test_no_effort_and_no_sampling_parameter_is_passed(fake_claude, tmp_path):
    fake_claude()

    endpoint = dataclasses.replace(ENDPOINT, seed=3, max_tokens=8192)
    method.answer(TASK, endpoint, task_folder(tmp_path))

    (call,) = fake_claude.calls()
    flags = {arg for arg in call["argv"] if arg.startswith("--")}
    assert not {"--effort", "--seed", "--max-tokens", "--temperature"} & flags


@pytest.mark.parametrize(
    ("benchmark", "question"),
    [
        (None, f"{TASK.question}\n\n{TASK.instructions}\n\n{DOCUMENTS_SENTENCE}"),
        ("multihop-rag", f"{TASK.prompt}\n\n{DOCUMENTS_SENTENCE}"),
        (
            "toy",
            f"{TASK.instructions}\n\n{TASK.question}\n\n{DOCUMENTS_SENTENCE}",
        ),
    ],
)
def test_claude_is_asked_the_benchmarks_question_then_where_the_documents_are(
    fake_claude, monkeypatch, tmp_path, benchmark, question
):
    def instructions_first(task):
        return f"{task.instructions}\n\n{task.question}"

    monkeypatch.setitem(method.QUESTIONS, "toy", instructions_first)
    fake_claude()

    method.answer(TASK, ENDPOINT, task_folder(tmp_path), benchmark=benchmark)

    (call,) = fake_claude.calls()
    assert call["argv"][2] == question


def test_the_reply_is_the_last_result_events_text(fake_claude, tmp_path):
    fake_claude(
        [
            assistant({"type": "text", "text": "Adding them up."}),
            claude_code_result("An earlier result."),
            claude_code_result("The answer is 300."),
        ]
    )

    answer = method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    assert answer.text == "The answer is 300."
    assert answer.error is None
    assert answer.quotes == []


def test_a_raw_line_separator_in_the_stream_does_not_split_its_event(
    fake_claude, tmp_path
):
    reply = "Ben hid it. So the answer is B. \x85"
    fake_claude([claude_code_result(reply)])

    answer = method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    assert " " in fake_claude.stream.read_text(encoding="utf-8")
    assert answer.error is None
    assert answer.text == reply


def test_usage_counts_every_model_in_model_usage_and_the_total_cost(
    fake_claude, tmp_path
):
    fake_claude()

    answer = method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    prompt = (10 + 38000 + 14000) + (5 + 100 + 0)
    assert answer.usage == {
        MODEL: {
            "tokens": {"prompt": prompt, "completion": 630, "total": prompt + 630},
            "usd": 0.1081,
            "partial": False,
            "num_turns": 3,
            "duration_ms": 1234,
            "model_usage": CLAUDE_CODE_MODEL_USAGE,
        }
    }


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (
            {
                "events": [
                    claude_code_result("", subtype="error_max_turns", is_error=True)
                ]
            },
            "ClaudeCodeError: error_max_turns",
        ),
        (
            {"events": [claude_code_result("API Error: 500", is_error=True)]},
            "ClaudeCodeError: success: API Error: 500",
        ),
        (
            {"stderr": "Error: not logged in\n", "exit_status": 1},
            "ClaudeCodeError: claude exited with status 1: Error: not logged in",
        ),
        ({"events": []}, "ClaudeCodeError: the stream has no result event"),
        (
            {"stderr": "⚠ Sandbox disabled: bubblewrap (bwrap) not installed\n"},
            (
                "ClaudeCodeError: ran without its sandbox: ⚠ Sandbox disabled: "
                "bubblewrap (bwrap) not installed"
            ),
        ),
    ],
    ids=["max-turns", "error-result", "non-zero-exit", "no-result", "no-sandbox"],
)
def test_a_failed_run_is_an_error_with_no_text(fake_claude, tmp_path, reply, error):
    fake_claude(**reply)

    answer = method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    assert answer.text == ""
    assert answer.error == error


def test_an_error_result_keeps_its_usage(fake_claude, tmp_path):
    fake_claude([claude_code_result("", subtype="error_max_turns", is_error=True)])

    answer = method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    assert answer.usage[MODEL]["usd"] == 0.1081


CUT_SHORT = [
    assistant(
        {"type": "thinking", "thinking": "..."},
        message_id="m1",
        usage=message_usage(read=8000, created=4000, output=16),
    ),
    assistant(
        tool_use("Grep", {"pattern": "Ben"}, "grep"),
        message_id="m1",
        usage=message_usage(read=8000, created=4000, output=16),
    ),
    assistant(
        tool_use("Read", {"file_path": "Part_1.txt"}, "read"),
        parent="agent-call",
        message_id="m2",
        usage=message_usage(read=12000, created=200, output=16),
    ),
]
CUT_SHORT_USAGE = {
    MODEL: {
        "tokens": {
            "prompt": (2 + 8000 + 4000) + (2 + 12000 + 200),
            "completion": 32,
            "total": (2 + 8000 + 4000) + (2 + 12000 + 200) + 32,
        },
        "usd": None,
        "partial": True,
    }
}


def test_a_run_over_the_timeout_is_killed_and_counts_its_partial_usage(
    fake_claude, tmp_path, monkeypatch
):
    monkeypatch.setattr(method, "TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(method, "POLL_SECONDS", 0.1)
    fake_claude(CUT_SHORT, sleep=30)
    start = time.monotonic()

    answer = method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    assert time.monotonic() - start < 10
    assert answer.error == "ClaudeCodeError: timed out: claude ran over 0.5 s, killed"
    assert answer.usage == CUT_SHORT_USAGE


def test_a_cancelled_run_is_killed_and_counts_its_partial_usage(
    fake_claude, tmp_path, monkeypatch
):
    monkeypatch.setattr(method, "POLL_SECONDS", 0.1)
    fake_claude(CUT_SHORT, sleep=30)
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()

    answer = method.answer(TASK, ENDPOINT, task_folder(tmp_path), cancel=cancel)

    assert answer.error == "ClaudeCodeError: cancelled: the run was interrupted"
    assert answer.usage == CUT_SHORT_USAGE


def test_no_run_starts_once_cancelled(fake_claude, tmp_path):
    fake_claude()
    cancel = threading.Event()
    cancel.set()

    answer = method.answer(TASK, ENDPOINT, task_folder(tmp_path), cancel=cancel)

    assert answer.error == "ClaudeCodeError: cancelled: the run was interrupted"
    assert answer.audit is None
    assert fake_claude.calls() == []


@pytest.mark.parametrize("missing", ["claude", "bwrap", "socat"])
def test_a_missing_claude_or_sandbox_tool_fails_clearly_before_any_run(
    fake_claude, tmp_path, monkeypatch, missing
):
    fake_claude()
    (tmp_path / "bin" / missing).unlink()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))

    answer = method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    assert answer.error.startswith(f"ClaudeCodeError: not on PATH: {missing}.")
    assert fake_claude.calls() == []


def unwritable_document(tmp_path):
    return dataclasses.replace(TASK, documents={"Part 1": "half a surrogate \ud800"})


def task_folder_that_is_a_file(tmp_path):
    folder = task_folder(tmp_path)
    folder.parent.mkdir(parents=True)
    folder.write_text("not a folder")
    return TASK


@pytest.mark.parametrize(
    ("setup", "error"),
    [
        (unwritable_document, "UnicodeEncodeError: "),
        (task_folder_that_is_a_file, "NotADirectoryError: "),
    ],
)
def test_a_setup_failure_is_that_questions_error_and_not_the_runs(
    fake_claude, tmp_path, setup, error
):
    fake_claude()
    task = setup(tmp_path)

    answer = method.answer(task, ENDPOINT, task_folder(tmp_path))

    assert answer.text == ""
    assert answer.error.startswith(error)
    assert fake_claude.calls() == []
    assert not list((tmp_path / "ccbase").glob("*"))


def test_the_logs_are_written_into_the_task_folder(fake_claude, tmp_path):
    fake_claude(stderr="a warning\n")
    folder = task_folder(tmp_path)

    method.answer(TASK, ENDPOINT, folder)

    (call,) = fake_claude.calls()
    logs = folder / "claude-code" / "1"
    assert sorted(
        str(path.relative_to(logs)) for path in logs.rglob("*") if path.is_file()
    ) == [
        "command.json",
        "session/subagents/agent-a1.jsonl",
        "settings.json",
        "stderr.txt",
        "stream.jsonl",
        "transcript.jsonl",
    ]
    assert (logs / "stream.jsonl").read_text() == fake_claude.stream.read_text()
    assert (logs / "stderr.txt").read_text() == "a warning\n"
    assert json.loads((logs / "settings.json").read_text()) == call["settings"]
    recorded = json.loads((logs / "command.json").read_text())
    assert recorded["argv"] == call["argv"]
    assert recorded["cwd"] == call["cwd"]
    assert recorded["environment"]["set"] == {"TMPDIR": call["tmpdir"]}
    assert (logs / "transcript.jsonl").read_text() == (
        '{"type": "user", "session": "main"}\n'
    )
    subagent = logs / "session" / "subagents" / "agent-a1.jsonl"
    assert subagent.read_text() == FAKE_CLAUDE_SUBAGENT


def test_the_transcripts_are_moved_out_of_claude_codes_projects(fake_claude, tmp_path):
    fake_claude()

    method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    assert list((tmp_path / "home" / ".claude" / "projects").iterdir()) == []


def test_a_retry_keeps_the_earlier_attempts_logs(fake_claude, tmp_path):
    folder = task_folder(tmp_path)
    fake_claude(exit_status=1)
    method.answer(TASK, ENDPOINT, folder)
    fake_claude()

    answer = method.answer(TASK, ENDPOINT, folder)

    assert answer.error is None
    attempts = sorted(path.name for path in (folder / "claude-code").iterdir())
    assert attempts == ["1", "2"]


@pytest.mark.parametrize("exit_status", [0, 1])
def test_the_question_folder_is_removed_afterwards(fake_claude, tmp_path, exit_status):
    fake_claude(exit_status=exit_status)

    method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    (call,) = fake_claude.calls()
    assert Path(call["cwd"]).parent.parent == tmp_path / "ccbase"
    assert list((tmp_path / "ccbase").iterdir()) == []


WORK = Path("/tmp/ccbase/q/work")
AUDITED = [
    assistant(
        tool_use("Read", {"file_path": "/tmp/ccbase/q/work/Part_1.txt"}, "read-in"),
        tool_use("Read", {"file_path": "/home/user/secret.json"}, "read-out"),
        tool_use("Grep", {"pattern": "/home/Ben", "path": "."}, "grep-in"),
        tool_use("Glob", {"pattern": "**/*", "path": "/tmp"}, "glob-out"),
        tool_use("Write", {"file_path": "a.py", "content": "open('/root/x')"}, "write"),
        tool_use("Bash", {"command": "wc -l *.txt 2>/dev/null"}, "bash-in"),
        tool_use("Bash", {"command": "cat ../settings.json ~/.netrc"}, "bash-out"),
        tool_use("Bash", {"command": "curl -s https://example.com"}, "bash-net"),
    ),
    assistant(
        tool_use("Bash", {"command": "pip install requests"}, "sub-pip"),
        parent="agent-call",
    ),
    tool_result(
        "bash-net",
        "curl: (6) Could not resolve host\n<sandbox_violations>\n"
        "deny network-outbound example.com:443\n</sandbox_violations>",
    ),
    tool_result("read-in", [{"type": "text", "text": "Alpha University"}]),
    {
        "type": "system",
        "subtype": "permission_denied",
        "tool_name": "Glob",
        "tool_use_id": "glob-out",
        "decision_reason": "Reads outside the working directories are blocked",
    },
    {"type": "system", "subtype": "permission_denied", "tool_name": "Read"},
    {"type": "system", "subtype": "permission_denied", "tool_name": "Grep"},
    claude_code_result(
        permission_denials=[
            {
                "tool_name": "Glob",
                "tool_use_id": "glob-out",
                "tool_input": {"pattern": "**/*", "path": "/tmp"},
            }
        ]
    ),
]


def test_the_audit_flags_bash_words_and_other_tools_path_keys_outside_work():
    audit = method.audit(AUDITED, WORK)

    assert [(c["tool_use_id"], c["paths"]) for c in audit["outside_paths"]] == [
        ("read-out", ["/home/user/secret.json"]),
        ("glob-out", ["/tmp"]),
        ("bash-out", ["../settings.json", "~/.netrc"]),
        ("bash-net", ["//example.com"]),
    ]
    assert audit["outside_paths"][0]["tool_input"] == {
        "file_path": "/home/user/secret.json"
    }


def test_the_audit_flags_sandbox_violations_denials_and_network_commands():
    audit = method.audit(AUDITED, WORK)

    assert audit["sandbox_violations"] == [
        {
            "tool_use_id": "bash-net",
            "parent_tool_use_id": None,
            "violations": "deny network-outbound example.com:443",
        }
    ]
    assert audit["permission_denials"] == [
        {
            "tool_name": "Glob",
            "tool_use_id": "glob-out",
            "reason": "Reads outside the working directories are blocked",
            "tool_input": {"pattern": "**/*", "path": "/tmp"},
        },
        {"tool_name": "Read", "tool_use_id": None, "reason": None},
        {"tool_name": "Grep", "tool_use_id": None, "reason": None},
    ]
    assert [
        (c["tool_use_id"], c["parent_tool_use_id"]) for c in audit["network_commands"]
    ] == [("bash-net", None), ("sub-pip", "agent-call")]
    assert audit["counts"] == {
        "outside_paths": 4,
        "sandbox_violations": 1,
        "permission_denials": 3,
        "network_commands": 2,
        "environment_dumps": 0,
    }
    assert audit["tool_calls"] == {
        "Read": 2,
        "Grep": 1,
        "Glob": 1,
        "Write": 1,
        "Bash": 4,
    }


def test_the_audit_is_saved_with_the_answer_and_leaves_the_reply_alone(
    fake_claude, tmp_path
):
    fake_claude(AUDITED)

    answer = method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    assert answer.text == "300"
    assert answer.error is None
    assert answer.audit["counts"]["sandbox_violations"] == 1
    assert answer.audit["counts"]["permission_denials"] == 3


@pytest.mark.parametrize(
    ("command", "dumps"),
    [
        ("env", True),
        ("env | cut -d= -f1 | sort", True),
        ("cd /tmp/ccbase/q/work && env", True),
        ("printenv HOME", True),
        ("set", True),
        ("x=1; set | grep PATH", True),
        ("(set)", True),
        ("export -p", True),
        ("cat /proc/self/environ", True),
        ("tr '\\0' '\\n' < /proc/1/environ", True),
        ("/usr/bin/env python3 count.py", False),
        ("set -euo pipefail; ls", False),
        ("cat .env", False),
        ("grep -rn environment .", False),
        ("export PATH=$PATH:.", False),
    ],
)
def test_the_audit_flags_bash_commands_that_dump_the_environment(command, dumps):
    events = [assistant(tool_use("Bash", {"command": command}, "call"))]

    audit = method.audit(events, WORK)

    assert audit["counts"]["environment_dumps"] == int(dumps)


HOST_SECRET = "ghp-the-host-gave-it-back-0123"
QUOTED_SECRET = 'a "quoted" \\ password'


def test_the_saved_logs_and_answer_hold_a_dropped_secret_redacted(
    fake_claude, tmp_path, monkeypatch
):
    monkeypatch.setenv("GH_TOKEN", HOST_SECRET)
    monkeypatch.setenv("DB_PASSWORD", QUOTED_SECRET)
    monkeypatch.setenv("FAKE_CLAUDE_TRANSCRIPT", json.dumps({"x": HOST_SECRET}) + "\n")
    monkeypatch.setenv("FAKE_CLAUDE_SUBAGENT", json.dumps({"x": HOST_SECRET}) + "\n")
    fake_claude(
        [
            assistant(tool_use("Bash", {"command": "env | sort"}, "dump")),
            tool_result("dump", f"HOME=/root\nGH_TOKEN={HOST_SECRET}\n"),
            claude_code_result(f"It is {HOST_SECRET}, and {QUOTED_SECRET}."),
        ],
        stderr=f"warning: saw {HOST_SECRET}\n",
    )
    folder = task_folder(tmp_path)

    answer = method.answer(TASK, ENDPOINT, folder)

    logs = folder / "claude-code" / "1"
    saved = {
        str(path.relative_to(logs)): path.read_text(encoding="utf-8")
        for path in logs.rglob("*")
        if path.is_file()
    }
    escaped = json.dumps(QUOTED_SECRET)[1:-1]
    assert not [name for name, text in saved.items() if HOST_SECRET in text]
    assert not [name for name, text in saved.items() if escaped in text]
    for name in ("stream.jsonl", "stderr.txt", "transcript.jsonl"):
        assert "<redacted GH_TOKEN>" in saved[name]
    assert "<redacted GH_TOKEN>" in saved["session/subagents/agent-a1.jsonl"]
    assert answer.text == "It is <redacted GH_TOKEN>, and <redacted DB_PASSWORD>."
    assert HOST_SECRET not in json.dumps(dataclasses.asdict(answer))
    assert answer.audit["counts"]["environment_dumps"] == 1


def test_a_value_under_eight_characters_is_not_redacted(
    fake_claude, tmp_path, monkeypatch
):
    monkeypatch.setenv("PIN_TOKEN", "1234567")
    fake_claude([claude_code_result("The answer is 1234567.")])

    answer = method.answer(TASK, ENDPOINT, task_folder(tmp_path))

    assert answer.text == "The answer is 1234567."


def test_versions_name_the_installed_claude_code(fake_claude):
    assert method.versions() == {"claude": "9.9.9 (Claude Code)"}


@pytest.mark.live
@pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("claude", "bwrap", "socat")),
    reason="claude, bwrap or socat is not on PATH",
)
def test_the_real_claude_code_answers_a_toy_task_in_its_sandbox(tmp_path):
    answer = method.answer(TOY_TASKS[0], ENDPOINT, tmp_path)

    assert answer.error is None
    assert re.search(r"\b300\b", answer.text)
    assert answer.usage[MODEL]["tokens"]["prompt"] > 0
    assert answer.usage[MODEL]["usd"] > 0
    logs = tmp_path / "claude-code" / "1"
    assert (logs / "transcript.jsonl").exists()
    assert answer.audit["counts"]["outside_paths"] == 0
    question = json.loads((logs / "command.json").read_text())["cwd"]
    assert not Path(question).parent.exists()
