"""Claude Code (``claude -p``) run headless, once per task, in a fresh folder under
``SANDBOX_ROOT`` that holds the task's documents and nothing of this repo: ``work/``,
its working folder, with the files ``FILES`` gives for the benchmark, a module beside
this one (the running example's: the corpus's original files in their folders), copied
there at their paths, else one file per document, named from the document's name by
``core.safe_name`` with ``.txt`` added, holding its text exactly; ``tmp/``, its
``TMPDIR``; and ``settings.json``, outside ``work/``, which turns on Claude Code's
sandbox and blocks reads outside ``work/`` (see :func:`settings`). The model is the
endpoint's, a Claude Code model name, and the effort, one of ``EFFORTS``, is passed as
``--effort`` when the run gives one, else none is and Claude Code's default applies; no
sampling parameter is passed, so Claude Code's defaults apply. It signs in as the
host's Claude Code does: the endpoint's base URL and key are not used. It runs in this
environment without the repo's ``.env`` variables and anything named like a secret (see
:func:`child_environment`). The folder is removed once the logs are saved.

It is asked the benchmark's own question if ``QUESTIONS`` has one, a module beside this
one, else the task's prompt, then a blank line and the sentence saying where the
documents are, in the current folder, and for a benchmark in ``FILES`` its subfolders.
The reply is the ``result`` of the stream's last result event, and the usage comes from
that event too, or, for a run without one, from the stream's messages.
Each attempt's logs go to ``claude-code/<n>/`` in the task folder, numbered from 1 so a
retry keeps the earlier ones: the stream, stderr, the command, the settings, and Claude
Code's transcript of the session with its subagents', with the values of the variables
it was not given redacted, since a host may give its tools some back. The answer's
``audit`` lists, from the stream, the tool calls that name a path outside ``work/``, the
sandbox's violation notices, the permission denials and the Bash commands that mention
the network or ``pip install`` or dump the environment.
"""

import collections
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dotenv
import jinja2
import structlog
from r3trace.masking import one_line

from demo_evals.config import DOTENV, REPO
from demo_evals.core import Answer, Endpoint, Task, safe_name
from demo_evals.methods.claude_code import running_example_2

log = structlog.get_logger()

PROMPTS = jinja2.Environment(
    loader=jinja2.PackageLoader("demo_evals.methods.claude_code", "prompts"),
    undefined=jinja2.StrictUndefined,
)
QUESTION = PROMPTS.get_template("question.j2")
CLAUDE = "claude"
BASH = "Bash"
SANDBOX_TOOLS = ("bwrap", "socat")
SANDBOX_ROOT = Path("/tmp/ccbase")
WORK, TMP, SETTINGS = "work", "tmp", "settings.json"
DOCUMENT_SUFFIX = ".txt"
SHOWN_MISSING = 5
LOG_FOLDER = "claude-code"
STREAM, STDERR, COMMAND = "stream.jsonl", "stderr.txt", "command.json"
TRANSCRIPT, SESSION = "transcript.jsonl", "session"
TOOLS = "Read,Grep,Glob,Bash,Write,Edit,Agent"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
DISALLOWED_TOOLS = ("WebFetch", "WebSearch", "mcp__*")
MAX_TURNS = 100
TIMEOUT_SECONDS = 60 * 60
POLL_SECONDS = 1.0
VERSION_TIMEOUT_SECONDS = 60
TMPDIR = "TMPDIR"
CONFIG_DIR_VARIABLE = "CLAUDE_CONFIG_DIR"
CONFIG_DIR = ".claude"
PROJECTS = "projects"
CACHE = ".cache"
HF_HOME = "HF_HOME"
ALWAYS_HIDDEN = ("/root", "/home", "/tmp", "/mnt")
# A task folder is <runs>/<benchmark>/<method>/<model>/<task>, as run makes it.
RUNS_DEPTH = 3
ROOT = Path("/")
SECRET_NAMES = ("ANTHROPIC_API_KEY",)
SECRET_SUFFIXES = ("_API_KEY", "_KEY", "_TOKEN", "_SECRET", "_PASSWORD")
# Claude Code signs in here without any secret-named variable (tested 2026-11-15).
AUTH_NAMES: tuple[str, ...] = ()
SECRET_MIN_CHARS = 8
SANDBOX_DISABLED = "Sandbox disabled"
CANCELLED = "cancelled: the run was interrupted"
PATH_KEYS = ("file_path", "path", "notebook_path")
PATH_SEPARATORS = re.compile(r"""[\s'"`;|&<>()=:,]+""")
STANDARD_STREAMS = ("/dev/null", "/dev/stdin", "/dev/stdout", "/dev/stderr")
NETWORK = re.compile(r"curl|wget|http|pip3?\s+install", re.IGNORECASE)
COMMAND_START = r"(?:^|[;&|(`]|\$\()\s*"
COMMAND_END = r"(?=\s|$|[;&|)`])"
ENVIRONMENT_DUMP = re.compile(
    rf"{COMMAND_START}(?:(?:env|printenv){COMMAND_END}|set(?=\s*(?:$|[;&|)`]))"
    rf"|export\s+-p{COMMAND_END})|/proc/[^\s/]+/environ",
    re.MULTILINE,
)
VIOLATIONS = re.compile(r"<sandbox_violations>(.*?)</sandbox_violations>", re.DOTALL)
PROMPT_FIELDS = ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")
OUTPUT_FIELD = "outputTokens"
MESSAGE_PROMPT_FIELDS = (
    "input_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)
MESSAGE_OUTPUT_FIELD = "output_tokens"


class ClaudeCodeError(RuntimeError):
    """Claude Code did not give an answer."""


def default_question(task: Task) -> str:
    """What Claude Code is asked for a benchmark without a question of its own, before
    the sentence saying where the documents are: the task's prompt."""
    return task.prompt


QUESTIONS: dict[str, Callable[[Task], str]] = {
    "running-example-2": running_example_2.question,
}
FILES: dict[str, Callable[[Task], dict[str, Path]]] = {
    "running-example-2": running_example_2.files,
}


def asked(task: Task, benchmark: str | None = None) -> str:
    """The text Claude Code is given for ``task``: ``benchmark``'s question in
    ``QUESTIONS``, or :func:`default_question` for a benchmark without one, then a blank
    line and "The documents are the files in the current folder.", which says "in the
    current folder and its subfolders" for a benchmark in ``FILES``."""
    question = QUESTIONS.get(benchmark, default_question)(task)
    return QUESTION.render(question=question, in_subfolders=benchmark in FILES)


def answer(
    task: Task,
    endpoint: Endpoint,
    folder: Path,
    cancel: threading.Event | None = None,
    benchmark: str | None = None,
    effort: str | None = None,
) -> Answer:
    """Claude Code's reply to ``task``, asked as :func:`asked` puts it at ``effort``
    (Claude Code's default for ``None``), in a fresh
    folder under ``SANDBOX_ROOT`` removed afterwards, its logs in a new attempt folder
    under ``folder/claude-code/``. An answer is an error, with no text, when ``claude``,
    ``bwrap`` or ``socat`` is not on PATH, when the run is cancelled, runs over
    ``TIMEOUT_SECONDS`` or exits non-zero, when Claude Code says on stderr that it ran
    without its sandbox, when the stream's last result event is an error or there is
    none, or when anything else fails, such as a document that cannot be written or an
    original file ``FILES`` names that is missing. Its usage and audit are those of
    whatever the stream holds; there is no audit when no question folder was made."""
    logs = sandbox = events = None
    try:
        _require_tools()
        if cancel is not None and cancel.is_set():
            raise ClaudeCodeError(CANCELLED)
        logs = _attempt_folder(folder / LOG_FOLDER)
        SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
        sandbox = Path(tempfile.mkdtemp(dir=SANDBOX_ROOT))
        _ask(task, endpoint, benchmark, folder, sandbox, logs, cancel, effort)
        events = _events(logs / STREAM)
        text, error = _reply(events), None
    except ClaudeCodeError as failure:
        text, error = "", one_line(failure)
    except Exception as failure:
        log.exception("claude_code_failed", task=task.id)
        text, error = "", one_line(failure)
    finally:
        if sandbox is not None:
            shutil.rmtree(sandbox, onexc=_not_removed)
    if events is None:
        events = [] if logs is None else _events(logs / STREAM)
    return Answer(
        text=text,
        usage=usage(events, endpoint.model),
        error=error,
        audit=None if sandbox is None else audit(events, sandbox / WORK),
    )


def settings(sandbox: Path, folder: Path) -> dict[str, Any]:
    """The Claude Code settings of the question folder ``sandbox`` for the task folder
    ``folder``: its sandbox on, with no network, Bash's commands auto-allowed in it and
    never run outside it, and reads of each of :func:`hidden_paths` denied but for
    ``sandbox``'s ``work/`` and ``tmp/``; reads outside the working folder blocked, and
    those of each hidden path that does not hold ``sandbox`` denied."""
    hidden = hidden_paths(folder)
    forms = (sandbox, sandbox.resolve())
    denied = [path for path in hidden if not any(f.is_relative_to(path) for f in forms)]
    return {
        "sandbox": {
            "enabled": True,
            "failIfUnavailable": True,
            "allowUnsandboxedCommands": False,
            "autoAllowBashIfSandboxed": True,
            "network": {"allowedDomains": []},
            "filesystem": {
                "denyRead": hidden,
                "allowRead": [str(sandbox / WORK), str(sandbox / TMP)],
            },
        },
        "permissions": {
            "blockReadsOutsideWorkingDirectories": True,
            "deny": [f"Read(/{path}/**)" for path in denied],
        },
    }


def hidden_paths(folder: Path) -> list[str]:
    """What Claude Code must not read for the task folder ``folder``: ``/root``,
    ``/home``, ``/tmp`` and ``/mnt``; this repo; the runs folder ``folder`` is in;
    the home folder, its ``.cache`` and ``HF_HOME`` if set; and the host's Claude Code
    temporary folder, ``claude-<uid>`` in its temporary folder. Each is given as it is
    and, if that differs, with its links resolved; ``/`` never is."""
    home = Path.home()
    named = [
        *map(Path, ALWAYS_HIDDEN),
        REPO,
        _runs_folder(folder),
        home,
        home / CACHE,
        os.environ.get(HF_HOME),
        Path(tempfile.gettempdir()) / f"claude-{os.getuid()}",
    ]
    forms = (
        form
        for path in named
        if path
        for form in (Path(path).absolute(), Path(path).resolve())
    )
    return list(dict.fromkeys(str(form) for form in forms if form != ROOT))


def _runs_folder(folder: Path) -> Path:
    parents = folder.resolve().parents
    return parents[min(RUNS_DEPTH, len(parents) - 1)]


def child_environment(tmp: Path) -> tuple[dict[str, str], list[str]]:
    """The environment ``claude`` runs in: this one, with ``TMPDIR`` set to ``tmp``
    and without each variable the repo's ``.env`` sets (``run`` loads it) or whose name
    is in ``SECRET_NAMES`` or ends in one of ``SECRET_SUFFIXES``, but for those in
    ``AUTH_NAMES``; and the names left out."""
    from_dotenv = dotenv.dotenv_values(DOTENV) if DOTENV.exists() else {}
    dropped = sorted(
        name
        for name in os.environ
        if name not in AUTH_NAMES
        and (
            name in from_dotenv
            or name in SECRET_NAMES
            or name.upper().endswith(SECRET_SUFFIXES)
        )
    )
    left_out = set(dropped)
    kept = {name: value for name, value in os.environ.items() if name not in left_out}
    return {**kept, TMPDIR: str(tmp)}, dropped


def command(
    claude: str,
    question: str,
    model: str,
    session: str,
    sandbox: Path,
    effort: str | None = None,
) -> list[str]:
    """The command line that runs ``claude`` headless on ``question`` with ``model``,
    at ``effort`` if one is given, as session ``session``, with ``sandbox``'s settings,
    every customization and MCP server off, only ``TOOLS``, at most ``MAX_TURNS`` turns,
    and its stream, subagents' text included, on stdout."""
    return [
        claude,
        "-p",
        question,
        "--model",
        model,
        *(["--effort", effort] if effort is not None else []),
        "--session-id",
        session,
        "--settings",
        str(sandbox / SETTINGS),
        "--safe-mode",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--tools",
        TOOLS,
        "--disallowedTools",
        *DISALLOWED_TOOLS,
        "--max-turns",
        str(MAX_TURNS),
        "--output-format",
        "stream-json",
        "--verbose",
        "--forward-subagent-text",
    ]


def _require_tools() -> None:
    missing = [tool for tool in (CLAUDE, *SANDBOX_TOOLS) if shutil.which(tool) is None]
    if missing:
        raise ClaudeCodeError(
            f"not on PATH: {', '.join(missing)}. claude-code needs the claude CLI, "
            "logged in, and bubblewrap (bwrap) and socat for its sandbox"
        )


def _ask(
    task: Task,
    endpoint: Endpoint,
    benchmark: str | None,
    folder: Path,
    sandbox: Path,
    logs: Path,
    cancel: threading.Event | None,
    effort: str | None,
) -> None:
    """Lays out ``sandbox`` for ``task``, saves the settings and the command to
    ``logs``, runs ``claude``, moves its transcripts to ``logs`` and redacts there the
    values of the variables it was not given (see :func:`redact`), whatever happens;
    raises :class:`ClaudeCodeError` if it exits non-zero or says it ran without its
    sandbox."""
    session = str(uuid.uuid4())
    question = asked(task, benchmark)
    argv = command(
        shutil.which(CLAUDE), question, endpoint.model, session, sandbox, effort
    )
    environment, dropped = child_environment(sandbox / TMP)
    its_settings = json.dumps(settings(sandbox, folder), indent=2) + "\n"
    originals = FILES[benchmark](task) if benchmark in FILES else None
    _lay_out(sandbox, task.documents, originals, its_settings)
    (logs / SETTINGS).write_text(its_settings, encoding="utf-8")
    record = {
        "argv": argv,
        "cwd": str(sandbox / WORK),
        "environment": {
            "set": {TMPDIR: environment[TMPDIR]},
            "kept": sorted(environment),
            "dropped": dropped,
        },
    }
    (logs / COMMAND).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    try:
        status = _run(argv, sandbox / WORK, environment, logs, cancel)
    finally:
        try:
            _save_transcripts(session, logs)
        finally:
            redact(logs, dropped)
    said = (logs / STDERR).read_text(encoding="utf-8", errors="replace")
    if status != 0:
        raise ClaudeCodeError(f"claude exited with status {status}: {said.strip()}")
    disabled = next(
        (line for line in said.splitlines() if SANDBOX_DISABLED in line), ""
    )
    if disabled:
        raise ClaudeCodeError(f"ran without its sandbox: {disabled}")


def _lay_out(
    sandbox: Path,
    documents: dict[str, str],
    originals: dict[str, Path] | None,
    its_settings: str,
) -> None:
    """``sandbox``'s ``work/`` with ``originals`` copied in (see :func:`copy_files`),
    or, without them, ``documents``, one text file each; its ``tmp/`` and its
    settings."""
    work = sandbox / WORK
    work.mkdir()
    (sandbox / TMP).mkdir()
    if originals is not None:
        copy_files(originals, work)
    else:
        for name, text in documents.items():
            path = work / f"{safe_name(name)}{DOCUMENT_SUFFIX}"
            path.write_text(text, encoding="utf-8", newline="")
    (sandbox / SETTINGS).write_text(its_settings, encoding="utf-8")


def copy_files(files: dict[str, Path], work: Path) -> None:
    """Copies each of ``files``, ``{path in work: source}``, to that path in ``work``,
    its folders made; a copy, never a link, so nothing done in ``work`` reaches the
    source. Refused, with nothing copied, when a source is not a file."""
    missing = sorted(name for name, source in files.items() if not source.is_file())
    if missing:
        raise ClaudeCodeError(
            f"{len(missing)} original files missing: {missing[:SHOWN_MISSING]}"
        )
    for name, source in files.items():
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def _run(
    argv: list[str],
    work: Path,
    environment: dict[str, str],
    logs: Path,
    cancel: threading.Event | None,
) -> int:
    """``argv``'s exit status, run in ``work`` in ``environment`` with stdin
    ``/dev/null``, its stdout written to ``logs/stream.jsonl`` and its stderr to
    ``logs/stderr.txt`` as they come."""
    with (logs / STREAM).open("wb") as stdout, (logs / STDERR).open("wb") as stderr:
        process = subprocess.Popen(
            argv,
            cwd=work,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        return _wait(process, cancel)


def _wait(process: subprocess.Popen, cancel: threading.Event | None) -> int:
    """``process``'s exit status; once ``cancel`` is set or it has run over
    ``TIMEOUT_SECONDS``, its process group is killed and :class:`ClaudeCodeError`
    raised."""
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while time.monotonic() < deadline and not (cancel and cancel.is_set()):
        with contextlib.suppress(subprocess.TimeoutExpired):
            return process.wait(timeout=POLL_SECONDS)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    if cancel and cancel.is_set():
        raise ClaudeCodeError(CANCELLED)
    raise ClaudeCodeError(f"timed out: claude ran over {TIMEOUT_SECONDS} s, killed")


def _save_transcripts(session: str, logs: Path) -> None:
    """Moves Claude Code's transcript of ``session``, ``<project>/<session>.jsonl``
    under its ``projects/`` folder, to ``logs/transcript.jsonl``, and the session's own
    folder beside it, which holds its subagents' transcripts in ``subagents/``, to
    ``logs/session/``; the project folder, the question folder's own, goes too once
    empty."""
    for transcript in (_config_folder() / PROJECTS).glob(f"*/{session}.jsonl"):
        shutil.move(transcript, logs / TRANSCRIPT)
        own = transcript.parent / session
        if own.is_dir():
            shutil.move(own, logs / SESSION)
        with contextlib.suppress(OSError):
            transcript.parent.rmdir()
        return
    log.warning("transcript_not_found", session=session)


def redact(logs: Path, names: list[str]) -> None:
    """Replaces, in every file under ``logs``, each value this environment gives one
    of ``names`` with ``<redacted NAME>``, the longest first, and as JSON escapes it;
    values under ``SECRET_MIN_CHARS`` characters are left, as too likely to be
    words. A file is rewritten whole or not at all. The values go nowhere else."""
    secrets = {
        name: os.environ[name]
        for name in names
        if len(os.environ.get(name, "")) >= SECRET_MIN_CHARS
    }
    if not secrets:
        return
    for path in [path for path in logs.rglob("*") if path.is_file()]:
        text = path.read_bytes().decode("utf-8", errors="surrogateescape")
        clean = _redacted(text, secrets)
        if clean != text:
            partial = path.with_name(f"{path.name}.partial")
            partial.write_bytes(clean.encode("utf-8", errors="surrogateescape"))
            partial.replace(path)


def _redacted(text: str, secrets: dict[str, str]) -> str:
    for name, value in sorted(secrets.items(), key=lambda item: -len(item[1])):
        escaped = json.dumps(value, ensure_ascii=False)[1:-1]
        for form in dict.fromkeys((value, escaped)):
            text = text.replace(form, f"<redacted {name}>")
    return text


def _config_folder() -> Path:
    """Where Claude Code keeps its state: ``CLAUDE_CONFIG_DIR``, else ``~/.claude``."""
    return Path(os.environ.get(CONFIG_DIR_VARIABLE) or Path.home() / CONFIG_DIR)


def _attempt_folder(logs: Path) -> Path:
    """A new folder in ``logs`` for this attempt's logs, numbered from 1."""
    logs.mkdir(parents=True, exist_ok=True)
    attempt = logs / str(len(list(logs.iterdir())) + 1)
    attempt.mkdir()
    return attempt


def _events(path: Path) -> list[dict[str, Any]]:
    """The events of the stream at ``path``, one JSON object a line, its lines split
    at newlines alone (the JSON may hold a raw U+2028); a line that is not one, such as
    the last of a killed run, is skipped."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    return [event for event in map(_event, lines) if isinstance(event, dict)]


def _event(line: str) -> Any:
    if not line.strip():
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def _last_result(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    return next((e for e in reversed(events) if e.get("type") == "result"), None)


def _reply(events: list[dict[str, Any]]) -> str:
    """The text of the last result event of ``events``; raises
    :class:`ClaudeCodeError` if there is none or it is an error."""
    result = _last_result(events)
    if result is None:
        raise ClaudeCodeError("the stream has no result event")
    if result.get("is_error") or result.get("subtype") != "success":
        said = (str(result.get("subtype")), str(result.get("result") or ""))
        raise ClaudeCodeError(": ".join(part for part in said if part))
    return result.get("result", "")


def _not_removed(function: Callable[..., Any], path: str, error: BaseException) -> None:
    log.warning("sandbox_not_removed", path=path, error=one_line(error))


def usage(events: list[dict[str, Any]], model: str) -> dict[str, Any]:
    """The usage of a run whose stream holds ``events``, under ``model``: that of its
    last result event (see :func:`result_usage`), or, for a run without one, killed or
    cut short, the ``partial`` usage of its messages (see :func:`streamed_usage`); none
    for a run without either."""
    result = _last_result(events)
    if result is not None:
        return {model: result_usage(result)}
    streamed = streamed_usage(events)
    return {} if streamed is None else {model: streamed}


def result_usage(result: dict[str, Any]) -> dict[str, Any]:
    """A ``result`` event's usage: its ``tokens``, over every model in its
    ``modelUsage`` (its subagents' included, which its ``usage`` leaves out), the
    prompt's its input, cache-read and cache-creation tokens and the completion's its
    output tokens; its ``usd``, its ``total_cost_usd``; its ``num_turns`` and
    ``duration_ms``; and its ``modelUsage`` as it is."""
    models = result.get("modelUsage") or {}
    prompt = sum(used.get(f, 0) for used in models.values() for f in PROMPT_FIELDS)
    completion = sum(used.get(OUTPUT_FIELD, 0) for used in models.values())
    return {
        "tokens": _tokens(prompt, completion) if models else None,
        "usd": result.get("total_cost_usd"),
        "partial": False,
        "num_turns": result.get("num_turns"),
        "duration_ms": result.get("duration_ms"),
        "model_usage": models,
    }


def streamed_usage(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The usage the stream's ``assistant`` events report, each message once (a message
    of several blocks comes as an event each), subagents' included; ``None`` without
    any. It is ``partial``: its ``usd`` is unknown, and its completion tokens a lower
    bound, the stream giving each message's output tokens as they stood when it
    began."""
    messages = {}
    for position, event in enumerate(events):
        message = event.get("message") or {}
        if event.get("type") == "assistant" and message.get("usage"):
            messages[message.get("id") or position] = message["usage"]
    if not messages:
        return None
    used = messages.values()
    prompt = sum(one.get(f) or 0 for one in used for f in MESSAGE_PROMPT_FIELDS)
    completion = sum(one.get(MESSAGE_OUTPUT_FIELD) or 0 for one in used)
    return {"tokens": _tokens(prompt, completion), "usd": None, "partial": True}


def _tokens(prompt: int, completion: int) -> dict[str, int]:
    return {"prompt": prompt, "completion": completion, "total": prompt + completion}


def audit(events: list[dict[str, Any]], work: Path) -> dict[str, Any]:
    """What the stream's ``events`` show Claude Code did, subagents included: the count
    of its tool calls by tool; each call that names a path outside ``work`` (see
    :func:`outside_paths`), with those paths; each sandbox violation notice in a tool's
    result; each permission denial; each Bash command that mentions ``curl``,
    ``wget``, ``http`` or ``pip install``; and each that dumps the environment, running
    ``env``, ``printenv``, a bare ``set`` or ``export -p``, or naming a
    ``/proc/*/environ``; with the count of each."""
    calls = [
        {
            "tool_name": block.get("name"),
            "tool_use_id": block.get("id"),
            "parent_tool_use_id": event.get("parent_tool_use_id"),
            "tool_input": block.get("input")
            if isinstance(block.get("input"), dict)
            else {},
        }
        for event in events
        if event.get("type") == "assistant"
        for block in _blocks(event, "tool_use")
    ]
    outside = [
        {**call, "paths": paths}
        for call in calls
        if (paths := outside_paths(call["tool_name"], call["tool_input"], work))
    ]
    found = {
        "outside_paths": outside,
        "sandbox_violations": _violations(events),
        "permission_denials": _denials(events),
        "network_commands": _bash_calls(calls, NETWORK),
        "environment_dumps": _bash_calls(calls, ENVIRONMENT_DUMP),
    }
    return {
        "counts": {name: len(entries) for name, entries in found.items()},
        "tool_calls": dict(collections.Counter(call["tool_name"] for call in calls)),
        **found,
    }


def _bash_calls(
    calls: list[dict[str, Any]], pattern: re.Pattern
) -> list[dict[str, Any]]:
    return [
        call
        for call in calls
        if call["tool_name"] == BASH
        and pattern.search(str(call["tool_input"].get("command", "")))
    ]


def outside_paths(tool_name: str, tool_input: dict[str, Any], work: Path) -> list[str]:
    """The paths a tool call names outside ``work``: for Bash, each word of its command
    that starts with ``/``, ``~`` or ``../``, or is ``..``; for any other tool, its
    ``file_path``, ``path`` or ``notebook_path``. A relative path is taken from
    ``work``; the standard streams under ``/dev`` are not counted."""
    if tool_name == BASH:
        named = _path_words(str(tool_input.get("command", "")))
    else:
        named = [
            tool_input[key] for key in PATH_KEYS if isinstance(tool_input.get(key), str)
        ]
    return [path for path in dict.fromkeys(named) if _outside(path, work)]


def _path_words(text: str) -> list[str]:
    return [word for word in PATH_SEPARATORS.split(text) if _names_a_path(word)]


def _names_a_path(word: str) -> bool:
    """Whether ``word`` is a path to check: it starts with ``~`` or ``../``, is ``..``,
    or starts with ``/`` and is more than slashes (so not a division)."""
    absolute = word.startswith("/") and bool(word.strip("/"))
    return absolute or word == ".." or word.startswith(("~", "../"))


def _outside(path: str, work: Path) -> bool:
    if path.startswith("~"):
        return True
    if path in STANDARD_STREAMS:
        return False
    return not Path(os.path.normpath(work / path)).is_relative_to(work)


def _violations(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each ``<sandbox_violations>`` notice in a tool's result, with the call's id."""
    return [
        {
            "tool_use_id": block.get("tool_use_id"),
            "parent_tool_use_id": event.get("parent_tool_use_id"),
            "violations": notice.strip(),
        }
        for event in events
        if event.get("type") == "user"
        for block in _blocks(event, "tool_result")
        for notice in VIOLATIONS.findall(_text(block.get("content")))
    ]


def _denials(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each permission denial, once by its call's id: a ``permission_denied`` notice
    as it came, joined by the input the result event's ``permission_denials`` give. A
    denial without an id is one of its own, by where it is in the stream."""
    denials: dict[Any, dict[str, Any]] = {}
    for position, event in enumerate(events):
        if (
            event.get("type") == "system"
            and event.get("subtype") == "permission_denied"
        ):
            denial = {k: event.get(k) for k in ("tool_name", "tool_use_id")}
            denial["reason"] = event.get("decision_reason")
            key = denial["tool_use_id"] or ("notice", position)
            denials.setdefault(key, {}).update(denial)
        for index, denial in enumerate(event.get("permission_denials") or []):
            key = denial.get("tool_use_id") or ("result", position, index)
            denials.setdefault(key, {}).update(denial)
    return list(denials.values())


def _blocks(event: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    content = (event.get("message") or {}).get("content")
    if not isinstance(content, list):
        return []
    return [
        block
        for block in content
        if isinstance(block, dict) and block.get("type") == kind
    ]


def _text(content: Any) -> str:
    """A tool result's text: the string, or the text of each of its blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(item.get("text", "")) for item in content if isinstance(item, dict)
        )
    return ""


def versions() -> dict[str, Any]:
    """The installed Claude Code's version, as ``claude --version`` gives it, or
    ``None`` when it gives none."""
    claude = shutil.which(CLAUDE)
    if claude is None:
        return {"claude": None}
    try:
        done = subprocess.run(
            [claude, "--version"],
            capture_output=True,
            text=True,
            check=True,
            stdin=subprocess.DEVNULL,
            timeout=VERSION_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as error:
        log.warning("claude_version_unreadable", error=one_line(error))
        return {"claude": None}
    return {"claude": done.stdout.strip()}
