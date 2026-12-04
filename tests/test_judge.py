import subprocess
import sys

from pydantic import BaseModel
from r3trace.runs import StageRun, TaskLogger

from demo_evals import judge

SAMPLING_PARAMETERS = {"temperature", "top_p", "seed", "max_tokens", "n"}


class Grade(BaseModel):
    reason: str
    passed: bool


def test_ask_sends_the_prompts_to_the_configured_judge_and_parses_its_reply(
    judge_replies,
):
    requests = judge_replies('{"reason": "fine", "passed": true}')

    reply = judge.ask("Be strict.", "Grade this.", Grade, model=judge.model())

    assert reply == Grade(reason="fine", passed=True)
    (request,) = requests
    assert request["model"] == "openai/gpt-6-luna"
    assert request["messages"] == [
        {"role": "system", "content": "Be strict."},
        {"role": "user", "content": "Grade this."},
    ]


def test_ask_without_a_system_message_sends_the_user_message_alone(judge_replies):
    requests = judge_replies('{"reason": "fine", "passed": true}')

    reply = judge.ask(None, "Grade this.", Grade, model=judge.model())

    assert reply == Grade(reason="fine", passed=True)
    (request,) = requests
    assert request["messages"] == [{"role": "user", "content": "Grade this."}]


def test_ask_sends_no_sampling_parameters(judge_replies):
    requests = judge_replies('{"reason": "fine", "passed": true}')

    judge.ask("Be strict.", "Grade this.", Grade, model=judge.model())

    (request,) = requests
    assert not SAMPLING_PARAMETERS & request.keys()


def test_ask_records_the_call_in_the_run_as_a_judge_call(judge_replies, tmp_path):
    judge_replies('{"reason": "fine", "passed": true}')
    run = StageRun(stage="judge", task_logger=TaskLogger("run", root=tmp_path))

    judge.ask("Be strict.", "Grade this.", Grade, model=judge.model(), run=run)

    (step,) = run.steps
    assert step.kind == "judge"
    assert step.messages[1] == {"role": "user", "content": "Grade this."}


def test_importing_the_benchmarks_does_not_import_litellm():
    check = "import sys, demo_evals.benchmarks; assert 'litellm' not in sys.modules"

    subprocess.run([sys.executable, "-c", check], check=True)
