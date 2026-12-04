import json
import re
import types

import pytest
from conftest import toy_score

from demo_evals import report
from demo_evals.benchmarks import BENCHMARKS

MODEL = "hosted_vllm/test-model"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def run_folder(runs_dir, benchmark, model, seed):
    """Writes a run folder's ``run.json`` as ``run`` does, for r3trace on ``benchmark``,
    ``name:variant`` or a bare name; returns the folder."""
    name, _, variant = benchmark.partition(":")
    suffix = "" if seed is None else f"_seed-{seed}"
    model_folder = f"{model.replace('/', '_')}{suffix}"
    folder = runs_dir / benchmark.replace(":", "-") / "r3trace" / model_folder
    identity = {
        "benchmark": name,
        "variant": variant or None,
        "method": "r3trace",
        "model": model,
        "seed": seed,
    }
    invocation = {
        "arguments": {"benchmark": benchmark, "seed": seed},
        "endpoint": {"model": model},
    }
    write_json(folder / "run.json", {"identity": identity, "invocations": [invocation]})
    return folder


def model_run(runs_dir, *tasks, model=MODEL, seed=None):
    """Writes a toy benchmark's model run folder as ``run`` and ``score`` leave it:
    ``tasks`` are ``(task_id, answer fields, verdict score or None)``."""
    folder = run_folder(runs_dir, "toy:small", model, seed)
    for task_id, fields, verdict_score in tasks:
        answer = {
            "task_id": task_id,
            "metadata": {},
            "text": "The answer is: 1",
            "usage": {model: {"tokens": None, "usd": None}},
            "seconds": 1.0,
            "error": None,
            **fields,
        }
        write_json(folder / task_id / "answer.json", answer)
        if verdict_score is not None:
            verdict = {"score": verdict_score, "model": "judge"}
            write_json(folder / task_id / "verdict.json", verdict)


def tables(capsys, runs_dir):
    """The report's tables, each a list of rows keyed by the header."""
    report.main([str(runs_dir)])
    found, rows = [], None
    for line in capsys.readouterr().out.splitlines():
        if not line.startswith("|"):
            rows = None
            continue
        cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]]
        if rows is None:
            header, rows = cells, []
            found.append(rows)
        elif cells[0] != "---":
            rows.append(dict(zip(header, cells, strict=True)))
    return found


FAILED = {"text": "", "error": "RuntimeError: the server is down"}


def test_failed_and_unjudged_answers_count_as_zero_in_the_all_attempted_accuracy(
    capsys, tmp_path
):
    model_run(
        tmp_path,
        ("right", {}, 1),
        ("wrong", {}, 0),
        ("failed", FAILED, None),
        ("unjudged", {}, None),
    )

    [(row,)] = tables(capsys, tmp_path)

    assert row["Benchmark"] == "toy-small"
    assert row["Method"] == "r3trace"
    assert row["Model"] == MODEL
    assert row["Attempted"] == "4"
    assert row["Answered"] == "3"
    assert row["Failed"] == "1"
    assert row["Judged"] == "2"
    assert row["Accuracy (all)"] == "25.0%"
    assert row["Accuracy (judged)"] == "50.0%"


def test_the_summary_counts_the_tasks_whose_documents_were_truncated(capsys, tmp_path):
    cut = {"truncated": True, "window": 100, "budget": 90}
    whole = {"truncated": False, "window": 100, "budget": 90}
    model_run(
        tmp_path,
        ("cut", {"truncation": cut}, 1),
        ("whole", {"truncation": whole}, 1),
        ("unknown", {"truncation": {"truncated": False, "window": "unknown"}}, 0),
        ("not-cut-by-the-method", {"truncation": None}, 0),
        ("from-before-truncation", {}, 0),
    )

    [(row,)] = tables(capsys, tmp_path)

    assert row["Truncated"] == "1"


def test_the_report_says_how_failures_count(capsys, tmp_path):
    model_run(tmp_path, ("right", {}, 1))

    report.main([str(tmp_path)])

    assert "a failed or unjudged answer counting as 0" in capsys.readouterr().out


def usage(prompt, completion, usd):
    tokens = {"prompt": prompt, "completion": completion, "total": prompt + completion}
    return {"usage": {MODEL: {"tokens": tokens, "usd": usd}}}


def test_tokens_and_cost_are_totalled_over_every_attempt(capsys, tmp_path):
    model_run(
        tmp_path,
        ("a", {**usage(100, 10, 0.5), "seconds": 3.0}, 1),
        ("b", {**usage(200, 20, 0.25), "seconds": 9.0}, 1),
        ("c", {**FAILED, **usage(5, 0, 0.0), "seconds": 4.0}, None),
        ("d", {**FAILED, "usage": {}, "seconds": 1.0}, None),
    )

    [(row,)] = tables(capsys, tmp_path)

    assert row["Prompt tokens"] == "305"
    assert row["Completion tokens"] == "30"
    assert row["USD"] == "0.7500"
    assert row["Median seconds"] == "3.5"


def test_cost_is_unknown_when_any_call_is_unpriced_and_missing_tokens_count_as_zero(
    capsys, tmp_path
):
    model_run(
        tmp_path,
        ("priced", usage(100, 10, 0.5), 1),
        ("unpriced", {}, 1),
    )

    [(row,)] = tables(capsys, tmp_path)

    assert row["USD"] == "–"
    assert row["Prompt tokens"] == "100"


def test_a_benchmark_without_score_gets_no_accuracy_but_its_tokens_and_cost(
    toy_benchmark, monkeypatch, capsys, tmp_path
):
    monkeypatch.delattr(toy_benchmark, "score")
    model_run(tmp_path, ("a", usage(100, 10, 0.5), None))

    [(row,)] = tables(capsys, tmp_path)

    assert row["Judged"] == "0"
    assert row["Accuracy (all)"] == row["Accuracy (judged)"] == "–"
    assert row["Prompt tokens"] == "100"
    assert row["USD"] == "0.5000"


def test_each_model_run_folder_gets_its_own_row(capsys, tmp_path):
    model_run(tmp_path, ("a", {}, 1), model="hosted_vllm/one")
    model_run(tmp_path, ("a", {}, 0), model="hosted_vllm/two")

    [summary] = tables(capsys, tmp_path)

    assert [(row["Model"], row["Accuracy (all)"]) for row in summary] == [
        ("hosted_vllm/one", "100.0%"),
        ("hosted_vllm/two", "0.0%"),
    ]


def test_a_variants_run_gets_its_own_row_named_by_its_folder(capsys, tmp_path):
    for benchmark, score in (("multihop-rag", 1), ("multihop-rag:n90", 0)):
        folder = run_folder(tmp_path, benchmark, MODEL, seed=None)
        answer = {
            "task_id": "7",
            "metadata": {},
            "text": "Yes",
            "usage": {MODEL: {"tokens": None, "usd": None}},
            "seconds": 1.0,
            "error": None,
        }
        write_json(folder / "7" / "answer.json", answer)
        write_json(folder / "7" / "verdict.json", {"score": score, "model": "judge"})

    [summary] = tables(capsys, tmp_path)

    assert [(row["Benchmark"], row["Accuracy (all)"]) for row in summary] == [
        ("multihop-rag", "100.0%"),
        ("multihop-rag-n90", "0.0%"),
    ]


def test_each_k_and_embedder_of_a_run_that_retrieves_gets_its_own_row(capsys, tmp_path):
    server = {"embedder_base_url": "http://127.0.0.1:1/v1"}
    for k, score, at in ((4, 1, {}), (10, 0, server)):
        model_run(tmp_path, ("a", {}, score), model=f"hosted_vllm/k{k}")
        run_json = next(tmp_path.glob(f"*/*/hosted_vllm_k{k}/run.json"))
        record = json.loads(run_json.read_text(encoding="utf-8"))
        record["identity"] |= {"rag_k": k, "embedder": "text-embedding-3-large", **at}
        record["invocations"][0]["endpoint"]["model"] = MODEL
        write_json(run_json, record)
    embeddings = tmp_path / "embeddings" / "text-embedding-3-large" / "queries"
    embeddings.mkdir(parents=True)
    (embeddings / "0123.npy").write_bytes(b"")

    [summary] = tables(capsys, tmp_path)

    assert {(row["Model"], row["Accuracy (all)"]) for row in summary} == {
        (f"{MODEL} (K=4, text-embedding-3-large)", "100.0%"),
        (f"{MODEL} (K=10, text-embedding-3-large at http://127.0.0.1:1/v1)", "0.0%"),
    }


def test_each_repeat_gets_its_own_row_labelled_after_the_model(capsys, tmp_path):
    for name, score, repeat in (("first", 1, None), ("again", 0, 2)):
        model_run(tmp_path, ("a", {}, score), model=f"hosted_vllm/{name}")
        run_json = next(tmp_path.glob(f"*/*/hosted_vllm_{name}/run.json"))
        record = json.loads(run_json.read_text(encoding="utf-8"))
        if repeat is not None:
            record["identity"]["repeat"] = repeat
        record["invocations"][0]["endpoint"]["model"] = MODEL
        write_json(run_json, record)

    [summary] = tables(capsys, tmp_path)

    assert {(row["Model"], row["Accuracy (all)"]) for row in summary} == {
        (MODEL, "100.0%"),
        (f"{MODEL} (repeat 2)", "0.0%"),
    }


def test_each_effort_gets_its_own_row_and_a_run_without_one_keeps_its_label(
    capsys, tmp_path
):
    for name, score, effort in (("default", 1, None), ("max", 0, "max")):
        model_run(tmp_path, ("a", {}, score), model=f"hosted_vllm/{name}")
        run_json = next(tmp_path.glob(f"*/*/hosted_vllm_{name}/run.json"))
        record = json.loads(run_json.read_text(encoding="utf-8"))
        if effort is not None:
            record["identity"]["effort"] = effort
        record["invocations"][0]["endpoint"]["model"] = MODEL
        write_json(run_json, record)

    [summary] = tables(capsys, tmp_path)

    assert {(row["Model"], row["Accuracy (all)"]) for row in summary} == {
        (MODEL, "100.0%"),
        (f"{MODEL} (effort max)", "0.0%"),
    }


def test_each_number_of_summary_rounds_gets_its_own_row_labelled_after_the_model(
    capsys, tmp_path
):
    runs = (("default", 1, None), ("one", 0, 1), ("two", 1, 2))
    for name, score, rounds in runs:
        model_run(tmp_path, ("a", {}, score), model=f"hosted_vllm/{name}")
        run_json = next(tmp_path.glob(f"*/*/hosted_vllm_{name}/run.json"))
        record = json.loads(run_json.read_text(encoding="utf-8"))
        if rounds is not None:
            record["identity"]["summary_rounds"] = rounds
        record["invocations"][0]["endpoint"]["model"] = MODEL
        write_json(run_json, record)

    [summary] = tables(capsys, tmp_path)

    assert {(row["Model"], row["Accuracy (all)"]) for row in summary} == {
        (MODEL, "100.0%"),
        (f"{MODEL} (1 summary round)", "0.0%"),
        (f"{MODEL} (2 summary rounds)", "100.0%"),
    }


def test_a_pipe_in_a_cell_is_escaped(capsys, tmp_path):
    model_run(tmp_path, ("a", {}, 1), model="hosted_vllm/a|b")

    [(row,)] = tables(capsys, tmp_path)

    assert row["Model"] == r"hosted_vllm/a\|b"


def metric_run(runs_dir, *verdicts, seed=None):
    """Writes a MultiHop-RAG run folder whose task ``i`` has the ``i``-th of
    ``verdicts``' metrics, or no verdict for ``None``."""
    folder = run_folder(runs_dir, "multihop-rag", MODEL, seed)
    for task_id, metrics in enumerate(verdicts):
        answer = {
            "task_id": str(task_id),
            "metadata": {"question_type": "inference_query"},
            "text": "Yes",
            "usage": {MODEL: {"tokens": None, "usd": None}},
            "seconds": 1.0,
            "error": None,
            "quotes": [],
        }
        write_json(folder / str(task_id) / "answer.json", answer)
        if metrics is not None:
            verdict = {
                "score": metrics["joint"],
                "model": None,
                "metrics": metrics,
            }
            write_json(folder / str(task_id) / "verdict.json", verdict)


def test_a_benchmark_with_metrics_gets_the_accuracy_of_each(capsys, tmp_path):
    metric_run(
        tmp_path,
        {"ans": 1, "evid": 1, "joint": 1},
        {"ans": 1, "evid": 0, "joint": 0},
        None,
    )

    (summary,), metrics = tables(capsys, tmp_path)

    assert summary["Accuracy (all)"] == "33.3%"
    assert [
        (row["Metric"], row["Judged"], row["Accuracy (all)"], row["Accuracy (judged)"])
        for row in metrics
    ] == [
        ("ans", "2", "66.7%", "100.0%"),
        ("evid", "2", "33.3%", "50.0%"),
        ("joint", "2", "33.3%", "50.0%"),
    ]


def test_a_verdict_without_a_metric_counts_as_unjudged_for_it(capsys, tmp_path):
    metric_run(tmp_path, {"ans": 1, "evid": 1, "joint": 1}, {"joint": 0})

    *_, metrics = tables(capsys, tmp_path)

    assert [(row["Metric"], row["Judged"]) for row in metrics] == [
        ("ans", "1"),
        ("evid", "1"),
        ("joint", "2"),
    ]


def test_a_benchmark_without_metrics_gets_no_metric_table(capsys, tmp_path):
    model_run(tmp_path, ("a", {}, 1))

    report.main([str(tmp_path)])

    assert "Mean per metric" not in capsys.readouterr().out


def macro_f1(golds, predictions):
    """The macro-F1 of ``predictions`` against ``golds``, matched by position, over the
    labels among them; a prediction of ``None``, none made, is wrong for its gold and
    is no label's."""
    pairs = list(zip(golds, predictions))
    scores = []
    for label in set(golds) | (set(predictions) - {None}):
        gold = sum(g == label for g, _ in pairs)
        predicted = sum(p == label for _, p in pairs)
        right = sum(g == p == label for g, p in pairs)
        scores.append(2 * right / (gold + predicted) if right else 0.0)
    return sum(scores) / len(scores)


def classified(tasks):
    """The macro-F1 of a benchmark whose answer is the predicted label and whose
    metadata holds the gold one."""
    golds = [task["answer"]["metadata"]["label"] for task in tasks]
    predictions = [
        task["answer"]["text"] if task["verdict"] else None for task in tasks
    ]
    return {"macro_f1": macro_f1(golds, predictions)}


def classification_run(runs_dir, monkeypatch, *tasks, seed=None):
    """Writes a run folder of a classification benchmark with ``classified`` as its
    ``aggregate``; ``tasks`` are ``(gold, answer fields, verdict score or None)``."""
    monkeypatch.setitem(
        BENCHMARKS,
        "labels",
        types.SimpleNamespace(aggregate=classified, score=toy_score),
    )
    folder = run_folder(runs_dir, "labels:test", MODEL, seed)
    for task_id, (gold, fields, verdict_score) in enumerate(tasks):
        answer = {
            "task_id": str(task_id),
            "metadata": {"label": gold},
            "usage": {MODEL: {"tokens": None, "usd": None}},
            "seconds": 1.0,
            "error": None,
            **fields,
        }
        write_json(folder / str(task_id) / "answer.json", answer)
        if verdict_score is not None:
            verdict = {"score": verdict_score, "model": None}
            write_json(folder / str(task_id) / "verdict.json", verdict)


def test_a_run_level_metric_counts_failed_and_unjudged_answers_as_no_prediction(
    capsys, monkeypatch, tmp_path
):
    classification_run(
        tmp_path,
        monkeypatch,
        ("yes", {"text": "yes"}, 1),
        ("no", {"text": "no"}, 1),
        ("no", FAILED, None),
        ("yes", {"text": "yes"}, None),
    )

    (summary,), (row,) = tables(capsys, tmp_path)

    assert summary["Accuracy (all)"] == "50.0%"
    assert row["Benchmark"] == "labels-test"
    assert row["Metric"] == "macro_f1"
    assert row["Attempted"] == "4"
    assert row["Judged"] == "2"
    assert row["Value (all)"] == "66.7%"
    assert row["Value (judged)"] == "100.0%"


def test_a_run_with_nothing_judged_has_no_judged_run_level_value(
    capsys, monkeypatch, tmp_path
):
    classification_run(tmp_path, monkeypatch, ("yes", FAILED, None))

    *_, (row,) = tables(capsys, tmp_path)

    assert row["Value (all)"] == "0.0%"
    assert row["Value (judged)"] == "–"


def test_the_report_says_how_failures_count_in_a_run_level_metric(
    capsys, monkeypatch, tmp_path
):
    classification_run(tmp_path, monkeypatch, ("yes", {"text": "yes"}, 1))

    report.main([str(tmp_path)])

    assert "answer counting as no prediction, wrong for its gold label" in (
        capsys.readouterr().out
    )


def test_a_benchmark_without_aggregate_gets_no_run_level_table(
    toy_benchmark, capsys, tmp_path
):
    model_run(tmp_path, ("a", {}, 1))
    metric_run(tmp_path, {"ans": 1, "evid": 1, "joint": 1})

    report.main([str(tmp_path)])

    assert "Run-level metrics" not in capsys.readouterr().out


def test_seeds_of_one_run_get_a_row_each_then_their_mean_and_range(capsys, tmp_path):
    model_run(tmp_path, ("a", {}, 0), ("b", {}, 0))
    model_run(tmp_path, ("a", {}, 1), ("b", {}, 1), seed=10)
    model_run(tmp_path, ("a", {}, 1), ("b", {}, None), seed=2)

    [summary] = tables(capsys, tmp_path)

    assert [
        (row["Seed"], row["Accuracy (all)"], row["Accuracy (judged)"])
        for row in summary
    ] == [
        ("–", "0.0%", "0.0%"),
        ("2", "50.0%", "100.0%"),
        ("10", "100.0%", "100.0%"),
        ("mean of 2 seeds", "75.0% (50.0–100.0%)", "100.0% (100.0–100.0%)"),
    ]
    mean = summary[-1]
    assert (mean["Benchmark"], mean["Method"], mean["Model"]) == (
        "toy-small",
        "r3trace",
        MODEL,
    )
    assert mean["Attempted"] == mean["USD"] == "–"
    assert "ran different questions" not in report.report(tmp_path)


def test_seeds_that_attempted_different_tasks_get_no_mean_row_and_a_line_says_so(
    capsys, tmp_path
):
    both = {"ans": 1, "evid": 1, "joint": 1}
    metric_run(tmp_path, both, {"ans": 0, "evid": 0, "joint": 0}, seed=1)
    metric_run(tmp_path, both, seed=2)

    summary, metrics = tables(capsys, tmp_path)

    assert [row["Seed"] for row in summary] == ["1", "2"]
    assert {row["Seed"] for row in metrics} == {"1", "2"}
    line = f"The seeds of multihop-rag · r3trace · {MODEL} ran different questions"
    assert line in report.report(tmp_path)


def test_each_metric_and_run_level_metric_gets_its_mean_over_the_seeds(
    capsys, monkeypatch, tmp_path
):
    metric_run(tmp_path, {"ans": 1, "evid": 0, "joint": 0}, seed=1)
    metric_run(tmp_path, {"ans": 1, "evid": 1, "joint": 1}, seed=2)
    classification_run(tmp_path, monkeypatch, ("yes", {"text": "no"}, 0), seed=1)
    classification_run(tmp_path, monkeypatch, ("yes", {"text": "yes"}, 1), seed=2)

    _, metrics, run_metrics = tables(capsys, tmp_path)

    means = [row for row in metrics if row["Seed"] == "mean of 2 seeds"]
    assert [(row["Metric"], row["Accuracy (all)"]) for row in means] == [
        ("ans", "100.0% (100.0–100.0%)"),
        ("evid", "50.0% (0.0–100.0%)"),
        ("joint", "50.0% (0.0–100.0%)"),
    ]
    (mean,) = [row for row in run_metrics if row["Seed"] == "mean of 2 seeds"]
    assert (mean["Benchmark"], mean["Metric"]) == ("labels-test", "macro_f1")
    assert mean["Value (all)"] == "50.0% (0.0–100.0%)"


@pytest.mark.parametrize(
    "runs",
    [
        [(MODEL, 1)],
        [(MODEL, None), (MODEL, 1)],
        [("hosted_vllm/one", 1), ("hosted_vllm/two", 2)],
    ],
    ids=["one seed", "a seed and an unseeded run", "seeds of two models"],
)
def test_no_mean_row_without_two_seeds_of_one_identity(capsys, tmp_path, runs):
    for model, seed in runs:
        model_run(tmp_path, ("a", {}, 1), model=model, seed=seed)

    [summary] = tables(capsys, tmp_path)

    assert [row["Seed"] for row in summary] == [
        "–" if seed is None else str(seed) for _, seed in runs
    ]


def test_a_run_json_from_before_identities_is_reported_with_its_identity(
    capsys, tmp_path
):
    folder = tmp_path / "toy-small" / "r3trace" / MODEL.replace("/", "_")
    arguments = {
        "benchmark": "toy:small",
        "method": "r3trace",
        "model": MODEL,
        "base_url": None,
    }
    invocation = {"arguments": arguments, "endpoint": {"model": MODEL}}
    write_json(folder / "run.json", [invocation])
    write_json(
        folder / "a" / "answer.json",
        {"task_id": "a", "text": "1", "usage": {}, "seconds": 1.0, "error": None},
    )
    write_json(folder / "a" / "verdict.json", {"score": 1, "model": "judge"})
    model_run(tmp_path, ("a", {}, 0), seed=1)
    model_run(tmp_path, ("a", {}, 1), seed=2)

    [summary] = tables(capsys, tmp_path)

    assert [(row["Seed"], row["Accuracy (all)"]) for row in summary] == [
        ("–", "100.0%"),
        ("1", "0.0%"),
        ("2", "100.0%"),
        ("mean of 2 seeds", "50.0% (0.0–100.0%)"),
    ]
