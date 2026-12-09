# %% [markdown]
# # Results
#
# Every number is computed from the runs in git (`runs/`): each task's `answer.json`
# and Luna's `verdict.json`; the quote matching table, from r3trace's relevance results,
# run logs not in git; the judge's check, also from the two co-authors' grading sheets.

# %%
import itertools
import json
import math
import os
import statistics
from collections import Counter
from pathlib import Path

from demo_evals.benchmarks import benchmark_tasks
from demo_evals.benchmarks.multihop_rag import multihop_rag
from demo_evals.core import safe_name
from demo_evals.run import PARSED

ROOT = next(
    p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").exists()
)
RUNS = ROOT / "runs"
PAPER = Path(os.environ.get("PAPER_DIR", ROOT.parent / "paper"))
TEMPLATED = PAPER / "templated"

# %% [markdown]
# ## The paper's evaluation table: MultiHop-RAG `nall`
#
# The rows of the LaTeX table, from the `\midrule` under the column headers to the
# DR-Tulu-8B row (each block: a `\midrule`, its header, a `\midrule`, its rows), printed
# and written to the paper repo's `templated/main_results_table.tex` (the clone beside
# this repo, or `PAPER_DIR`). `main.tex` has only the column headers before the line
# that reads it, `\csname @@input\endcsname templated/main_results_table.tex`
# (LaTeX's `\input` breaks inside a `tabular`). Sample: the first 200 questions of
# `multihop-rag:nall` in benchmark order; every run must have answered each without an
# error and have its verdict, or the cell raises naming the run and the missing tasks.
# Columns: Answer Accuracy (`ans`), Precision (`citation_precision`), Recall
# (`citation_recall`) and F1 (`citation_f1`), from each `verdict.json`'s `metrics`. Each cell is `\score{mean}{SE}`, both ×100 with one
# decimal: the mean over the questions and its standard error, the sample standard
# deviation (ddof=1) over the questions divided by √n. In each model block, each
# column's best shown mean is bold, every tie too; a block of one row has none. Each
# block's header ends with its model's context length as vLLM served it (`context`;
# none for DR-Tulu-8B). Each Gemma block's RAG rows are llm-rag at its model's
# `RAG_SHOWN` best K of `RAG_KS` by mean Answer Accuracy over the sample (a tie to the
# smaller K), in order of K; a K the model has no run for is left out. The paper shows
# only the best K; Figure `rag-at-k` has all nine.

# %%
GEMMA = {
    "Gemma-4-E4B": ("128K", "hosted_vllm_google_gemma-4-E4B-it-f9b5b810"),
    "Gemma-4-12B": ("256K", "hosted_vllm_google_gemma-4-12B-it-4c4cf018"),
    "Gemma-4-26B-A4B": ("256K", "hosted_vllm_google_gemma-4-26B-A4B-it-bb354bce"),
    "Gemma-4-31B": ("256K", "hosted_vllm_google_gemma-4-31B-it-e79e9f51"),
}
DR_TULU_8B = {"DR-Tulu": "dr-tulu/hosted_vllm_rl-research_DR-Tulu-8B-2551c66d"}
RAG_KS, RAG_SHOWN, EMBEDDER = (
    (4, 10, 25, 50, 100, 200, 300, 400, 600),
    1,
    "text-embedding-3-large",
)
BENCHMARK, FOLDER, SAMPLE = "multihop-rag:nall", "multihop-rag-nall", 200
COLUMNS = ("ans", "citation_precision", "citation_recall", "citation_f1")
INDENT, MIDRULE = " " * 8, r"\midrule"
SAMPLE_TASKS = list(itertools.islice(benchmark_tasks(BENCHMARK), SAMPLE))
TASKS = [safe_name(t.id) for t in SAMPLE_TASKS]


def judged(task):
    """Whether the task folder has an answer without an error and a verdict."""
    answer, verdict = task / "answer.json", task / "verdict.json"
    if not (answer.exists() and verdict.exists()):
        return False
    return json.loads(answer.read_text()).get("error") is None


def verdicts(run):
    """The run's verdicts over TASKS; raises naming the tasks lacking one."""
    path = RUNS / FOLDER / run
    missing = [task for task in TASKS if not judged(path / task)]
    if missing:
        raise ValueError(
            f"{run}: {len(missing)} of the {SAMPLE} tasks lack an answer without an "
            f"error or a verdict: {missing}"
        )
    return [json.loads((path / t / "verdict.json").read_text()) for t in TASKS]


def rag_rows(model):
    """The table's llm-rag rows for the model: its RAG_SHOWN best K by mean Answer
    Accuracy over TASKS, a tie to the smaller K, in order of K."""
    runs = {k: f"llm-rag/{model}_k-{k}_embedder-{EMBEDDER}" for k in RAG_KS}
    runs = {k: run for k, run in runs.items() if (RUNS / FOLDER / run).is_dir()}
    accuracy = {
        k: statistics.mean(v["metrics"]["ans"] for v in verdicts(run))
        for k, run in runs.items()
    }
    best = sorted(accuracy, key=lambda k: (-accuracy[k], k))[:RAG_SHOWN]
    print(model, {k: round(100 * accuracy[k], 1) for k in runs}, "→ K", sorted(best))
    return {r"\quad + RAG@" + str(k): runs[k] for k in sorted(best)}


def gemma_rows(model):
    """The rows of a Gemma model's block, label → run."""
    return {
        r"Full context\textsuperscript{\textdagger}": f"llm/{model}",
        **rag_rows(model),
        "GPT-Researcher": f"gpt-researcher/{model}",
        "DR-Tulu": f"dr-tulu/{model}",
        "OpenHands": f"openhands/{model}",
        r"\method{} (ours)": f"r3trace/{model}",
    }


def cells(metrics, columns=COLUMNS):
    """The (mean, SE) of each of ``columns`` over ``metrics``, one dict of metrics a
    task, ×100 and shown with one decimal."""
    columns = [[m[column] for m in metrics] for column in columns]
    return [
        (
            f"{100 * statistics.mean(values):.1f}",
            f"{100 * statistics.stdev(values) / math.sqrt(len(values)):.1f}",
        )
        for values in columns
    ]


def block(scores, bold=True):
    """The LaTeX rows of a model block from each row's ``cells``; with ``bold``, each
    column's best mean bold if several rows."""
    best = [max(float(mean) for mean, _ in column) for column in zip(*scores.values())]
    lines = []
    for label, row in scores.items():
        parts = []
        for (mean, se), top in zip(row, best):
            part = r"\score{" + mean + "}{" + se + "}"
            best_shown = bold and len(scores) > 1 and float(mean) == top
            parts.append(r"\textbf{" + part + "}" if best_shown else part)
        lines.append(INDENT + " & ".join([label, *parts]) + r" \\")
    return lines


def header(model, context, width):
    """A model block's header lines: a `\\midrule`, its name spanning ``width``
    columns, with its context length if known, and a `\\midrule`."""
    name = r"\texttt{" + model + "}"
    if context:
        name += " (" + context + ")"
    spanned = r"\multicolumn{" + str(width) + r"}{>{\columncolor{tableblock}}c}{"
    return [INDENT + MIDRULE, INDENT + spanned + name + r"} \\", INDENT + MIDRULE]


def write(name, rows):
    """Prints ``rows`` and writes them to the paper repo's ``templated/<name>``."""
    print(rows)
    if not TEMPLATED.parent.is_dir():
        print(f"\nNo paper repo at {PAPER}: set PAPER_DIR to write the rows there.")
        return
    TEMPLATED.mkdir(exist_ok=True)
    generated = (
        "% Generated by r3trace-evaluation notebooks/results.py; don't edit by hand.\n"
    )
    (TEMPLATED / name).write_text(generated + rows + "\n")
    print(f"\nWritten to {TEMPLATED / name}")


TABLE = {name: (context, gemma_rows(model)) for name, (context, model) in GEMMA.items()}
TABLE["DR-Tulu-8B"] = (None, DR_TULU_8B)
lines = [INDENT + MIDRULE]
for model, (context, rows) in TABLE.items():
    lines += header(model, context, len(COLUMNS) + 1)
    scores = {
        label: cells([v["metrics"] for v in verdicts(run)])
        for label, run in rows.items()
    }
    lines += block(scores)
write("main_results_table.tex", "\n".join(lines))

# %% [markdown]
# ## The appendix's evidence attribution table: r3trace, fine- vs coarse-grained
#
# For each Gemma model's r3trace run, citation Precision, Recall and F1 over the same
# sample, written to `templated/evidence_attribution_results.tex` (read the same way,
# with only the column headers before it in `main.tex`). Fine-grained: the answer's
# evidence trail, the quotes its claims are linked to in r3trace's final step, which each
# `verdict.json` scores (the main table's r3trace row). Coarse-grained: every quote on the
# answer's relevant trail, before that linking, scored by MultiHop-RAG's `rescore` from
# the answer (its parse) and the `ans` its verdict saved, the judge never asked. Cells
# as in the main table; none bold. The fine-grained row says it is the default.

# %%
ATTRIBUTION = ("citation_precision", "citation_recall", "citation_f1")


def relevant_trail_metrics(run):
    """The run's metrics over TASKS with each answer's whole relevant trail cited."""
    verdicts(run)
    metrics = []
    for task in SAMPLE_TASKS:
        folder = RUNS / FOLDER / run / safe_name(task.id)
        answer = json.loads((folder / "answer.json").read_text())
        verdict = json.loads((folder / "verdict.json").read_text())
        saved = {
            "model": verdict["model"],
            "metrics": {"ans": verdict["metrics"]["ans"]},
        }
        text = answer.get(PARSED, answer["text"])
        quotes = answer["relevant_trail"]["quotes"]
        metrics.append(multihop_rag.rescore(task, text, quotes, saved).metrics)
    return metrics


lines = [INDENT + MIDRULE]
for model, (context, run) in GEMMA.items():
    lines += header(model, context, len(ATTRIBUTION) + 1)
    r3trace = f"r3trace/{run}"
    scores = {
        r"\method{} (fine-grained, default)": cells(
            [v["metrics"] for v in verdicts(r3trace)], ATTRIBUTION
        ),
        r"\method{} (coarse-grained)": cells(
            relevant_trail_metrics(r3trace), ATTRIBUTION
        ),
    }
    lines += block(scores, bold=False)
write("evidence_attribution_results.tex", "\n".join(lines))

# %% [markdown]
# ## The appendix's quote matching table: how r3trace found its quotes in the documents
#
# For each Gemma model's r3trace run, over the same sample, every quote its relevance
# summaries wrote, in every round, by the first of r3trace's four matching steps that
# located it in its document (each quote's `match` in the run folder's
# `relevance/result.json`): exact; normalized or across an ellipsis (`normalized`,
# `elided`), shown together; fuzzy; or not found (`None`). Each row: the number of
# quotes, then each group's share of them, ×100 with one decimal and a `\%`. Written
# to `templated/quote_matching_results.tex` (read the same way, with only the column
# headers before it in `main.tex`). The relevance results are full run logs (not
# committed to git), so this cell raises naming any tasks whose run lacks them in `runs/`.

# %%
MATCH_GROUPS = {
    "exact": ("exact",),
    "normalized or elided": ("normalized", "elided"),
    "fuzzy": ("fuzzy",),
    "not found": (None,),
}


def relevance_results(run):
    """The relevance result of each task's run folder over TASKS; raises naming the
    tasks without one."""
    path = RUNS / FOLDER / run
    found = {task: list(path.glob(f"{task}/*/relevance/result.json")) for task in TASKS}
    missing = [task for task, results in found.items() if len(results) != 1]
    if missing:
        raise ValueError(
            f"{run}: {len(missing)} of the {SAMPLE} tasks lack one run folder with a "
            f"relevance/result.json (full run logs are not tracked in git): {missing}"
        )
    return [json.loads(results[0].read_text()) for results in found.values()]


def match_counts(run):
    """How many of the run's relevance quotes over TASKS each matching step found, by
    ``match``."""
    counts = Counter()
    for result in relevance_results(run):
        for round_ in result["rounds"]:
            for snippet in round_["snippets"]:
                counts.update(quote["match"] for quote in snippet["quotes"])
    return counts


lines = [INDENT + MIDRULE]
for model, (_, run) in GEMMA.items():
    counts = match_counts(f"r3trace/{run}")
    total = counts.total()
    shares = [
        f"{100 * sum(counts[match] for match in matches) / total:.1f}" + r"\%"
        for matches in MATCH_GROUPS.values()
    ]
    print(model, dict(counts))
    label = r"\texttt{" + model + "}"
    lines.append(INDENT + " & ".join([label, f"{total:,}", *shares]) + r" \\")
write("quote_matching_results.tex", "\n".join(lines))

# %% [markdown]
# ## The running example: score against cost, Claude Code and R3Trace
#
# `running-example-2`'s one question, `promise-pay`. A point is a setting: its runs' mean
# score (the share of the judge's two criteria met: the meals start in 2026–27, this
# year's funding found) against its runs' mean cost, with a shaded ±1 standard error.
# Claude Code: a line per model through its efforts (medium is Claude Code's default).
# R3Trace: a line per
# Gemma 4 model through one and two summary rounds (two is the default). A run's cost is
# its tokens at list prices, every input token at the full input price (no caching
# discount); Claude Code's input is its input, cache-read and cache-write tokens. Prices,
# input / output in USD per million tokens: Claude Opus 5.5 $4 / $20 and Sonnet 5.5
# $2 / $10; Gemma 4 31B $0.10 / $0.34 and 26B-A4B $0.049 / $0.1764 (OpenRouter, accessed
# 2026-11-29). Written to the paper repo's `figures/results/running_example_cost.pdf` (the
# clone beside this repo, or `PAPER_DIR`) and to `notebooks/figures/`, with a PNG to check.
# It is drawn just wide enough for its two legends side by side.

# %%
import re

import matplotlib.pyplot as plt
from matplotlib.image import BboxImage
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator
from matplotlib.transforms import Bbox, TransformedBbox

EXAMPLE, EXAMPLE_TASK = RUNS / "running-example-2", "promise-pay"
ASSETS, FIGURES = ROOT / "notebooks" / "assets", ROOT / "notebooks" / "figures"
PER_MILLION = 1e6
PRICES = {
    "claude-opus-5-5": (4, 20),
    "claude-sonnet-5-5": (2, 10),
    "hosted_vllm/google/gemma-4-31B-it": (0.10, 0.34),
    "hosted_vllm/google/gemma-4-26B-A4B-it": (0.049, 0.1764),
}
OURS_COLOR, CLAUDE_COLOR = (
    "#7ea6ce",
    "#8bbf9f",
)  # Claude Code not orange: R3Trace's brand
EFFORTS = ("low", "medium", "high")
EFFORT_LABELS = {"medium": "medium\n(default)"}
CLAUDE_MODELS = {
    "Sonnet 5.5": ("claude-sonnet-5-5", "s"),
    "Opus 5.5": ("claude-opus-5-5", "^"),
}
GEMMA = "hosted_vllm_google_gemma-4-"
R3TRACE_MODELS = {
    "Gemma-4-26B-A4B": (f"{GEMMA}26B-A4B-it-bb354bce", "o"),
    "Gemma-4-31B": (f"{GEMMA}31B-it-e79e9f51", "X"),
}
ROUNDS = {"1 round": "_rounds-1", "2 rounds\n(default)": ""}  # label, folder suffix
CLAUDE_MS, OURS_MS = 7.5, 9.5  # ours bigger, so it reads as our method
LINE_KW = {"linewidth": 1.8, "markeredgecolor": "black", "markeredgewidth": 0.4}
BAND_ALPHA = 0.25
LABEL_SIZE, AXIS_LABEL_SIZE, TICK_SIZE, LEGEND_SIZE = 9, 12, 10.5, 10
COST_TICK_SIZE = 11.5  # the x axis's dollars, a little bigger
LABEL_INK, LABEL_GAP = "#333333", 2.5  # gap in points
COST_TICKS = (0.25, 0.5, 1, 2, 4)
XLIM, YLIM = (0.20, 4.7), (0.1, 1.26)
FIGSIZE = (5.73, 2.15)  # as wide as the two legends side by side
POINTS_PER_INCH = 72
MAX_LINE_KW = {"color": "#b4b4b4", "ls": "--", "lw": 0.9, "zorder": 1}  # the best score
ICON_SCALE, OURS_ICON_SCALE = 1.35, 1.9  # icon heights, in legend handle heights
# "Claude Code" is wider than "Sonnet 5.5", which would push "Opus 5.5" far right; a
# negative spacing closes the gap. In font sizes.
COLUMN_SPACING = {"R3Trace (ours)": 0.6, "Claude Code": -0.35}
LEGEND_GAP = 0.08  # inches between the legend boxes, besides their own padding
LEGEND_SHIFT = 0.2  # inches right
# Where each point's label goes, by (series, label); the rest go above their marker.
SIDES = {
    ("Sonnet 5.5", "low"): "below",
    ("Sonnet 5.5", "medium\n(default)"): "below right",
    ("Opus 5.5", "low"): "below",
    ("Opus 5.5", "medium\n(default)"): "below right",
    ("Gemma-4-26B-A4B", "2 rounds\n(default)"): "left",
}
BELOW_RIGHT_NUDGE = 22  # points back toward the marker
LIFT = {("Gemma-4-26B-A4B", "2 rounds\n(default)"): 2}  # points
# Final nudges by eye, (right, up) in points.
NUDGE = {
    ("Sonnet 5.5", "low"): (-3, -1),
    ("Sonnet 5.5", "medium\n(default)"): (4, 0),
    ("Gemma-4-31B", "2 rounds\n(default)"): (-9, 0),
    ("Sonnet 5.5", "high"): (7, 0),
}
# Labels set on one line, to keep the plot short.
ONE_LINE = {("Gemma-4-31B", "2 rounds\n(default)")}


def example_runs(method, setting):
    """A setting's run folders: its folder, and its seeds' or repeats'."""
    pattern = re.escape(setting) + r"(_(seed|repeat)-\d+)?"
    folders = (EXAMPLE / method).iterdir()
    return sorted(p for p in folders if re.fullmatch(pattern, p.name))


def run_cost(answer):
    """A run's cost in USD, every input token at the full input price."""
    cost = 0.0
    for model, usage in answer["usage"].items():
        if "model_usage" not in usage:
            tokens = usage["tokens"]
            prices = PRICES[model]
            cost += tokens["prompt"] * prices[0] + tokens["completion"] * prices[1]
            continue
        for name, used in usage["model_usage"].items():
            read = (
                used["inputTokens"]
                + used["cacheReadInputTokens"]
                + used["cacheCreationInputTokens"]
            )
            cost += read * PRICES[name][0] + used["outputTokens"] * PRICES[name][1]
    return cost / PER_MILLION


def setting_point(method, setting):
    """A setting's mean cost and score over its runs, and the score's standard error."""
    costs, scores = [], []
    for run in example_runs(method, setting):
        task = run / EXAMPLE_TASK
        costs.append(run_cost(json.loads((task / "answer.json").read_text())))
        scores.append(json.loads((task / "verdict.json").read_text())["score"])
    se = statistics.stdev(scores) / math.sqrt(len(scores))
    return {
        "n": len(scores),
        "cost": statistics.mean(costs),
        "score": statistics.mean(scores),
        "se": se,
    }


def band(ax, points, color):
    """A line's ±1 standard error, shaded, clipped to 0-1."""
    ax.fill_between(
        [p["cost"] for p in points],
        [max(p["score"] - p["se"], 0) for p in points],
        [min(p["score"] + p["se"], 1) for p in points],
        color=color,
        alpha=BAND_ALPHA,
        linewidth=0,
        zorder=1,
    )


def point_label(ax, series, text, p, markersize):
    """The point's label beside its marker where SIDES says, else just above whichever is
    taller, its band or its marker."""
    radius = markersize / 2
    side = SIDES.get((series, text), "above")
    lift = LIFT.get((series, text), 0)
    if side == "left":
        xytext, ha, va = (-(radius + LABEL_GAP), lift), "right", "center"
    elif side == "below":
        xytext, ha, va = (0, -(radius + LABEL_GAP)), "center", "top"
    elif side == "below right":
        offset = (radius - BELOW_RIGHT_NUDGE, -(radius + LABEL_GAP))
        xytext, ha, va = offset, "left", "top"
    else:
        height = ax.get_window_extent().height / ax.figure.dpi * POINTS_PER_INCH
        above = max(p["se"] * height / (YLIM[1] - YLIM[0]), radius)
        xytext, ha, va = (0, above + LABEL_GAP + lift), "center", "bottom"
    nudge_x, nudge_y = NUDGE.get((series, text), (0, 0))
    ax.annotate(
        text.replace("\n", " ") if (series, text) in ONE_LINE else text,
        (p["cost"], p["score"]),
        xytext=(xytext[0] + nudge_x, xytext[1] + nudge_y),
        textcoords="offset points",
        ha=ha,
        va=va,
        fontsize=LABEL_SIZE,
        color=LABEL_INK,
        linespacing=1.0,
        zorder=5,
    )


class IconHandler(HandlerBase):
    """Draws a legend entry's symbol as an image, keeping its aspect ratio."""

    def __init__(self, image, scale):
        super().__init__()
        self.image, self.scale = image, scale

    def create_artists(
        self, legend, handle, xdescent, ydescent, width, height, _, trans
    ):
        tall = self.scale * height
        wide = tall * self.image.shape[1] / self.image.shape[0]
        left = -xdescent + (width - wide) / 2
        bottom = -ydescent + (height - tall) / 2
        box = TransformedBbox(Bbox.from_bounds(left, bottom, wide, tall), trans)
        image = BboxImage(box, interpolation="antialiased")
        image.set_data(self.image)
        return [image]


def icon_handle(path, scale):
    """A legend handle drawn as the image at `path`, and its `handler_map` entry."""
    handle = Line2D([], [], linestyle="None")
    return handle, {handle: IconHandler(plt.imread(path), scale)}


def legend_group(fig, header, header_text, handles, names, handler_map, anchor, **kw):
    """A framed legend box, two columns: the header (an icon and the system's name) on
    top, its two lines side by side below. Legends fill column by column, hence the
    order: header, first line, blank, second line."""
    blank = Line2D([], [], linestyle="None")
    return fig.legend(
        [header, handles[0], blank, handles[1]],
        [header_text, names[0], "", names[1]],
        handler_map=handler_map,
        bbox_to_anchor=anchor,
        ncol=2,
        fontsize=LEGEND_SIZE,
        frameon=True,
        handletextpad=0.35,
        columnspacing=COLUMN_SPACING[header_text],
        handlelength=1.5,
        labelspacing=0.6,
        **kw,
    )


claude = {
    model: {
        EFFORT_LABELS.get(e, e): setting_point("claude-code", f"{folder}_effort-{e}")
        for e in EFFORTS
    }
    for model, (folder, _) in CLAUDE_MODELS.items()
}
ours = {
    model: {
        r: setting_point("r3trace", folder + suffix) for r, suffix in ROUNDS.items()
    }
    for model, (folder, _) in R3TRACE_MODELS.items()
}
for series in (claude, ours):
    for model, points in series.items():
        for setting, p in points.items():
            print(
                f"{model:16} {setting.replace(chr(10), ' '):18} n={p['n']:2}  "
                f"score {p['score']:.2f} ±{p['se']:.2f}  ${p['cost']:.2f}"
            )

plt.rcParams["font.family"] = "DejaVu Sans"  # a machine's matplotlibrc can swap it
fig, ax = plt.subplots(figsize=FIGSIZE)
lines = {}
for series, colors, sizes in (
    (claude, CLAUDE_COLOR, CLAUDE_MS),
    (ours, OURS_COLOR, OURS_MS),
):
    markers = {**CLAUDE_MODELS, **R3TRACE_MODELS}
    for model, points in series.items():
        values = list(points.values())
        band(ax, values, colors)
        lines[model] = ax.plot(
            [p["cost"] for p in values],
            [p["score"] for p in values],
            color=colors,
            marker=markers[model][1],
            markersize=sizes,
            zorder=3,
            **LINE_KW,
        )[0]
ax.set_xscale("log")
ax.set_xlim(*XLIM)
ax.set_xticks(COST_TICKS)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_ylim(*YLIM)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("Average Cost per Run ($)", fontsize=AXIS_LABEL_SIZE)
ax.set_ylabel("Score", fontsize=AXIS_LABEL_SIZE)
ax.tick_params(axis="y", labelsize=TICK_SIZE)
ax.tick_params(axis="x", labelsize=COST_TICK_SIZE)
ax.grid(True, ls=":", alpha=0.4, zorder=0)
ax.axhline(1.0, **MAX_LINE_KW)
fig.tight_layout()
for series, size in ((claude, CLAUDE_MS), (ours, OURS_MS)):
    for model, points in series.items():
        for setting, p in points.items():
            point_label(ax, model, setting, p, size)

right = ax.get_position().x1
claude_icon, claude_map = icon_handle(ASSETS / "claude-code.png", ICON_SCALE)
claude_box = legend_group(
    fig,
    claude_icon,
    "Claude Code",
    [lines[m] for m in CLAUDE_MODELS],
    list(CLAUDE_MODELS),
    claude_map,
    (right + LEGEND_SHIFT / FIGSIZE[0], 0.97),
    loc="lower right",
    framealpha=0.9,
    borderpad=0.4,
)
renderer = fig.canvas.get_renderer()
claude_left = (
    claude_box.get_window_extent(renderer).transformed(fig.transFigure.inverted()).x0
)
ours_icon, ours_map = icon_handle(ASSETS / "r3trace.png", OURS_ICON_SCALE)
legend_group(
    fig,
    ours_icon,
    "R3Trace (ours)",
    [lines[m] for m in R3TRACE_MODELS],
    list(R3TRACE_MODELS),
    ours_map,
    (claude_left - LEGEND_GAP / FIGSIZE[0], 0.97),
    loc="lower right",
    framealpha=0.95,
    borderpad=0.5,
    edgecolor=OURS_COLOR,
)
FIGURES.mkdir(exist_ok=True)
fig.savefig(FIGURES / "running_example_cost.pdf", bbox_inches="tight")
fig.savefig(FIGURES / "running_example_cost.png", dpi=300, bbox_inches="tight")
if (PAPER / "figures").is_dir():
    (PAPER / "figures" / "results").mkdir(exist_ok=True)
    fig.savefig(
        PAPER / "figures" / "results" / "running_example_cost.pdf", bbox_inches="tight"
    )
    print(f"Written to {PAPER / 'figures' / 'results' / 'running_example_cost.pdf'}")
plt.show()

# %% [markdown]
# ## The running example: the judge against two co-authors
#
# Two co-authors graded 30 of the running example's answers by hand, on their own: three
# drawn at random from each of the figure's ten settings, each on the judge's two criteria
# (`promise_correct`, `funding_found`), yes or no. Their sheets are
# `human-grading/grading-haemin.xlsx` and `grading-hoda.xlsx` in the benchmark's folder,
# and `key.csv` there gives each answer's run; the judge's grades are each run's
# `verdict.json`, checked against the key's. Over both criteria together, 60 yes/no
# verdicts for each grader: the share of verdicts each pair agrees on, and Cohen's κ.

# %%
import csv

import openpyxl

GRADING = (
    ROOT / "src" / "demo_evals" / "benchmarks" / "running_example_2" / "human-grading"
)
GRADERS = {"Haemin": "grading-haemin.xlsx", "Hoda": "grading-hoda.xlsx"}
CRITERIA = ("promise_correct", "funding_found")
GRADE = {"yes": 1, "no": 0}


def sheet_grades(path, ids):
    """Each answer's grades in a grader's sheet, by its id: 0 or 1 for each criterion."""
    rows = openpyxl.load_workbook(path, read_only=True).active.iter_rows(
        values_only=True
    )
    found = {
        row[0]: [GRADE[str(grade).strip().lower()] for grade in row[2:4]]
        for row in rows
        if row[0] in ids
    }
    if missing := ids - found.keys():
        raise ValueError(f"{path.name} has no grades for {sorted(missing)}")
    return found


def judge_grades(answer):
    """The judge's grades of an answer of ``key.csv``: its run's verdict, 0 or 1 for each
    criterion; raises if the key gives others."""
    folder = EXAMPLE / answer["method"] / answer["run_folder"] / EXAMPLE_TASK
    metrics = json.loads((folder / "verdict.json").read_text())["metrics"]
    grades = [metrics[criterion] for criterion in CRITERIA]
    if grades != [int(answer[f"judge_{criterion}"]) for criterion in CRITERIA]:
        raise ValueError(
            f"{answer['id']}: key.csv's judge grades are not its verdict's"
        )
    return grades


def cohen_kappa(a, b):
    """Cohen's κ of two equally long lists of 0s and 1s."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    p, q = sum(a) / n, sum(b) / n
    chance = p * q + (1 - p) * (1 - q)
    return (observed - chance) / (1 - chance)


with (GRADING / "key.csv").open(newline="") as file:
    answers = list(csv.DictReader(file))
ids = [answer["id"] for answer in answers]
verdicts = {"Judge": [grade for answer in answers for grade in judge_grades(answer)]}
for grader, sheet in GRADERS.items():
    grades = sheet_grades(GRADING / sheet, set(ids))
    verdicts[grader] = [grade for answer_id in ids for grade in grades[answer_id]]
print(f"{len(ids)} answers, {len(verdicts['Judge'])} verdicts from each grader")
for a, b in itertools.combinations(verdicts, 2):
    agree = sum(x == y for x, y in zip(verdicts[a], verdicts[b]))
    n = len(verdicts[a])
    print(
        f"{a} and {b}: {agree}/{n} = {100 * agree / n:.1f}%, "
        f"Cohen's κ {cohen_kappa(verdicts[a], verdicts[b]):.2f}"
    )
