from typing import TYPE_CHECKING

from pydantic import BaseModel

from demo_evals import config

if TYPE_CHECKING:
    from r3trace.runs import StageRun


def model() -> str:
    """The judge's model, as ``evals.toml`` names it."""
    return config.load()["judge"]["model"]


def ask[Reply: BaseModel](
    system: str | None,
    user: str,
    schema: type[Reply],
    *,
    model: str,
    run: "StageRun | None" = None,
) -> Reply:
    """``model``'s reply to ``user``, sent after ``system`` as the system message, or
    alone when ``system`` is ``None``, parsed as ``schema``, its call recorded in
    ``run`` as kind ``"judge"`` if given."""
    # Imported here so that loading a benchmark's tasks does not load litellm.
    from r3trace.runtime.llm import litellm_chat_completion

    messages = [{"role": "user", "content": user}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    return litellm_chat_completion(
        messages=messages,
        model=model,
        schema=schema,
        run=run,
        kind="judge",
    )
