import functools
import tomllib
from pathlib import Path
from typing import Any

REPO = Path(__file__).parents[2]
CONFIG_PATH = REPO / "evals.toml"
DOTENV = REPO / ".env"


@functools.cache
def load(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("rb") as file:
        return tomllib.load(file)
