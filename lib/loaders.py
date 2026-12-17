import json
from pathlib import Path

from .documents import GameDocument


def load_games(games_dir: str = "games") -> list[GameDocument]:
    """Load every games/*.json file into a GameDocument."""
    games = []
    for path in sorted(Path(games_dir).glob("*.json")):
        data = json.loads(path.read_text())
        games.append(GameDocument(id=path.stem, **data))
    return games
