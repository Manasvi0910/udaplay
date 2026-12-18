import json
from pathlib import Path
from typing import Any


class ConversationMemory:
    """In-session conversation state: every user question and agent answer this run."""

    def __init__(self):
        self.turns: list[dict[str, str]] = []

    def add(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})

    def history_text(self, max_turns: int = 6) -> str:
        recent = self.turns[-max_turns:]
        return "\n".join(f"{t['role']}: {t['content']}" for t in recent)

    def is_empty(self) -> bool:
        return not self.turns


class LongTermMemory:
    """Stand-out extension: persists web-search answers to disk across sessions,
    so the agent 'learns' and doesn't re-search the web for a question it already
    answered in a previous run."""

    def __init__(self, path: str = "long_term_memory.json"):
        self.path = Path(path)
        self.store: dict[str, Any] = {}
        if self.path.exists():
            try:
                self.store = json.loads(self.path.read_text())
            except json.JSONDecodeError:
                self.store = {}

    def get(self, query: str) -> dict | None:
        return self.store.get(query.strip().lower())

    def set(self, query: str, record: dict) -> None:
        self.store[query.strip().lower()] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.store, indent=2))
