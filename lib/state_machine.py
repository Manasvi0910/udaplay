from enum import Enum
from typing import Callable


class AgentState(str, Enum):
    RETRIEVE = "RETRIEVE"
    EVALUATE = "EVALUATE"
    WEB_SEARCH = "WEB_SEARCH"
    ANSWER = "ANSWER"
    DONE = "DONE"


class StateMachine:
    """Minimal state machine: register one handler per state with @sm.on(state).
    Each handler receives the shared context dict and returns the next state.
    run() drives state -> handler(context) -> next_state until DONE."""

    def __init__(self, start: AgentState):
        self.start = start
        self.handlers: dict[AgentState, Callable[[dict], AgentState]] = {}

    def on(self, state: AgentState):
        def decorator(fn: Callable[[dict], AgentState]):
            self.handlers[state] = fn
            return fn

        return decorator

    def run(self, context: dict) -> dict:
        state = self.start
        while state != AgentState.DONE:
            handler = self.handlers.get(state)
            if handler is None:
                raise ValueError(f"No handler registered for state {state}")
            state = handler(context)
        return context
