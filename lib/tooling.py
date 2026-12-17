import inspect
from typing import Any, Callable, get_type_hints

_TYPE_MAP = {str: "string", int: "integer", float: "number", bool: "boolean"}


class Tool:
    """A callable wrapped with an OpenAI-style function-calling JSON schema."""

    def __init__(self, func: Callable, name: str, description: str):
        self.func = func
        self.name = name
        self.description = description
        self.schema = self._build_schema()

    def _build_schema(self) -> dict[str, Any]:
        sig = inspect.signature(self.func)
        hints = get_type_hints(self.func)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for pname, param in sig.parameters.items():
            ptype = hints.get(pname, str)
            properties[pname] = {"type": _TYPE_MAP.get(ptype, "string")}
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

    def __repr__(self) -> str:
        return f"<Tool {self.name}>"


def tool(name: str | None = None, description: str | None = None):
    """Decorator turning a plain function into a schema-carrying Tool."""

    def decorator(func: Callable) -> Tool:
        tool_name = name or func.__name__
        tool_desc = description or (func.__doc__ or "").strip() or tool_name
        return Tool(func, tool_name, tool_desc)

    return decorator
