import json

from openai import OpenAIError

from .llm import DEFAULT_MODEL, chat
from .tooling import tool

EVAL_SYSTEM_PROMPT = """You are a strict evaluator for a video-game question-answering system.
Given a user's question and a block of retrieved context, judge whether the context
contains enough information to answer the question confidently.

Respond ONLY with a JSON object of this exact shape, no prose, no markdown fences:
{"sufficient": true or false, "confidence": "high" or "medium" or "low", "reason": "<one short sentence>"}
"""


def _parse_verdict(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    try:
        verdict = json.loads(raw)
    except json.JSONDecodeError:
        verdict = None
    if not isinstance(verdict, dict):
        return {"sufficient": False, "confidence": "low", "reason": "Evaluator output could not be parsed."}
    verdict.setdefault("sufficient", False)
    verdict.setdefault("confidence", "low")
    verdict.setdefault("reason", "")
    return verdict


@tool(
    name="evaluate_retrieval",
    description=(
        "Judge whether retrieved context is sufficient and confident enough to answer the "
        "user's question, or whether a web search fallback is needed."
    ),
)
def evaluate_retrieval(query: str, retrieved_context: str, model: str = DEFAULT_MODEL) -> dict:
    if not retrieved_context.strip():
        return {"sufficient": False, "confidence": "low", "reason": "No documents were retrieved."}

    try:
        response = chat(
            messages=[
                {"role": "system", "content": EVAL_SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {query}\n\nRetrieved context:\n{retrieved_context}"},
            ],
            model=model,
            temperature=0,
        )
    except OpenAIError:
        # Fail safe: if the judge call itself errors (rate limit, timeout, ...), treat the
        # retrieval as insufficient so the agent falls back to web search instead of crashing.
        return {"sufficient": False, "confidence": "low", "reason": "The evaluator LLM call failed."}
    return _parse_verdict(response.choices[0].message.content)
