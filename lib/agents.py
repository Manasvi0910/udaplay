import os

from tavily import TavilyClient

from .evaluation import evaluate_retrieval
from .llm import chat
from .memory import ConversationMemory, LongTermMemory
from .messages import AgentResponse, TraceStep
from .state_machine import AgentState, StateMachine
from .tooling import tool
from .vector_db import VectorStoreManager

ANSWER_SYSTEM_PROMPT = """You are UdaPlay, a video game research assistant.
Answer the user's question using ONLY the provided context. Be concise, factual,
and write in natural language. If the context does not fully answer the question,
say so explicitly instead of guessing."""


def _make_retrieve_game(store: VectorStoreManager):
    @tool(
        name="retrieve_game",
        description="Search the local video game vector database for entries relevant to a question.",
    )
    def retrieve_game(query: str, n_results: int = 3) -> list[dict]:
        return store.query(query, n_results=n_results)

    return retrieve_game


def _make_game_web_search():
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

    @tool(
        name="game_web_search",
        description="Search the web for current video game information not found in the local database.",
    )
    def game_web_search(query: str, max_results: int = 3) -> list[dict]:
        response = client.search(query=f"video game: {query}", max_results=max_results, search_depth="basic")
        return [
            {"title": item.get("title", ""), "url": item.get("url", ""), "content": (item.get("content") or "")[:600]}
            for item in response.get("results", [])
        ]

    return game_web_search


def _hits_to_context(hits: list[dict]) -> str:
    return "\n".join(f"- {h['document']} (distance={h['distance']:.3f})" for h in hits)


class UdaPlayAgent:
    """Stateful UdaPlay research agent: RAG over the local game DB, falling back
    to Tavily web search when local knowledge is missing or low-confidence.
    Remembers prior turns in the session via ConversationMemory."""

    def __init__(
        self,
        store: VectorStoreManager,
        model: str = "gpt-4o-mini",
        use_long_term_memory: bool = False,
        long_term_memory_path: str = "long_term_memory.json",
    ):
        self.store = store
        self.model = model
        self.memory = ConversationMemory()
        self.long_term_memory = LongTermMemory(long_term_memory_path) if use_long_term_memory else None

        self.retrieve_game = _make_retrieve_game(store)
        self.evaluate_retrieval = evaluate_retrieval
        self.game_web_search = _make_game_web_search()

        self.sm = self._build_state_machine()

    # -- conversation-aware query rewriting -------------------------------
    def _contextualize(self, query: str) -> str:
        if self.memory.is_empty():
            return query
        prompt = (
            "Conversation so far:\n" + self.memory.history_text() + "\n\n"
            f"New question: {query}\n\n"
            "Rewrite the new question as a standalone question that does not depend on "
            "the conversation history (e.g. resolve pronouns like 'it' or 'that game'). "
            "If it is already standalone, return it unchanged. Reply with only the rewritten question."
        )
        response = chat(messages=[{"role": "user", "content": prompt}], model=self.model, temperature=0)
        content = response.choices[0].message.content
        return content.strip() if content else query

    # -- state machine -----------------------------------------------------
    def _build_state_machine(self) -> StateMachine:
        sm = StateMachine(start=AgentState.RETRIEVE)

        @sm.on(AgentState.RETRIEVE)
        def _retrieve(ctx: dict) -> AgentState:
            hits = self.retrieve_game(ctx["standalone_query"])
            ctx["hits"] = hits
            ctx["trace"].append(
                TraceStep(
                    state="RETRIEVE",
                    detail=f"Queried the local 'udaplay' vector DB for: {ctx['standalone_query']!r}",
                    data={"matches": [{"name": h["metadata"]["name"], "distance": round(h["distance"], 4)} for h in hits]},
                )
            )
            return AgentState.EVALUATE

        @sm.on(AgentState.EVALUATE)
        def _evaluate(ctx: dict) -> AgentState:
            context_text = _hits_to_context(ctx["hits"])
            verdict = self.evaluate_retrieval(ctx["standalone_query"], context_text, self.model)
            ctx["verdict"] = verdict
            ctx["trace"].append(
                TraceStep(
                    state="EVALUATE",
                    detail=f"LLM-judged retrieval confidence: {verdict.get('confidence')} ({verdict.get('reason')})",
                    data=verdict,
                )
            )
            if verdict.get("sufficient") and verdict.get("confidence") == "high":
                ctx["source"] = "internal"
                return AgentState.ANSWER
            # "medium" means the local hits are relevant but likely incomplete — still
            # worth citing, so combine them with a web search instead of discarding them.
            ctx["combine_local"] = verdict.get("sufficient") and verdict.get("confidence") == "medium"
            return AgentState.WEB_SEARCH

        @sm.on(AgentState.WEB_SEARCH)
        def _web_search(ctx: dict) -> AgentState:
            cached = self.long_term_memory.get(ctx["standalone_query"]) if self.long_term_memory else None
            if cached and "web_hits" in cached:
                ctx["web_hits"] = cached["web_hits"]
                ctx["trace"].append(
                    TraceStep(
                        state="WEB_SEARCH",
                        detail="Local knowledge was insufficient; reused a cached web answer from long-term memory.",
                        data={"cached": True},
                    )
                )
            else:
                web_hits = self.game_web_search(ctx["standalone_query"])
                ctx["web_hits"] = web_hits
                ctx["trace"].append(
                    TraceStep(
                        state="WEB_SEARCH",
                        detail=f"Local knowledge was insufficient; searched the web via Tavily for: {ctx['standalone_query']!r}",
                        data={"urls": [h["url"] for h in web_hits]},
                    )
                )
                if self.long_term_memory:
                    self.long_term_memory.set(ctx["standalone_query"], {"web_hits": web_hits})
            # If evaluate_retrieval judged the local hits merely "medium" (relevant but
            # incomplete), keep citing them alongside the web results. Otherwise they were
            # judged insufficient/irrelevant, so the answer is web-only — citing them would
            # misattribute an irrelevant nearest-neighbor as a source.
            ctx["source"] = "internal+web" if ctx.get("combine_local") else "web"
            return AgentState.ANSWER

        @sm.on(AgentState.ANSWER)
        def _answer(ctx: dict) -> AgentState:
            context_parts = []
            citations = []
            if ctx["source"] in ("internal", "internal+web") and ctx.get("hits"):
                context_parts.extend(f"[Local DB] {h['document']}" for h in ctx["hits"])
                citations.append("Local UdaPlay game database (ChromaDB 'udaplay' collection)")
            if ctx.get("web_hits"):
                context_parts.extend(f"[Web: {h['url']}] {h['content']}" for h in ctx["web_hits"])
                citations.extend(h["url"] for h in ctx["web_hits"])
            context_text = "\n".join(context_parts) if context_parts else "No context was found."

            response = chat(
                messages=[
                    {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Question: {ctx['standalone_query']}\n\nContext:\n{context_text}"},
                ],
                model=self.model,
                temperature=0.2,
            )
            content = response.choices[0].message.content
            ctx["answer"] = content.strip() if content else "I wasn't able to generate an answer for this question."
            ctx["citations"] = citations
            ctx["trace"].append(
                TraceStep(state="ANSWER", detail="Composed the final answer from the available context.", data={"citations": citations})
            )
            return AgentState.DONE

        return sm

    def run(self, query: str) -> AgentResponse:
        ctx = {"query": query, "standalone_query": self._contextualize(query), "hits": [], "trace": []}
        ctx = self.sm.run(ctx)

        self.memory.add("user", query)
        self.memory.add("assistant", ctx["answer"])

        return AgentResponse(
            query=query,
            answer=ctx["answer"],
            confidence=ctx["verdict"].get("confidence", "unknown"),
            source=ctx.get("source", "internal"),
            citations=ctx.get("citations", []),
            trace=ctx["trace"],
        )
