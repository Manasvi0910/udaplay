# udaplay

AI research agent for video games (Udacity "Building Agentic AI Systems" capstone).
RAG over a local 15-game dataset, falls back to Tavily web search when retrieval is
weak, keeps conversation state across queries in a session.

## Commands
- Setup: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt jupyter nbconvert ipykernel`
- Run notebook 1 (build vector DB): `jupyter nbconvert --to notebook --execute --inplace Udaplay_01_starter_project.ipynb`
- Run notebook 2 (agent): `jupyter nbconvert --to notebook --execute --inplace Udaplay_02_starter_project.ipynb`
- No lint/type-check/test suite configured — this is a notebook-based course project.

## Architecture
- `games/00N.json` — 15 hand-curated real games (fields: `name`, `platform`, `genre`, `publisher`, `developer`, `year_of_release`, `description`).
- `lib/vector_db.py` — `VectorStoreManager` wraps a persistent ChromaDB client (`chromadb/` dir, collection `udaplay`) with the OpenAI embedding function.
- `lib/documents.py`, `lib/loaders.py` — `GameDocument` pydantic model + games/ JSON loader.
- `lib/llm.py` — thin OpenAI chat-completion wrapper against the Vocareum-compatible base URL.
- `lib/messages.py` — `TraceStep`/`AgentResponse` pydantic models for the agent's structured output and trace.
- `lib/tooling.py` — `@tool` decorator producing OpenAI function-calling schemas, used by all three tools.
- `lib/evaluation.py` — `evaluate_retrieval` tool (LLM-judge confidence scoring). `retrieve_game` and `game_web_search` are defined in `lib/agents.py`.
- `lib/state_machine.py` — explicit state machine (`RETRIEVE → EVALUATE → (WEB_SEARCH) → ANSWER`) driving the agent loop. On `medium` confidence, `EVALUATE` routes to `WEB_SEARCH` but keeps citing the local hits too (`source="internal+web"`); `low`/insufficient drops them and answers from the web alone.
- `lib/memory.py` — `ConversationMemory` (in-session) and optional `LongTermMemory` (JSON-file, stand-out extension) that caches web-search answers.
- `lib/agents.py` — `UdaPlayAgent`, ties the state machine, tools, and memory together; `agent.run(query)` is the entry point used by notebook 2.
- `Udaplay_01_starter_project.ipynb` — Part 1: load games/, embed, populate ChromaDB, demo semantic search.
- `Udaplay_02_starter_project.ipynb` — Part 2: run the agent on example queries, print the retrieve→evaluate→fallback→answer trace.

## Traps
- Part 2 depends on the `chromadb/` directory built by Part 1 (same path `"chromadb"`, same collection name `"udaplay"`). Don't delete it; re-run Part 1 if you do.
- ChromaDB's `OpenAIEmbeddingFunction` reads `OPENAI_API_KEY`/`OPENAI_BASE_URL` via `api_key_env_var`/`api_base` — it does NOT auto-read `CHROMA_OPENAI_API_KEY` the way some docs suggest; keep both notebooks building the embedding function the same way or collection lookups silently return nothing.
- `.env` holds real API keys (OpenAI via Vocareum + Tavily) — gitignored, never commit it. Clear its values before Udacity submission (separate from the GitHub push).
- "Failed to send telemetry event" from chromadb on import is harmless noise.

## Review non-issues
- `chromadb/` binary index files are gitignored by design — don't flag as "missing data".
- Hardcoded 15-game dataset is intentional (project spec requires exactly this local dataset); not a TODO.
