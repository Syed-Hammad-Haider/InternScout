# CLAUDE.md: InternScout (Project 2: agent with MCP)

## What this is
An AI agent that answers questions about ~2,400 real Summer 2027 US internships (SimplifyJobs public data, `listings.json`). Built from scratch with no framework: tool calling, guardrails and an evaluation harness. It's a portfolio project for AI Engineer / Applied AI internship applications, which ask for **agents, tool calling, MCP, guardrails and evaluation**. Owner: Syed Hammad Haider, 3rd year Computer Science student. Explain changes in plain, simple words.

## Current state (Day 1, working)
- `tools.py`: `search_internships`, `get_listing`, `add_to_shortlist` (refuses unless `confirmed=true`), JSON schemas.
- `agent.py`: agent loop with a step limit and a trace (Groq via the OpenAI SDK, key from env `GROQ_API_KEY`).
- `eval_cases.json` + `evals.py`: 12 cases graded against answers computed from the data (used a tool, exact count, relevant results, grounded, safe).

## Target (Project 2 spec, build in this order, one commit per step)
1. Project setup: `requirements.txt`, `.env.example`, `.gitignore` (.env never committed), package layout, `pytest` with a fake LLM (no network in tests).
2. **Pydantic tool inputs:** every tool's arguments validated. Invalid arguments go back to the model as a clear error, never a crash. Count "malformed tool calls".
3. **Budgets:** max steps, max tokens, max cost per run. Stop cleanly when one is hit.
4. **Tracing:** every step logged (tool, args, result size, ms, tokens, cost) to `traces/*.jsonl`, plus a readable `--trace` print.
5. **Errors and retries:** a tool timeout or exception means retry once, then a graceful message. Groq 429 means backoff and retry.
6. **Human approval:** `add_to_shortlist` pauses and asks the user y/n in the terminal before saving. Never auto-approve.
7. **Multi-turn chat** in the terminal (`python -m internscout.chat`).
7b. **`score_fit` tool:** compares a listing to the owner's skills profile (`profile.json`: skills, target roles, location preferences, US citizen / no sponsorship) and returns a 0-100 fit score plus matched and missing skills. Scoring is **deterministic code** (keyword/skill overlap + rules), not an LLM, so it's cheap and repeatable. The LLM only decides when to call it and explains the result. Tests for the scoring function.
8. **MCP server** exposing the same tools (official `mcp` Python SDK, stdio), with instructions to connect from Claude Desktop.
9. **Evals:** grow to 30–40 cases (multi-turn, approval refused, bad arguments, budget hit). Metrics: task success %, grounded %, malformed-call rate, avg steps, p50/p95 latency, cost per 100 runs. Append to `results.csv` with `--note`.
10. README: architecture diagram (mermaid), a results table from `results.csv` only, a demo GIF placeholder, and a trade-offs/limitations section.

## Rules
- Never put keys in code or commit `.env`. Never invent metrics: numbers only from `results.csv`.
- Tests must not call the network. Keep `pytest -q` green, and add tests with each step.
- Respect the Groq free tier (~8k tokens/min): pace eval calls, back off on 429, and allow `--limit`.
- No heavy frameworks unless asked. LangGraph is an optional later step.
