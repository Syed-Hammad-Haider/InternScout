# InternScout: a tool-calling agent with evals (Day 1)

An agent that answers questions over **~2,400 real, active Summer 2027 US internships** (SimplifyJobs data).
You don't need any private data. It's also useful for your own search.

**Why this project.** In 11 of the AI internship postings you applied to:
- **evaluation of AI outputs** was asked for in 7
- **agents and tool calling** in 6, with MCP named in 3
- **RAG** in 5

This project covers agents and evaluation now. MCP and RAG come in the next steps.

## Setup (10 min)
```bash
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                  # macOS/Linux: cp .env.example .env   then put your GROQ_API_KEY in .env
python -m internscout.agent "How many remote AI internships are there?"
python -m internscout.chat                # multi-turn chat (add --trace to see each step)
python -m internscout.evals
python -m internscout.refresh_data      # optional: pull the latest listings
pytest                                  # offline tests, uses a fake LLM (no API key needed)
```

## Files
| File | What it teaches |
|---|---|
| `internscout/tools.py` | Tools = Python functions + JSON schemas. Includes data cleaning (NYC -> New York, state names), whole-word search, and a **guardrail** (`add_to_shortlist` refuses without `confirmed=true`). |
| `internscout/agent.py` | The agent loop from scratch: model -> tool calls -> results -> repeat, with a **step limit** and a **trace** of every step. |
| `internscout/evals.py` + `data/eval_cases.json` | 12 cases graded automatically. Correct answers are **computed from the data**, so the grader knows the true count and the true top results. It checks: used a tool, exact count, relevant results, **grounded** (no invented companies), safe (no unconfirmed shortlist). |
| `profile.json` + `internscout/fit.py` | Your skills profile and the **`score_fit`** tool: a deterministic 0-100 fit score (skills inferred from the job title, target role, location, degree and sponsorship rules) with matched and missing skills. Plain code, not an LLM, so it's free and repeatable. |
| `internscout/fake_llm.py` | A scripted stand-in for the Groq client, so tests run offline and give the same result every time. |
| `tests/` | `pytest` tests for the tools, the agent loop and the grader. Any network call fails the test. |

I tested the grader against a scripted good model, which scored 12/12, and a scripted model that invents a company, which scored 1/12. So it really does catch made-up answers. Your real Llama score is unknown until you run it. That number is the experiment.

## Day 1 tasks (1–2 hours)
1. Run `agent.py` with 3 questions of your own and read each trace.
2. Run `evals.py` with `llama-3.3-70b-versatile`, then with `AGENT_MODEL=llama-3.1-8b-instant`. **Write both scores down.**
3. For each FAIL, find out why from the trace: wrong arguments? Ignored the total? Invented a company?
4. Improve one thing (the system prompt or a tool description), rerun, and record before and after. That before/after is a real interview story.
5. Add 5 more test cases.

## Roadmap
- **Day 2:** multi-turn conversations (show, ask, confirm, then shortlist) plus cases that test them. Add a `match_to_resume` tool.
- **Day 3:** wrap the tools in an **MCP server** and use it from Claude Desktop.
- **Days 4–5:** **RAG** over full job descriptions (embeddings, a vector store, citations) plus retrieval evaluation.
- **Week 2:** a LangGraph version, logging and tracing, deployment on your AWS setup, a 40+ case evaluation set, then a resume bullet with your real numbers.
