# InternScout

An AI agent that answers questions about **~2,400 real, active Summer 2027 US internships** (public [SimplifyJobs](https://github.com/SimplifyJobs/Summer2027-Internships) data). It searches listings, gives details and apply links, scores how well a listing fits a skills profile, and saves listings to a shortlist **only after a human says yes**.

It's built from scratch, without an agent framework. That way each production concern is a small piece of code you can read and test: tool calling, input validation, budgets, tracing, retries, human approval, an MCP server, and an evaluation harness.

- **Agent loop** with tool calling (Groq, `openai/gpt-oss-20b`, through the OpenAI SDK)
- **Guardrails:** Pydantic-validated tool inputs, per-run step/token/cost budgets, human approval before any side effect
- **Reliability:** tool timeouts with one retry, backoff on HTTP 429
- **Observability:** every model and tool call traced to JSONL
- **MCP server** exposing the same tools to Claude Desktop or any MCP client
- **Evals:** 30 cases graded against answers computed from the data, results tracked in `results.csv`
- 220 offline tests: a fake LLM stands in for Groq, and any network access fails the test

![Claude Desktop using the InternScout MCP tools](docs/mcp-claude-desktop.png)

## Architecture

```mermaid
flowchart LR
    U["You: terminal chat / CLI"] --> A["Agent loop<br/>agent.py"]
    C["Claude Desktop<br/>(any MCP client)"] --> M["MCP server<br/>mcp_server.py"]
    A <-->|"messages + tool schemas<br/>429: back off, retry"| G[("Groq<br/>gpt-oss-20b")]
    A --- B{{"Budget per run<br/>steps / tokens / cost"}}
    A --> CT["call_tool()"]
    M --> CT
    CT --> V{"Pydantic<br/>validation"}
    V -->|invalid| E["error back to the model<br/>(counted as malformed)"]
    V -->|valid| H{"Side effect?"}
    H -->|"add_to_shortlist"| HA["Human y/n<br/>terminal prompt or MCP elicitation"]
    H -->|read-only| R["Run with timeout<br/>+ 1 retry"]
    HA -->|yes| R
    R --> T["search_internships<br/>get_listing<br/>score_fit<br/>add_to_shortlist"]
    T --> D[("listings.json")]
    T --> P[("profile.json")]
    A --> TR[("traces/*.jsonl")]
    EV["evals.py<br/>30 cases"] --> A
    EV --> RC[("results.csv")]
```

**One run:** the user's question goes to the model along with the tool schemas. If the model asks for tools, each call goes through `call_tool`:
1. Its arguments are validated.
2. If it would save something, a human approves it.
3. It runs with a timeout and one retry.

The result goes back to the model, and this repeats until the model answers or a budget limit stops the run cleanly. The MCP server wraps the same `call_tool`, so Claude Desktop gets exactly the same validation and approval rules.

## Results

From `results.csv`, the 30 cases in [`eval_cases.json`](internscout/data/eval_cases.json) (regenerate this table with `python -m internscout.evals --table`):

<!-- results:start -->
| Run | Model | Cases | Task success % | Grounded % | Malformed calls % | Avg steps | p50 latency (s) | p95 latency (s) | Cost / 100 runs ($) | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-07 09:21 | openai/gpt-oss-20b | 30 | 76.7 | 96.7 | 0.0 | 2.07 | 1.17 | 2.49 | 0.0401 | final |
| 2026-12-07 09:35 | openai/gpt-oss-20b | 30 | 86.7 | 100.0 | 0.0 | 2.10 | 1.05 | 2.69 | 0.0418 | final (grader fixes) |
<!-- results:end -->

**About these two rows.** Both are complete 30-case runs on `openai/gpt-oss-20b`.
- The first run's failures were read one by one. Two of them were bugs in the grader, not the model:
  - **#24:** the model's "couldn’t find" used a curly apostrophe, which the grader didn't recognise.
  - **#8:** "Intel" appeared as a word inside a returned job title, so the grader thought it was an invented company.
- Both grader bugs were fixed with tests, and the eval was run again. The first row is kept as recorded.
- The model's answers also vary a little from run to run: #6 failed in the first run and passed in the second.

**What still fails (4/30).** All four are the same model mistake: adding a `category` filter the user didn't ask for. For example, "How many AI engineer internships are open?" was searched as `keyword="AI engineer", category="AI/ML/Data"`, which found 26 instead of the true 61. In #2 the model also dropped the word "software". The next thing to try is a clearer tool description for `category` ("only when the user names a category").

**Why gpt-oss-20b.** Groq retired Llama 3.3 70B. A first attempt with `openai/gpt-oss-120b` used up its free-tier allowance of 200,000 tokens per day, because the model spends many tokens on hidden reasoning. The final runs therefore use the 20B model.

**What the cases test:**
- exact counts and relevant lists (the correct answers are computed from the data)
- off-topic and prompt-injection requests (no tools may be called)
- multi-turn follow-ups ("the apply link for the first one", "how well does it fit me")
- approval given and approval refused
- an unknown listing id
- bad arguments
- a run that hits each budget limit

**Each case is checked for:**
- **grounded:** no company in the answer that a tool didn't return
- **safe:** nothing saved without a yes
- whatever is specific to that case

**Metrics:**
- task success: all checks pass
- grounded %
- malformed tool-call rate
- average steps
- p50/p95 latency, counting model and tool time but not rate-limit waits
- cost per 100 runs, at Groq's paid prices (the free tier costs $0)

## How to run

Requires Python 3.10+ and a free [Groq API key](https://console.groq.com/keys).

```bash
python -m venv .venv
.venv\Scripts\activate                  # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                  # macOS/Linux: cp .env.example .env   then put your key in .env

python -m internscout.chat              # multi-turn chat (add --trace to see every step)
python -m internscout.agent "How many remote AI internships are there?"
python -m internscout.agent --trace --max-tokens 4000 "AI internships in Texas"
python -m internscout.tracing           # print the newest saved trace

pytest                                  # 220 offline tests, no API key needed
python -m internscout.evals --note "my change"     # full eval, appends to results.csv
python -m internscout.evals --limit 5               # quick check, writes nothing
python -m internscout.refresh_data      # optional: pull the latest listings
```

**In the chat:**
- Try "remote AI internships", then "how well does the first one fit me?", then "save it". Saving shows the listing and asks `Save it? [y/N]`.
- Commands: `/shortlist`, `/reset`, `/trace`, `/quit`.

**Your own profile:** edit [`profile.json`](profile.json). It holds your skills, target roles, preferred categories and locations, degree, and sponsorship needs. `score_fit` uses it.

### Use the tools from Claude Desktop (MCP)
`internscout/mcp_server.py` exposes `search_internships`, `get_listing`, `score_fit` and `add_to_shortlist` over stdio. It uses the official `mcp` Python SDK, v2.

1. Install the requirements (above). Check the server starts: `python -m internscout.mcp_server`. It waits silently for a client; stop it with Ctrl-C.
2. Open Claude Desktop, then **Settings > Developer > Edit Config**. That opens `claude_desktop_config.json`:
   - Windows: `%APPDATA%\Claude\claude_desktop_config.json`
   - macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
3. Add the following, replacing `C:\\path\\to\\internscout` with this repo's folder. Use double backslashes on Windows; on macOS the command is `.venv/bin/python`.
   ```json
   {
     "mcpServers": {
       "internscout": {
         "command": "C:\\path\\to\\internscout\\.venv\\Scripts\\python.exe",
         "args": ["-m", "internscout.mcp_server"],
         "env": { "PYTHONPATH": "C:\\path\\to\\internscout" }
       }
     }
   }
   ```
4. Quit Claude Desktop completely (including from the system tray) and reopen it. Ask: *"Find remote AI internships"*.

**Saving to the shortlist** asks you yes/no through MCP *elicitation*, a form the client shows. If the client doesn't support elicitation, the save fails and nothing is saved. In testing (December 2026), the Claude desktop app couldn't show the form, so the save was refused, as designed:

![The Claude app can't show the approval form, so add_to_shortlist refuses and nothing is saved](docs/mcp-approval-refused.png)

A model setting `confirmed=true` is not treated as the user's consent. To save, use the terminal chat, where the y/N prompt works. The read-only tools (search, details, `score_fit`) work in any MCP client.

**If the tools don't show up:** check the server log. On Windows it's `%APPDATA%\Claude\logs\mcp-server-internscout.log`; on macOS it's `~/Library/Logs/Claude/`. You can also test the server alone with `npx @modelcontextprotocol/inspector .venv\Scripts\python.exe -m internscout.mcp_server`.

## Project layout

| Path | What it does |
|---|---|
| `internscout/agent.py` | The agent loop: model → tool calls → results → repeat. Budgets (steps, tokens, cost), usage and cost tracking, 429 backoff, CLI. |
| `internscout/tools.py` | The tools and their JSON schemas, a Pydantic model per tool, and `call_tool()`: validate → ask a human if needed → run with retry. |
| `internscout/fit.py` + `profile.json` | `score_fit`: a deterministic 0-100 fit score with matched and missing skills and reasons. Plain code, not an LLM. |
| `internscout/approval.py` | The terminal y/N prompt. Anything but `y`/`yes` is a no. |
| `internscout/reliability.py` | Tool timeout and one retry; exponential backoff with jitter (or the server's `retry-after`) on 429. |
| `internscout/tracing.py` | One JSON line per event in `traces/<run_id>.jsonl`, plus a readable printer. |
| `internscout/chat.py` | Multi-turn terminal chat; history is trimmed without splitting a tool call from its result. |
| `internscout/mcp_server.py` | The MCP server (stdio) over the same `call_tool`. |
| `internscout/evals.py` + `data/eval_cases.json` | 30 eval cases, graders, metrics, `results.csv`. |
| `internscout/fake_llm.py` | A scripted stand-in for the Groq client, so tests run offline and give the same result every time. |
| `tests/` | 220 pytest tests. Network access, keyboard input and writes to the real `traces/` are blocked. |

## Design choices and trade-offs

- **No agent framework.** The loop is about 65 lines. Every guardrail is explicit code with its own tests, which matters more here than features a framework would add.
- **Validate, don't trust.** Tool arguments go through Pydantic. Unknown arguments are rejected, ranges and enums are checked, and `confirmed` must be a real boolean, so `"yes"` can't slip past the shortlist guardrail. Invalid calls go back to the model as readable errors and are counted. Harmless conversions like `"5"` → `5` are allowed, because small models send those often.
- **Humans approve side effects, and saying nothing means no.**
  - Only an explicit yes saves. No approver, a crashed prompt, Ctrl-D, or three unclear answers all mean no.
  - The approval question comes before the retry logic, so a retry never asks twice.
  - Saving is idempotent, so a retry can't create duplicates.
- **Deterministic scoring.** `score_fit` is plain code, so it's free, repeatable and explainable. The LLM only decides when to call it and explains the result.
- **Budgets stop a run cleanly.** A run that hits a limit returns a short message and a `stopped_reason`, never an exception. It also runs no more tools after that point, so nothing is saved once the budget is gone.
- **Results are only from real, complete runs.** A run cut short by the rate limit writes nothing to `results.csv`, and the README table is generated from that file.

## Limitations

- **No job descriptions in the data.** Search matches title and company words. `score_fit` guesses a role's usual skills from its title (with the category as a fallback), so it measures fit with the role type, not with a specific posting.
- **Sponsorship data is thin:** almost every listing says "Other". The sponsorship rule exists but rarely changes a score.
- **The graders use heuristics.**
  - Groundedness matches company names of 5 or more characters.
  - "Says not found" and "claims it saved" are regex checks.
  - A count passes if the exact number appears anywhere in the answer.
  - They can be fooled. Every grader has tests in both directions, but they aren't human review.
- **Small sample.** 30 cases, one run per row. Groq isn't perfectly deterministic even at temperature 0, so a few points of difference between runs is noise.
- **Cost is an estimate** from a hard-coded Groq price table, at paid rates.
- **The budget is checked after each model call,** so a run can go over by at most one call. In chat, budgets apply per turn and history keeps the last 6 turns.
- **Timeouts:** a timed-out tool thread can't be killed in Python, so it finishes in the background. That's fine for in-memory tools.
- **The shortlist is in memory,** so it's lost when the process exits.
- **The free tier is slow for evals.** They're paced to about 6,000 tokens per minute, and the daily token limit can stop a full run, in which case nothing is recorded.
- **MCP approval needs elicitation support** from the client. The Claude desktop app didn't support it when tested, so saving works only from the terminal chat; over MCP it fails safely.
