# Offline labs

Hands-on labs: a way to practise **without an API key and without Docker**. They are the same labs as the Practice tab
of the course on Udemy, so if your plan does not include lab workspaces, run them here.

**You do not need an API key.** Each lab ships with `demostore_lab.py`, a small standard-library-only simulator of the
`anthropic` SDK and of DemoStore's systems (Ledgerline, ServiceNow, the carrier's SFTP server, PostgreSQL, Confluence,
Mailpit, Ollama). The code you write is the code of the lesson; the replies are computed by rules, not by a model, and
`explain(response)` says why a reply came out the way it did. Set `ANTHROPIC_API_KEY` and the very same notebook calls
Claude for real; labs that use DemoStore's systems then need the course's Docker sandbox running, as in the course.

## How to run a lab

You need Python 3.11 or newer.

```bash
git clone https://github.com/termidy/FDE-Bootcamp.git
cd FDE-Bootcamp/offline-labs
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install jupyterlab pandas
cd lab_structured_output
jupyter lab                                             # or open notebook.ipynb in VS Code
```

Open **`notebook.ipynb`** and work through it top to bottom. Every cell already holds the code, with blanks marked `...`
and a comment saying what goes in each one. Each task ends with a `check(...)` call that prints PASS with an explanation,
or FAIL with a hint. `START_HERE.md` in the lab folder has the details; `solution.ipynb` is the completed notebook if you
get stuck.

The labs are on the `main` branch. If you work on a branch from a day's tag (`c1-d3-start` and so on), this folder is not
there: keep a second copy of the repository for the labs, or download it from GitHub (Code, Download ZIP).

Files a lab writes while it runs (`data/chats.json`, the sponsor report and so on) stay out of git.

## The labs

In course order. Each lab practises the code of one lecture; the last column names the course files it mirrors.

| Lab | Lecture | Course files |
| --- | --- | --- |
| `lab_first_call` | First Call: the Adapter llm.py from Scratch, One Function for Every Call | `llm.py`, `try_ask.py` |
| `lab_structured_output` | Structured Output: a Customer Message Becomes Intent JSON with a Schema | `intent.py`, `llm.py` |
| `lab_ground_truth` | Exploring the Ground Truth: 40 Conversations the Support Team Labeled | `explore.py` |
| `lab_compare_models` | Haiku vs Sonnet vs Opus on 40 Conversations: Accuracy, Cost, Latency, 3 Runs | `compare.py` |
| `lab_agent_loop` | An Agent Loop from Scratch: Two Tools and a Guardrail in Code | `tools.py`, `agent.py` |
| `lab_agent_or_call` | Agent or One Call? Measured on the Same Conversations | `agent_or_call.py` |
| `lab_erp_query` | Querying the ERP: an Order, Its Items, Shipments and Invoices | `erp_schema.py`, `erp_query.py` |
| `lab_middleware` | A Middleware API over Oracle with FastAPI: an Order Only for Its Owner | `middleware.py` |
| `lab_pull_chats` | Pulling 2,000 Old Chats from ServiceNow: Pagination, Retries, No Duplicates | `pull_chats.py` |
| `lab_carrier_feed` | Ingesting the Carrier Feed and Catching a Broken File Before It Lands | `ingest_feed.py` |
| `lab_clean_chats` | Cleaning 2,000 Chats with pandas: Masked Data, a Quality Report, an Intent List | `clean_chats.py`, `send/read_batch.py` |
| `lab_verified_session` | Verified Sessions in Code: Tools Stay Locked Until the Customer Is Checked | `verify.py`, `app.py` |
| `lab_contract_price` | A Contract Price Only for the Right Role: a Buyer Check and a Leaking Cache | `prices.py` |
| `lab_returns_prompt` | Return Eligibility in the Prompt: 30 Borderline Cases over 3 Runs | `returns_prompt.py` |
| `lab_returns_rule` | The Return Rule in Code: Tests on the Edges, and the Model Only Explains | `returns.py`, `test_returns.py` |
| `lab_missing_cent` | The Missing Cent in a Partial Refund: $10 of Tax, a Failing Test, the Fix | `refund_split.py` |
| `lab_return_request` | The Return Request: a Staging Table, an Approval Task and an Event Queue | `staging.py`, `approvals.py`, `worker.py` |
| `lab_idempotency` | Through the Middleware Without a Second Refund: a Timeout, a Retry, a Key | `middleware.py`, `submit_return.py` |
| `lab_traces` | See What the AI Did, a Trace of Every Call: Prompt, Answer, Tokens, Cost, Time | `traces.py` |
| `lab_one_door` | One Door for Every Call: the Agent Loop Through the Adapter, a Trace per Chat | `llm.py`, `agent.py` |
| `lab_score_pilot` | Scoring the Pilot over 3 Runs: Right Action, Handoffs, Confident-Wrong, Cost | `score.py` |
| `lab_missed_handoffs` | The Missed Handoffs: a Debugger on Each One, a Wider Rule, the Held-Out 20 | `intent.py` |
| `lab_simulated_customers` | Simulated Customers over 3 Runs: Profiles, Outcomes in the Database | `profiles.py`, `simulate.py` |
| `lab_hard_customers` | Difficult Customers: Green on Polite Profiles, Then Fifteen Hard Ones | `simulate.py` |
| `lab_policy_search` | Policy Answers with Sources: the Return Window Changed Yesterday | `index_policies.py`, `search.py` |
| `lab_grounded_answer` | The Answer with Its Link: Pieces In, Numbers Out, Price from the Catalog | `answer.py` |
| `lab_fresh_index` | The Return Window Changed Yesterday: a Freshness Test and a New Index | `test_index.py` |
| `lab_attachment` | A Return with an Attachment: the Invoice Must Match the Order | `attachment.py`, `check_attachment.py` |
| `lab_attachment_currency` | The Currency the Check Missed: Thirty Files Scored, a Debugger, a Two-Line Fix | `score_attachments.py` |
| `lab_production_adapter` | The Adapter for Production: Timeouts, Retries, Settings, a Way Out When Down | `llm.py` |
| `lab_no_answer` | When Claude Does Not Answer: a Clear Error, Then a Person Takes Over | `llm.py`, `app.py` |
| `lab_local_model` | The Same Conversations on a Local Model in Ollama: Accuracy, Cost, Speed | `compare_local.py` |
| `lab_pilot_metrics` | Pilot Metrics from Traces: Outcomes, Handoff Reasons, Refunds, Cost in SQL Views | `metrics.sql`, `metrics.py` |
| `lab_handoff_reasons` | Why Chats Go to a Person, and What a Resolved Chat Costs | `metrics.sql` |
| `lab_sponsor_report` | The Sponsor Report: the Same Numbers, Written from Code | `report.py` |
| `lab_launch_switch` | The Launch Switch: a Sticky 5 % Split, a Kill Switch, Both Groups Logged | `launch.py` |
| `lab_kill_switch` | The Control Group and the Kill Switch: People as Before, and Off in Seconds | `switch.py`, `app.py` |

## The simulator follows the current API

The labs use `claude-sonnet-5-5` and the other current models, as the lectures do. Like the real API, the simulator
rejects `temperature`, `top_p`, `top_k` and an assistant prefill on current models, checks a JSON schema in
`output_config.format`, and enforces the tool protocol: every `tool_use` needs its `tool_result` in the next message. A
mistake you make offline gives the same error the API would.
