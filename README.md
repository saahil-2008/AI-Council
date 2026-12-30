# AI Council

![AI Council — the Advocate makes a case, the Challenger responds, and the Judge weighs both sides](docs/council.svg)

<p align="center">
  <a href="#how-the-debate-works">Debate flow</a> ·
  <a href="#run-locally">Quick start</a> ·
  <a href="#api">API</a> ·
  <a href="#deployment-and-privacy">Deployment &amp; privacy</a>
</p>

AI Council helps founders decide which assumption to test before they spend money. Give it a startup idea, and two agents research it separately, debate the evidence, and put their arguments to a judge. The result includes a recommendation, break-even math, cited evidence, the biggest risk, and a practical next step.

**Built with** Python 3.14 · FastAPI · LangGraph · LangChain · Tavily · SQLite · HTML, CSS and JavaScript

## Try a decision

> I run a mobile bicycle repair service. A second team would cost ₹40,000 upfront and ₹18,000 per month. Each completed service brings in ₹1,800 and costs ₹1,050 to deliver. I have 52 refundable deposits for next month. Should I expand if I want to recover the setup cost in six months?

This fictional example gives you a way to check the council’s work. Each job contributes **₹750**. Over six months, the team needs to cover ₹148,000 in setup and fixed costs. That takes **198 completed jobs**, or 33 per month on average.

The deposits suggest interest in month one. Will enough customers book and pay in months two through six? That’s the question a useful verdict should address.

## How the debate works

```mermaid
flowchart TD
    Q([Startup question]) --> F[Demand and pricing research]
    Q --> A[Cost and constraint research]
    F --> P[Advocate]
    A --> P
    P -->|One supported claim| C[Challenger]
    C -->|Claim and response| J[Judge]
    J --> S[Record the ruling and update scores]
    S --> D{Which round?}
    D -->|Rounds 1–4| P
    D -->|Rounds 5–7| G{Can another round resolve a gap?}
    G -->|Yes| P
    G -->|No| V([Final assessment])
    D -->|Round 8| V
    classDef pro fill:#142d25,stroke:#a1edc0,color:#d7ffea
    classDef con fill:#37221e,stroke:#ff9077,color:#ffe0d9
    classDef judge fill:#30233a,stroke:#e8caf6,color:#f7eaff
    classDef neutral fill:#1d2028,stroke:#a6afc2,color:#f7f5f1
    class F,P pro
    class A,C con
    class J,S,V judge
    class Q,D,G neutral
```

| Role | Model | Responsibility |
| --- | --- | --- |
| Advocate | `qwen/qwen3.7-flash` | Explain one attainable benefit and what could weaken it. |
| Challenger | `qwen/qwen3.7-flash` | Challenge that specific benefit with evidence or concede it. |
| Judge | `deepseek/deepseek-v4.1-flash-1214` | Score the exchange and assess the proposal as a whole. |

**Research.** The first two searches run in parallel. Each side has its own source list and can request one follow-up search. The judge sees both lists. Source IDs such as `[F1]` and `[A1]` link the verdict to retrieved URLs. A matching ID confirms that a source was retrieved. Readers still need to check whether it supports the claim.

**Scoring.** The judge can award one point to either side or leave a round unscored. It sees previous arguments to spot repetition, with earlier winners and reasons omitted. A malformed judge reply leaves both scores unchanged. A points lead alone does not determine the business recommendation.

**Stopping.** A verdict becomes eligible after five rounds. The judge can continue through round eight. If it still provides no usable recommendation, the app reports an inconclusive result. A full run uses **15–24 model calls** and up to **four searches**, before provider retries.

## Run locally

Use Python 3.14 and [uv](https://docs.astral.sh/uv/). Run these commands from a terminal.

```sh
git clone https://github.com/saahil-2008/AI-Council.git
cd AI-Council
uv sync --locked
```

Create a file named `.env` in the project root next to [agents.py](agents.py). Replace the placeholders with your own credentials.

```dotenv
AICREDITS_API_KEY=your_aicredits_key
TAVILY_API_KEY=your_tavily_key
```

- [AICredits](https://aicredits.in/) supplies both models through one key. The key must have access to both model IDs above.
- [Tavily](https://tavily.com/) supplies web search. If the key is missing, the debate can run without web evidence. Check the research notes in the verdict.
- Keep keys on the server. Never commit `.env` or paste secrets into a debate.

Start the app from the repository root.

```sh
uv run uvicorn app.main:app --reload --port 8000
```

Open [AI Council](http://127.0.0.1:8000/) or explore the [interactive API docs](http://127.0.0.1:8000/docs). FastAPI serves both the frontend and the API. SQLite creates the local database on startup.

<details>
<summary>Using pip instead of uv on Windows</summary>

From the repository root, with Python 3.14 installed and the same environment file in place, run the following in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

</details>

## From question to history

```mermaid
sequenceDiagram
    autonumber
    participant UI as Browser
    participant API as FastAPI
    participant Graph as LangGraph
    participant DB as SQLite
    UI->>API: POST /debate with conflict
    API->>Graph: Start with empty history and zero scores
    activate Graph
    Graph->>Graph: Research and debate for 5 to 8 rounds
    Graph-->>API: Scores, rulings and verdict
    deactivate Graph
    API->>API: Validate the result
    API->>DB: Save the summary
    DB-->>API: Debate ID
    API-->>UI: Full debate with ID
    UI->>API: GET /history
    API->>DB: Read saved summaries
    DB-->>API: Newest first
    API-->>UI: Summary list
```

The browser receives the full exchange when the request finishes. Reopening a debate from History shows the question, scores, verdict and date. SQLite does **not** store the individual arguments or round rulings.

## API

| Method | Path | Result |
| --- | --- | --- |
| GET | `/` | Question screen |
| GET | `/debate` | Debate screen |
| POST | `/debate` | Run a debate and return its ID, scores, rulings and verdict |
| GET | `/history` | List saved summaries, newest first |
| DELETE | `/history/{debate_id}` | Delete one summary. Returns 204 on success or 404 if missing. |

To run a debate, send a JSON body with a nonempty `conflict` field. This request uses API credits.

```json
{
  "conflict": "Should I add a second bicycle repair team if I need 33 paid jobs per month to break even?"
}
```

## Deployment and privacy

> [!WARNING]
> **History is shared.** Anyone who can reach the API can read or delete saved summaries and run debates using the server’s credits. Restrict access before sharing a deployment. For a multi-user service, add authentication, per-user history checks and request limits.

| Environment | SQLite location | Retention |
| --- | --- | --- |
| Local | `app/council.db` | Survives restarts on the same machine |
| Vercel | `/tmp/council.db` | Temporary and specific to one function instance |

For Vercel, configure the environment variables in the target deployment environment and redeploy. Use a persistent database if history must survive restarts or be consistent across instances.

The pitch goes to the model provider. Research queries include the beginning of the pitch and may include generated follow-up terms. Use fictional or anonymized inputs for sensitive ideas.

## Code map

| File | Start here to change |
| --- | --- |
| [agents.py](agents.py) | Models, prompts, research, scoring and graph edges |
| [app/main.py](app/main.py) | Startup and frontend pages |
| [app/routes.py](app/routes.py) | Debate and history endpoints |
| [app/schemas.py](app/schemas.py) | Request and response validation |
| [app/database.py](app/database.py) | SQLite tables and summary queries |
| [frontend/index.html](frontend/index.html) | Question form, debate view and history |
