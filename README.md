# HR policy copilot

I built this to answer employees' HR questions from approved company policy, show the exact wording
behind each answer, and say "ask HR" when the policy does not cover it. HR staff can publish a new
version of a policy and restore an older one. The company, PeoplePrime Technologies, and its
documents are made up.

## Try it

Python 3.11, no accounts or keys:

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Open http://127.0.0.1:8080 and choose "Continue as an employee" or "Continue as HR". Ask how much
annual leave full-time employees get.

In this demo mode, search is keyword matching in memory and the answer is sentences quoted from the
best section. No language model is involved. Demo mode matches words, so it can miss a question or
pick the wrong section. Read the quoted section before relying on it. Policies you publish are lost
when the server restarts.

There is also a `Dockerfile` and a `docker-compose.yml`, meant to start the same demo with
`docker compose up --build`. I have not built the image yet, so treat both as untested.

## Using real providers

Copy `.env.example` to `.env`, set `DEMO_MODE=false`, two access keys, and your OpenAI and
Pinecone keys. Then load the sample documents once and start the server:

```bash
python ingest_sample_kb.py
python run.py
```

With Docker (again, not yet tried): `docker compose run --rm copilot python ingest_sample_kb.py`,
then `docker compose up --build`. The image starts with demo mode off and refuses to run without keys.

## How an answer is made

1. The key on the request decides the role: employee or HR.
2. Account, card, phone, email and ID-like numbers are masked.
3. Greetings and questions about your own record ("how many days do I have left?") are answered
   locally. No provider sees them.
4. Otherwise only the live versions that role may read are searched.
5. The evidence is graded. If it is weak, the question is rewritten and searched once more.
6. The draft is a list of statements, each with a quote. Before an answer is shown, code checks
   that each quote is in the policy section it names, and that the numbers, common units and links
   in each statement also appear in its quote; it does not check meaning, so a statement that
   misreads its quote without changing a number could still get through. If any statement fails,
   nothing from the draft is shown.
7. Missing or conflicting rules end with "contact HR".

Questions that only ask for public holiday dates take a separate path, off by default. When it is
on, the search is limited to one official government site for a short list of countries, and only
the country and year are sent.

The code is in `app/rag/workflow.py` (LangGraph), `app/rag/vectorstore.py` (search),
`app/services/policies.py` (versions) and `app/api/` (HTTP).

## Safety choices

| Choice | Why |
| --- | --- |
| Restricted and old versions are filtered inside the search | The model cannot repeat what it was never given |
| Company questions never go to the web | A public page is not company policy |
| The audit log has no questions or answers | People put private things in questions. It keeps the time, role, outcome, cited titles and versions, steps and duration |
| LangSmith tracing is turned off while answering | A setting left in the shell should not copy questions to another service |
| Errors sent to the browser are fixed sentences | Exception text can carry keys, questions or document content |
| Demo keys work only in demo mode, and placeholder keys never work | A forgotten default should not open the app |
| A mismatched Pinecone index stops with an explanation | Deleting and rebuilding it would destroy data |
| Policy text is delimited and marked as data for the model | An uploaded document may contain instructions. This lowers the risk but cannot remove it |

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
node --test "tests/js/*.test.mjs"
```

The tests use fakes and temporary folders and need no keys. The last command needs Node 22 and
tests the browser code. The CI workflow is set up to run all three, on Python 3.11 and Node 22,
without secrets. It has not run on GitHub yet.

## Limits

- Shared access keys are not real sign-in. Anyone with the HR key is HR, and the log cannot tell
  people apart.
- The citation check covers quotes, numbers, common units and links, not meaning. A statement can
  quote a real sentence and still misread it.
- Masking is pattern matching. It misses names and short numbers with no label.
- No live evaluation has been run yet, so I make no claim about answer quality with a real model.
  The OpenAI and Pinecone paths are tested only with fakes.
- The Docker image has not been built. It is not deployed, and there is no rate limiting, HTTPS or log retention rule.
- A published version goes live at once. Future effective dates are refused rather than scheduled.

## Credit

This started from [entbappy's tutorial project](https://github.com/entbappy/Enterprise-HR-Policy-Employee-Support-Agentic-RAG-Copilot/tree/e3b9716)
([video](https://www.youtube.com/watch?v=Ycl5aiYRcmU)), licensed under Apache 2.0. The FastAPI,
LangGraph, Pinecone and OpenAI stack and the sample documents come from there.
See [CHANGES.md](CHANGES.md) for what I changed, and why.

My delivery plan is in [PROJECT_PLAN.md](PROJECT_PLAN.md).
