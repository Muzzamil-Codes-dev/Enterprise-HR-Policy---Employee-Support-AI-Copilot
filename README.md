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
best section. No language model is involved, so it misses some questions that the policy does
answer. Policies you publish are lost when the server restarts.

With Docker, `docker compose up --build` starts the same demo on the same address.

## Using real providers

Copy `.env.example` to `.env`, set `DEMO_MODE=false`, two access keys, and your OpenAI and
Pinecone keys. Then load the sample documents once and start the server:

```bash
python ingest_sample_kb.py
python run.py
```

With Docker: `docker compose run --rm copilot python ingest_sample_kb.py`, then
`docker compose up --build`. The image starts with demo mode off and refuses to run without keys.

## How an answer is made

1. The key on the request decides the role: employee or HR.
2. Account, card, phone, email and ID-like numbers are masked.
3. Greetings and questions about your own record ("how many days do I have left?") are answered
   locally. No provider sees them.
4. Otherwise only the live versions that role may read are searched.
5. The evidence is graded. If it is weak, the question is rewritten and searched once more.
6. The draft is a list of statements, each with a quote. Code checks that the quote is in the named
   section and that the statement's numbers and links are in the quote. If any statement fails,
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
| Errors sent to the browser are fixed sentences | Exception text can carry keys, questions or document content |
| Demo keys work only in demo mode, and placeholder keys never work | A forgotten default should not open the app |
| A mismatched Pinecone index stops with an explanation | Deleting and rebuilding it would destroy data |
| Policy text is delimited and marked as data for the model | An uploaded document may contain instructions. This lowers the risk but cannot remove it |

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests use fakes and temporary folders and need no keys. CI runs the same two checks on Python
3.11 without secrets.

## Limits

- Shared access keys are not real sign-in. Anyone with the HR key is HR, and the log cannot tell
  people apart.
- The citation check covers quotes, numbers and links, not meaning. A statement can quote a real
  sentence and still misread it.
- Masking is pattern matching. It misses names and short numbers with no label.
- No live evaluation has been run yet, so I make no claim about answer quality with a real model.
  The OpenAI and Pinecone paths are tested only with fakes.
- It is not deployed, and there is no rate limiting, HTTPS or log retention rule.
- A published version goes live at once. Future effective dates are refused rather than scheduled.

## Credit

This started from [entbappy's tutorial project](https://github.com/entbappy/Enterprise-HR-Policy-Employee-Support-Agentic-RAG-Copilot/tree/e3b9716)
([video](https://www.youtube.com/watch?v=Ycl5aiYRcmU)), licensed under Apache 2.0. The FastAPI,
LangGraph, Pinecone and OpenAI stack and the sample documents come from there. What I changed:

- Added employee and HR roles; before, chat was open and one admin key guarded uploads.
- Added versioned publishing with restore, and HR-only documents.
- Replaced the automatic web search fallback, which sent the question to Tavily, with the narrow
  holiday lookup above.
- Added the citation check, masking and a demo mode that needs no keys.
- Removed the code that deleted the Pinecone index on a size mismatch.
- Stopped storing raw questions, and stopped returning exception text to the browser.
- Rebuilt the web interface, and added tests and CI.

My delivery plan is in [PROJECT_PLAN.md](PROJECT_PLAN.md).
