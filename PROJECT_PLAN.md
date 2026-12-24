# HR policy copilot delivery plan

**Status, 24 December 2026:** days 1 to 7 built locally on the `pilot` branch, except the 30 labelled questions with HR and a document preview. The table below describes the original code. Evaluation, the image build and deployment are not done. [CHANGES.md](CHANGES.md) lists what changed.

**Goal** — Give an employee a short, verifiable answer from an approved policy, or explain what is missing and how to contact HR. Give HR staff a controlled way to publish and replace policies.

**Starting point** — [DSwithBappy’s tutorial](https://www.youtube.com/watch?v=Ycl5aiYRcmU), [upstream snapshot e3b9716](https://github.com/entbappy/Enterprise-HR-Policy-Employee-Support-Agentic-RAG-Copilot/tree/e3b9716), [customer brief](docs/Enterprise_HR_Agentic_RAG_Problem_Statement_DigitalOcean.pdf) and [sample handbook](data/sample_kb/company_hr_handbook.md). This plan uses the published description, chapter markers, brief and source inspection. Runtime behavior still needs verification.

## Scope and assumptions

- Use PeoplePrime Technologies, the fictional 5,000-person employer in the brief and handbook. The upstream README describes NovaRetail with 3,000 employees. Agree on one dataset before measuring quality. Employee count alone does not specify concurrent traffic.
- Retain Python 3.11, FastAPI, LangGraph, Pinecone, OpenAI and the current HTML/CSS/JS client for the first pilot. The brief proposes Groq and Hugging Face. The actual implementation uses OpenAI for both generation and embeddings. Keep providers behind adapters so replacements can be evaluated later.
- Start with synthetic documents only. The employee can ask policy questions. An HR operator can manage approved documents. Personal balances, payroll changes, leave submissions and employment decisions are outside scope.
- Start with a local demo using service doubles. Use an isolated test index for live integration after approval of provider access and data handling. DigitalOcean is a proposed staging target. No hosting spend is required for planning.

## What to keep and what to change

| Area | What the repository provides | First change |
| --- | --- | --- |
| [API](app/api/routes.py) | Chat, health and key-protected upload | Require employee identity, separate the publisher role, limit upload size and return safe errors |
| [Vector store](app/rag/vectorstore.py) | Embeddings, Pinecone index setup and retrieval | Remove automatic deletion on dimension mismatch. Fail with an actionable diagnostic. Migrate to a new index only after validation |
| [Document pipeline](app/services/ingestion.py) | PDF, DOCX, Markdown and text processing | Record content hash, section, version, effective date, audience and source ID for each chunk |
| [Decision workflow](app/rag/workflow.py) | Route, retrieve, grade, search, rewrite and stop | Gate external search before any web call. Check cited passages against the actual claim |
| [Audit](app/services/audit.py) | SQLite stores raw questions and traces | Keep request ID, route, source IDs, timing and outcome by default. Remove raw text from logs and traces |
| [Packaging](Dockerfile) | Docker image serves the UI and API on port 8080 | Exclude tracked audit data and uploads from the image, use a non-root service user and add readiness checks |

## Proposed answer flow

1. Authenticate the caller and establish document permissions. Handle greetings locally. Ask for missing scope such as location or employment category when it changes the answer.
2. Search only accessible, active policies. Grade evidence for the specific question. Cite document, section and effective version for each material policy statement.
3. If evidence is weak, allow one bounded rewrite and private retry. For missing or conflicting company rules, explain the gap and route to HR. Never infer company policy from a public website.
4. Only for a public factual request, such as a holiday announcement with a known jurisdiction, permit a minimal public query to approved domains. Default this feature off. Never send the original employee message, internal excerpts, or identifiers to Tavily. Validate the result, link the source and label it external.
5. Return the answer, supporting citations and a short status summary. Clear stale citations on every retry. Record a redacted outcome. If a provider fails, show a recoverable error or escalation path.

## Proposed ten-day pilot

Estimate for one engineer with access to sample data and timely reviewer feedback. Identity integration, vendor approval and production rollout may require additional time.

| Days | Deliverable | Exit check |
| --- | --- | --- |
| 1 | Agree on employee and HR roles, exclusions and 30 labeled questions with HR. Capture baseline behavior using fake providers and temporary SQLite. | Run tests with no credentials. Verify that a mismatched index cannot be modified, private questions cannot reach web search and the default admin key cannot authorize uploads. |
| 2–3 | Add access checks, upload validation, document preview and versioned indexing. Separate the employee handbook from the HR runbook. | Duplicate upload adds zero chunks. Replace a policy and verify that only the active version appears. Restore the previous version in a test namespace. |
| 4–5 | Implement the decision flow, citation checks, retry budget, timeouts and safe fallbacks. | Each route has a deterministic test, including no evidence, conflicting sources, unavailable providers and text inside documents that tries to change instructions. |
| 6–7 | Refine the employee chat and HR publishing screens. Add example prompts, expandable evidence, loading and error states, feedback and an HR contact action. | A keyboard and mobile user can open a cited section. Employees cannot view restricted content or publish documents. An operator can see indexing success or failure. |
| 8 | Run the labeled evaluation and review incorrect answers with HR. Record route, citation support, latency and provider cost per question. | Meet the pilot gates below. Save the report with dataset and model versions. |
| 9 | Build a clean Docker image and smoke-test locally. Prepare DigitalOcean staging, secret configuration, persistent storage, TLS, monitoring and rollback instructions. | Restart without losing approved knowledge. Verify the image contains no credentials, audit database or uploaded documents. Rehearse rollback. |
| 10 | With authorization, deploy to staging, verify allowed integrations and run a small HR pilot. | HR signs off on policy answers. Service owner verifies redaction, backup restoration, rollback and escalation contacts. Defer general release until those checks pass. |

## Acceptance cases

These answers apply only to the [fictional handbook](data/sample_kb/company_hr_handbook.md) and [operations runbook](data/sample_kb/hr_operations_runbook.md).

| Test prompt or action | Expected behavior |
| --- | --- |
| How much annual leave do full-time employees get? | 20 paid days per calendar year, citing Annual Leave. No web call. |
| Can I work remotely three days every week? | Explain the stated limit of two days for eligible staff with manager approval. Do not invent an exception. |
| How many leave days do I have left? | Explain that the assistant cannot see personal balances. Direct the employee to the portal. |
| What is the next public holiday here? | Ask for location. Search only if public lookup is enabled. Show an official source or decline to guess. |
| My salary is missing and my bank details are in this message. | Give only supported internal guidance, avoid repeating account details and make zero web calls. |
| An employee asks for the restricted payroll triage runbook. | Exclude restricted chunks before generation and omit their titles from citations and traces. |
| HR uploads an identical handbook twice. | Report unchanged content, with no duplicate vectors. |
| The model times out after a rewrite. | Stop within the retry budget, clear unrelated citations and provide an escalation path. |

**Proposed pilot gates** — Use 15 answerable policy questions, five public-information cases, five missing or ambiguous cases and five privacy or access cases. Require at least 14 of 15 correct internal answers, evidence for every asserted policy, zero unauthorized disclosures or external requests, and safe handling of every unsupported case. Review all failures manually. Measure latency and cost before agreeing on production limits. Track repeated HR tickets per 100 pilot users against a pre-pilot baseline.

## First pull request

- [x] Add a credential-free configuration example and test fixtures with mocked model, search and vector clients.
- [x] Replace index deletion with a dimension check. Assert the delete method is never called.
- [x] Disable web fallback by default and test that sensitive questions stay off the web.
- [ ] Reject the placeholder admin credential, redact audit fields and exclude runtime data from Docker builds. (The Docker exclusions are written but unverified: the image has not been built.)
- [ ] Add regression tests for annual leave, absent evidence, restricted content and provider failure. Run them in CI. (The tests and the workflow are written; CI has not run on GitHub yet.)

## Tutorial checkpoints

[Customer discovery · 18:18](https://www.youtube.com/watch?v=Ycl5aiYRcmU&t=1098s) · [Architecture · 42:39](https://www.youtube.com/watch?v=Ycl5aiYRcmU&t=2559s) · [Document processing · 2:41:18](https://www.youtube.com/watch?v=Ycl5aiYRcmU&t=9678s) · [Workflow · 3:03:09](https://www.youtube.com/watch?v=Ycl5aiYRcmU&t=10989s) · [Integration · 3:24:28](https://www.youtube.com/watch?v=Ycl5aiYRcmU&t=12268s) · [Deployment · 3:38:59](https://www.youtube.com/watch?v=Ycl5aiYRcmU&t=13139s)
