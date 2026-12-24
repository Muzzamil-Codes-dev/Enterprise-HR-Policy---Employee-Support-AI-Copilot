# What I changed

This project started from [entbappy's tutorial project](https://github.com/entbappy/Enterprise-HR-Policy-Employee-Support-Agentic-RAG-Copilot/tree/e3b9716)
at commit `e3b9716`, licensed under Apache 2.0. I wanted to turn it into an HR help desk where an
answer can be checked against the policy, restricted documents stay restricted, and a question the
policy does not cover goes to HR. The original was a teaching project with different goals.

## What came from the original

- The stack: Python, FastAPI, LangGraph, OpenAI for the model and embeddings, Pinecone for search,
  Tavily for web search, SQLite, a plain HTML/CSS/JavaScript page, and Docker.
- The core idea of a LangGraph workflow that retrieves policy text, grades whether it is enough,
  rewrites the query and retries once, then answers with sources or stops.
- The app layout under `app/`, and support for PDF, Word, Markdown and text documents.
- The two [sample documents](data/sample_kb), unchanged, with their made-up company, PeoplePrime
  Technologies.
- The [Apache 2.0 licence](LICENSE), the [problem statement](docs/Enterprise_HR_Agentic_RAG_Problem_Statement_DigitalOcean.pdf)
  and the [learning notebook](Agentic-RAG-demo/Agentic_RAG.ipynb), all unchanged.

## Main changes

| Area | In the original | In this version | Why it matters |
| --- | --- | --- | --- |
| [Access and roles](app/api/access.py) | Chat was open. One admin key, with a default value, guarded uploads | Every question needs an employee or HR key. Only HR manages policies, and some documents are HR only | The HR runbook is no longer searchable by everyone |
| [Web search](app/rag/public_lookup.py) and [privacy](app/rag/privacy.py) | Weak policy evidence sent the question, or its rewrite, to Tavily | Policy questions never go to the web. An optional holiday-date lookup, off by default, sends only a country and year and keeps official-site results. Account, contact and ID-like values are masked first, and LangSmith tracing is turned off while answering | A public page is not company policy, and questions can hold private details |
| [Checking answers](app/rag/workflow.py) | Evidence was graded, then the model wrote free text | The [model](app/rag/llm.py) returns statements with quotes. Code checks each quote is in the named passage, and the statement's numbers, common units and links are in the quote. One failure holds back the whole draft | The reader can see the wording behind the answer |
| [Documents and versions](app/services/policies.py) | Uploading a file again added more passages beside the old ones | Publishing under the same title makes a new version. Only the live one is searched, HR can restore an older one, and a title that is only nearly the same is refused | An outdated rule stops being quoted |
| [Pinecone index](app/rag/vectorstore.py) | An embedding size mismatch deleted the index and created a new one | It stops and explains what to do. It never deletes an index. Calls to Pinecone have a time limit | A settings mistake should not destroy data |
| [Audit log](app/services/audit.py) | Stored each question, the source and the trace | Stores role, outcome, cited titles and versions, steps and duration, plus helpful or not. No questions or answers | People put private things in questions |
| [Errors](app/main.py) | A failed chat returned the exception text to the browser | Fixed messages. A provider failure says to try again or contact HR | Exception text can carry internal or private details |
| [Demo mode](app/core/config.py) | Needed provider accounts and keys | Runs without them: keyword search in memory and sentences quoted from the policy. No language model | Anyone can try the flow |
| [Web page](templates/index.html) ([scripts](static/js)) | Chat with an agent trace panel and an upload box | Sign-in, labelled answers with quotes, feedback, and an HR screen to publish and restore. Signing out clears the page | Written for employees and HR staff |
| [Docker](Dockerfile) ([compose](docker-compose.yml)) | Copied the project folder into the image | Copies only named files, runs as a non-root user, has a health check, and needs real keys unless demo mode is asked for | Local files stay out of the image |
| [Tests](tests) and [CI](.github/workflows/ci.yml) | A script that printed the number of chunks | A pytest suite using fakes and temporary folders, a few Node tests for the browser code, and a workflow set up to run lint and both sets of tests | Changes can be checked without provider keys |

## One example: a question the handbook does not cover

"Does the company offer a sabbatical?"

In the original:

1. The model routed it to the knowledge base, which returned the nearest four passages.
2. The model graded them. A weak grade sent the question to Tavily.
3. The model graded the web results. If good, it answered from them, saying this was external
   information that HR might need to confirm.
4. If weak, it rewrote the question, searched the knowledge base again and possibly the web again,
   then said it could not find enough reliable evidence.
5. The question was saved in the audit log.

Now:

1. The key sets the role, and local rules mask private values and classify it as a policy question.
2. Only live documents that role may read are searched.
3. Any passages found are graded. If there are none, or they are weak, the question is rewritten
   and searched once more.
4. It answers: "I could not find an answer to this in the published policies. Please contact HR at"
   followed by the HR address. The web is not searched.
5. The audit log records the outcome and steps, not the question.

In demo mode the search finds nothing for this question. With Pinecone, a search can return
unrelated passages, so the outcome depends on the model grading them as weak.

## What I removed

- The automatic web fallback and web grading, for the reasons above.
- The model call that routed each message. Local rules do this, before any provider sees it.
- `create_project.py`, `steps.md` and `test.py`: scaffolding, build notes and a manual script.
- `docs/architecture.png`: it showed the web fallback flow, and parts that are not built here.
- `data/audit.db`: a database written while running, which does not belong in a repository.
- `uploads/novacore_company_information.pdf`: it describes NovaCore Technologies, a different
  fictional company, with leave rules that differ from the PeoplePrime handbook.
- The `langchain-community`, `langchain-tavily` and `langchain-pinecone` packages. The code now
  uses the underlying libraries or HTTP directly.

The removed files are still in the Git history.

## What is not done

- No evaluation with a live model, so I make no claim about answer quality. The OpenAI and Pinecone
  paths are tested only with fakes.
- No real sign-in. Keys are shared, so the log cannot tell people apart.
- Not deployed, and I have not built the Docker image. There is no rate limiting or HTTPS.
- The CI workflow has not run on GitHub yet.
- Demo mode matches words, so it can miss a question or pick the wrong section.
- Demo mode is the default when run from source, and its keys are public. Do not expose it.
- The citation check does not check meaning. A statement that misreads its quote without changing a
  number could still get through.
- Masking is pattern matching. It misses names and short numbers with no label.
- A policy can be replaced or restored, but not withdrawn or deleted from the app.
- Future effective dates are refused, not scheduled.
- Which version is live is kept in a local SQLite file. It needs backing up with the index, and the
  publishing lock only covers a single server process.
- There is no screen for the audit log or feedback, and no retention rule.
- Questions are handled one at a time, with no memory of the conversation.
