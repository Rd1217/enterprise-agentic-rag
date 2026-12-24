# enterprise-agentic-rag

In-memory Qdrant retrieval with a LangGraph retrieval/answer workflow. Optional OpenAI grounded generation; extractive fallback without credentials.

## Quick start

Python 3.11+.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://localhost:8000/docs for the interactive API. POST /documents {"id":1,"text":"Paris is the capital of France"} then POST /ask {"question":"capital France"}

Run tests with `python -m pytest -q`. Optional OpenAI credentials are supplied through environment variables, never committed.

## Architecture

Client → FastAPI → project-specific processing → JSON response.

## Scope

Portfolio prototype using synthetic data. No production performance claims. Authentication, deployment hardening and load testing are future work.
