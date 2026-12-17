
# Let's Talk - AI Assistant Professional
**A fully working RAG chatbot — runs locally with one command**

Originally initialized as `genai-communication-data-platform`.

---

## Project Structure

```

lets-talk/
├── app/
│   ├── frontend/
│   │   └── chatbot.py                  <- Streamlit chat UI
│   ├── backend/
│   │   ├── api.py                      <- FastAPI backend
│   │   └── chat_history.py             <- Persistent chat storage
│   └── core/
│       ├── rag_engine.py               <- RAG pipeline
│       └── issue_logging.py            <- Shared runtime logging
├── data/
│   ├── dataset/
│   │   ├── pricing/
│   │   ├── features/
│   │   └── troubleshooting/
│   ├── prompts/
│   │   └── v1/
│   │       ├── system.txt
│   │       └── user_template.txt
│   └── index_store/                    <- auto-created, stores the built index
├── notebooks/                          <- step-by-step teaching notebooks (01-09)
├── run.py                              <- START HERE — runs everything
├── requirements.txt
└── .env.example
```

---

## Quickstart — 5 Steps

### Step 1 — Create a virtual environment

Open a terminal (in VS Code: Terminal -> New Terminal) and run:

```bash
python -m venv .genai_venv                  # py -m venv .genai_venv
source .genai_venv/bin/activate             # Windows: .genai_venv\Scripts\activate
```

You should see (genai_env) at the start of the prompt.

---

### Step 2 — Install dependencies and libraries

```bash
pip install -r requirements.txt                 # This takes 3-5 minutes on first run.
```

---

### Step 3 — Create your .env file

- Copy `.env.example` to `.env`.
- Set `LLM_API_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`.
- Change `LLM_MODEL` to use any model exposed by the configured provider.

```powershell
Copy-Item .env.example .env
```

Do not commit `.env`; use `.env.example` as the template.

---

### Step 4 — Set up an LLM API

**Configure an AI Model-compatible LLM API (cloud or local) in `.env`**

Get the LLM Model API Key from the provider and set `.evn`

```text
LLM_API_BASE_URL=https://your-ai-model-provider.example/v1
LLM_API_KEY=your_api_key_here
LLM_MODEL=your-model-name
```

The template includes Gemini values for a ready example. `LLM_API_KEY` may be
omitted for local providers that do not require authentication.

The embedding and reranking models are downloaded from Hugging Face on the
first run. Their repositories are public, so a Hugging Face token is not
required. If downloads are rate-limited, create a read-only token at
<https://huggingface.co/settings/tokens> and add it to `.env` as `HF_TOKEN`.

*To use Ollama instead, make sure Ollama is running and configure:*

```text
LLM_API_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen2.5:1.5b
```

Pull the selected Ollama model before starting the app:

```powershell
ollama pull qwen2.5:1.5b
```

---

### Step 5 — Launch the app

```bash
python run.py        #re-run local server anytime: .\.genai_venv\Scripts\python.exe -m uvicorn app.api:app --port 8000 
```

That is it. This single command:

- Starts the FastAPI backend on <http://localhost:8000>
- Builds the document index on first run (~30 seconds)
- Starts the Streamlit chatbot on <http://localhost:8501>
- Opens your browser automatically

First run: ~30 seconds to embed documents and build the index.
Every run after: index loads from disk, starts in under 5 seconds.

To stop: press Ctrl+C in the terminal.

---

## Notebook Training and RAG Pipeline

Run the notebooks in numeric order. This flow prepares the knowledge base,
builds the RAG pipeline, exposes and evaluates the service, and records
production feedback. It is a training-and-validation workflow; the base model
is not retrained or fine-tuned.

```mermaid
flowchart LR
    A[01 Model Setup]           -->     B[02 Data Preparation]
    B[02 Data Preparation]      -->     C[03 Prompts]
    C[03 Prompts]               -->     D[04 Retrieval]
    D[04 Retrieval]             -->     E[05 RAG Pipeline]
    E[05 RAG Pipeline]          -->     F[06 API]
    F[06 API]                   -->     G[07 Evaluation]
    G[07 Evaluation]            -->     H[08 Observability]
    H[08 Observability]         -->     I[09 Human-in-the-Loop]
    I[09 Human-in-the-Loop]     -->     G[Reviewed corrections]
```

| Step | Notebook | Run | Output |
|------|----------|-----|--------|
| 1 | `01_model_setup.ipynb` | Configure Google Gemini credentials and initialize the LLM client. | Verified `MODEL` and client configuration |
| 2 | `02_data_prep.ipynb` | Load `data/dataset/`, clean the documents, and split them into chunks. | Chunked documents and metadata |
| 3 | `03_prompts.ipynb` | Load versioned prompts from `data/prompts/v1/` and validate request/response behavior. | Approved system and user prompt templates |
| 4 | `04_retrieval.ipynb` | Embed chunks, build the vector index, and test semantic retrieval and reranking. | Retrieval configuration and ranked chunks |
| 5 | `05_rag_pipeline.ipynb` | Combine prompts, retrieval, and the LLM into an end-to-end RAG query function. | Working `rag()` pipeline |
| 6 | `06_api.ipynb` | Add FastAPI endpoints and expose the RAG pipeline through a REST API. | `/query` and `/health` service |
| 7 | `07_evaluation.ipynb` | Run retrieval and answer evaluation against the golden dataset. | Precision, correctness, and RAGAS metrics |
| 8 | `08_observability.ipynb` | Log queries, responses, latency, sources, confidence, and estimated cost. | Request log and cost/latency analysis |
| 9 | `09_hitl.ipynb` | Route low-confidence answers to review and convert approved corrections into golden examples. | Feedback records and corrected evaluation cases |

### Execution Instructions

1. Open the notebooks in the numbered sequence.
2. Run each notebook from top to bottom with `Run All`.
3. Complete the setup and credential cells before later notebooks.
4. Keep `data/dataset/`, `data/prompts/`, and `data/index_store/` in place.
5. Add new golden examples after notebook 9 when the pipeline fails in notebook 7.
6. Rebuild the index after changing files in `data/dataset/`:

```text
Delete data/index_store/chroma_db and data/index_store/chunks.pkl
```

---

## What You Will See (User Interface)

The chatbot opens in your browser at <http://localhost:8501>

- Type any question in the chat box
- Answers are grounded in the support documents
- Each answer shows the source document and confidence level
- Suggested questions appear on the home screen
- Chat history is saved locally in plaintext in `data/chat_history.sqlite3`,
  shared by all users of this app instance, and excluded from Git. Use the
  sidebar to search or reopen a chat; **New chat** starts a separate conversation.

Try these:

- How many projects can I have on the free tier?
- How much does the Pro plan cost?
- Does the free tier include Jira integration?
- Can I recover a deleted task?
- What happens if I forget my password?

*The API docs are also available at* <http://localhost:8000/docs>

---

## Switching Models

The application accepts any OpenAI-compatible API through these variables:

Variable | Purpose
---------|--------
`LLM_API_BASE_URL` | Provider API base URL
`LLM_API_KEY` | API key, or omit for a provider that requires no authentication
`LLM_MODEL` | Model name exposed by the provider
`HF_TOKEN` | Optional Hugging Face token for higher model-download rate limits

---

## Adapting to Your Own Domain

| What to change | Where |
|----------------|-------|
| Your documents | Replace the data/dataset/ folder with your own .txt files |
| Chunk size | CHUNK_SIZE in app/core/rag_engine.py (300 for short support documents, 600 for longer docs) |
| Product name | product_name= in app/core/rag_engine.py query() method |
| Persona + rules | Edit data/prompts/v1/system.txt |
| Collection name | "lets-talk" in app/core/rag_engine.py |

After changing documents: delete the data/index_store/chroma_db folder.
The index will be rebuilt automatically on next launch.

---

## Troubleshooting

Application startup failures, API errors, and chatbot request errors are recorded
in `issue.log` at the project root. Entries include timestamps, process IDs, and
error categories or HTTP status codes, but not questions, answers, or API keys.
The file is created when the application starts and is excluded from Git.

Problem                         | Fix
--------------------------------|--------------------------------------------------
(genai_env) not showing         | Run genai_env\Scripts\activate again
ModuleNotFoundError             | Run pip install -r requirements.txt
No API key found error          | Check .env exists and key has no extra spaces
Browser does not open           | Go to <http://localhost:8501> manually
Port already in use             | Restart machine, or change ports in run.py
503 model or endpoint not found | For Gemini, set `LLM_API_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/` and verify `LLM_MODEL`; restart the app after editing `.env`.
Index builds every time         | Do not delete data/index_store/ between runs
Slow first startup              | Normal — embedding ~30 docs takes ~30 seconds once

---

## Teaching Notebooks

The notebooks/ folder contains 9 step-by-step notebooks (Videos 03-11)
that walk through building this system from scratch, one concept at a time.

Open them in JupyterLab:

```bash
    pip install jupyterlab
    jupyter lab

```

Or upload them to Google Colab at colab.research.google.com

---
