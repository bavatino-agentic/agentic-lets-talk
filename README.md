
# Let's Talk AI Assistant Chatbot
**A fully working RAG chatbot — runs locally with one command**

Originally initialized as `genai-communication-data-platform`.

---

## Project Structure

```

lets-talk/
├── app/
│   ├── rag_engine.py                   <- RAG pipeline (shared core)
│   ├── api.py                          <- FastAPI backend
│   └── chatbot.py                      <- Streamlit chat UI
├── dataset/
│   ├── pricing/                        <- 4 support documents
│   ├── features/                       <- 4 support documents
│   └── troubleshooting                 <- 3 support documents
├── prompts/
│   └── v1/
│       ├── system.txt                  <- edit this for your domain
│       └── user_template.txt
├── notebooks/                          <- step-by-step teaching notebooks (Videos 03-11)
├── index_store/                        <- auto-created, stores the built index
├── run.py                              <- START HERE — runs everything
├── requirements.txt
└── .env.example
```

---

## Quickstart — 5 Steps

### Step 1 — Set up an LLM API

Configure any OpenAI-compatible LLM API in `.env`:

```text
LLM_API_BASE_URL=https://your-provider.example/v1
LLM_API_KEY=your_api_key_here
LLM_MODEL=your-model-name
```

Do not commit `.env`; use `.env.example` as the template.

The template includes Gemini values for a ready example. `LLM_API_KEY` may be
omitted for local providers that do not require authentication.

To use Ollama instead, make sure Ollama is running and configure:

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

### Step 2 — Create a virtual environment

Open a terminal (in VS Code: Terminal -> New Terminal) and run:

```bash
python -m venv .genai_venv                  # py -m venv .genai_venv
source .genai_venv/bin/activate             # Windows: .genai_venv\Scripts\activate
```

You should see (genai_env) at the start of the prompt.

---

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt                 # This takes 3-5 minutes on first run.
```

---

### Step 4 — Create your .env file

- Copy `.env.example` to `.env`.
- Set `LLM_API_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`.
- Change `LLM_MODEL` to use any model exposed by the configured provider.

```powershell
Copy-Item .env.example .env
```

---

### Step 5 — Launch the app

```bash
python run.py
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

## What You Will See

The chatbot opens in your browser at <http://localhost:8501>

- Type any question in the chat box
- Answers are grounded in the support documents
- Each answer shows the source document and confidence level
- Suggested questions appear on the home screen

Try these:

- How many projects can I have on the free tier?
- How much does the Pro plan cost?
- Does the free tier include Jira integration?
- Can I recover a deleted task?
- What happens if I forget my password?

The API docs are also available at <http://localhost:8000/docs>

---

## Switching Models

The application accepts any OpenAI-compatible API through these variables:

Variable | Purpose
---------|--------
`LLM_API_BASE_URL` | Provider API base URL
`LLM_API_KEY` | API key, or omit for a provider that requires no authentication
`LLM_MODEL` | Model name exposed by the provider

---

## Adapting to Your Own Domain

| What to change | Where |
|----------------|-------|
| Your documents | Replace the dataset/ folder with your own .txt files |
| Chunk size | CHUNK_SIZE in app/rag_engine.py (300 for short support documents, 600 for longer docs) |
| Product name | product_name= in app/rag_engine.py query() method |
| Persona + rules | Edit prompts/v1/system.txt |
| Collection name | "lets-talk" in app/rag_engine.py |

After changing documents: delete the index_store/chroma_db folder.
The index will be rebuilt automatically on next launch.

---

## Troubleshooting

Problem                         | Fix
--------------------------------|--------------------------------------------------
(genai_env) not showing         | Run genai_env\Scripts\activate again
ModuleNotFoundError             | Run pip install -r requirements.txt
No API key found error          | Check .env exists and key has no extra spaces
Browser does not open           | Go to <http://localhost:8501> manually
Port already in use             | Restart machine, or change ports in run.py
Index builds every time         | Do not delete index_store/ between runs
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
