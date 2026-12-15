
# TaskFlow FAQ Chatbot
**A fully working RAG chatbot — runs locally with one command**

Originally initialized as `genai-communication-data-platform`.

---

## Project Structure

```

taskflow_chatbot/
├── app/
│   ├── rag_engine.py                   <- RAG pipeline (shared core)
│   ├── api.py                          <- FastAPI backend
│   └── chatbot.py                      <- Streamlit chat UI
├── dataset/
│   ├── pricing/                        <- 4 FAQ documents
│   ├── features/                       <- 4 FAQ documents
│   └── troubleshooting                 <- 3 FAQ documents
├── prompts/
│   └── v1/
│       ├── system.txt                  <- edit this for your domain
│       └── user_template.txt
├── notebooks/                          <- step-by-step teaching notebooks (Videos 03-11)
├── index_store/                        <- auto-created, stores the built index
├── launch.py                           <- START HERE — runs everything
├── requirements.txt
└── .env.example
```

---

## Quickstart — 5 Steps

### Step 1 — Set up the Ollama model

Install Ollama and make sure its service is running:

```bash
# Windows (winget)
winget install --id Ollama.Ollama --exact

# Download the default chat model
ollama pull qwen2.5:1.5b
```

Ollama must be available at `http://localhost:11434`. The cloud provider
options in `.env.example` are configuration references only and are not
selectable at runtime.

---

### Step 2 — Create a virtual environment

Open a terminal (in VS Code: Terminal -> New Terminal) and run:

```bash
cd genai_chatbot_Ollama_version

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
- The default Ollama settings are `OLLAMA_BASE_URL=http://localhost:11434/v1`
  and `OLLAMA_MODEL=qwen2.5:1.5b`.
- To use another installed Ollama model, update `OLLAMA_MODEL` and run
  `ollama pull <model-name>`.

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
- Answers are grounded in the FAQ documents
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

The available model options are:

Option | Provider | Runtime status
-------|----------|---------------
1 | Gemini | Not yet connected
2 | Claude | Not yet connected
3 | OpenAI | Not yet connected
4 | Local Model (Ollama, `qwen2.5:1.5b`) | Currently used by the application

Changing Ollama's `OLLAMA_MODEL` or `OLLAMA_BASE_URL` updates the local provider.
The Gemini, Claude, and OpenAI keys remain configuration references and do not
switch providers at runtime.

---

## Adapting to Your Own Domain

| What to change | Where |
|----------------|-------|
| Your documents | Replace the dataset/ folder with your own .txt files |
| Chunk size | CHUNK_SIZE in app/rag_engine.py (300 for FAQs, 600 for longer docs) |
| Product name | product_name= in app/rag_engine.py query() method |
| Persona + rules | Edit prompts/v1/system.txt |
| Collection name | "taskflow" in app/rag_engine.py |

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
Port already in use             | Restart machine, or change ports in launch.py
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
