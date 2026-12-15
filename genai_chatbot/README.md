# TaskFlow FAQ Chatbot
### A fully working RAG chatbot — runs locally with one command

---

## Project Structure

```
taskflow_chatbot/
├── app/
│   ├── rag_engine.py   <- RAG pipeline (shared core)
│   ├── api.py          <- FastAPI backend
│   └── chatbot.py      <- Streamlit chat UI
├── dataset/
│   ├── pricing/        <- 4 FAQ documents
│   ├── features/       <- 4 FAQ documents
│   └── troubleshooting <- 3 FAQ documents
├── prompts/
│   └── v1/
│       ├── system.txt        <- edit this for your domain
│       └── user_template.txt
├── notebooks/          <- step-by-step teaching notebooks (Videos 03-11)
├── index_store/        <- auto-created, stores the built index
├── launch.py           <- START HERE — runs everything
├── requirements.txt
└── .env.example
```

---

## Quickstart — 5 Steps

### Step 1 — Get a DeepSeek API key (free)

1. Go to https://platform.deepseek.com
2. Sign up (free, no subscription needed)
3. Go to API Keys and create a new key
4. Copy it — you will use it in Step 2

Free alternative (no credit card at all):
1. Go to https://aistudio.google.com
2. Get API Key -> Create API key
3. In .env use GOOGLE_API_KEY instead (see Step 2)

Set a monthly spend cap before using:
- DeepSeek: Settings -> Usage limits
- Full module costs under $3

---

### Step 2 — Create your .env file

In the project folder, find .env.example.
Copy it and rename the copy to .env
Open .env and replace the placeholder:

    DEEPSEEK_API_KEY=paste_your_actual_key_here

Save. That is the only configuration needed.

---

### Step 3 — Create a virtual environment

Open a terminal (in VS Code: Terminal -> New Terminal) and run:

    python -m venv genai_env
    genai_env\Scripts\activate

You should see (genai_env) at the start of the prompt.

---

### Step 4 — Install dependencies

    pip install -r requirements.txt

This takes 3-5 minutes on first run.

---

### Step 5 — Launch the app

    python launch.py

That is it. This single command:
- Starts the FastAPI backend on http://localhost:8000
- Builds the document index on first run (~30 seconds)
- Starts the Streamlit chatbot on http://localhost:8501
- Opens your browser automatically

First run: ~30 seconds to embed documents and build the index.
Every run after: index loads from disk, starts in under 5 seconds.

To stop: press Ctrl+C in the terminal.

---

## What You Will See

The chatbot opens in your browser at http://localhost:8501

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

The API docs are also available at http://localhost:8000/docs

---

## Switching Models

Open .env and change the key and model:

Provider         | .env setting
-----------------|---------------------------------------------
DeepSeek (default) | DEEPSEEK_API_KEY=your_key
OpenAI           | OPENAI_API_KEY=your_key  and  OPENAI_MODEL=gpt-4o-mini
Gemini           | Not yet wired in — use DeepSeek or OpenAI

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
Browser does not open           | Go to http://localhost:8501 manually
Port already in use             | Restart machine, or change ports in launch.py
Index builds every time         | Do not delete index_store/ between runs
Slow first startup              | Normal — embedding ~30 docs takes ~30 seconds once

---

## Teaching Notebooks

The notebooks/ folder contains 9 step-by-step notebooks (Videos 03-11)
that walk through building this system from scratch, one concept at a time.

Open them in JupyterLab:

    pip install jupyterlab
    jupyter lab

Or upload them to Google Colab at colab.research.google.com

---
