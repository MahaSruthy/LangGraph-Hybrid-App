# 3-Node LangGraph: Router → RAG / SQL → Responder

A small CPU-friendly teaching project using:
- LangGraph for orchestration
- Ollama (`llama3.2:1b`) for responses and SQL generation
- Ollama (`nomic-embed-text`) for embeddings
- ChromaDB for document retrieval
- SQLite for structured employee data

## 1. Requirements

- Python 3.10+
- Ollama installed and running
- Internet access for installing Python packages and downloading Ollama models

## 2. Install

Open a terminal in this project folder:

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Download models:
```bash
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

Make sure the Ollama service is running. On Windows, Ollama normally runs in the background. If needed, run `ollama serve` in a separate terminal.

## 3. Start the app

Web chat:
```bash
streamlit run app.py
```

Terminal:
```bash
python main.py
```

The first question creates `company.db` and fills `chroma_db/` if they are missing.

Try these questions:
- `What is the average salary in each department?` (SQL)
- `How many days can employees work from home?` (RAG)
- `Who has the highest salary, and what is the leave policy?` (both)

## 4. Change the policies

Edit `data/company_policy.txt` or add more `.txt` files to `data/`. Separate sections with a blank line, then run:

```bash
python documents.py
```

## 5. Graph

```mermaid
flowchart TD
    A([START]) --> B[Router]
    B -->|RAG| C[RAG / SQL Retriever]
    B -->|SQL| C
    B -->|Both| C
    C --> D[Responder]
    D --> E([END])
```

There are exactly three application nodes. RAG and SQL are branches inside the shared retriever node.

## Notes

- The router uses simple keyword matching for learning purposes; it is not an LLM classifier.
- The SQL connection is opened read-only and query-only. This is a teaching safeguard, not a complete production security design.
- If a generated query fails, the error goes back to the model, up to 3 attempts in total.
- A query can run without errors and still be wrong. The app shows the SQL and its result so you can check.
