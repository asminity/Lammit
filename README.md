# Lammit

Lammit is a Streamlit chatbot with conversation history, tools, and document Q&A. The main app stores conversations and attachments in PostgreSQL. A second Streamlit app runs the same document pipeline in a standalone workspace.

## Run locally

Run these commands from the repository root in PowerShell. The current development environment uses Python 3.14. On a new checkout, create the virtual environment with `py -3.14 -m venv .venv`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py
```

Set `POSTGRES_URI` and `OPENAI_API_KEY` in the root `.env`. PostgreSQL needs pgvector for document retrieval. The main app also needs `SERPAPI_API_KEY` when it initializes its tool registry. Gmail tools read their credentials when invoked. Place the local T5 weights at `rag_chatbot/crag_evaluator/models/mindie-crag/model.safetensors` for document scoring.

### Google login

1. Create a Google OAuth Web application client and register `http://localhost:8501/oauth2callback` as an authorized redirect URI. For a hosted app, use its public HTTPS callback URL. Copy [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) to `.streamlit/secrets.toml` and fill in the client credentials and a randomly generated cookie secret. [Streamlit authentication guide](https://docs.streamlit.io/develop/concepts/connections/authentication)
2. Launch the app with a fresh PostgreSQL schema and sign in with Google. The app creates your user record and assigns new chats to your account.
3. To enable the server's Gmail tools for your account, look up your verified Google `subject` in PostgreSQL and copy it to `OWNER_GOOGLE_SUB` in the root `.env`. Restart the app to apply the setting.

   ```sql
   SELECT subject, email, name FROM users WHERE issuer = 'https://accounts.google.com';
   ```

### Saved memories

After verifying ownership, point the package resolver at the `neo4j-graph-ltm` 0.1.1 wheel or your package index. That release supports OpenAI SDK 2.x and 3.x. The app requires at least 2.45 for LangChain. Run a dry run first to verify dependency resolution.

```powershell
.\.venv\Scripts\python.exe -m pip install --dry-run -r requirements-memory.txt --find-links ..\memory\dist
.\.venv\Scripts\python.exe -m pip install -r requirements-memory.txt --find-links ..\memory\dist
```

Add `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` and, if needed, `NEO4J_DATABASE` to the root `.env`. The memory package also needs `OPENAI_BASE_URL=https://api.openai.com/v1`, `OPENAI_MODEL=gpt-4o-mini` and `OPENAI_EMBEDDING_MODEL=text-embedding-3-small` alongside the existing API key. See the [memory package setup](https://github.com/asminity/neo4j-graph-ltm#7-setup--usage) for custom endpoints and embedding dimensions.

```powershell
.\.venv\Scripts\python.exe -m neo4j_graph_ltm.ltm_schema
```

After the Neo4j indexes are online, set `MEMORY_ENABLED=true` and restart the app. Regular chat recalls relevant facts with a two-second deadline and schedules ingestion after a completed reply. In **Saved memories**, **Stop using this fact** marks a fact inactive. Neo4j can retain the source episode after the fact is stopped or the chat is deleted. Document Q&A continues to use its attachment evidence flow.

For a rollout check, sign in with two Google accounts in separate browser profiles. Save a fact in account A, wait for it to appear under **Saved memories**, and ask about it in a new chat. Confirm B sees neither the chat nor the fact. In A, stop using the fact and ask about it in a fresh chat. Open a chat with attachments, then check regular streaming while Neo4j is unavailable.

### Standalone document app

To run only the standalone document app, use its narrower requirements and launch directory.

```powershell
Set-Location rag_chatbot
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe -m streamlit run app.py
```

## Project layout

- `frontend/` contains the main chat UI, conversation navigation and Streamlit-to-async bridge.
- `backend/` owns the chat graph, title generation, document adapter, PostgreSQL storage, SQL setup and tool registry.
- `rag_chatbot/` contains the standalone UI, shared corrective retrieval pipeline, configuration, evaluator and retrieval benchmarks.
- `tests/` exercises Streamlit session behavior with local fixtures. From the repository root, run `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v`.

See the [document pipeline guide](rag_chatbot/README.md) and [evaluation commands](rag_chatbot/evaluation/README.md).
