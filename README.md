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

The root `requirements.txt` pins `neo4j-graph-ltm` to 0.1.2. If you use a wheel built from the sibling `memory` checkout, pass its `dist` directory to pip.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --find-links ..\memory\dist
```

Add `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` and, if needed, `NEO4J_DATABASE` to the root `.env`. The memory package also needs `OPENAI_BASE_URL=https://api.openai.com/v1`, `OPENAI_MODEL=gpt-4o-mini` and `OPENAI_EMBEDDING_MODEL=text-embedding-3-small` alongside the existing API key. See the [memory package setup](https://github.com/asminity/neo4j-graph-ltm#7-setup--usage) for custom endpoints and embedding dimensions.

```powershell
.\.venv\Scripts\python.exe -m neo4j_graph_ltm.ltm_schema
```

After the Neo4j indexes are online, set `MEMORY_ENABLED=true` and restart the app. Regular chat recalls relevant facts with a ten-second deadline and schedules ingestion after a completed reply. In **Saved memories**, **Stop using this fact** marks a fact inactive. Neo4j can retain the source episode after the fact is stopped or the chat is deleted. Document Q&A continues to use its attachment evidence flow.

In FastAPI, `GET /api/memories` returns the signed-in account's saved facts with `id` and `fact`. To mark a fact inactive, call `POST /api/memories/{fact_id}/stop-using` with its ID and no body. A successful request returns `204`. Reload the list to see the updated facts.

Open **Saved memories** in Streamlit to switch between **Facts** and **Entities**. A fact's actions can stop recall or delete the saved fact. An entity's actions can rename it or remove it and its attached facts. The signed-in account's root entity is protected. Deleting graph records can leave the original chat and source episodes available.

For React, use `DELETE /api/memories/{fact_id}` to delete the saved fact, `GET /api/memories/entities` to list entities, and `DELETE /api/memories/entities/{entity_id}` to forget an entity. These write operations return `204` on success.

- `PATCH /api/memories/entities/{entity_id}` with `{"name":"New name"}` renames the entity and returns `204`. The entity keeps its ID and relationships.
- `POST /api/memories/messages/status` accepts `{"messages":[{"conversation_id":"<thread_id>","source_id":"<user message id>"}]}`. Use the user message ID from conversation history. The results follow the request order and include `status` and `skipped_reason`. Filter for `status !== "saved"` to find messages without a saved episode. A missing or inaccessible message or conversation returns `404`.
- `GET /api/memories/messages/skipped` lists recorded skips for the signed-in account, with `episode_id`, `source_id`, `conversation_id`, and `skipped_reason`. Legacy records can have null source or conversation IDs.

For a rollout check, sign in with two Google accounts in separate browser profiles. Save a fact in account A, wait for it to appear under **Saved memories**, and ask about it in a new chat. Confirm B sees neither the chat nor the fact. In A, stop using the fact and ask about it in a fresh chat. Open a chat with attachments, then check regular streaming while Neo4j is unavailable.

### Standalone document app

To run only the standalone document app, use its narrower requirements and launch directory.

```powershell
Set-Location rag_chatbot
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe -m streamlit run app.py
```

### Stream a reply from React

Sign in to the FastAPI app and create a conversation with `POST /api/conversations`. Send the message to `POST /api/conversations/{thread_id}/messages`. Each response line is a JSON event. Append `delta.text` to the draft, then use `done.message` as the saved assistant message. A failed stream sends an `error` event. Document Q&A currently sends its answer in the `done` event.

After the first completed reply, FastAPI generates the title in the background. `GET /api/conversations/titles` returns the signed-in account's titles and thread IDs. Refresh this list as the background title becomes available. The first attachment's filename can serve as a provisional title. A manual rename takes precedence, including a rename to `New Chat`.

Call `POST /api/auth/logout` to clear the Lammit API session cookie. Success returns `204`. A subsequent `GET /api/me` returns `401` until the user signs in again.

```js
async function streamReply(threadId, payload, onDelta, signal) {
  const response = await fetch(`/api/conversations/${encodeURIComponent(threadId)}/messages`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "same-origin",
    body: JSON.stringify(payload),
    signal,
  });
  if (!response.ok) {
    throw new Error(`Request failed (${response.status})`);
  }

  let pending = "";
  for await (const chunk of response.body.pipeThrough(new TextDecoderStream())) {
    pending += chunk;
    const lines = pending.split("\n");
    pending = lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      const event = JSON.parse(line);
      if (event.type === "delta") onDelta(event.text);
      if (event.type === "done") return event.message;
      if (event.type === "error") throw new Error(event.message);
    }
  }
  throw new Error("The reply stream ended early.");
}
```

In React, start with an empty draft and pass `text => setDraft(previous => previous + text)` as `onDelta`. When the function resolves, replace the draft with the returned message. Use its `content` to render the final reply and its `rag` field to render any document evidence.

```js
const payload = {
  text: "How does RAG work?",
  message_id: crypto.randomUUID(),
  occurred_at: new Date().toISOString(),
};
const reply = await streamReply(threadId, payload, text => setDraft(previous => previous + text));
```

Keep the same payload if you retry a send. In development, proxy `/api` from React's dev server to FastAPI so the browser sees one origin. If React runs at `http://127.0.0.1:5173`, set `LAMMIT_GOOGLE_CALLBACK_URL` to `http://127.0.0.1:5173/api/auth/google/callback`, add that URL to the Google OAuth client, and start sign-in from `http://127.0.0.1:5173/api/auth/google/login`.

## Project layout

- `frontend/` contains the main chat UI, conversation navigation and Streamlit-to-async bridge.
- `backend/` owns the chat graph, title generation, document adapter, PostgreSQL storage, SQL setup and tool registry.
- `rag_chatbot/` contains the standalone UI, shared corrective retrieval pipeline, configuration, evaluator and retrieval benchmarks.
- `tests/` exercises Streamlit session behavior with local fixtures. From the repository root, run `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v`.

See the [document pipeline guide](rag_chatbot/README.md) and [evaluation commands](rag_chatbot/evaluation/README.md).
