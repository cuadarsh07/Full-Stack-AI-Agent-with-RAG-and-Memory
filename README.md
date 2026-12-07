# Adarsh AI — Full-Stack Multi-Agent Portfolio Assistant

A React and FastAPI application with LangGraph orchestration, MCP tools, conversational state and advanced RAG.

[Live demo](https://full-stack-ai-agent-with-rag-and-me.vercel.app)

## Architecture
- `frontend/src/Chat.jsx`: conversational portfolio UI; calls the FastAPI master-chat endpoint.
- `main.py`: FastAPI, Gemini/Groq integration, session management, tool execution, structured responses and telemetry.
- `agent_graph.py`: supervisor routing to resume, web, hybrid (parallel), or small-talk paths.
- `mcp_server.py`: MCP tools for resume search and live web research (Tavily and other configured providers).
- `rag_pipeline.py`: document ingestion, namespace routing, query rewriting, multi-query expansion, dense candidate retrieval with BM25 ranking/RRF, MMR, cross-encoder reranking, optional compression and cited answers. The document API is separate from the portfolio chat UI.
- `frontend/src/backendReadiness.js`: shared readiness polling for sleeping Render services.

## Resume data and vector storage
The portfolio resume agent uses `processed_chunks.json` by default. Set `USE_PINECONE_RESUME_SEARCH=true` on the backend to enable the cloud vector search path; configure Pinecone and the embedding model before switching. The dedicated resume namespace is `portfolio-rag` in `portfolio-rag-chunks`. User-uploaded documents have separate namespaces. The December 2026 knowledge snapshot includes previous employment, current availability, projects, and ongoing study. Do not regenerate from an outdated PDF.

For a future resume refresh, replace both resume PDF copies with the same current source, then regenerate the structured chunks (review current availability and other supplemental facts before committing):
```bash
python build_pipeline.py --pdf Adarsh_Kumar_Resume.pdf
```
After confirming the JSON is up to date, refresh only the portfolio resume vectors:
```bash
python upload_to_pinecone.py
```
The upload script upserts current vectors before deleting stale IDs from the dedicated resume namespace. It does not delete other namespaces. Use the same 384-dimensional all-MiniLM-L6-v2 embedding model for upload and query. Keep credentials in environment variables; never commit keys.

## Run locally
Install Python dependencies with `pip install -r requirements.txt`. Configure provider keys and Pinecone settings in a local environment file, then run `uvicorn main:app --reload`. In `frontend`, run `npm ci` and `npm run dev`. Set `VITE_API_URL=http://127.0.0.1:8000` for local API calls; otherwise the frontend uses the configured Render backend. The deployed frontend is hosted on Vercel.
