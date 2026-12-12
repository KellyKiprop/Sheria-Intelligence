# Sheria Intelligence Platform

**AI-powered legal research for Kenyan law.** Ask a question in plain language and get an answer grounded in actual legislation, with the sources cited.

🔗 **Live demo:** [sheria-intelligence-app.vercel.app](https://sheria-intelligence-app.vercel.app)
🖥️ **Frontend repo:** [KellyKiprop/sheria-intelligence-app](https://github.com/KellyKiprop/sheria-intelligence-app)

> Sheria provides legal *information*, not legal advice. Consult a qualified advocate for your specific situation.

---

## Why this exists

Kenyan legislation is public but hard to use. It is long, written in legal language, and scattered across PDFs. Most citizens never read it, and even professionals lose time searching it. Sheria retrieves the relevant provisions, reasons over them, verifies its own claims against the sources, and explains the result either in plain language or as a formal legal brief.

---

## Features

- **Multi-agent RAG pipeline** with four specialised agents: Research → Analysis → Citation → Drafting
- **Citation verification with retry routing.** If the Citation agent can't support the claims, the graph loops back for a broader search instead of shipping an unsupported answer
- **Two output tiers:** a plain-language explanation for the public, or a structured legal brief for professionals
- **Conversation memory.** Follow-ups like "what if it's a first offence?" resolve against the previous turns
- **Follow-up question suggestions** generated in the same LLM call as the answer
- **Claude-style chat UI** with a session sidebar, persistent history, voice input and a live pipeline stepper
- **Domain detection** that routes each query to the right body of law
- **Response caching** with a 24-hour TTL to reduce LLM load and rate-limit pressure

---

## Architecture

```
                ┌──────────────────────────────────────────────┐
  User query ──▶│  FastAPI  (/query, /stats, /health, /domains)│
  + history     └───────────────────┬──────────────────────────┘
                                    │  cache check (skipped when history present)
                                    ▼
                         ┌─────────────────────┐
                         │   LangGraph pipeline │
                         └─────────────────────┘
                                    │
   ┌──────────┐    ┌──────────┐    ┌──────────┐
   │ Research │───▶│ Analysis │───▶│ Citation │──── pass ───▶┌──────────┐
   │          │    │          │    │ verifier │              │ Drafting │──▶ answer
   └────▲─────┘    └──────────┘    └────┬─────┘              └──────────┘    + citations
        │                               │                                    + follow-ups
        └──── retry: broader scope ─────┘
        (domain filter dropped, higher top_k, capped at MAX_RETRIES)

   Research:  detect domain → embed query (Gemini) → pgvector cosine search
   Analysis:  legal reasoning over retrieved chunks (Llama 3.3 70B)
   Citation:  verify claims against sources, flag unsupported ones
   Drafting:  tier-specific format + conversation context + follow-up questions
```

**Design decisions worth noting**

- **Domain detection is per query, history only affects drafting.** A new question can legitimately change domain, so retrieval always looks at the current query alone. Conversation context is only injected at the drafting step.
- **History-aware requests bypass the cache.** The cache key is query + tier, and a follow-up means different things depending on what came before it.
- **Bounded memory.** Only the last 3 turns are sent, with older answers truncated. That keeps token usage predictable and avoids diluting the prompt.
- **Client-side sessions for v1.** Sessions live in `localStorage`. Server-side storage needs real user accounts, which is planned as its own piece of work.

---

## Tech stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph (conditional retry routing) |
| LLM | Llama 3.3 70B via Groq |
| Embeddings | Gemini `gemini-embedding-001` (768 dimensions) |
| Vector store | PostgreSQL + pgvector (Aiven) |
| Backend | FastAPI, Pydantic, psycopg2 |
| Frontend | React, Vite, Tailwind, TanStack Query, react-markdown |
| Ingestion | pdfplumber-based PDF ingestor |
| Evaluation | DeepEval (Groq as judge) |
| Deployment | Railway (API), Vercel (frontend) |

---

## Knowledge base

**10 Acts · 5 domains · 2,412 embedded chunks**

| Domain | Legislation |
|---|---|
| Employment | Employment Act 2007, Labour Relations Act 2007 |
| Land | Land Act 2012, Land Registration Act 2012 |
| Business | Companies Act 2015, Business Registration Service Act 2015, Anti-Counterfeit Act 2008 |
| Cybercrime | Computer Misuse and Cybercrimes Act 2018, Amendment Act 2025 |
| Criminal | Penal Code (Cap 63) |

---

## API

| Endpoint | Description |
|---|---|
| `POST /query` | Run the pipeline. Accepts `query`, `user_tier` (`public` or `professional`) and optional `conversation_history` |
| `GET /stats` | Live document, chunk, embedding and query counts per domain |
| `GET /domains` | Available domains and the Acts in each |
| `GET /health` | API and database status |

```json
// POST /query
{
  "query": "What is the penalty for theft in Kenya?",
  "user_tier": "public",
  "conversation_history": [{ "query": "...", "response": "..." }]
}
```

Interactive docs are available at `/docs`.

---

## Getting started

```bash
git clone https://github.com/KellyKiprop/Sheria-Intelligence.git
cd Sheria-Intelligence
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:

```
DB_HOST=
DB_PORT=
DB_USER=
DB_PASSWORD=
DB_NAME=
GEMINI_API_KEY=
GROQ_API_KEY=
```

Run the API:

```bash
cd api && uvicorn main:app --reload --port 8000
```

### Ingesting a new Act

Kenya Law's site is JavaScript-rendered, which broke scraping, so Acts are ingested from PDFs.

1. Place the PDF in `data/acts/`
2. Add an entry to `PDF_ACTS` in `ingestion/pdf_ingestor.py` (title, path, domain, source URL)
3. Run `python3 ingestion/pdf_ingestor.py`. Already-ingested Acts are skipped.
4. If it's a new domain, add its keywords to `detect_domain()` in `agents/research_agent.py`

---

## Project structure

```
agents/        research, analysis, citation and drafting agents + LangGraph pipeline
api/           FastAPI application (routes, models, caching)
ingestion/     PDF ingestion and embedding
data/acts/     source legislation PDFs
airflow/       original orchestration DAGs
```

---

## Engineering notes

Problems hit while building this, and what fixed them:

- **Zero-result retrievals on Land law.** Vector search returned nothing for one domain. The cause was the `ivfflat.probes` setting in the pgvector query, and fixing it restored recall.
- **Scraping stopped working.** Kenya Law moved to a JS-rendered site, so I built a PDF ingestion path instead.
- **Crash on PDF-ingested chunks.** They have no `source_url`, which the response model didn't allow. `CitationResponse.source_url` is now `Optional`.
- **Over-eager retries.** The citation retry logic was burning rate-limited LLM calls. It now retries only on LOW confidence with more than 2 unsupported claims.
- **Frontend/backend contract drift.** The UI expected a structured response, but the API returns markdown plus citations. I removed the brittle section-parsing layer and aligned the types.
- **Stale cache for follow-ups.** The cache table never stored follow-up questions, so cache hits dropped them. I added the column and persisted them.

---

## Roadmap

- [ ] Constitution of Kenya 2010 (Bill of Rights, Art. 49 arrest rights) and the Criminal Procedure Code
- [ ] User accounts with server-side session storage
- [ ] Complete a clean DeepEval run (faithfulness, answer relevancy)
- [ ] Auto-regenerate the answer when the tier toggle changes
- [ ] Connection pooling and retrieval latency tuning
- [ ] Streaming responses so the pipeline stepper reflects real progress

---

## Author

**Kelly Kiprop Rotich**, Data & AI Engineer, Nairobi, Kenya
[GitHub](https://github.com/KellyKiprop)

Source legislation is publicly available via [Kenya Law](https://new.kenyalaw.org).
