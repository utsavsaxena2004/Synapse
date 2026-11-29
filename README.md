# Synapse 2.0 — Autonomous Multi-Agent Scientific Research Engine

![Version](https://img.shields.io/badge/version-2.0.0-blue)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Node.js](https://img.shields.io/badge/Node.js-20%2B-339933?logo=nodedotjs&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

**AI & Agents**

![Gemini](https://img.shields.io/badge/Gemini_4-Hydrogen_%26_Carbon-8E75B2?logo=googlegemini&logoColor=white)
![PydanticAI](https://img.shields.io/badge/PydanticAI-2.x-E92063?logo=pydantic&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C?logo=langchain&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-Model_Context_Protocol-000000?logo=modelcontextprotocol&logoColor=white)
![IBM Docling](https://img.shields.io/badge/IBM_Docling-PDF_Parsing-052FAD?logo=ibm&logoColor=white)
![Hybrid RAG](https://img.shields.io/badge/Hybrid_RAG-Dense_%2B_Lexical_%2B_RRF-336791)

**Backend & Data**

![FastAPI](https://img.shields.io/badge/FastAPI-Async_API-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![pgvector](https://img.shields.io/badge/pgvector-HNSW-336791?logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-7-DC382D?logo=redis&logoColor=white)
![ARQ](https://img.shields.io/badge/ARQ-Background_Worker-5A4FCF)
![SSE](https://img.shields.io/badge/SSE-Live_Streaming-FF6F00)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-ORM-D71F00?logo=sqlalchemy&logoColor=white)
![Alembic](https://img.shields.io/badge/Alembic-Migrations-6BA81E)

**Frontend**

![Next.js](https://img.shields.io/badge/Next.js-14-000000?logo=nextdotjs&logoColor=white)
![React](https://img.shields.io/badge/React-Server_Components-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-06B6D4?logo=tailwindcss&logoColor=white)

**Data Sources**

![arXiv](https://img.shields.io/badge/arXiv-B31B1B?logo=arxiv&logoColor=white)
![Semantic Scholar](https://img.shields.io/badge/Semantic_Scholar-1857B6?logo=semanticscholar&logoColor=white)
![OpenAlex](https://img.shields.io/badge/OpenAlex-F36D24)

**Tooling & Testing**

![uv](https://img.shields.io/badge/uv-package_manager-DE5FE9?logo=uv&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-linter-D7FF64?logo=ruff&logoColor=black)
![Pytest](https://img.shields.io/badge/Pytest-32_tests-0A9EDC?logo=pytest&logoColor=white)
![Jest](https://img.shields.io/badge/Jest-9_tests-C21325?logo=jest&logoColor=white)

---

## Table of Contents

- [Overview](#overview)
- [Key Features & Capabilities (v2.0.0)](#key-features--capabilities-v200)
- [System Architecture & Pipeline Flow](#system-architecture--pipeline-flow)
- [Tech Stack & Architecture Matrix](#tech-stack--architecture-matrix)
- [Repository Structure](#repository-structure)
- [Quick Start & Local Setup](#quick-start--local-setup)
- [Running Tests & Quality Checks](#running-tests--quality-checks)
- [Engineering Challenges & Hardening Highlights](#engineering-challenges--hardening-highlights)
- [Roadmap (Phase 7-8)](#roadmap-phase-7-8)
- [Security & Git Hygiene Notes](#security--git-hygiene-notes)

---

## Overview

**Synapse 2.0** is an enterprise-grade, full-stack autonomous multi-agent scientific research and discovery platform. Built to bridge the gap between simple search aggregators and deep academic synthesis, Synapse 2.0 orchestrates high-throughput literature discovery, full-text document parsing, hybrid vector/lexical retrieval, hypothesis formulation, and adversarial validation into a unified, reproducible pipeline.

### Moving Beyond Single-Shot Prompting

Traditional LLM search tools rely on single-shot prompt chains evaluated against truncated search engine snippets. This approach introduces severe limitations: hallucinated citations, loss of technical depth, vulnerability to SEO bias, and an inability to perform complex multi-hop reasoning across technical literature.

Synapse 2.0 fundamentally restructures autonomous academic research through a **self-correcting multi-agent system**:

1. **Targeted Query Planning:** Deconstructs complex research goals into sub-queries across academic domains (computer science, physics, biology, medicine).
2. **Optional Human-in-the-Loop (HITL) Curation:** Enables domain experts to audit, filter, or introduce specific source URLs and papers before deep ingestion.
3. **Full-Text Layout-Aware Parsing:** Leverages **IBM Docling** to convert raw academic PDFs into structured document objects, preserving tables, formulas, and structural hierarchy.
4. **Hybrid Dense + Lexical RAG:** Indexes chunks into PostgreSQL using dual-indexing — dense vector embeddings via `pgvector` alongside BM25-style lexical search using `tsvector` — fused through **Reciprocal Rank Fusion (RRF)**.
5. **Strictly Cited Synthesis:** Generates grounded literature reviews and novel scientific hypotheses with precise, traceable inline citations linked directly to database chunk identifiers.
6. **Deterministic Citation Verification:** Bypasses LLM self-evaluation by executing a pure-Python verification engine that audits every single claim, chunk ID, and external source identifier against raw database records.
7. **Adversarial Critique & Self-Correction:** Subjects synthesized reports to an independent Critic Agent that detects logical gaps, weak citations, or ungrounded assertions, dynamically triggering LangGraph state revisions until strict quality criteria are met.

---

## Key Features & Capabilities (v2.0.0)

### Tiered Multi-Agent Reasoning (PydanticAI 2.x)

Synapse 2.0 implements a decoupled, dual-tier LLM execution architecture powered by **PydanticAI 2.x**, isolating structural fast-path tasks from high-order reasoning:

- **Fast Tier** (`gemini-4-hydrogen` default; `gemini-3.5-flash-lite` supported for dev): Handles structural query generation, domain classification, metadata extraction, and initial document synthesis with low latency.
- **Reasoning Tier** (`gemini-4-carbon` default; `gemini-3.6-flash` / `gemini-3.8-flash` supported): Executes hypothesis generation, cross-domain analogy mapping, and rigorous adversarial critiques requiring extended context windows and deep reasoning.
- **Resilience & Fault Tolerance:** All agent tool invocations and LLM calls are wrapped in `tenacity` exponential-backoff retry policies targeting transient provider errors (HTTP `429`, `500`, `502`, `503`, `504`, and `TimeoutError`). Each attempt is enforced by a hard 60-second `asyncio.wait_for()` timeout boundary.

### Durable Cyclic Orchestration (LangGraph)

The core research pipeline is modeled as a stateful `StateGraph` executed within **LangGraph** and backed by an `AsyncPostgresSaver` checkpointer:

- **Durable State Persistence:** Every state transition, tool execution payload, and intermediate artifact is serialized to PostgreSQL, enabling fault-tolerant resume across process crashes.
- **Adversarial Correction Loops:** Automatically routes rejected reports back to synthesis nodes with explicit critic feedback until target scoring thresholds are achieved or max retries are exhausted.
- **HITL Pause & Resume:** Implements an `awaiting_review` state interrupt allowing users to approve, adjust, or discard candidate literature before expensive full-text ingestion.

### Standalone MCP Research Tool Server

External data gathering is decoupled into an independent, HTTP-based **Model Context Protocol (MCP)** server running in `packages/mcp-research-tools` on port `8003`:

- **Multi-Provider Integration:** Native adapters for ArXiv, Semantic Scholar, OpenAlex, and broad Web Search providers.
- **Caching Layer:** Integrated Redis response caching prevents redundant upstream API calls and respects provider rate limits.

### Hybrid RAG + Full-Text PDF Parsing

- **IBM Docling Parser:** Extracts complex multi-column PDFs into clean Markdown/JSON, preserving table structure and inline mathematical notation. Features local model pre-caching and an opt-in toggle in the user interface for rapid prototyping.
- **Granular Embeddings:** Wraps text chunks into discrete Google GenAI `types.Content` objects before passing to `gemini-embedding-2` (768 dimensions), preventing multi-chunk vector collapse.
- **Dual Engine Search:** Combines `pgvector` HNSW cosine similarity search with PostgreSQL `tsvector` GIN lexical search.
- **Reciprocal Rank Fusion (RRF):** Merges dense and sparse search result sets using a deterministic rank fusion algorithm to ensure high recall without sacrificing precision.

### Deterministic Citation Verification

Rather than relying on LLM self-grading, Synapse 2.0 incorporates a pure-Python verification gate (`verification.py`):

- **Database Verification:** Extracts every inline chunk reference (`chunk_id`) and source identifier (`external_id`) from generated reports and queries PostgreSQL directly.
- **Grounding Audit:** Checks text overlap, verifies entity presence, and validates that cited excerpts explicitly support the assertions made in the text. Reports containing ungrounded claims are automatically marked invalid and returned to the research cycle.

### Non-Blocking Async Execution & Live SSE Workbench

- **Asynchronous Engine:** Built on **FastAPI**, an **ARQ** Redis background worker, and **Redis Streams** to process multi-minute research tasks without blocking API responsiveness.
- **Real-Time Streaming (SSE):** Event streams provide full execution traceability via standard SSE endpoints featuring `Last-Event-ID` support for automatic reconnects and zero event loss.
- **Next.js Research Workbench:** An interactive dashboard featuring an auto-scrolling event timeline, HITL source approval panel, interactive citation-to-source highlighting, *Re-run*, *Edit & Re-run*, *Hide Failed* runs, and a single-click **+ New Mission** workspace.

---

## System Architecture & Pipeline Flow

### System Architecture Diagram

```text
+------------------------------------------------------------------------------------+
|                                 NEXT.JS WORKBENCH                                  |
|              (Interactive Control Panel, Live Timeline, Dynamic RAG)               |
+------------------------------------------+-----------------------------------------+
                                           |  HTTP / SSE (Port 3000 -> 8000)
                                           v
+------------------------------------------------------------------------------------+
|                                  FASTAPI GATEWAY                                   |
|                (Mission Control, SSE Dispatcher, Pipeline Trigger)                 |
+------------------------------------------+-----------------------------------------+
                                           |
                                           v
+------------------------------------------------------------------------------------+
|                                 ARQ WORKER ENGINES                                 |
|  +------------------------------------------------------------------------------+  |
|  |                           LANGGRAPH ORCHESTRATION                            |  |
|  |                                                                              |  |
|  | [Plan] ---> [MCP Search] ---> [HITL Pause] ---> [Docling PDF Parsing]        |  |
|  |                                                              |               |  |
|  |                                                              v               |  |
|  | [Verified Report] <--- [Critic] <--- [Theorize] <--- [Hybrid Vector/Lexical] |  |
|  |                            |             ^                                   |  |
|  |                            +- Rejection -+                                   |  |
|  |                                                                              |  |
|  +------------------------------------------------------------------------------+  |
+------------+----------------------------+----------------------------+-------------+
             |                            |                            |
             v                            v                            v
+--------------------------+ +--------------------------+ +--------------------------+
| REDIS STREAMS            | | POSTGRESQL 16            | | MCP TOOLS SERVER         |
| (SSE Event Pub/Sub       | | (pgvector/tsvector,      | | (Port 8003: ArXiv,       |
| & Worker State)          | | AsyncPostgres)           | | OpenAlex, Web)           |
+--------------------------+ +--------------------------+ +--------------------------+
```

### End-to-End Pipeline Execution Flow

1. **Mission Planning (Plan):** The Fast Tier Agent receives the research objective, decomposes it into structured domain queries, and constructs execution parameters.
2. **Literature Discovery (MCP Search):** The orchestrator dispatches tools to the MCP server (port `8003`), querying ArXiv, Semantic Scholar, and OpenAlex. Results are cached in Redis.
3. **Human-in-the-Loop Intercept (HITL Review):** If enabled, the execution enters `awaiting_review`. The pipeline yields control back to the UI, allowing the user to select, remove, or manually add document URLs.
4. **Parsing & Hybrid Indexing (Hybrid RAG):** Approved documents are fetched and parsed via IBM Docling. Chunked text is converted to vectors via `gemini-embedding-2` and committed to PostgreSQL alongside `tsvector` document vectors.
5. **Synthesis & Hypothesis Generation (Synthesize / Theorize):** The Fast Tier synthesizes core findings while the Reasoning Tier generates non-obvious hypotheses, generating strict citations for every factual statement.
6. **Deterministic Verification (Verification Gate):** The `verification.py` engine extracts cited IDs and verifies them against raw database rows, asserting citation validity and text alignment.
7. **Adversarial Critique Loop (Critic):** The Reasoning Tier audits the verified output for structural completeness, logical consistency, and empirical depth. If deficiencies are found, the state increments its retry counter and returns to the synthesis node with targeted instructions.
8. **Final Delivery (Verified Report):** Upon passing verification and critique, the state locks, records final execution metrics, and dispatches the complete report to the workbench via SSE.

---

## Tech Stack & Architecture Matrix

| Layer | Technology | Role / Notes |
| --- | --- | --- |
| **Orchestration** | LangGraph | Stateful `StateGraph` execution, checkpointing, cyclic routing, and HITL pauses. |
| **Agent Framework** | PydanticAI 2.x | Type-safe structured outputs, agent tool binding, and multi-model abstraction. |
| **Tool Protocol** | MCP Python SDK | Model Context Protocol server delivering unified access to external search APIs. |
| **LLM Engine** | Gemini 4 (Hydrogen & Carbon) | Hydrogen for low-latency planning/synthesis; Carbon for reasoning/critique. |
| **Document Processing** | IBM Docling | Layout-aware PDF structure extraction, Markdown conversion, and table parsing. |
| **Database & Search** | PostgreSQL 16 + `pgvector` + `tsvector` | Hybrid store combining HNSW vector cosine similarity and GIN lexical BM25-style search. |
| **Async & Streaming** | Redis 7 + ARQ + Redis Streams | Job queueing, non-blocking execution, state caching, and SSE event streaming. |
| **Backend API** | FastAPI | Async HTTP engine, SSE stream handlers, and mission management endpoints. |
| **Frontend UI** | Next.js 14 + TypeScript | React Server Components, Tailwind CSS, real-time SSE stream renderer, and citation viewer. |
| **Tooling & Test** | uv + Ruff + Pytest + Jest | Python package management, linting, formatting, and unit/integration/component testing suites. |

---

## Repository Structure

```text
synapse-2.0/
├── apps/
│   ├── api/                   # FastAPI Application & Orchestration Engine
│   │   ├── app/
│   │   │   ├── agents/        # PydanticAI Agent definitions (Planner, Synthesizer, Critic)
│   │   │   ├── core/          # Core configuration, database clients, and security
│   │   │   ├── db/            # SQLAlchemy models, migrations, pgvector/tsvector schemas
│   │   │   ├── graph/         # LangGraph StateGraph, nodes, edges, and checkpointers
│   │   │   ├── services/      # Docling parser, embedding generator, RRF search engine
│   │   │   ├── verification/  # Pure-Python deterministic citation verification engine
│   │   │   └── main.py        # FastAPI entry point & SSE route handlers
│   │   ├── tests/             # Pytest test suite (32 tests covering unit & integration)
│   │   ├── alembic/           # Database migration scripts
│   │   └── pyproject.toml     # Backend dependencies managed via uv
│   └── web/                   # Next.js Workbench Application
│       ├── app/               # App router, mission dashboards, SSE hooks
│       ├── components/        # UI components (Timeline, CitationViewer, HITLPanel)
│       ├── package.json       # Frontend dependencies
│       └── tsconfig.json      # TypeScript configuration
├── packages/
│   └── mcp-research-tools/    # Standalone HTTP Model Context Protocol Server
│       ├── src/               # ArXiv, Semantic Scholar, OpenAlex, Web tool modules
│       ├── server.py          # MCP Server running on port 8003
│       └── pyproject.toml
├── infra/
│   ├── docker-compose.yml     # Infrastructure services (PostgreSQL 16 pgvector + Redis 7)
│   └── init-db.sql            # Database initialization scripts (extensions setup)
├── .env.example               # Comprehensive environment template
├── .gitignore                 # Global git exclusion rules
├── ARCHITECTURE.md            # Deep-dive system architecture documentation
└── README.md                  # Project documentation
```

---

## Quick Start & Local Setup

### Prerequisites

Ensure the following tools are installed on your system before proceeding:

- **Python:** 3.12 or higher
- **Python Package Manager:** [`uv`](https://docs.astral.sh/uv/) (`pip install uv` or via system package manager)
- **Node.js:** 20.0.0 or higher
- **Container Runtime:** Docker Desktop or Podman
- **API Key:** Google AI Studio `GEMINI_API_KEY` ([Get Key Here](https://aistudio.google.com/app/apikey))

### Step 1: Environment & Infrastructure Configuration

1. Clone the repository and navigate to the project root:

   ```bash
   git clone https://github.com/your-org/synapse-2.0.git
   cd synapse-2.0
   ```

2. Copy the default environment template:

   ```bash
   cp .env.example .env
   ```

3. Open `.env` and enter your credentials:

   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   POSTGRES_SERVER=localhost
   POSTGRES_PORT=5432
   POSTGRES_DB=synapse
   POSTGRES_USER=postgres
   POSTGRES_PASSWORD=postgres
   REDIS_URL=redis://localhost:6379/0
   MCP_SERVER_URL=http://localhost:8003
   ```

   > [!WARNING]
   > Never commit your `.env` file. See [Security & Git Hygiene Notes](#security--git-hygiene-notes).

4. Spin up the infrastructure containers (PostgreSQL with `pgvector` and Redis 7):

   ```bash
   docker compose -f infra/docker-compose.yml up -d
   ```

### Step 2: Database Initialization & Model Pre-Caching

1. Install backend dependencies using `uv`:

   ```bash
   cd apps/api
   uv sync
   ```

2. Run Alembic migrations to construct database tables, vector indexes, and lexical text search indices:

   ```bash
   uv run alembic upgrade head
   ```

3. *(Optional)* Pre-cache local IBM Docling parsing models to avoid download delays during the initial run:

   ```bash
   uv run docling-tools models download
   ```

### Step 3: Launch Services

Launch the four core system processes in separate terminal windows (each starting from the project root).

**Terminal 1 — MCP Tool Server (Port 8003)**

```bash
cd packages/mcp-research-tools
uv run python server.py
```

**Terminal 2 — ARQ Background Worker**

```bash
cd apps/api
uv run arq app.worker.WorkerSettings
```

**Terminal 3 — FastAPI Gateway (Port 8000)**

```bash
cd apps/api
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 4 — Next.js Research Workbench (Port 3000)**

```bash
cd apps/web
npm install
npm run dev
```

### Step 4: Run a Test Research Mission

1. Open your browser and navigate to <http://localhost:3000>.
2. Enter a research objective (e.g., *"Investigate quantum coherence preservation in topological qubits using active error correction"*).
3. Select an execution profile (toggle **Enable HITL** to manually inspect candidates, or **Opt-in Fast PDF** for accelerated document ingestion).
4. Click **Start Research Mission**.
5. Observe real-time state transitions, step through HITL approvals, view the automated citation verification output, and inspect the final structured synthesis document.

---

## Running Tests & Quality Checks

Synapse 2.0 enforces strict code quality standards across backend engines and frontend user interface components.

### Backend Verification (Python Suite)

Run Ruff linting and execute the full unit and integration test suite:

```bash
cd apps/api

# Run static analysis and lint checks
uv run ruff check app tests

# Execute full Pytest suite (32 unit & integration tests)
uv run pytest -v
```

### Frontend Verification (TypeScript Suite)

Validate type safety and run component test suites:

```bash
cd apps/web

# Execute TypeScript compiler checks
npm run typecheck

# Run Jest component tests (9 unit tests)
npm test
```

---

## Engineering Challenges & Hardening Highlights

During the development of Synapse 2.0, several complex integration challenges were solved to achieve production resilience:

- **PydanticAI 2.x Model Invocation Patterns:** Standardized model string identifiers across all agents using explicit `google:` prefixes (`google:gemini-4-hydrogen`) and refactored token usage parsing to conform to the updated `.usage` object properties.
- **Vector Collapsing Mitigation in `gemini-embedding-2`:** Discovered that multi-chunk list inputs to the embedding API were aggregating into single mean vectors. Resolved by explicitly wrapping each text chunk inside individual `types.Content` structures, ensuring 1:1 vector generation integrity across large document batches.
- **Gemini Free-Tier Capacity Spikes:** Mitigated upstream `503 Service Unavailable` errors during high-load periods by decorating all LLM calls with `tenacity` exponential backoff strategies combined with strict 60-second execution boundaries via `asyncio.wait_for()`.
- **Docling Execution Acceleration:** Addressed high initial PDF parsing latencies by implementing a local model pre-caching mechanism and adding an opt-in toggle within the Next.js workbench UI to select between lightweight text extraction and full layout-aware PDF reconstruction.
- **Test Environment Isolation:** Corrected state leakage in `test_phase1.py` by implementing isolated transaction rollbacks and dynamic database fixture resets between test runs.
- **Workbench UX Resilience:** Upgraded the Next.js stream client to support seamless reconnection, dynamic auto-scrolling log streams, inline retry handlers, and citation-to-source side-by-side highlighting.

For detailed root-cause analyses and code fixes, refer to the companion document: *Synapse 2.0 — Engineering Challenges, Errors & Resolutions Log*.

---

## Roadmap (Phase 7-8)

The upcoming engineering roadmap for Synapse 2.0 includes:

- [ ] **Cross-Provider Model Failover:** Implement `FallbackModel` chains using Groq and OpenRouter to ensure continuous operation during upstream API outages.
- [ ] **Graph RAG Integration:** Deploy Neo4j knowledge graph persistence to enable cross-paper entity extraction and interactive visual network navigation via React Flow.
- [ ] **Multi-Format Export Engine:** Add one-click export capabilities for completed dossiers into Markdown, JSON-LD, and fully formatted BibTeX reference files.
- [ ] **Observability & Evaluation Gates:** Integrate Langfuse OpenTelemetry tracing and automated continuous evaluation checks using RAGAS and DeepEval frameworks.
- [ ] **Cloud Native Deployment:** Provide production-ready multi-stage Dockerfiles, Helm charts, and Terraform modules for AWS EKS and GCP GKE deployments.

---

## Security & Git Hygiene Notes

Maintainers and contributors must strictly follow these security practices:

- **Environment Variables:** Never commit `.env` files or exposed credentials to source control. Ensure `.env` is listed in all `.gitignore` manifests.
- **Secret Management:** Production deployments must source credentials from secure stores such as AWS Secrets Manager, HashiCorp Vault, or GCP Secret Manager.
- **Credential Rotation:** If an API key is accidentally exposed during local testing, revoke and rotate the secret immediately before pushing code to public repositories.
