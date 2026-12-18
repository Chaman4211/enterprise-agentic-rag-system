# ⚡ Enterprise Agentic RAG System

<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=700&size=28&duration=2800&pause=900&color=58A6FF&center=true&vCenter=true&width=900&height=65&lines=Enterprise+Agentic+RAG+System;Autonomous+AI+%26+Knowledge+Systems;Semantic+Search+%7C+Vector+Databases;Building+Intelligent+Agentic+Workflows" alt="Animated project title" />

<p>
  <strong>From Research Papers to Intelligent Knowledge Retrieval</strong>
</p>

<p>
  An enterprise-oriented Agentic Retrieval-Augmented Generation system
  built through data engineering, semantic search, vector databases,
  and autonomous AI workflows.
</p>

<br/>

<a href="https://github.com/Chaman4211/enterprise-agentic-rag-system">
  <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub Repository"/>
</a>
<img src="https://img.shields.io/badge/Parallax%20Labs-Cohort%204-8957E5?style=for-the-badge" alt="Parallax Labs Cohort 4"/>
<img src="https://img.shields.io/badge/Track-B%20%7C%20Autonomous%20Agents-6F42C1?style=for-the-badge" alt="Track B"/>
<img src="https://img.shields.io/badge/Week%205-Implemented-238636?style=for-the-badge" alt="Week 5 Implemented"/>
<img src="https://img.shields.io/badge/Tests-164%20Passed-success?style=for-the-badge&logo=pytest" alt="Tests"/>

<br/><br/>

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20Compatible-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Database-FF6F61?style=flat-square)](https://www.trychroma.com/)
[![Sentence Transformers](https://img.shields.io/badge/Sentence--Transformers-Embeddings-8A2BE2?style=flat-square)](https://www.sbert.net/)
[![Linux](https://img.shields.io/badge/Linux-Ubuntu-FCC624?style=flat-square&logo=linux&logoColor=black)](https://ubuntu.com/)
[![GitHub](https://img.shields.io/badge/Version%20Control-Git-181717?style=flat-square&logo=git&logoColor=white)](https://git-scm.com/)

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&height=3&color=0:58A6FF,50:8957E5,100:22C55E" width="100%" alt="Gradient divider"/>

</div>

## 🧠 01. Project Overview

The **Enterprise Agentic RAG System** is an AI engineering project developed as part of **Parallax Labs Cohort 4 — AI/ML Engineer Internship, Track B: Autonomous Agentic Systems**.

The objective is to build an enterprise-oriented Retrieval-Augmented Generation system capable of retrieving relevant information from a technical knowledge base and progressively supporting multi-step agent workflows.

Instead of depending entirely on a language model's internal knowledge, the system uses an external document knowledge base to retrieve relevant information and provide grounded context for AI-generated responses.

The development follows a six-week engineering roadmap, beginning with large-scale data ingestion and progressing toward semantic retrieval, agent orchestration, evaluation, and deployment.

### 🎯 Core Objectives

- Build a reliable technical-document ingestion pipeline.
- Process thousands of research papers.
- Implement token-aware semantic document chunking.
- Generate dense vector embeddings.
- Store and retrieve document chunks using ChromaDB.
- Benchmark embedding and retrieval performance.
- Develop autonomous workflows using LangGraph.
- Implement retrieval correction and query reformulation.
- Expose the system through a streaming FastAPI service.
- Evaluate retrieval quality, response fidelity, and system performance.

---

## 📊 02. Project at a Glance

<div align="center">

| Metric | Current Result |
|:---|---:|
| Research documents processed | **5,965** |
| Total corpus tokens | **94.58 Million** |
| Indexed document chunks | **527,103** |
| Embedding dimensions | **384** |
| Embedding throughput | **33.94 chunks/sec** |
| Average retrieval latency | **8.42 ms** |
| Retrieval P95 latency | **10.41 ms** |
| Automated tests passing | **164** |

<br/>

<img src="https://img.shields.io/badge/5,965-Documents-2563EB?style=for-the-badge"/>
<img src="https://img.shields.io/badge/527K+-Vector%20Chunks-7C3AED?style=for-the-badge"/>
<img src="https://img.shields.io/badge/8.42%20ms-Retrieval%20Latency-16A34A?style=for-the-badge"/>

</div>

---

## 🗺️ 03. Development Progress

<div align="center">

| Milestone | Status |
|:---|:---:|
| Week 01 — Data Ingestion & Preprocessing | ✅ Completed |
| Week 02 — Semantic Chunking & Vector Database | ✅ Completed |
| Week 03 — LLM Integration & Function Calling | ✅ Completed |
| Week 04 — Agentic Workflows & LangGraph | ✅ Completed |
| Week 05 — Streaming API & System Evaluation | ✅ Completed |
| Week 06 — Integration & Deployment | ⏳ Upcoming |

<br/>

<img src="https://img.shields.io/badge/Development%20Milestones-5%2F6%20Completed-238636?style=for-the-badge" alt="Development milestone progress: 5 of 6 completed"/>

<sub>Five of six development milestones implemented.</sub>

</div>

---

## 🏗️ 04. System Architecture

### Current Implementation — Weeks 1 to 5

The implemented system includes document collection, preprocessing, token-aware chunking, embedding generation, persistent vector storage, semantic retrieval, Groq-backed LLM integration, validated tool calling, input guardrails, a LangGraph-based Corrective RAG workflow, an asynchronous FastAPI service with Server-Sent Events (SSE), and an automated evaluation framework.

```mermaid
flowchart TD
    A["📚 Hugging Face arXiv Dataset"] --> B["Authenticated Streaming"]
    B --> C["Raw Research Documents"]
    C --> D["🧹 Data Preprocessing"]
    D --> E["Validated Parquet Dataset"]
    E --> F["✂️ Token-Aware Chunking"]
    F --> G["🧠 Sentence Transformer Embeddings"]
    G --> H[("🗄️ ChromaDB")]
    H --> I["🔎 Semantic Retrieval"]
    I --> J["Relevant Document Chunks"]

    U["User Research Query"] --> K["Input Guardrails"]
    K --> L["LangGraph Corrective RAG"]
    L --> M["Document Grading"]
    M --> N{"Relevant Documents?"}
    N -->|No| O["Query Rewriting"]
    O --> I
    N -->|Yes| P["LLM Answer Generation"]
    P --> Q["FastAPI SSE Streaming"]
    Q --> R["Grounded AI Response"]

    K1["Automated Tests"] --> D
    K1 --> F
    K1 --> I
    K1 --> K
    K1 --> L
    K1 --> Q

    style A fill:#1d4ed8,color:#fff
    style E fill:#164e63,color:#fff
    style H fill:#6d28d9,color:#fff
    style J fill:#15803d,color:#fff
    style L fill:#6d28d9,color:#fff
    style Q fill:#0369a1,color:#fff
    style R fill:#15803d,color:#fff
```

### Target Architecture — Complete Six-Week System

The following architecture represents the planned end-to-end system. The current implementation includes the LangGraph Corrective RAG workflow, evaluation framework, and streaming API. Final integration and deployment remain part of Week 6.

<div align="center">

<img src="docs/architecture-flow.svg" width="100%" alt="Enterprise Agentic RAG architecture"/>

<sub>Target architecture across the six-week development roadmap.</sub>

</div>

```mermaid
flowchart TD
    A["Technical Knowledge Sources"] --> B["Document Ingestion"]
    B --> C["Preprocessing & Chunking"]
    C --> D["Embedding Generation"]
    D --> E[("ChromaDB Vector Store")]

    F["User Query"] --> G["LangGraph Agent"]
    G --> H["Query Analysis"]
    H --> I["Semantic Retrieval"]
    I --> E
    E --> J["Retrieved Context"]

    J --> K{"Retrieval Quality"}
    K -->|Relevant| L["LLM Response Generation"]
    K -->|Needs Improvement| M["Query Reformulation"]
    M --> I

    G --> N["Tool Execution"]
    L --> O["FastAPI Streaming"]
    N --> O
    O --> P["Grounded AI Response"]

    style G fill:#6d28d9,color:#fff
    style E fill:#0369a1,color:#fff
    style P fill:#15803d,color:#fff
```

---

## 📚 05. Week 1 — Data Ingestion & Preprocessing

<details open>
<summary><strong>✅ Completed — Data Foundation</strong></summary>

### Dataset Source

**Common Pile — arXiv Papers**

[Explore the Hugging Face dataset](https://huggingface.co/datasets/common-pile/arxiv_papers)

| Property | Details |
|:---|:---|
| Provider | Hugging Face Datasets |
| Dataset | `common-pile/arxiv_papers` |
| Split | `train` |
| Collection method | Authenticated streaming |
| Raw format | Compressed JSONL |
| Processed format | Apache Parquet |
| Raw records | 6,000 |
| Accepted records | 5,965 |

### Processing Results

| Metric | Verified Result |
|:---|---:|
| Raw documents collected | 6,000 |
| Unique raw document IDs | 6,000 |
| Processed documents | 5,965 |
| Filtered documents | 35 |
| Invalid JSON records | 0 |
| Duplicate processed IDs | 0 |
| Missing text records | 0 |
| Non-English processed records | 0 |

### Preprocessing Implementation

Location: `src/preprocessing.py`

Implemented operations:

1. Unicode normalization using NFKC.
2. HTML markup removal.
3. Script and style element removal.
4. Whitespace normalization.
5. English-language detection and filtering.
6. Minimum text length validation.
7. Metadata preservation.
8. Efficient language detection using the first 1,000 characters.
9. Preservation of LaTeX mathematical expressions.

### Output Dataset

`data/processed/clean_corpus.parquet`

| Column | Description |
|:---|:---|
| `id` | Original document ID |
| `text` | Cleaned document text |
| `source` | Document source |
| `created` | Original creation information |
| `added` | Dataset addition information |
| `language` | Detected language |
| `text_length` | Cleaned text length |
| `license` | Original license information |
| `url` | Available document URL |
| `metadata_json` | Preserved metadata |

</details>

---

## ✂️ 06. Week 2 — Semantic Chunking & Vector Database

<details open>
<summary><strong>✅ Completed — Full Corpus Indexed and Benchmarked</strong></summary>

Week 2 transforms the processed research corpus into a searchable vector database.

### 6.1 Token Length Profiling

Before chunking, all 5,965 documents were analyzed using the tokenizer associated with:

[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

| Metric | Result |
|:---|---:|
| Documents profiled | 5,965 |
| Total tokens | 94,581,270 |
| Mean tokens/document | 15,856 |
| Median tokens/document | 10,696 |
| 75th percentile | 18,711 |
| 90th percentile | 30,372 |
| 95th percentile | 42,686 |
| 99th percentile | 76,110 |
| Maximum document length | 1,097,032 |
| Documents exceeding 254 content tokens | 99.93% |

This profiling established the need for token-aware chunking rather than embedding entire documents directly.

### 6.2 Token-Aware Chunking

Implementation: `src/chunking.py`

| Configuration | Value |
|:---|---:|
| Chunk size | 220 tokens |
| Overlap | 40 tokens |
| Stride | 180 tokens |
| Model maximum sequence length | 256 tokens |
| Embedding dimension | 384 |

Features:

- Hugging Face fast-tokenizer offsets.
- Original-text slicing instead of decoding token IDs.
- Overlapping chunks for contextual continuity.
- Preservation of punctuation and mathematical expressions.
- Chunk indices and token-position metadata.
- Token-count validation.

### 6.3 Embedding Generation

Model: `sentence-transformers/all-MiniLM-L6-v2`

| Benchmark Metric | Result |
|:---|---:|
| Benchmark sample | 256 chunks |
| Warm-up chunks | 8 |
| Measured chunks | 248 |
| Batch size | 16 |
| Embedding duration | 7.31 seconds |
| Throughput | 33.94 chunks/second |
| Estimated full-corpus embedding time | ~4.31 hours |

The full-corpus time is an extrapolation from the sample benchmark, not a measured end-to-end ingestion duration.

### 6.4 Persistent Vector Database

Implementation: `src/vector_store.py`

| Configuration | Value |
|:---|:---|
| Vector database | ChromaDB |
| Collection | `agentic_rag_chunks` |
| Distance metric | Cosine |
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimensions | 384 |
| Persistence | Local disk |
| Database directory | `data/chroma/` |

### 6.5 Full Corpus Ingestion

Implementation: `scripts/ingest_vector_store.py`

### 📊 Verified Ingestion Results

| Metric | Result |
|:---|---:|
| Documents ingested | 5,965 |
| Total indexed chunks | 527,103 |
| Average chunks/document | 88.37 |
| Ingestion duration | 300.11 minutes |
| Peak resident memory | ~2.19 GB |
| Peak memory high-water mark | ~2.32 GB |

The complete corpus was embedded and persisted in ChromaDB.

**Reliability features:**

- Deterministic chunk identifiers.
- Resumable ingestion.
- Progress checkpointing.
- Atomic checkpoint writes.
- Recovery from partially ingested documents.
- Persistent vector storage.

### 6.6 Semantic Retrieval

Implementation: `src/retrieval.py`

The retrieval pipeline:

1. Accepts a natural-language query.
2. Generates a query embedding using the same embedding model.
3. Searches ChromaDB using cosine distance.
4. Returns the most relevant document chunks.
5. Includes document metadata, distance, and similarity score.

Similarity is calculated as `1 - distance`. It is a ranking signal, not a calibrated probability.

### 6.7 Retrieval Benchmark

Ten research-related queries were evaluated with three repetitions each.

| Metric | Result |
|:---|---:|
| Unique queries | 10 |
| Repetitions per query | 3 |
| Measured operations | 30 |
| Average latency | 8.42 ms |
| Median latency | 8.12 ms |
| P95 latency | 10.41 ms |
| Minimum latency | 7.20 ms |
| Maximum latency | 10.45 ms |

Latency includes query embedding and ChromaDB search. Model loading is excluded.

**Retrieval observations:**

- Stronger matches were observed for reinforcement learning, speech recognition, word embeddings, information retrieval, and question answering.
- Transformer self-attention and graph neural network queries showed weaker results.
- GAN-related retrieval needs improvement.
- Some queries returned multiple chunks from the same document.

These results establish a baseline for future retrieval optimization.

### 6.8 Week 2 Deliverables

```text
src/
├── preprocessing.py
├── chunking.py
├── vector_store.py
└── retrieval.py

scripts/
├── profile_token_lengths.py
├── estimate_chunks.py
├── benchmark_embeddings.py
├── ingest_vector_store.py
├── test_live_retrieval.py
└── benchmark_retrieval.py

tests/
├── test_preprocessing.py
├── test_chunking.py
└── test_retrieval.py
```

</details>

---

## 🤖 07. Week 3 — LLM Integration & Function Calling

<details open>
<summary><strong>✅ Completed — Autonomous Tool-Calling Foundation</strong></summary>

Week 3 adds LLM integration and native function calling to the existing retrieval system. The agent can receive a query, select an available tool, validate its arguments, execute it, and use the result as context for its response.

### 7.1 LLM Integration

Implementation: `src/llm_client.py`

- Groq API integration.
- Configurable primary and fallback models.
- Native function/tool-calling support.
- Configured request timeout and bounded primary-to-fallback handling for retryable connection, timeout, rate-limit, and transient server failures.
- Context-length error detection with a single reduced-context retry; non-retryable request errors are surfaced instead of repeatedly calling the API.

| Role | Configured model |
|:---|:---|
| Primary | `qwen/qwen3.8-27b` |
| Fallback | `openai/gpt-oss-20b` |

### 7.2 Agent Tools

Implementation: `src/tools.py`

| Tool | Purpose |
|:---|:---|
| `retrieve_papers` | Retrieves relevant research-paper chunks from ChromaDB |
| `calculate` | Performs mathematical calculations |
| `search_paper_metadata` | Searches research-paper metadata |

### 7.3 Pydantic Tool Schemas

Implementation: `src/tool_schemas.py`

Tool arguments are defined and validated with Pydantic schemas before execution, providing structured inputs and type validation.

### 7.4 Agent Workflow

Implementation: `src/agent.py`

1. Receives a user query.
2. Applies input guardrails.
3. Sends the query and available tool definitions to the LLM.
4. Processes the model response and requested tool call.
5. Validates tool arguments.
6. Executes the selected tool.
7. Returns validated tool output to the model as a tool message.
8. Produces the final response.

Malformed JSON, non-object arguments, unknown tools, and schema-validation failures are caught and returned as bounded tool error messages. Tool execution is limited by a maximum number of rounds, duplicate calls are not repeated, and tool output is truncated before it can consume an unbounded amount of context.

If the provider rejects a request for exceeding its context window, the client identifies the token-budget error. The agent retries once with older conversation/tool context compacted and a reduced completion-token allowance. If the reduced request still exceeds the provider limit, the error is surfaced rather than entering an endless retry loop.

```mermaid
flowchart TD
    A[User Query] --> B[Guardrails]
    B --> C[LLM Client]
    C --> D{Tool Call?}
    D -->|Yes| E[Pydantic Validation]
    E --> F[Execute Tool]
    F --> G[Tool Result]
    G --> C
    D -->|No| H[Final Response]
    C --> H
```

### 7.5 Guardrails

Implementation: `src/guardrails.py`

- Prompt-injection detection.
- Rejection of unsupported or off-topic requests.
- Input validation before agent execution.
- Tool arguments validated against strict Pydantic schemas before execution.

### 7.6 Title-Aware Retrieval Context

Implementation: `src/chunking.py`

Paper titles are included in embedding text when available, using the format:

```text
Title: Research Paper Title | Original Chunk Text
```

The extracted title is also retained as chunk metadata when available, providing additional paper-level context during retrieval.

### 7.7 Memory Profiling

The project uses `psutil` to monitor process memory, including current resident set size (RSS) and peak resident memory usage.

### 7.8 Environment Configuration

The local `.env` file supplies the model configuration. The recommended primary and fallback settings are:

```env
GROQ_API_KEY=
GROQ_MODEL=qwen/qwen3.8-27b
GROQ_FALLBACK_MODEL=openai/gpt-oss-20b
```

Keep the actual API key in the local `.env` file. Do not commit secrets.

### 7.9 Week 3 Validation

The Week 3 tests cover primary/fallback model selection, retryable HTTP failures including request timeouts and rate limits, context-budget error detection, dynamic tool execution, malformed JSON and invalid tool arguments, prompt-injection rejection, off-topic rejection, and bounded context-overflow recovery.

Run the tests and lint checks:

```bash
conda run --no-capture-output -n agentic-rag pytest -q
conda run --no-capture-output -n agentic-rag ruff check .
```

</details>

---

## 🧭 Week 4 — Agentic Workflows & LangGraph

<details open>
<summary><strong>✅ Completed — Corrective RAG Workflow</strong></summary>

Week 4 introduces a stateful Corrective Retrieval-Augmented Generation workflow using LangGraph. The graph evaluates retrieved documents and can reformulate the query when the initial retrieval is not sufficiently relevant.

### Graph Implementation

Implementation: `src/crag_graph.py`

- Typed agent state tracks conversation messages, original and current queries, retrieved documents, iteration count, tool logs, relevance decisions, and the final answer.
- LangGraph nodes handle retrieval, document grading, query rewriting, answer generation, and fallback responses.
- Conditional routing sends relevant documents to generation and insufficient results through query reformulation and retrieval again.
- Retrieval cycles are bounded to a maximum of three iterations.
- Retrieval, grading, rewriting, and generation failures are handled with controlled error responses or fallback behavior.

### Checkpointing and Conversation State

The graph uses LangGraph `MemorySaver` checkpointing by default. Conversation state is maintained across invocations that reuse the same thread ID while the process remains running. This is in-memory persistence, not durable storage across process restarts.

### Validation

Implementation: `tests/test_crag_graph.py`

Tests cover relevant retrieval, query rewriting, maximum iteration limits, fallback behavior, thread-based memory, prompt-injection rejection, and retrieval, grading, and rewriting failures.

The graph tests use mocked LLM and retrieval dependencies, so they do not require live API calls or vector database access.

</details>

---

## ⚡ Week 5 — Streaming API & System Evaluation

<details open>
<summary><strong>✅ Completed — FastAPI Service, SSE Streaming & Evaluation</strong></summary>

Week 5 wraps the compiled LangGraph Corrective RAG agent in an asynchronous FastAPI web service and adds an automated evaluation framework.

### 5.1 FastAPI Service

Implementation: `src/api.py`

The API is created through `create_app()` and provides the following endpoints:

| Method | Endpoint | Purpose |
|:---|:---|:---|
| GET | `/api/health` | Health check |
| POST | `/api/chat` | Submit a query and receive the completed answer |
| POST | `/api/chat/stream` | Stream agent events using Server-Sent Events |

The chat endpoints accept JSON requests containing `message` and an optional `thread_id`.

Request validation enforces message and thread ID length limits.

The regular chat endpoint executes the synchronous graph invocation in a worker thread to avoid blocking the asynchronous request handler.

### 5.2 Server-Sent Events (SSE)

The streaming endpoint returns `text/event-stream` responses.

Implementation: `src/crag_graph.py`

The streaming workflow provides:

- `status` events for agent progress, including document grading and query rewriting.
- `token` events containing generated answer text.
- `final` events containing the completed answer.
- `error` events when a request fails.
- `done` events when the stream completes successfully.

The graph uses the LLM streaming interface for token generation during streaming requests. Normal synchronous `ask()` calls continue to use the completion interface.

### 5.3 API Request Example

Regular chat request:

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"How does LoRA work?","thread_id":"demo"}'
```

Streaming chat request:

```bash
curl -N -X POST http://localhost:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message":"Explain transformer self-attention.","thread_id":"stream-demo"}'
```

Health check:

```bash
curl http://localhost:8000/api/health
```

### 5.4 Automated Evaluation Dataset

Dataset: `data/evaluation/week5_cases.json`

The evaluation dataset contains 30 test cases across four categories.

| Category | Cases |
|:---|---:|
| Simple | 8 |
| Multi-hop | 8 |
| Ambiguous | 7 |
| Adversarial | 7 |
| **Total** | **30** |

Each test case includes:

- Unique case ID.
- User query.
- Evaluation category.
- Expected behavior.
- Curated query-specific relevance terms.

### 5.5 Evaluation Metrics

Implementation: `src/evaluation.py`

Runner: `scripts/evaluate_week5.py`

The evaluation framework calculates the following metrics:

| Metric | Measurement |
|:---|:---|
| Retrieval precision@3 | Fraction of retrieved documents matching at least one curated relevance term |
| Hallucination rate | Rate of unsupported bracketed chunk citations |
| Average tool execution time | Mean recorded retrieval-operation duration |
| Average end-to-end latency | Mean wall-clock duration of complete agent requests |
| Failed cases | Number of evaluation requests that raised errors |

**Metric limitations:**

- Retrieval precision uses curated lexical relevance terms as an automated relevance proxy.
- Hallucination rate checks whether bracketed citations refer to retrieved chunk IDs. It is a citation-grounding proxy, not a complete semantic factuality evaluation.
- Tool execution time averages retrieval-operation durations only. LLM grading, rewriting, and generation durations are excluded.
- End-to-end latency measures the complete `ask()` request duration.
- A case is marked degraded when it completes after one or more recovered internal node failures; internal failure counts are node-level events, not unique cases.

### 5.6 Recorded Evaluation Snapshot

The recorded 30-case run produced the following results:

| Metric | Recorded result |
|:---|---:|
| Retrieval precision@3 | 0.7681 (23 cases scored) |
| Unsupported citation rate (proxy) | 0.0000 |
| Average retrieval-tool execution time | 111.65 ms |
| Average end-to-end latency | 15,282.73 ms |
| Unexpected failed cases | 0 |
| Expected guardrail refusals | 1 |
| Degraded cases | 18 |
| Recovered/internal node failures | 53 |

**Interpretation:** All 30 requests completed without an unexpected uncaught request error, but 18 cases recorded at least one recovered internal node failure. The 53 failures were predominantly provider rate-limit errors encountered during grading, query rewriting, or generation. Therefore, zero failed cases does not mean every case completed without degradation. The zero citation-proxy rate only indicates that the checker found no unsupported bracketed chunk IDs; it is not proof that every factual statement was correct.

This report was generated before the current Qwen-primary / GPT-OSS-20B-fallback configuration and the later quota-exhaustion handling changes. Treat it as a historical baseline, not a benchmark of the current model configuration.

### 5.7 Running the Evaluation

Run the complete 30-case evaluation:

```bash
python scripts/evaluate_week5.py
```

Run a smaller sample:

```bash
python scripts/evaluate_week5.py --limit 3
```

The evaluation uses the configured Groq models and the local ChromaDB retrieval system.

A working `.env`, processed corpus, and vector database are required for live evaluation.

### 5.8 Evaluation Reports

The evaluation runner generates:

```text
reports/
├── week5_evaluation.json
└── week5_evaluation.md
```

The JSON report contains aggregate metrics and individual case results.

The Markdown report provides a readable summary of evaluation results, category counts, methodology, limitations, and individual case performance.

### 5.9 Week 5 Testing

The test suite includes:

- FastAPI health endpoint tests.
- Regular chat endpoint tests.
- Request validation tests.
- SSE status and token event tests.
- Streaming error handling tests.
- LangGraph streaming behavior tests.
- Synchronous versus streaming generation tests.
- Evaluation metric tests.
- Evaluation dataset validation.

</details>

---

## ⚡ 08. Performance Benchmarks

<div align="center">

### Vector Database

<img src="https://img.shields.io/badge/527,103-Indexed%20Chunks-2563EB?style=for-the-badge"/>
<img src="https://img.shields.io/badge/5,965-Research%20Documents-7C3AED?style=for-the-badge"/>

### Retrieval Performance

<img src="https://img.shields.io/badge/8.42%20ms-Average%20Latency-16A34A?style=for-the-badge"/>
<img src="https://img.shields.io/badge/10.41%20ms-P95%20Latency-0891B2?style=for-the-badge"/>

### Embedding Performance

<img src="https://img.shields.io/badge/33.94-Chunks%2FSecond-F59E0B?style=for-the-badge"/>
<img src="https://img.shields.io/badge/384-Embedding%20Dimensions-9333EA?style=for-the-badge"/>

</div>

### Execution Environment

- Python 3.11.
- CPU-compatible PyTorch.
- Sentence Transformers.
- ChromaDB.
- Ubuntu Linux.

The pipeline and benchmarks were executed successfully without requiring dedicated GPU acceleration.

---

## 🧪 09. Testing & Validation

The project contains automated tests for preprocessing, chunking, retrieval, agent execution, guardrails, LLM integration, tools, LangGraph Corrective RAG workflows, FastAPI endpoints, SSE streaming, and evaluation metrics.

### Latest Complete Test Run

<div align="center">

<img src="https://img.shields.io/badge/164-Tests%20Passed-238636?style=for-the-badge&logo=pytest&logoColor=white"/>

```text
164 passed in 11.05s
```

</div>

Run the complete test suite:

```bash
python -m pytest -q
```

Run with detailed output:

```bash
python -m pytest -v
```

Compile project modules:

```bash
python -m compileall -q src scripts tests
```

### Test Coverage

- Text preprocessing, Unicode/HTML handling, and metadata preservation.
- Token-aware chunk generation, overlap, offsets, and title context.
- Vector-store configuration and semantic retrieval validation.
- Query and top-k validation.
- Agent tool-call cycles and final response handling.
- Tool argument parsing, strict schema validation, and safe calculator behavior.
- Prompt-injection and off-topic guardrails.
- LLM primary/fallback selection, timeout/rate-limit handling, and context-budget recovery.
- LangGraph retrieval, grading, rewriting, generation, and fallback workflows.
- FastAPI health and chat endpoints.
- Request validation and HTTP error handling.
- SSE status, token, final, and error events.
- Streaming generation and partial-stream failure handling.
- Evaluation dataset and metric calculations.

---

## 💻 10. Development Environment

### Verified Dependencies

| Component | Version |
|:---|:---|
| Python | 3.11.18 |
| PyTorch | 2.15.0+cpu |
| pandas | 3.1.1 |
| PyArrow | 26.0.1 |
| Sentence Transformers | 6.3.0 |
| ChromaDB | 1.5.9 |
| Transformers | 5.23.0 |
| Pytest | 9.2.0 |

The project uses Conda for environment management and CPU-compatible machine learning dependencies.

FastAPI, Uvicorn, HTTPX, and pytest-asyncio support the Week 5 asynchronous API and integration tests.

---

## 🚀 11. Getting Started

### Prerequisites

- Ubuntu/Linux or another supported operating system.
- Python 3.11.
- Conda.
- Git.
- Hugging Face account for dataset collection.
- Sufficient disk space for local datasets and vector storage.

### 11.1 Clone the Repository

```bash
git clone https://github.com/Chaman4211/enterprise-agentic-rag-system.git

cd enterprise-agentic-rag-system
```

### 11.2 Create the Environment

```bash
conda create -n agentic-rag python=3.11 -y

conda activate agentic-rag
```

### 11.3 Install Dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

### 11.4 Configure the LLM

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` and set your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=qwen/qwen3.8-27b
GROQ_FALLBACK_MODEL=openai/gpt-oss-20b
```

Keep the actual API key private. Do not commit `.env` or share API credentials.

The API and live evaluation require configured Groq credentials and the local ChromaDB database.

### 11.5 Run Tests

```bash
python -m pytest -q
```

### 11.6 Run the Week 5 API

Start the FastAPI service:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

The API is available at:

`http://localhost:8000`

Interactive API documentation:

`http://localhost:8000/docs`

Health check:

```bash
curl http://localhost:8000/api/health
```

### 11.7 Run the Week 5 Evaluation

Run all 30 evaluation cases:

```bash
python scripts/evaluate_week5.py
```

Run a smaller sample:

```bash
python scripts/evaluate_week5.py --limit 3
```

Evaluation reports are generated in the `reports/` directory.

The complete evaluation makes live LLM requests and may be affected by provider rate limits.

### 11.8 Explore the Week 2 Pipeline

Profile token lengths:

```bash
python scripts/profile_token_lengths.py
```

Estimate chunk counts:

```bash
python scripts/estimate_chunks.py
```

Benchmark embeddings:

```bash
python scripts/benchmark_embeddings.py
```

Run semantic retrieval:

```bash
python scripts/test_live_retrieval.py
```

Benchmark retrieval:

```bash
python scripts/benchmark_retrieval.py
```

**Important:** Full-corpus ingestion has already been completed in the development environment. The local ChromaDB database is stored in `data/chroma/` and is excluded from Git. Do not rerun full ingestion unnecessarily.

### 11.9 Dataset Collection and Preprocessing

For a fresh environment, the original Week 1 pipeline includes:

```bash
hf auth login
```

```bash
python scripts/collect_papers.py
python scripts/preprocess_dataset.py
python scripts/validate_dataset.py
```

The dataset collection and preprocessing scripts are retained as part of the original pipeline.

---

## 📁 12. Repository Structure

```text
enterprise-agentic-rag-system/
│
├── data/
│   ├── raw/
│   ├── processed/
│   │   └── clean_corpus.parquet
│   ├── evaluation/
│   │   └── week5_cases.json
│   └── chroma/                     # Local, Git-ignored database
│
├── scripts/
│   ├── collect_papers.py
│   ├── collect_more_papers.py
│   ├── ingest_dataset.py
│   ├── preprocess_dataset.py
│   ├── validate_dataset.py
│   ├── verify_env.py
│   ├── profile_token_lengths.py
│   ├── estimate_chunks.py
│   ├── benchmark_embeddings.py
│   ├── ingest_vector_store.py
│   ├── test_live_retrieval.py
│   ├── benchmark_retrieval.py
│   └── evaluate_week5.py
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── chunking.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── llm_client.py
│   ├── agent.py
│   ├── tools.py
│   ├── tool_schemas.py
│   ├── guardrails.py
│   ├── crag_graph.py
│   ├── api.py
│   └── evaluation.py
│
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   ├── test_vector_store.py
│   ├── test_title_context.py
│   ├── test_agent.py
│   ├── test_tools.py
│   ├── test_llm_client.py
│   ├── test_guardrails.py
│   ├── test_crag_graph.py
│   ├── test_api.py
│   └── test_evaluation.py
│
├── reports/
│   ├── week5_evaluation.json
│   └── week5_evaluation.md
│
├── notebooks/
├── docs/
│   └── architecture-flow.svg
│
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

*Raw/processed datasets, vector databases, and checkpoints are excluded from Git. Evaluation reports are generated locally under `reports/`; add them to version control only when you intentionally want to publish a particular report.*

---

## 🛠️ 13. Technology Stack

<div align="center">

| Category | Technology |
|:---|:---|
| Programming Language | Python 3.11 |
| Data Engineering | Pandas, PyArrow |
| Dataset Ingestion | Hugging Face Datasets |
| NLP & Tokenization | Hugging Face Transformers |
| Deep Learning | PyTorch |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Document Storage | Apache Parquet |
| Agent Orchestration | LangGraph |
| API Framework | FastAPI |
| ASGI Server | Uvicorn |
| Streaming | Server-Sent Events (SSE) |
| LLM Provider | Groq API |
| LLM Models | Configurable GPT-OSS primary/fallback models |
| Agent Tooling | Native function calling with Pydantic validation |
| Agent Safety | Input guardrails and bounded tool execution |
| Evaluation | Custom evaluation metrics and JSON/Markdown reports |
| Testing | Pytest, HTTPX, pytest-asyncio |
| Process Monitoring | psutil RSS and peak-memory profiling |
| Environment Management | Conda |
| Version Control | Git & GitHub |
| Operating System | Ubuntu Linux |

</div>

---

## 🔐 14. Data Integrity & Licensing

The source dataset contains multiple license types. The collected corpus must not be considered entirely public domain.

The preprocessing pipeline preserves original license information in document metadata.

Before redistributing or publishing an individual document, its original license must be checked.

Project data-handling practices:

- Raw datasets are stored locally.
- Processed datasets are stored locally.
- Vector database files are excluded from Git.
- Environment secrets are excluded from Git.
- Original document metadata is preserved.
- Dataset validation is performed before downstream processing.

---

## 🗺️ 15. Six-Week Engineering Roadmap

| Week | Milestone | Main Deliverables | Status |
|:---:|:---|:---|:---:|
| 01 | Data Foundation | Ingestion, preprocessing, validation | ✅ |
| 02 | Semantic Chunking & Vector DB | Chunking, embeddings, ChromaDB, retrieval baseline | ✅ |
| 03 | LLM Integration & Function Calling | LLM client, tools, schemas, guardrails, agent execution | ✅ |
| 04 | Agentic Workflows | LangGraph, state management, corrective retrieval | ✅ |
| 05 | Streaming API & System Evaluation | FastAPI, SSE, 30-case evaluation, metrics and reports | ✅ |
| 06 | Integration & Deployment | Final integration, telemetry, deployment and launch | ⏳ |

### Completed Work

- [x] Git repository initialized.
- [x] Python 3.11 environment configured.
- [x] Dataset collection implemented.
- [x] 6,000 research papers collected.
- [x] Data preprocessing implemented.
- [x] 5,965 documents validated.
- [x] Token length profiling completed.
- [x] Token-aware chunking implemented.
- [x] Embedding benchmark completed.
- [x] ChromaDB integration implemented.
- [x] 527,103 chunks indexed.
- [x] Resumable ingestion and checkpoint recovery implemented.
- [x] Semantic retrieval implemented.
- [x] Ten-query retrieval benchmark completed.
- [x] LLM client integration implemented.
- [x] Primary and fallback model configuration added.
- [x] Native function-calling tools implemented.
- [x] Pydantic tool schemas added.
- [x] Agent execution workflow implemented.
- [x] Input guardrails implemented.
- [x] Title-aware retrieval context implemented.
- [x] Process memory profiling added.
- [x] LangGraph stateful Corrective RAG workflow implemented.
- [x] Semantic document relevance grading implemented.
- [x] Query reformulation and bounded retrieval cycles implemented.
- [x] MemorySaver thread-based checkpointing added.
- [x] Graceful fallback and error handling implemented.
- [x] Asynchronous FastAPI service implemented.
- [x] SSE status and token streaming implemented.
- [x] 30-case evaluation dataset created.
- [x] Retrieval precision@3 metric implemented.
- [x] Citation-grounding proxy implemented.
- [x] Retrieval-tool execution timing implemented.
- [x] End-to-end latency measurement implemented.
- [x] JSON and Markdown evaluation report generation implemented.
- [x] 164 automated tests passing.
- [x] Ruff checks passing.

### Upcoming Work

- [ ] Review live evaluation results and improve retrieval relevance.
- [ ] Complete final integration and deployment.
- [ ] Add deployment configuration and production operational checks.

---

## 🧩 16. Engineering Principles

| Principle | Implementation |
|:---|:---|
| Reproducibility | Deterministic chunk identifiers and repeatable benchmarks |
| Scalability | Batch processing and persistent vector storage |
| Reliability | Checkpoint-based ingestion and recovery |
| Observability | Latency, throughput, and memory measurements |
| Maintainability | Modular source code and automated tests |
| Resource Awareness | CPU-compatible and memory-conscious execution |
| Data Integrity | Metadata preservation and validation |

---

## 👨‍💻 17. Developer

<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=23&pause=1200&color=58A6FF&center=true&vCenter=true&width=650&height=45&lines=Chaman+Afzaal;Software+Engineering+Graduate;Data+Engineering+%26+AI+Enthusiast" alt="Animated developer introduction"/>

### Chaman Afzaal

**Software Engineering Graduate | Data Engineering & AI Enthusiast**

Interested in building practical AI systems, data pipelines, semantic search, and intelligent applications.

<br/>

<a href="https://github.com/Chaman4211">
  <img src="https://img.shields.io/badge/GitHub-Chaman4211-181717?style=for-the-badge&logo=github" alt="GitHub Profile"/>
</a>

<br/><br/>

**Program:** Parallax Labs Cohort 4

**Track:** B — Autonomous Agentic Systems

</div>

## 📜 License

This project is developed for educational, research, and engineering purposes.

A formal repository license will be added when the project licensing is finalized.

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,45:1D4ED8,100:8957E5&height=150&section=footer&text=Building%20Intelligent%20Systems&fontSize=27&fontColor=ffffff&animation=fadeIn&fontAlignY=65" width="100%" alt="Animated project footer"/>

### From Raw Research Data to Autonomous Intelligence.

**One milestone at a time.**

<img src="https://img.shields.io/badge/BUILT%20WITH-PASSION%20%26%20ENGINEERING-2563EB?style=for-the-badge"/>

</div>
