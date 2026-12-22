<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&height=190&color=0:0B1220,35:164E63,70:2563EB,100:7C3AED&text=ENTERPRISE%20AGENTIC%20RAG&fontSize=34&fontColor=FFFFFF&fontAlignY=38&desc=Corrective%20Retrieval%20%7C%20Autonomous%20Research%20Assistant&descAlignY=58&descSize=15&animation=fadeIn" width="100%" alt="Animated Enterprise Agentic RAG banner"/>

<a href="https://github.com/Chaman4211/enterprise-agentic-rag-system">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=700&size=25&duration=2800&pause=850&color=58A6FF&center=true&vCenter=true&width=900&height=60&lines=Enterprise+Agentic+RAG+System;Corrective+Retrieval-Augmented+Generation;LangGraph+%7C+ChromaDB+%7C+FastAPI;Research+Assistant+with+Self-Correction" alt="Animated project title"/>
</a>

<h1>Enterprise Agentic RAG System</h1>

<p>
  <strong>An agentic research assistant powered by LangGraph, semantic retrieval, ChromaDB, and Groq LLMs.</strong>
</p>

<p>
  <a href="https://github.com/Chaman4211/enterprise-agentic-rag-system">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Repository"/>
  </a>
  <img src="https://img.shields.io/badge/Parallax%20Labs-Cohort%204-8957E5?style=for-the-badge" alt="Parallax Labs Cohort 4"/>
  <img src="https://img.shields.io/badge/Track-B%20%7C%20Autonomous%20Agents-6F42C1?style=for-the-badge" alt="Track B"/>
  <img src="https://img.shields.io/badge/Week%206-Completed-238636?style=for-the-badge" alt="Week 6 completed"/>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11"/>
  <img src="https://img.shields.io/badge/LangGraph-Agentic%20Workflow-1C3C3C?style=flat-square" alt="LangGraph"/>
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/ChromaDB-Vector%20Database-orange?style=flat-square" alt="ChromaDB"/>
  <img src="https://img.shields.io/badge/Groq-LLM%20Inference-F55036?style=flat-square" alt="Groq"/>
</p>

<p>
  <img src="https://img.shields.io/badge/Pytest-164%20Passed-2EA44F?style=flat-square&logo=pytest" alt="164 tests passed"/>
  <img src="https://img.shields.io/badge/Ruff-Passing-D7FF64?style=flat-square&logo=ruff" alt="Ruff passed"/>
  <img src="https://img.shields.io/badge/Mypy-Passing-2A6DB2?style=flat-square" alt="Mypy passed"/>
  <img src="https://img.shields.io/badge/Release-PR%20%238%20Merged-238636?style=flat-square&logo=github" alt="Release PR 8 merged"/>
</p>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient divider"/>

<p>
  <a href="#-01-project-overview">Overview</a> •
  <a href="#-04-system-architecture">Architecture</a> •
  <a href="#-06-retrieval--performance-benchmarks">Benchmarks</a> •
  <a href="#-08-testing-api--system-evaluation">Evaluation</a> •
  <a href="#-09-interactive-cli-demonstration">Demo</a> •
  <a href="#️-10-installation--setup">Installation</a> •
  <a href="#-13-technology-stack--development-roadmap">Roadmap</a>
</p>

<p>
  <a href="https://img.shields.io/github/stars/Chaman4211/enterprise-agentic-rag-system?style=for-the-badge&logo=github&label=Stars"><img src="https://img.shields.io/github/stars/Chaman4211/enterprise-agentic-rag-system?style=for-the-badge&logo=github&label=Stars" alt="GitHub stars"/></a>
  <a href="https://img.shields.io/github/forks/Chaman4211/enterprise-agentic-rag-system?style=for-the-badge&logo=github&label=Forks"><img src="https://img.shields.io/github/forks/Chaman4211/enterprise-agentic-rag-system?style=for-the-badge&logo=github&label=Forks" alt="GitHub forks"/></a>
  <a href="https://img.shields.io/github/last-commit/Chaman4211/enterprise-agentic-rag-system?style=for-the-badge&logo=git&label=Last%20commit"><img src="https://img.shields.io/github/last-commit/Chaman4211/enterprise-agentic-rag-system?style=for-the-badge&logo=git&label=Last%20commit" alt="Last commit"/></a>
</p>

<p>
  <img src="https://skillicons.dev/icons?i=python,fastapi,pytorch,pandas,git,github,sqlite&perline=7" alt="Technology icons: Python, FastAPI, PyTorch, Pandas, Git, GitHub, SQLite"/>
</p>

### Project Snapshot

<table>
  <tr>
    <td align="center"><strong>5,928</strong><br/><sub>Processed research records</sub></td>
    <td align="center"><strong>527K+</strong><br/><sub>Indexed chunks · historical snapshot</sub></td>
    <td align="center"><strong>164</strong><br/><sub>Passing tests · latest verified run</sub></td>
    <td align="center"><strong>3</strong><br/><sub>Maximum retrieval attempts</sub></td>
  </tr>
</table>

</div>
---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## 📌 01. Project Overview

Enterprise Agentic RAG System is a research-oriented question-answering application that retrieves information from a local academic research corpus and generates evidence-grounded responses.

Traditional Retrieval-Augmented Generation systems typically follow a fixed retrieval-and-generation pipeline. This project extends that approach with a corrective agent workflow.

The system uses **LangGraph** to coordinate retrieval, document relevance grading, query rewriting, answer generation, and fallback handling.

When retrieved documents are not sufficiently relevant, the agent can reformulate the original query and perform another retrieval cycle instead of immediately generating an unsupported response.

### Problem Statement

Research assistants need to retrieve relevant information from large collections of academic documents while reducing unsupported answers.

A basic RAG pipeline may retrieve irrelevant passages and still attempt to generate a response.

This project addresses that problem through:

- Semantic retrieval over an academic research corpus.
- Relevance grading of retrieved document chunks.
- Conditional routing based on evidence quality.
- Automatic query rewriting when retrieval is unsuccessful.
- Bounded retrieval attempts to prevent infinite loops.
- Evidence-based answer generation.
- Fallback responses when sufficient evidence cannot be found.
- Conversation continuity using thread-based graph checkpointing.

### Project Goals

| Objective | Implementation |
|---|---|
| Academic document processing | Python preprocessing pipeline |
| Semantic retrieval | Sentence Transformers |
| Vector storage | Persistent ChromaDB |
| Agent orchestration | LangGraph StateGraph |
| Corrective retrieval | Relevance grading and query rewriting |
| LLM integration | Groq API |
| Research tools | Retrieval, metadata search, calculator |
| Backend service | FastAPI |
| Streaming responses | Server-Sent Events |
| Evaluation | Custom benchmark and test suite |
| Code quality | Ruff, Mypy, Pytest |

### Key Features

- Corrective Retrieval-Augmented Generation.
- Multi-step agent reasoning and conditional graph routing.
- Semantic search over locally stored research papers.
- Query rewriting and bounded retrieval retries.
- Tool execution with structured schemas.
- Multi-turn conversation support.
- FastAPI REST and streaming endpoints.
- Interactive terminal demonstration.
- Automated tests and evaluation scripts.
- CPU-based embedding and retrieval workflow.

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## 🎯 02. Project Objectives

The project was developed around the following engineering objectives.

**1. Reliable retrieval**

Retrieve relevant research passages from a large local vector collection.

**2. Self-correcting workflow**

Evaluate retrieved evidence and retry retrieval with a rewritten query when necessary.

**3. Controlled generation**

Generate answers from retrieved research context and provide a fallback when evidence is insufficient.

**4. Modular architecture**

Separate data processing, retrieval, agent orchestration, tools, LLM integration, and API functionality.

**5. Evaluation and maintainability**

Use automated tests, static analysis, type checking, and performance measurements to validate the system.

**6. Production-oriented interface**

Expose the research assistant through both an interactive CLI and a FastAPI service with streaming support.

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## 📊 03. Research Dataset & Processing

The system uses an academic research corpus collected from arXiv-related sources.

### Dataset Overview

| Property | Details |
|---|---|
| Data source | arXiv research papers |
| Collection target | Approximately 6,000 papers |
| Earlier processed snapshot | 5,965 records |
| Latest verified processed corpus | 5,928 records |
| Storage format | Parquet |
| Main processed file | `clean_corpus.parquet` |
| Primary content | Research paper text |
| Processing framework | Python and Pandas |

The corpus has been processed and stored locally. Dataset files are not committed to the Git repository.

### Dataset Fields

The processed dataset includes:

| Field | Description |
|---|---|
| `id` | Research paper identifier |
| `paper_title` | Paper title |
| `text` | Extracted research text |
| `source` | Source information |
| `created` | Original creation date |
| `added` | Collection or ingestion date |
| `language` | Detected language |
| `text_length` | Text length information |
| `license` | License metadata when available |
| `url` | Source URL |
| `metadata_json` | Additional metadata |

### Processing Pipeline

The processing workflow includes:

1. Research paper collection.
2. Dataset loading.
3. Metadata validation.
4. Text normalization.
5. Language detection.
6. Invalid-record handling.
7. Duplicate and missing-value handling.
8. Processed Parquet generation.
9. Chunk preparation for vector ingestion.

### Local Dataset Layout

```text
data/
├── raw/
├── processed/
│   └── clean_corpus.parquet
└── chroma/
```

Raw data, processed datasets, and vector database files are local artifacts and are excluded from Git where configured in `.gitignore`.

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## 🏗️ 04. System Architecture

The system follows a modular architecture with separate data-processing, retrieval, agent-orchestration, and API layers.

### Architecture Diagram

The diagram below represents the implemented corrective retrieval workflow and its semantic retrieval pipeline.

The editable architecture source is maintained in `docs/architecture.mmd`.

```mermaid
flowchart TD
    U["User"] --> CLI["Interactive CLI"]
    U --> API["FastAPI"]

    CLI --> AGENT["CorrectiveRAGAgent"]
    API --> AGENT

    AGENT --> GRAPH["LangGraph StateGraph"]

    subgraph WORKFLOW["Corrective RAG Workflow"]
        START((START)) --> RETRIEVE["retrieve"]
        RETRIEVE --> GRADE["grade_documents"]
        GRADE --> DECISION{"Relevant evidence?"}

        DECISION -->|Yes| GENERATE["generate"]
        DECISION -->|No, attempts remain| REWRITE["rewrite_query"]
        REWRITE --> RETRIEVE
        DECISION -->|Retry limit reached| FALLBACK["fallback"]

        GENERATE --> END((END))
        FALLBACK --> END
    end

    GRAPH --> START

    subgraph RETRIEVAL["Semantic Retrieval Pipeline"]
        TOOL["ResearchTools.retrieve_papers"]
        EMBED["SentenceTransformer"]
        CHROMA[("ChromaDB")]
        RESULTS["Retrieved document chunks"]

        TOOL --> EMBED
        EMBED --> CHROMA
        CHROMA --> RESULTS
    end

    RETRIEVE --> TOOL
    RESULTS --> RETRIEVE

    GRAPH -.-> MEMORY["MemorySaver Checkpointer"]
    GRAPH -.-> EVENTS["astream Events"]

    GENERATE --> ANSWER["Evidence-Based Answer"]
    FALLBACK --> ANSWER

    ANSWER --> CLI
    ANSWER --> API
    EVENTS --> CLI
    EVENTS --> API
```

### LangGraph Nodes

The corrective agent is implemented through a LangGraph StateGraph.

| Node | Responsibility |
|---|---|
| `retrieve` | Retrieve research document chunks |
| `grade_documents` | Evaluate retrieved evidence |
| `rewrite_query` | Reformulate an unsuccessful query |
| `generate` | Generate an evidence-grounded response |
| `fallback` | Return a response when evidence remains insufficient |

### Conditional Routing

After document grading, the graph evaluates the relevance decision.

1. Relevant evidence routes to the generation node.
2. Insufficient evidence with attempts remaining routes to query rewriting.
3. Rewritten queries return to retrieval.
4. Exhausted retrieval attempts route to fallback.

The maximum retrieval cycle count is configured as:

```python
MAX_RETRIEVAL_CYCLES = 3
```

This bounds the corrective retrieval workflow.

### Agent State

The graph maintains structured state containing:

- Conversation messages.
- Original query.
- Current query.
- Retrieved documents.
- Retrieval iteration count.
- Tool execution logs.
- Document relevance decision.
- Relevance explanation.
- Generated answer.
- Streaming tokens.

### Conversation Checkpointing

The project uses LangGraph `MemorySaver` for thread-based conversation checkpointing.

A stable thread ID allows subsequent requests to reuse the same in-process conversation state.

**Persistence limitation:** `MemorySaver` is in-memory checkpointing. It does not provide durable conversation persistence across application restarts.

### Retrieval Architecture

The active retrieval pipeline uses:

1. Sentence Transformer query embeddings.
2. Persistent ChromaDB vector storage.
3. Cosine-distance similarity search.
4. Ranked document chunks.
5. LLM-based relevance grading.

The active graph uses semantic retrieval.

Optional lexical and hybrid retrieval utilities are available in `src/retrieval.py`, but they are not currently integrated into the active graph retrieval path.

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## 🧩 05. Document Chunking & Vector Database

### Chunking Configuration

The document chunking pipeline uses overlapping text windows to preserve context between adjacent chunks.

| Parameter | Configuration |
|---|---:|
| Chunk size | 220 |
| Chunk overlap | 40 |
| Chunk stride | 180 |
| Embedding model | `all-MiniLM-L6-v2` |
| Embedding dimensions | 384 |
| Vector database | ChromaDB |
| Collection | `agentic_rag_chunks` |
| Distance metric | Cosine |
| Execution device | CPU |

### Why Chunking Matters

Chunking allows the retrieval system to search smaller document passages rather than entire research papers.

Overlapping chunks help preserve contextual information that may otherwise be lost at chunk boundaries.

The pipeline also incorporates title context into chunks to improve document identification and retrieval.

### Vector Database

The persistent vector collection is:

```text
agentic_rag_chunks
```

The previously indexed collection contained approximately:

```text
527,103 chunks
```

This is a historical indexing snapshot, not a guarantee that a fresh installation already contains the vector database.

The vector database must be created locally from the processed corpus.

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## ⚡ 06. Retrieval & Performance Benchmarks

The project includes embedding and retrieval benchmarking scripts.

### Historical Retrieval Infrastructure

| Metric | Recorded Value |
|---|---:|
| Earlier processed corpus | 5,965 documents |
| Indexed chunks | 527,103 |
| Embedding dimensions | 384 |
| Embedding throughput | 33.94 chunks/sec |
| Average retrieval latency | 8.42 ms |
| P95 retrieval latency | 10.41 ms |

These values are historical local benchmark results. They depend on the machine, data snapshot, embedding model, and index configuration.

They should not be interpreted as guaranteed production performance or as measurements of end-to-end LLM response latency.

### Retrieval Implementation

The active retrieval path is:

```text
ResearchTools.retrieve_papers()
        |
        v
semantic_search()
        |
        v
SentenceTransformer
        |
        v
ChromaDB
        |
        v
Ranked document chunks
```

The active embedding model is:

```text
sentence-transformers/all-MiniLM-L6-v2
```

The embedding model is loaded on CPU.

### Retrieval Scripts

| Script | Purpose |
|---|---|
| `benchmark_embeddings.py` | Measure embedding performance |
| `benchmark_retrieval.py` | Measure retrieval performance |
| `test_live_retrieval.py` | Inspect live retrieval behavior |
| `build_lexical_index.py` | Build an optional lexical index |

### Important Retrieval Limitation

The active agent uses semantic retrieval. Although lexical and hybrid retrieval utilities exist, the current graph does not combine them with semantic retrieval.

This distinction is important when interpreting benchmark results and describing the implemented architecture.

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## 🧪 07. LLM Integration, Tools & Agentic Reasoning

The project integrates Groq-hosted language models for agent operations.

### LLM Configuration

The example environment configuration is:

```env
GROQ_API_KEY=
GROQ_MODEL=qwen/qwen3.8-27b
GROQ_FALLBACK_MODEL=openai/gpt-oss-20b
```

The primary model is configured through `GROQ_MODEL`, with a fallback model configured separately.

The API key must be supplied through a local `.env` file and must never be committed.

### Research Tools

The research agent provides structured tools for its workflow.

| Tool | Purpose |
|---|---|
| `retrieve_papers` | Retrieve relevant academic research passages |
| `search_paper_metadata` | Search paper metadata |
| `calculate` | Perform safe mathematical calculations |

### Tool Execution

Tool schemas are maintained separately in:

```text
src/tool_schemas.py
```

Tool implementation is maintained in:

```text
src/tools.py
```

The calculator uses restricted expression evaluation rather than unrestricted Python execution.

### Corrective Agent Behavior

The agent follows a controlled workflow:

1. Receive a research question.
2. Retrieve relevant research chunks.
3. Grade retrieved documents.
4. Decide whether evidence is sufficient.
5. Rewrite the query when retrieval is unsuccessful.
6. Repeat retrieval within the configured limit.
7. Generate an evidence-based response or use fallback handling.

### Error Handling

The LLM client includes retry and fallback handling for transient provider failures.

External API availability and rate limits can affect live demonstrations and evaluation latency.

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## 🧪 08. Testing, API & System Evaluation

### Automated Testing

The project uses Pytest for unit and integration testing.

Latest verified test result:

<p align="center">
  <img src="https://img.shields.io/badge/Tests-164%20Passed-2EA44F?style=for-the-badge&logo=pytest&logoColor=white" alt="164 tests passed"/>
</p>

```text
164 passed in 11.10s
```

The test suite covers:

- Agent behavior.
- FastAPI endpoints.
- LangGraph workflow.
- Document chunking.
- Evaluation logic.
- Guardrails.
- LLM client behavior.
- Dataset preprocessing.
- Retrieval.
- Title context.
- Tool execution.
- Vector-store behavior.

Run the tests:

```bash
python -m pytest -q
```

### Code Quality

The Week 6 codebase is checked using Ruff and Mypy.

Latest verified results:

| Validation | Result |
|---|---|
| Ruff lint | Passed |
| Ruff formatting | 42 files formatted |
| Mypy | No issues in 13 source files |
| Pytest | 164 passed |

Commands:

```bash
python -m ruff check src scripts tests
python -m ruff format --check src scripts tests
python -m mypy
python -m pytest -q
```

### Week 5 Evaluation

The evaluation suite contains 30 research question cases:

| Category | Cases |
|---|---:|
| Simple | 8 |
| Multi-hop | 8 |
| Ambiguous | 7 |
| Adversarial | 7 |
| **Total** | **30** |

The evaluation framework tracks:

- Precision@3.
- Citation hallucination proxy.
- Tool execution latency.
- End-to-end response latency.
- Guardrail refusals.
- Unexpected failures.
- Internal node failures.

### Historical Evaluation Results

The recorded Week 5 evaluation report was generated on December 18, 2026.

| Metric | Recorded Result |
|---|---:|
| Retrieval precision@3 | 0.7681 |
| Scored cases | 23 |
| Unsupported citation proxy rate | 0.0 |
| Average retrieval-tool execution | 111.65 ms |
| Average end-to-end latency | 15,282.73 ms |
| Expected guardrail refusals | 1 |
| Degraded cases | 18 |
| Internal node failures | 53 |
| Unexpected failed cases | 0 |

### Evaluation Interpretation

These results should be interpreted with their limitations.

- The report was generated before the latest LLM model configuration and quota-handling changes.
- Only 23 cases contributed to the recorded precision@3 result.
- A zero citation proxy rate does not establish factual correctness.
- Lexical precision does not necessarily represent semantic relevance.
- Retrieval-tool execution time does not include all LLM inference time.
- Provider rate limits affected grading, rewriting, and generation operations.
- Degraded cases and internal node failures indicate areas requiring further evaluation.

The benchmark is a historical evaluation snapshot, not a claim of perfect factual accuracy or production reliability.

### Evaluation Files

```text
src/evaluation.py
reports/
├── week5_evaluation.json
└── week5_evaluation.md
```

The evaluation cases are maintained in the project's evaluation data configuration.

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## 💻 09. Interactive CLI Demonstration

The project includes an interactive terminal walkthrough that demonstrates the corrective RAG workflow.

The CLI uses:

```text
scripts/demo_cli.py
```

Run it from the repository root:

```bash
python -m scripts.demo_cli
```

To reuse a conversation thread:

```bash
python -m scripts.demo_cli --thread-id week6-demo-01
```

The same thread ID preserves in-process conversation context through the graph checkpointer.

### Demonstrated Workflow

The CLI displays:

- User research questions.
- Retrieval status.
- Document grading status.
- Query rewriting when needed.
- Generation status.
- Streaming answer output.
- Current-turn execution diagnostics.

### Verified Demonstration: Information Retrieval

A live demonstration used the research question:

```text
How does MapReduce support large-scale information retrieval experiments?
```

The observed workflow was:

```text
User Query
    |
    v
Retrieve Documents
    |
    v
Retrieved 3 Documents
    |
    v
Grade Documents
    |
    v
Relevant Evidence: True
    |
    v
Generate Answer
    |
    v
Final Research Response
```

The retrieved research evidence included the MIREX paper:

```text
MapReduce Information Retrieval Experiments
```

The generated response discussed the paper's use of MapReduce for large-scale information retrieval experiments.

### Verified Self-Correction Demonstration

A separate multi-turn demonstration showed the corrective behavior:

```text
User Question
    |
    v
First Retrieval
    |
    v
Document Grading
    |
    v
Evidence Not Relevant
    |
    v
Rewrite Query
    |
    v
Second Retrieval
    |
    v
Document Grading
    |
    v
Relevant Evidence
    |
    v
Generate Answer
```

The run also exercised retry handling after a Groq rate-limit response.

These are observed demonstration behaviors, not guarantees that every question will retrieve relevant evidence.

### Self-Correction Execution Trace

The sequence below shows the control flow observed during the corrective CLI run.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Agent as LangGraph Agent
    participant Retriever as Semantic Retriever
    participant Grader as Relevance Grader
    participant Rewriter as Query Rewriter
    participant LLM as Answer Generator

    User->>Agent: Submit research question
    Agent->>Retriever: Retrieve with original query
    Retriever-->>Agent: Top document chunks
    Agent->>Grader: Grade retrieved evidence
    Grader-->>Agent: Evidence not relevant
    Agent->>Rewriter: Rewrite current query
    Rewriter-->>Agent: Refined research query
    Agent->>Retriever: Retrieve with rewritten query
    Retriever-->>Agent: New document chunks
    Agent->>Grader: Grade new evidence
    Grader-->>Agent: Relevant evidence
    Agent->>LLM: Generate using retrieved context
    LLM-->>User: Evidence-grounded response
```

The graph limits retrieval to three total attempts. If evidence remains insufficient, it follows the fallback path rather than looping indefinitely.

### Current-Turn Diagnostics

The CLI reports execution information for the current turn rather than mixing it with older conversation logs.

This helps inspect retrieval attempts, retrieved document counts, and relevance decisions during a multi-turn session.

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## ⚙️ 10. Installation & Setup

### Prerequisites

- Python 3.11.
- Conda or another Python environment manager.
- Git.
- Groq API key.
- Sufficient local disk space for the research corpus and ChromaDB index.

The embedding and vector retrieval pipeline can run on CPU. A dedicated NVIDIA GPU is not required.

### 1. Clone the Repository

```bash
git clone https://github.com/Chaman4211/enterprise-agentic-rag-system.git

cd enterprise-agentic-rag-system
```

### 2. Create the Conda Environment

```bash
conda create -n agentic-rag python=3.11 -y

conda activate agentic-rag
```

Verify Python:

```bash
python --version
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt

python -m pip install -r requirements-dev.txt
```

### 4. Configure Environment Variables

Create a local environment file:

```bash
cp .env.example .env
```

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=qwen/qwen3.8-27b
GROQ_FALLBACK_MODEL=openai/gpt-oss-20b
```

Never commit `.env` or expose API credentials.

### 5. Prepare the Research Dataset

The processed research corpus and vector database are local artifacts and are not included in the repository.

Expected paths:

```text
data/processed/clean_corpus.parquet
data/chroma/
```

Prepare the processed corpus using the project's collection and preprocessing scripts.

### 6. Build the Vector Index

Once the processed corpus is available, run:

```bash
python -m scripts.ingest_vector_store
```

The ingestion script supports an optional document limit for pilot runs:

```bash
python -m scripts.ingest_vector_store --max-documents 100
```

The script uses CPU embeddings, persistent ChromaDB storage, and checkpoint-based ingestion.

A full ingestion can be resource-intensive and should be performed only when the local dataset and vector index need to be prepared.

The resulting collection must be compatible with:

```text
agentic_rag_chunks
```

### 7. Run the Interactive CLI

```bash
python -m scripts.demo_cli
```

### 8. Start the FastAPI Server

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Health endpoint:

```text
http://127.0.0.1:8000/api/health
```

### 9. Run Tests and Quality Checks

```bash
python -m pytest -q

python -m ruff check src scripts tests

python -m ruff format --check src scripts tests

python -m mypy
```

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## 🌐 11. FastAPI Endpoints

The project provides a FastAPI interface for non-streaming and streaming research requests.

### Health Check

**Endpoint**

```http
GET /api/health
```

Example:

```bash
curl http://127.0.0.1:8000/api/health
```

Response:

```json
{
  "status": "ok"
}
```

### Standard Chat

**Endpoint**

```http
POST /api/chat
```

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "How does MapReduce support information retrieval?",
    "thread_id": "research-session-01"
  }'
```

The response contains the generated answer and thread ID.

### Streaming Chat

**Endpoint**

```http
POST /api/chat/stream
```

Example:

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Explain the role of MapReduce in information retrieval.",
    "thread_id": "research-session-01"
  }'
```

The endpoint returns Server-Sent Events.

The event stream supports:

| Event | Purpose |
|---|---|
| `status` | Workflow progress |
| `token` | Streaming response content |
| `final` | Completed answer |
| `error` | Streaming error |
| `done` | Stream completion |

### API Request Model

```json
{
  "message": "Your research question",
  "thread_id": "research-session-01"
}
```

The message must contain between 1 and 10,000 characters.

The thread ID must contain between 1 and 200 characters.

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## 📂 12. Project Structure

The repository is organized into modular source code, research data-processing scripts, architecture documentation, evaluation reports, and automated tests.

```text
enterprise-agentic-rag-system/
│
├── data/
│   ├── raw/
│   ├── processed/
│   │   └── clean_corpus.parquet
│   └── chroma/
│
├── docs/
│   ├── architecture.mmd
│   └── architecture-flow.svg
│
├── reports/
│   ├── week5_evaluation.json
│   └── week5_evaluation.md
│
├── scripts/
│   ├── benchmark_embeddings.py
│   ├── benchmark_retrieval.py
│   ├── build_lexical_index.py
│   ├── collect_more_papers.py
│   ├── collect_papers.py
│   ├── demo_cli.py
│   ├── estimate_chunks.py
│   ├── evaluate_agent.py
│   ├── evaluate_week5.py
│   ├── ingest_dataset.py
│   ├── ingest_vector_store.py
│   ├── preprocess_dataset.py
│   ├── profile_token_lengths.py
│   ├── test_live_retrieval.py
│   ├── validate_dataset.py
│   └── verify_env.py
│
├── src/
│   ├── __init__.py
│   ├── agent.py
│   ├── api.py
│   ├── chunking.py
│   ├── crag_graph.py
│   ├── evaluation.py
│   ├── guardrails.py
│   ├── llm_client.py
│   ├── preprocessing.py
│   ├── retrieval.py
│   ├── tool_schemas.py
│   ├── tools.py
│   └── vector_store.py
│
├── tests/
│   ├── __init__.py
│   ├── test_agent.py
│   ├── test_api.py
│   ├── test_chunking.py
│   ├── test_crag_graph.py
│   ├── test_evaluation.py
│   ├── test_guardrails.py
│   ├── test_llm_client.py
│   ├── test_preprocessing.py
│   ├── test_retrieval.py
│   ├── test_title_context.py
│   ├── test_tools.py
│   └── test_vector_store.py
│
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

**Note:** The data directories are generated or populated locally. The `architecture-flow.svg` file is a legacy planned visualization; `architecture.mmd` is the current editable architecture source.

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## 🛠️ 13. Technology Stack & Development Roadmap

### Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python 3.11 |
| Data processing | Pandas, NumPy, PyArrow |
| NLP and embeddings | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Agent orchestration | LangGraph |
| LLM inference | Groq |
| Backend | FastAPI |
| API server | Uvicorn |
| Data validation | Pydantic |
| Testing | Pytest |
| HTTP testing | HTTPX |
| Linting | Ruff |
| Type checking | Mypy |
| Architecture documentation | Mermaid |
| Version control | Git and GitHub |

### Development Roadmap

| Week | Development Milestone | Status |
|:---:|---|:---:|
| **Week 1** | Research dataset collection and preprocessing | <img src="https://img.shields.io/badge/Completed-2EA44F?style=for-the-badge" alt="Completed"/> |
| **Week 2** | Chunking, embeddings, and vector database | <img src="https://img.shields.io/badge/Completed-2EA44F?style=for-the-badge" alt="Completed"/> |
| **Week 3** | Research tools and agent foundation | <img src="https://img.shields.io/badge/Completed-2EA44F?style=for-the-badge" alt="Completed"/> |
| **Week 4** | LangGraph corrective RAG workflow | <img src="https://img.shields.io/badge/Completed-2EA44F?style=for-the-badge" alt="Completed"/> |
| **Week 5** | FastAPI streaming and system evaluation | <img src="https://img.shields.io/badge/Completed-2EA44F?style=for-the-badge" alt="Completed"/> |
| **Week 6** | Architecture, benchmarks, code quality, CLI demonstration, and production release | <img src="https://img.shields.io/badge/Completed-2EA44F?style=for-the-badge" alt="Completed"/> |

### Week 6 Deliverables

The final engineering stage focuses on:

- PEP 8 and Ruff compliance.
- Comprehensive type hints.
- Public module, class, function, and method docstrings.
- Architecture documentation.
- Benchmark reporting.
- Multi-turn CLI demonstration.
- Recruiter-ready repository documentation.
- Final project release preparation.

Latest validation:

```text
Ruff lint:       Passed
Ruff formatting: 42 files formatted
Mypy:            No issues in 13 source files
Pytest:          164 passed
```

**Week 6 engineering is complete:** The code-quality checks, architecture documentation, recruiter-ready README, evaluation reporting, and interactive CLI walkthrough have been delivered.

---

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:58A6FF,50:8957E5,100:22C55E&height=3&section=header" width="100%" alt="Gradient section divider"/>

## 👨‍💻 Developer

<div align="center">

<h3>Chaman Afzaal</h3>

<p>Software Engineering Graduate | Data Engineering & AI/ML Engineer</p>

<a href="https://github.com/Chaman4211">
  <img src="https://img.shields.io/badge/GitHub-Chaman4211-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/>
</a>

<a href="https://github.com/Chaman4211/enterprise-agentic-rag-system">
  <img src="https://img.shields.io/badge/Repository-Enterprise%20Agentic%20RAG-2563EB?style=for-the-badge&logo=github&logoColor=white" alt="Repository"/>
</a>

<p>
  Built as part of the <strong>Parallax Labs — Cohort 4, Track B: Autonomous Agentic Systems</strong> internship project.
</p>

</div>

---

<div align="center">

<p><strong>Enterprise Agentic RAG System</strong></p>

<p>Research retrieval • Corrective reasoning • Evidence-grounded generation</p>

<sub>Designed and developed with Python, LangGraph, ChromaDB, and FastAPI.</sub>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0B1220,35:164E63,70:2563EB,100:7C3AED&height=150&section=footer&animation=fadeIn" width="100%" alt="Animated gradient footer"/>

</div>
