# Architecture

These diagrams describe the implemented production path. Rejected experiments such as Multi-Query Retrieval and standalone RRF are intentionally absent.

## A. System architecture

```mermaid
flowchart LR
    User[User browser]
    Gemini[External Gemini API]

    subgraph Host[Local workstation / Docker Compose]
        UI[Streamlit frontend]
        API[FastAPI backend]
        RAG[RAG orchestrator]
        Embed[all-MiniLM-L6-v2]
        Rerank[ms-marco-MiniLM-L-6-v2]
        Qdrant[Qdrant server]
        SQLite[Optional read-only SQLite backend]
        Models[(Persistent model cache)]
        Vectors[(Persistent Qdrant volume)]

        UI -->|HTTP| API
        API --> RAG
        RAG --> Embed
        RAG --> Rerank
        RAG --> Qdrant
        RAG -. configured alternative .-> SQLite
        Models --> Embed
        Models --> Rerank
        Vectors --> Qdrant
    end

    User --> UI
    RAG -->|system instructions, question, selected evidence, schema| Gemini
    Gemini -->|structured response and usage| RAG
```

Qdrant is internal to the Compose network. API and UI bind to host loopback. The credential is injected only into the API runtime.

## B. Offline ingestion pipeline

```mermaid
flowchart LR
    PDF[Owner-supplied PDF]
    Extract[PyMuPDF text extraction]
    Clean[Text cleaning]
    Meta[Document and page metadata]
    Dedup[SHA-256 document deduplication]
    Choose{Chunking strategy}
    Fixed[Fixed-size chunks]
    Recursive[Recursive chunks]
    Semantic[Semantic chunks]
    Embeddings[all-MiniLM-L6-v2 embeddings]
    Store[(SQLite vector store)]

    PDF --> Extract --> Clean --> Meta --> Dedup --> Choose
    Choose --> Fixed
    Choose --> Recursive
    Choose --> Semantic
    Fixed --> Embeddings
    Recursive --> Embeddings
    Semantic --> Embeddings
    Embeddings --> Store
```

All three chunking strategies are implemented. The evaluated corpus used semantic chunking and contained 350 chunks. Docker initialization subsequently migrates stored embeddings and metadata from SQLite to Qdrant without regenerating them.

## C. Online retrieval and generation pipeline

```mermaid
flowchart TD
    Query[User query] --> Mode{Retrieval mode}

    Mode -->|Fast| QEmbed[Query embedding]
    QEmbed --> DenseFast[Dense vector retrieval]
    DenseFast --> FastTop[Final top K, default 10]

    Mode -->|Quality| Dense30[Dense top 30]
    Mode -->|Quality| BM25[BM25 top 30]
    Dense30 --> Union[Deterministic candidate union]
    BM25 --> Union
    Union --> Cross[Cross-Encoder reranking]
    Cross --> QualityTop[Final top 10]

    FastTop --> Context[Context construction: max 10 items / 2,000 context tokens]
    QualityTop --> Context
    Context --> Prompt[Prompt builder: source IDs / 4,000 input-token budget]
    Prompt --> Pre[Pre-generation abstention assessment]
    Pre --> Eligible{Generation eligible?}
    Eligible -->|No| NoGen[Validated no-generation path]
    Eligible -->|Yes| Generate[Gemini structured generation]
    Generate --> Citation[Citation resolution and validation]
    NoGen --> Citation
    Citation --> Post[Post-generation abstention assessment]
    Post --> Validate[Structured response validation]
    Validate --> Response[Answer or validated abstention with provenance and diagnostics]
```

Fast and Quality modes converge before context construction. Generation is serialized by the API, has no automatic retry or fallback, and is skipped when the pre-generation policy finds insufficient evidence.
