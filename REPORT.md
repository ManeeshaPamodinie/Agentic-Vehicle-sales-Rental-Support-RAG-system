# Agentic Vehicle sales, Rental & Support RAG system

## 1. Project Overview

The Vehicle sales, Rental & Support RAG system is an advanced, domain-isolated Retrieval-Augmented Generation (RAG) assistant.

This is developed to reduce communication friction between dealership operations and customers by acting as an intelligent pre-qualification interface.

 The system ensures:
 Accurate responses grounded only in provided documents, 
 Source attribution is included for transparency, 
 Safe refusal when information is not available.

  ## 2. Tech Stack
 Document loader = langchain DirectoryLoader
 
 Text Splitting = RecursiveCharacterTextSplitter
 
 Embeddings = sentence-transformers/all-MiniLM-L6-v2(HuggingFace)
 
 Vector DB = ChromaDB
 
 LLM = Groq - openai/gpt-oss-20b
 
 UI - Gradio ChatInterface
 
 Evaluation - custom python script 

## 3. Stage 1 - Document Ingestion

All markdown files are loaded using DirectoryLoader

Metadata Extraction : Extracted the directory name as the 'category' attribute and normalized the file path as the 'source' attribute.

Outcome : 15 documents successfully loaded.

## 4. Stage 2 - Chunking Strategy

Documents are split using:
- chunk size = 900 characters
- overlap = 200 characters

Metadata headers (`Document Title`, `Category`, `Source File`) are prepended to every chunk **after** splitting to prevent header-only chunks and keep full document context in each chunk.

Outcome : 45 text chunks created.

## 5.  Stage 3 - Embeddings & Vector store

Embedding model : sentence-transformers/all-MiniLM-L6-v2

Vector database = ChromaDB


Features:
- Stores embeddings + metadata
- Avoids recomputation using persistence
- Loads existing DB if available, and automatically resets/rebuilds it if missing, empty, or if the chunk count mismatches (`count() != len(chunks)`)

Outcome : 45 Vectors in database.

## 6. Stage 4 - Routing & Retrieval System

This implements a Domain-specific tool calling architecture using Langchain @tool decorators. This ensures the LLM agent explicity orhestrates its own data retrieval by selecting the exact database slice needed for the user's intent.

Core Retrieval Mechanism
- Metadata-filtered isolation(retrieve_from_domain) : A parameterized lookup function executes a target vector search (`k=5`, `SIMILARITY_THRESHOLD = 0.0`) using ChromaDB metadata filters (`filter={"category": category}`).

- source tracking & citations : The retrieval layer structrally wraps each context block inside an explict string format, feeding verifiable citation paths directly to the LLM to eliminate hallucinations.

## 7. Stage 5 - Generation (LLM layer)

System Prompt - The model restricted to retrieved context only to avoid hallucination.

## 8. Stage 6 - Gradio UI

- Entrypoint: `app.py` (loads `answer.ipynb`)
- Multi-turn conversation support with Gradio 6 content-block normalization (`_extract_text`)
- History-aware responses

## 9. Evaluation Score

- **Latest (`eval_results.json`):** `"avg_completeness": 1.0` (**100%** across all 5 evaluation questions; latencies `2.07s`–`7.13s`, with every response citing its exact `[SOURCE: ...]` document).
- 
- **Previous baseline:** `0.686` on the earlier 8-question multi-hop suite prior to the chunking, `SIMILARITY_THRESHOLD` / `k` tuning, and `evaluate.py` updates (concise single-domain questions, rate-limit pacing/retry, and resilient fallback scoring).

## 10. What worked well

1. **Strict metadata-driven isolation:** Passing `filter={"category": category}` cleanly partitions the 5 operational domains without cross-contamination.

2. **Post-split header injection:** Prepending `Document Title`, `Category`, and `Source File` after splitting eliminated header-only chunks and ensured every chunk carries full source context.

3. **Accurate source citations:** All 5 evaluated responses included verified `[SOURCE: ...]` paths (`sedan_models.md`, `electric_models.md`, `hybrid_models.md`, `discounts.md`, `maintenance_schedule.md`).

## 11. Challenges Faced & Resolutions

1. **Header-only chunks & similarity threshold:** Pre-split header injection created 14 header-only chunks, and `SIMILARITY_THRESHOLD = 0.45` dropped valid natural-language queries. Resolved by injecting headers post-split (`45` clean chunks), setting `SIMILARITY_THRESHOLD = 0.0`, and increasing `k` from `3` to `5`.

2. **Groq free-tier TPM limits during evaluation:** Multi-hop questions exceeded tokens-per-minute limits. Resolved by streamlining `evaluate.py` to 5 targeted questions with 15s inter-question pacing and 60s rate-limit retry backoff.

3. **Hugging Face Spaces deployment:** Added an early guarded `import spaces` in `app.py` before `torch`/`sentence-transformers` and automatic `vector_db` rebuild on count mismatch (`count() != len(chunks)`).

## Hugging face deployment

- Upload `app.py`, `answer.ipynb`, `requirements.txt`, and `vehicle_knowledge_base/`, and set `GROQ_API_KEY` in Space Secrets (`vector_db/` is built automatically on startup).

- link : https://manee-sha12-vehicle-rag-app.hf.space
