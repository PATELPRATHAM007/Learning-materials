# Day 2 — Backend + AI/ML Interview Preparation Guide

**Sunday, 27 December · Target Roles:** Python Developer, Backend Developer, AI/ML Engineer, Generative AI Developer, AI Engineer

Complete, structured, interview-ready study material covering **every topic, subtopic, comparison table, formula, code walkthrough, cross-question, scenario question, and system-design prompt** from the Day 2 Master Syllabus.

---

## Guide Structure

| File | Scope | Topics Covered |
|---|---|---|
| [phase-3-django-drf.md](./phase-3-django-drf.md) | **Phase 3: Django & Django REST Framework** | Topics 1–15, full SQL ↔ Django ORM reference, request/serializer/JWT/middleware/transaction flows, N+1 fixes, phase revision & mixed test |
| [phase-4-fastapi.md](./phase-4-fastapi.md) | **Phase 4: FastAPI** | Topics 1–11, ASGI vs WSGI, DI, Pydantic v2, async/blocking traps, SQLAlchemy 2.0, JWT lifecycle, BackgroundTasks vs Celery, lifespan, comparisons, phase revision & mixed test |
| [phase-5-database-backend.md](./phase-5-database-backend.md) | **Phase 5: Database & Backend Engineering** | Topics 1–12, JOINs, subqueries, indexes (B-tree/GIN/composite), `EXPLAIN ANALYZE`, normalization, ACID, isolation levels & anomalies, PostgreSQL/JSONB, Redis data structures & caching patterns, REST/HTTP, Docker/Compose, Git, deployment, testing, phase revision & mixed test |
| [phase-6-machine-learning.md](./phase-6-machine-learning.md) | **Phase 6: Machine Learning** | Topics 1–22, foundations, preprocessing, outliers (IQR/Z-score), scaling/encoding, data leakage, loss vs cost, GD variants, L1/L2, bias-variance, evaluation metrics, all 8 algorithms in depth, end-to-end NumPy/Pandas/Scikit-learn pipeline, phase revision & mixed test |
| [phase-7a-dl-transformers-llm.md](./phase-7a-dl-transformers-llm.md) | **Phase 7 (Part A): Deep Learning, Transformers & LLM Internals** | Topics 1–8 (Sections A–E): neural nets, activations, backprop, optimizers, CNN/RNN/LSTM, tokenization & embeddings, Transformers & attention, 11-step LLM lifecycle, KV cache, prefill/decode, decoding strategies, quantization, prompt engineering |
| [phase-7b-rag-agents-prod.md](./phase-7b-rag-agents-prod.md) | **Phase 7 (Part B): RAG, Agents, MCP, Drift & Production Eval** | Topics 9–18 (Sections F–J): fine-tuning vs RAG, vector DBs, semantic/hybrid search, chunking, reranking, hallucination/RAGAS/guardrails, function calling, LangChain vs LangGraph (support-agent code), agents & MCP, AI drift & monitoring, model/workflow evaluation, phase revision & mixed test |
| [comparisons-and-formulas.md](./comparisons-and-formulas.md) | **Master Reference: All 35 Comparisons + Formulas** | Every comparison table requested in Section 4, every formula in Section 7 with symbols + worked numerical examples, and key conceptual distinctions |
| [final-interview-practice.md](./final-interview-practice.md) | **Final Interview Practice Section** | Prioritized Q bank, cross-question bank, scenario-based Qs, practical coding Qs (Django ORM, SQL, Python, FastAPI, ML), 5 system-design blueprints, common mistakes, quick revision notes, last-minute checklist |

---

## Standard Topic Format

Every topic across the phase guides follows the same interview-first template:

- **A. Concept and definition** — Definition first, easy explanation, what/why/how, types/categories, when to use, advantages, disadvantages, and common mistakes.
- **B. Practical example** — Realistic Python/Django/FastAPI/SQL/Scikit-learn/LangGraph example with line-by-line explanation and expected output or behavior.
- **C. Interview questions and answers** — Basic, Intermediate, and Advanced/Scenario questions answered in natural spoken first-person English, plus deeper notes for follow-ups.
- **D. Cross-questions and answers** — *"If the interviewer asks further…"* follow-ups with confident, concise answers.
- **E. Practical and scenario-based questions** — Production trade-offs, high-traffic behavior, debugging, optimization, testing, and monitoring.
- **Short recap** at the end of each topic, plus a **Phase-Level Revision & Mixed Interview Test** at the end of each phase.

---

## Suggested Study Order (Day 2 Sprint)

1. **Block 1 — Backend Core (2 hrs):** [Phase 3](./phase-3-django-drf.md) → focus heavily on ORM/SQL equivalents, `select_related`/`prefetch_related`, DRF ViewSets, JWT, middleware, transactions, and Celery.
2. **Block 2 — Modern Async APIs (1 hr):** [Phase 4](./phase-4-fastapi.md) → ASGI vs WSGI, event loop & blocking calls, DI, Pydantic, SQLAlchemy sessions, lifespan.
3. **Block 3 — Databases, Caching & Infra (1.5 hrs):** [Phase 5](./phase-5-database-backend.md) → JOINs, B-tree/composite indexes, `EXPLAIN ANALYZE`, ACID & isolation levels, Redis caching patterns, Docker & testing.
4. **Block 4 — Classical ML (1.5 hrs):** [Phase 6](./phase-6-machine-learning.md) → leakage, bias-variance, L1/L2, precision/recall/F1/ROC-AUC, 8 core algorithms, Scikit-learn `Pipeline`.
5. **Block 5 — DL & LLM Internals (1.5 hrs):** [Phase 7A](./phase-7a-dl-transformers-llm.md) → attention Q/K/V, tokenization/embeddings, 11-step LLM inference lifecycle, KV cache, decoding parameters, prompting.
6. **Block 6 — RAG, Agents, Drift & Eval (1.5 hrs):** [Phase 7B](./phase-7b-rag-agents-prod.md) → chunking/hybrid search/reranking, RAGAS & guardrails, tool calling vs agents, LangGraph, MCP, drift & monitoring.
7. **Final Hour — Active Recall:** Drill [Comparisons & Formulas](./comparisons-and-formulas.md) and [Final Interview Practice](./final-interview-practice.md), ending with the Last-Minute Revision Sheet.

---

## Progress Tracker

- [ ] Phase 3: Django & DRF (Topics 1–15)
- [ ] Phase 4: FastAPI (Topics 1–11)
- [ ] Phase 5: Database & Backend Engineering (Topics 1–12)
- [ ] Phase 6: Machine Learning (Topics 1–22)
- [ ] Phase 7A: Deep Learning, Transformers & LLM Internals (Topics 1–8)
- [ ] Phase 7B: RAG, Agents, MCP, Drift & Evaluation (Topics 9–18)
- [ ] Master Comparisons (35 tables) & Formulas
- [ ] Final Interview Practice, Coding & 5 System Designs

