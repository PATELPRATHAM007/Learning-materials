# Master Comparisons & Formulas Reference (Day 2 Interview Prep)

> **Purpose:** High-signal, interview-ready reference covering **all 35 required comparison tables** (Section 4), **all 11 required formula breakdowns with verified worked examples** (Section 7), and **all 8 essential conceptual distinctions** (End of Section 7).  
> **How to use:** Scan each table for the deciding trade-off, then practice saying the **Spoken takeaway** aloud in under 10 seconds.

---

## Table of Contents

### Part 1 — All 35 Required Comparison Tables (Section 4)
**Backend, Web, APIs & Auth**
1. [Django vs FastAPI vs Flask](#1-django-vs-fastapi-vs-flask)
2. [MVT vs MVC](#2-mvt-vs-mvc)
3. [APIView vs GenericAPIView vs ViewSet](#3-apiview-vs-genericapiview-vs-viewset)
4. [Authentication vs Authorization](#4-authentication-vs-authorization)
5. [JWT Access Token vs Refresh Token](#5-jwt-access-token-vs-refresh-token)
6. [`select_related` vs `prefetch_related`](#6-select_related-vs-prefetch_related)
7. [WSGI vs ASGI](#7-wsgi-vs-asgi)
8. [Sync vs Async](#8-sync-vs-async)

**Databases & Testing**
9. [SQL Database vs NoSQL Database](#9-sql-database-vs-nosql-database)
10. [PostgreSQL vs Redis](#10-postgresql-vs-redis)
11. [`INNER JOIN` vs `LEFT JOIN`](#11-inner-join-vs-left-join)
12. [Normalization vs Denormalization](#12-normalization-vs-denormalization)
13. [Unit vs Integration vs End-to-End Testing](#13-unit-vs-integration-vs-end-to-end-testing)

**Classical Machine Learning & Evaluation**
14. [Regression vs Classification](#14-regression-vs-classification)
15. [Supervised vs Unsupervised Learning](#15-supervised-vs-unsupervised-learning)
16. [Linear Regression vs Logistic Regression](#16-linear-regression-vs-logistic-regression)
17. [Decision Tree vs Random Forest](#17-decision-tree-vs-random-forest)
18. [Normalization vs Standardization](#18-normalization-vs-standardization)
19. [L1 vs L2 Regularization](#19-l1-vs-l2-regularization)
20. [Bias vs Variance](#20-bias-vs-variance)
21. [Overfitting vs Underfitting](#21-overfitting-vs-underfitting)
22. [Precision vs Recall](#22-precision-vs-recall)
23. [ROC-AUC vs PR-AUC](#23-roc-auc-vs-pr-auc)
24. [Batch vs Stochastic vs Mini-Batch Gradient Descent](#24-batch-vs-stochastic-vs-mini-batch-gradient-descent)

**Deep Learning, LLMs, RAG & Agents**
25. [CNN vs RNN vs LSTM vs Transformer](#25-cnn-vs-rnn-vs-lstm-vs-transformer)
26. [Encoder-Only vs Decoder-Only vs Encoder-Decoder Models](#26-encoder-only-vs-decoder-only-vs-encoder-decoder-models)
27. [Tokenization vs Embedding](#27-tokenization-vs-embedding)
28. [Dense vs Sparse Retrieval](#28-dense-vs-sparse-retrieval)
29. [Vector Database vs Relational Database](#29-vector-database-vs-relational-database)
30. [RAG vs Fine-Tuning](#30-rag-vs-fine-tuning)
31. [Tool Calling vs Agents](#31-tool-calling-vs-agents)
32. [Agentic Workflow vs Traditional Workflow](#32-agentic-workflow-vs-traditional-workflow)
33. [LangChain vs LangGraph](#33-langchain-vs-langgraph)
34. [MCP vs Function Calling](#34-mcp-vs-function-calling)
35. [Data Drift vs Concept Drift](#35-data-drift-vs-concept-drift)

### Part 2 — All Required Formulas Explained (Section 7)
1. [Linear Regression Prediction & Loss (MSE Cost)](#formula-1-linear-regression-prediction--loss-mse-cost)
2. [Logistic Regression, Sigmoid & Binary Cross-Entropy](#formula-2-logistic-regression-sigmoid--binary-cross-entropy)
3. [MSE, MAE, RMSE & R-Squared ($R^2$)](#formula-3-mse-mae-rmse--r-squared-r2)
4. [Confusion Matrix & Classification Metrics (Accuracy, Precision, Recall, Specificity, F1)](#formula-4-confusion-matrix--classification-metrics)
5. [Entropy & Information Gain (Decision Trees)](#formula-5-entropy--information-gain-decision-trees)
6. [Euclidean Distance, Cosine Similarity & Dot Product](#formula-6-euclidean-distance-cosine-similarity--dot-product)
7. [Gradient Descent Update Rule](#formula-7-gradient-descent-update-rule)
8. [L1 (Lasso) & L2 (Ridge) Regularization Objectives](#formula-8-l1-lasso--l2-ridge-regularization-objectives)
9. [Scaled Dot-Product Attention](#formula-9-scaled-dot-product-attention)
10. [IQR & Z-Score for Outlier Detection](#formula-10-iqr--z-score-for-outlier-detection)
11. [Bonus Production Formulas: RRF & PSI](#formula-11-bonus-production-formulas-rrf--psi)

### Part 3 — Essential Conceptual Distinctions (End of Section 7)
- [Statistical/Model Bias vs Dataset/Fairness Bias](#1-statisticalmodel-bias-vs-datasetfairness-bias)
- [Gradient Descent & Learning-Rate Behavior](#2-gradient-descent--learning-rate-behavior)
- [Loss Functions vs Optimizers](#3-loss-functions-vs-optimizers)
- [Early Stopping vs Regularization](#4-early-stopping-vs-regularization)
- [Outliers vs Noise](#5-outliers-vs-noise)
- [Model Parameters vs Hyperparameters](#6-model-parameters-vs-hyperparameters)
- [Training Loss vs Validation Loss (4 Curve Patterns)](#7-training-loss-vs-validation-loss-4-curve-patterns)
- [Why and How to Stop Training](#8-why-and-how-to-stop-training)

---

## Part 1 — All 35 Required Comparison Tables (Section 4)

### 1. Django vs FastAPI vs Flask

| Dimension | Django | FastAPI | Flask |
| --- | --- | --- | --- |
| **Philosophy** | Batteries-included full-stack framework | Modern, typed, async-first API framework | Minimalist microframework ("bring your own parts") |
| **Built-in tooling** | ORM, admin panel, auth, migrations, CSRF/security, templating | Pydantic validation, auto OpenAPI/Swagger docs, dependency injection | Routing, Jinja2 templates, basic request/response handling |
| **Async support** | Hybrid (WSGI default + growing ASGI/async views & ORM) | Native ASGI-first (`async def` built on Starlette) | WSGI-first (basic `async` views supported, sync extensions) |
| **Validation & docs** | Forms/Serializers (via DRF) + external schema tools (`drf-spectacular`) | First-class via Python type hints + Pydantic + auto `/docs` | Manual or via extensions (Marshmallow, Flask-Smorest) |
| **Learning curve / boilerplate** | Higher upfront conventions, fast once learned for large apps | Low boilerplate, intuitive for APIs | Very low to start, grows as you assemble architecture |
| **When to use each** | Content-rich apps, admin-heavy platforms, full-stack monoliths, CRUD apps needing fast secure delivery | High-throughput REST/JSON APIs, ML/LLM serving microservices, async I/O workloads | Small prototypes, simple internal services, or teams wanting full control over every library |

> **Spoken takeaway:** Django gives you the whole house pre-wired, FastAPI gives you a fast typed async API engine with auto-docs, and Flask gives you a blank frame to assemble only what you need.

---

### 2. MVT vs MVC

| Dimension | MVT (Model–View–Template, Django) | MVC (Model–View–Controller, Rails/Spring/ASP.NET) |
| --- | --- | --- |
| **Data & business logic** | **Model** (ORM classes, schema, domain rules) | **Model** (data layer, domain rules) |
| **Request-handling logic** | **View** (Python function/class deciding *what* data to return) | **Controller** (receives request, calls Model, picks View) |
| **Presentation / UI layer** | **Template** (HTML/text rendering layer) | **View** (UI/template rendered to the client) |
| **Who acts as the "Controller"?** | Django's framework itself (URL dispatcher + middleware) | Explicit Controller classes written by the developer |
| **Coupling & routing** | `urls.py` maps paths directly to Views | Router maps paths to Controller actions |
| **When to use each** | Django projects (server-rendered or DRF where Serializers/Renderers replace Templates) | Classic web frameworks and mental models separating UI (View) from orchestration (Controller) |

> **Spoken takeaway:** MVT is MVC with renamed roles—Django's View is the Controller, Django's Template is the View, and the framework handles URL-dispatching glue behind the scenes.

---

### 3. APIView vs GenericAPIView vs ViewSet

| Dimension | `APIView` | `GenericAPIView` (+ Mixins) | `ViewSet` / `ModelViewSet` |
| --- | --- | --- | --- |
| **Abstraction level** | Lowest (explicit HTTP methods) | Medium (reusable queryset/serializer hooks) | Highest (resource-oriented actions + routers) |
| **Methods defined** | `get()`, `post()`, `put()`, `patch()`, `delete()` | HTTP methods delegating to mixins (`list`, `retrieve`, `create`, etc.) | Actions: `list`, `retrieve`, `create`, `update`, `partial_update`, `destroy` |
| **Boilerplate** | Highest — you write querying, validation, pagination, responses manually | Moderate — declare `queryset`, `serializer_class`, pick mixins or concrete generics | Lowest — wire once to a `Router` to auto-generate list & detail URLs |
| **URL routing** | Manual `path()` per endpoint | Manual `path()` per endpoint | Automatic via `DefaultRouter` / `SimpleRouter` |
| **Custom non-CRUD logic** | Easiest and clearest | Good with minor overrides (`get_queryset`, `perform_create`) | Good with `@action(detail=True/False)` decorators |
| **When to use each** | Non-CRUD endpoints (webhooks, aggregations, custom RPC flows, ML inference) | Standard model endpoints where you want explicit control over allowed HTTP verbs and URLs | Standard REST CRUD resources where rapid, consistent routing and minimal boilerplate win |

> **Spoken takeaway:** Use `APIView` for custom logic, `GenericAPIView` (and concrete generics) for standard single-endpoint CRUD with explicit URLs, and `ModelViewSet` with a Router when you want full resource CRUD in a few lines.

---

### 4. Authentication vs Authorization

| Dimension | Authentication (AuthN) | Authorization (AuthZ) |
| --- | --- | --- |
| **Core question** | *"Who are you?"* | *"What are you allowed to do?"* |
| **Timing in request flow** | Runs **first** to verify identity | Runs **second**, after identity is known |
| **Mechanisms** | Passwords, OTP/MFA, API keys, SSO/OIDC, JWT signature check | RBAC (roles), ABAC (attributes), ACLs, OAuth scopes, object-level permissions |
| **Failure HTTP status** | `401 Unauthorized` (unauthenticated / invalid credentials) | `403 Forbidden` (authenticated, but lacks permission) |
| **Audit / risk if broken** | Account takeover / impersonation | Privilege escalation / IDOR (accessing another user's data) |
| **When to use each** | Every protected endpoint verifying a caller's identity | Every action touching scoped resources, tenant boundaries, or admin-only capabilities |

> **Spoken takeaway:** Authentication proves who you are (`401` if missing or invalid), and Authorization checks what you're allowed to touch (`403` if denied).

---

### 5. JWT Access Token vs Refresh Token

| Dimension | Access Token (JWT) | Refresh Token |
| --- | --- | --- |
| **Purpose** | Grants access to protected APIs on every request | Mints a new access token when the old one expires |
| **Lifetime** | Short-lived (minutes, e.g., 5–15 min) | Long-lived (days to weeks, e.g., 7–30 days) |
| **Where sent** | Every API call (`Authorization: Bearer <token>`) | Only to the dedicated `/token/refresh` endpoint |
| **Storage best practice** | In-memory (SPA) or short-lived `HttpOnly` cookie | `HttpOnly`, `Secure`, `SameSite` cookie (or encrypted secure mobile store) |
| **Revocation model** | Usually stateless (relies on short TTL unless using a denylist) | Stateful/revocable (tracked in DB/Redis + rotated on use to detect theft) |
| **Blast radius if leaked** | Limited by short expiry | High if unrotated/unrevoked — must support rotation and reuse detection |
| **When to use each** | Authorizing normal API requests without a DB lookup per request | Keeping users logged in securely without forcing frequent password re-entry |

> **Spoken takeaway:** Short-lived access tokens limit damage on API calls, while long-lived, rotated refresh tokens safely mint new access tokens only at the auth server.

---

### 6. `select_related` vs `prefetch_related`

| Dimension | `select_related` (Django ORM) | `prefetch_related` (Django ORM) |
| --- | --- | --- |
| **Relationship types** | Forward `ForeignKey`, `OneToOneField` (single-valued) | `ManyToManyField`, reverse `ForeignKey` (multi-valued) |
| **SQL mechanism** | **Single SQL query** using `INNER JOIN` / `LEFT OUTER JOIN` | **Separate SQL queries** (one per relation using `WHERE id IN (...)`) |
| **Where joining happens** | In the database | In Python memory (Django stitches related objects back) |
| **Row duplication risk** | None (each child row matches at most one parent) | Avoids Cartesian blow-up across many-to-many rows |
| **Customization** | Simple field traversal (`"author__org"`) | Supports `Prefetch(lookup, queryset=...)` for filtering/ordering |
| **When to use each** | Eliminating N+1 queries when fetching each item's single parent/profile | Eliminating N+1 queries when fetching lists of children, tags, or reverse relations |

> **Spoken takeaway:** Both solve the N+1 problem: `select_related` uses a SQL `JOIN` for single-object links, while `prefetch_related` runs a separate `IN` query and joins in Python for multi-object links.

---

### 7. WSGI vs ASGI

| Dimension | WSGI (Web Server Gateway Interface) | ASGI (Asynchronous Server Gateway Interface) |
| --- | --- | --- |
| **Execution model** | Synchronous (one request per worker thread/process at a time) | Asynchronous (event-loop concurrency + optional sync threadpool) |
| **Protocol support** | HTTP/1.x request–response only | HTTP/1.x, HTTP/2, WebSockets, SSE/streaming, lifespan events |
| **Typical servers** | Gunicorn, uWSGI, mod_wsgi | Uvicorn, Hypercorn, Daphne |
| **Typical frameworks** | Classic Django, Flask | FastAPI, Starlette, Django Channels / async Django |
| **Long-lived connections** | Poor fit (ties up a worker thread per open socket) | Strong fit (handles thousands of idle/streaming sockets on one loop) |
| **When to use each** | Standard synchronous CRUD APIs where DB/ORM calls are blocking | Streaming LLM tokens (SSE), WebSockets, chat, or high-concurrency async I/O APIs |

> **Spoken takeaway:** WSGI is synchronous HTTP-only (one blocking worker per request), while ASGI adds async concurrency plus WebSockets and streaming for modern I/O-heavy apps.

---

### 8. Sync vs Async

| Dimension | Synchronous (Sync) | Asynchronous (Async) |
| --- | --- | --- |
| **Execution flow** | Caller waits (blocks) until the operation finishes | Caller yields control while awaiting I/O and runs other tasks |
| **Best workload** | CPU-bound work or simple sequential scripts | I/O-bound work (HTTP calls, DB drivers, LLM API calls, file/network I/O) |
| **Concurrency scaling** | Needs more OS threads/processes (higher RAM & context-switch cost) | Single-threaded event loop handles many concurrent waits cheaply |
| **Pitfall** | Idle workers waste resources waiting on network latency | One blocking call (e.g., `time.sleep`, sync ORM) stalls the entire event loop |
| **Complexity / debugging** | Straightforward stack traces and state flow | Harder tracing, race conditions, async library compatibility ("function coloring") |
| **When to use each** | Straightforward CRUD apps, CPU-heavy math (use multiprocessing instead) | API gateways, fan-out requests to external/LLM APIs, streaming, WebSockets |

> **Spoken takeaway:** Async shines when you spend most time *waiting* on I/O, not *computing*—for CPU-bound work you need multiple processes, not `async/await`.

---

### 9. SQL Database vs NoSQL Database

| Dimension | SQL (Relational) | NoSQL (Document / KV / Wide-Column / Graph) |
| --- | --- | --- |
| **Data model** | Structured tables, rows, columns, foreign keys | Schema-flexible JSON docs, key-value pairs, column families, or graphs |
| **Schema enforcement** | Strict schema-on-write (migrations) | Flexible schema-on-read (validated in app layer) |
| **Consistency / transactions** | Strong **ACID** transactions and referential integrity | Often **BASE** / eventual consistency (though modern NoSQL adds multi-doc ACID) |
| **Query power** | Rich ad-hoc `JOIN`s, aggregations, constraints | Optimized for known access patterns; joins are limited or expensive |
| **Scaling style** | Primarily vertical + read replicas (sharding is harder) | Designed for horizontal sharding and multi-region distribution |
| **Examples** | PostgreSQL, MySQL, SQL Server | MongoDB, DynamoDB, Redis, Cassandra, Neo4j |
| **When to use each** | Complex relationships, billing/orders, analytics, strict integrity guarantees | High-scale key-value caching, nested/evolving documents, graph traversal, write-heavy logs |

> **Spoken takeaway:** Default to SQL when relationships and ACID consistency matter; reach for NoSQL when your access patterns are simple, schema-flexible, or demand massive horizontal scale.

---

### 10. PostgreSQL vs Redis

| Dimension | PostgreSQL | Redis |
| --- | --- | --- |
| **Primary role** | Durable system-of-record relational database | Ultra-fast in-memory data structure store / cache |
| **Storage medium** | Disk-backed (with RAM caching + WAL durability) | RAM-first (optional RDB/AOF persistence) |
| **Typical latency** | Single-digit to tens of milliseconds (depends on query/index) | Sub-millisecond (microseconds–1 ms in-memory) |
| **Data structures** | Tables, indexes, JSONB, arrays, PostGIS, `pgvector` | Strings, hashes, lists, sets, sorted sets, streams, pub/sub, TTLs |
| **Query complexity** | Full SQL (`JOIN`, CTEs, window functions, transactions) | Key-based lookups and atomic structure commands (no arbitrary joins) |
| **Cost per GB** | Low (SSD storage) | High (RAM is expensive) |
| **When to use each** | Source of truth for users, orders, history, complex queries, durable records | Caching, rate limiting, sessions, distributed locks, leaderboards, pub/sub, Celery broker |

> **Spoken takeaway:** PostgreSQL is your durable source of truth on disk; Redis is your sub-millisecond working memory in RAM for caching, rate limits, sessions, and queues.

---

### 11. `INNER JOIN` vs `LEFT JOIN`

| Dimension | `INNER JOIN` | `LEFT JOIN` (`LEFT OUTER JOIN`) |
| --- | --- | --- |
| **Rows returned** | Only rows with a matching key in **both** tables | **All** rows from the left table + matching rows from the right |
| **Unmatched left rows** | Dropped completely | Kept, with `NULL` filling all right-table columns |
| **Row count behavior** | At most `min`-like overlap (can grow on 1-to-many matches) | Always **at least** the left table's row count (unless filtered later) |
| **Classic bug / trap** | Silently losing records missing optional metadata (e.g., orders without coupon) | Putting a right-table filter in `WHERE` instead of `ON`, accidentally turning it into an `INNER JOIN` |
| **Example query** | Users **who have** placed at least one order | All users, **plus** their orders (`NULL` if zero orders — or `WHERE o.id IS NULL` to find inactive users) |
| **When to use each** | Reporting strictly valid intersections where missing counterpart rows are invalid | Preserving every primary entity and flagging missing/optional related records |

> **Spoken takeaway:** `INNER JOIN` keeps only matches in both tables, while `LEFT JOIN` keeps every left-side row and pads missing right-side matches with `NULL`—just be careful not to filter right-table columns in `WHERE`.

---

### 12. Normalization vs Denormalization

| Dimension | Normalization | Denormalization |
| --- | --- | --- |
| **Core goal** | Eliminate redundancy and update/insert/delete anomalies (1NF→3NF/BCNF) | Optimize read latency and simplify heavy query paths |
| **Schema shape** | Many focused tables linked via foreign keys | Fewer, wider tables with duplicated values or precomputed rollups |
| **Write performance & safety** | Fast, consistent updates (change once in one place) | Slower, riskier writes (must keep duplicated copies in sync) |
| **Read performance** | Slower for complex views (requires multiple `JOIN`s) | Faster reads (minimal or zero `JOIN`s) |
| **Storage footprint** | Compact (minimal duplicate data) | Larger (intentional duplication / materialized views) |
| **When to use each** | OLTP systems, transactional correctness, frequently updated records | OLAP/BI warehouses, read-heavy dashboards, snapshots (e.g., storing `unit_price_at_purchase` on an order line) |

> **Spoken takeaway:** Normalize first for write integrity and zero duplication; denormalize selectively (or use materialized views) only when profiling proves read joins are the bottleneck.

---
### 13. Unit vs Integration vs End-to-End Testing

| Dimension | Unit Test | Integration Test | End-to-End (E2E) Test |
| --- | --- | --- | --- |
| **Scope** | Single function, class, or pure logic module in isolation | Interaction across 2+ components (API + DB + cache + serializer) | Complete user journey across frontend, backend, DB, and external flows |
| **Dependencies** | Mocked/stubbed (no real DB, network, or clock) | Real or containerized services (test Postgres, Redis, DRF test client) | Full running stack (browser via Playwright/Cypress or live staging API) |
| **Speed** | Milliseconds per test | Tenths of a second to seconds | Seconds to tens of seconds |
| **Flakiness & maintenance** | Very low flakiness, easy to pinpoint root cause | Moderate — catches contract/schema/SQL bugs mocks miss | Higher flakiness (UI timing, network, seed data), expensive to maintain |
| **Coverage pyramid share** | Largest base (~70%) | Middle layer (~20%) | Smallest top (~10%, critical happy/revenue paths) |
| **When to use each** | Business rules, edge cases, parsers, math/metric helpers | ORM queries, migrations, auth permissions, API contracts, queue wiring | Signup/login, checkout, critical RAG/chat submission flows before release |

> **Spoken takeaway:** Test pure logic thoroughly with fast unit tests, prove components talk properly with integration tests, and reserve slower E2E tests for the handful of critical user journeys.

---

### 14. Regression vs Classification

| Dimension | Regression | Classification |
| --- | --- | --- |
| **Target output ($y$)** | Continuous numeric value (e.g., price, latency, temperature) | Discrete category/label (e.g., spam/ham, churn/stay, disease class) |
| **Prediction shape** | Real number $\hat{y} \in \mathbb{R}$ | Class label or probability vector $p(y = c \mid x) \in [0, 1]$ |
| **Common algorithms** | Linear/Ridge/Lasso, SVR, Gradient Boosted Trees, MLP | Logistic Regression, Random Forest, XGBoost, SVM, Neural Networks |
| **Typical loss functions** | MSE, MAE, Huber loss | Binary Cross-Entropy (Log Loss), Categorical Cross-Entropy |
| **Evaluation metrics** | MAE, RMSE, MSE, $R^2$, MAPE | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Log Loss |
| **When to use each** | Forecasting quantities ("how much?" / "how many?") | Assigning buckets or making yes/no decisions ("which class?") |

> **Spoken takeaway:** Regression predicts a continuous number scored by error size (RMSE/MAE/$R^2$), while classification predicts a discrete label or probability scored by decision quality (Precision/Recall/F1/AUC).

---

### 15. Supervised vs Unsupervised Learning

| Dimension | Supervised Learning | Unsupervised Learning |
| --- | --- | --- |
| **Training data** | Labeled pairs $(x_i, y_i)$ | Unlabeled inputs $x_i$ only |
| **Objective** | Learn a mapping $x \to y$ to predict unseen targets | Discover hidden structure, clusters, density, or lower-dim manifolds |
| **Core tasks** | Classification, regression, ranking | Clustering (K-Means, DBSCAN), dimensionality reduction (PCA, UMAP), anomaly detection |
| **Evaluation** | Direct against ground-truth labels (F1, RMSE, AUC) | Indirect / proxy (silhouette score, explained variance, downstream utility, human review) |
| **Data preparation cost** | High (labeling is expensive and slow) | Low upfront (no labels needed), harder to validate business usefulness |
| **When to use each** | Clear target outcome with historical labeled data (fraud, churn, house prices) | Exploration, customer segmentation, compression, detecting unknown anomalies |

> **Spoken takeaway:** Supervised learning learns from labeled answers to predict new ones; unsupervised learning finds hidden patterns or groupings when you don't have labels.

---

### 16. Linear Regression vs Logistic Regression

| Dimension | Linear Regression | Logistic Regression |
| --- | --- | --- |
| **Task type** | **Regression** (continuous target) | **Classification** (binary/multiclass despite the name!) |
| **Output range** | Unbounded $(-\infty, +\infty)$ | Probability strictly in $(0, 1)$ via sigmoid / softmax |
| **Core equation** | $\hat{y} = w^T x + b$ | $\hat{p} = \sigma(w^T x + b) = \frac{1}{1 + e^{-(w^T x + b)}}$ |
| **Loss function** | Mean Squared Error (MSE) | Binary Cross-Entropy (Log Loss) — convex! |
| **Parameter solving** | Closed-form OLS $(X^T X)^{-1} X^T y$ or Gradient Descent | Iterative optimization only (GD, Newton/L-BFGS); no closed form |
| **Decision boundary** | Fits a hyperplane *through* data points | Fits a linear hyperplane *separating* classes (at threshold $t$, default 0.5) |
| **When to use each** | Predicting continuous linear quantities with fast interpretable coefficients | Strong, interpretable, calibrated baseline for binary/multiclass classification |

> **Spoken takeaway:** Despite sharing "regression" in the name, linear regression predicts unbounded numbers using MSE while logistic regression squashes a linear score through sigmoid to predict class probabilities using log loss.

---

### 17. Decision Tree vs Random Forest

| Dimension | Decision Tree | Random Forest |
| --- | --- | --- |
| **Model family** | Single hierarchical tree of if/else splits | Bagged ensemble of many independent trees (majority vote / average) |
| **Bias / Variance** | Low bias (when deep), **high variance** (sensitive to tiny data changes) | Low bias, **much lower variance** (averaging cancels individual tree noise) |
| **Interpretability** | High — easy to visualize and trace every rule | Lower — hard to inspect 200 trees; use feature importance or SHAP |
| **Overfitting risk** | Very high unless pruned (`max_depth`, `min_samples_leaf`) | Much lower (bootstrapped rows + random feature subset per split decorrelate trees) |
| **Compute & latency** | Very fast to train and infer | Slower training, larger memory, slightly higher inference latency |
| **Feature scaling needed?** | No (monotonic splits are scale-invariant) | No (also scale-invariant) |
| **When to use each** | Regulated/explainable rules, fast baseline, small simple relationships | Strong out-of-the-box tabular baseline when accuracy and stability beat single-tree interpretability |

> **Spoken takeaway:** A single decision tree is easy to read but brittle and overfits; a random forest averages many decorrelated trees trained on bootstrapped data and random feature subsets to slash variance.

---

### 18. Normalization vs Standardization

| Dimension | Normalization (Min–Max Scaling) | Standardization (Z-Score Scaling) |
| --- | --- | --- |
| **Formula** | $x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$ | $x' = \frac{x - \mu}{\sigma}$ |
| **Output range / stats** | Bounded strictly to $[0, 1]$ (or $[a, b]$) | Unbounded; **mean = 0**, **std = 1** |
| **Sensitivity to outliers** | **Very high** — one extreme outlier crushes normal points into a tiny band | **Moderate** — outlier shifts $\mu, \sigma$, but doesn't hard-clip or collapse the bulk |
| **Distribution assumption** | No Gaussian assumption | Works best for roughly symmetric/Gaussian-like features (does *not* make data Gaussian!) |
| **Typical use cases** | Image pixels (0–255 → 0–1), bounded neural net inputs, cosine/distance features | Linear/logistic regression, SVM, k-NN, PCA, Ridge/Lasso, gradient descent convergence |
| **When to use each** | Known hard min/max bounds with minimal outliers (e.g., images) | Default scaler for tabular ML, especially with outliers or regularization/PCA |

> **Spoken takeaway:** Min–max normalization squashes values into `[0, 1]` and gets crushed by outliers; standardization centers data at mean 0 and std 1, making it the safer default for linear models, SVMs, and PCA.

---

### 19. L1 vs L2 Regularization

| Dimension | L1 Regularization (Lasso) | L2 Regularization (Ridge) |
| --- | --- | --- |
| **Penalty added** | $\lambda \sum_j \|w_j\|$ (absolute weights / Manhattan norm) | $\lambda \sum_j w_j^2$ (squared weights / Euclidean norm) |
| **Effect on weights** | Shrinks small weights **all the way to exact 0** (**sparsity**) | Shrinks weights smoothly **toward 0**, rarely exact 0 |
| **Feature selection** | **Yes** — acts as embedded feature selector | **No** — keeps all features with smaller magnitudes |
| **Correlated features** | Arbitrarily picks one and zeros out the others | Shares weight evenly across correlated features (more stable) |
| **Geometry / derivative** | Diamond constraint ball (sharp corners on axes); constant gradient $\pm\lambda$ | Circle/sphere constraint ball (smooth); gradient $2\lambda w$ shrinks near 0 |
| **When to use each** | High-dimensional sparse data where only a few features truly matter | Multicollinearity, dense signal across many features, better overall predictive stability (or combine via **Elastic Net**) |

> **Spoken takeaway:** L1 produces sparse models that zero out weak features for selection; L2 smoothly shrinks all weights without dropping them, which stabilizes correlated features.

---

### 20. Bias vs Variance

| Dimension | Bias (Error from Wrong Assumptions) | Variance (Error from Sensitivity to Noise) |
| --- | --- | --- |
| **Plain-English meaning** | Model is too simple to capture the true signal (systematically off) | Model is too complex and memorizes sample quirks (unstable across datasets) |
| **Training vs val error** | Both training error and validation error are **high** | Training error is **very low**, validation error is **high** (big gap) |
| **Failure mode** | **Underfitting** | **Overfitting** |
| **Typical causes** | Linear model on curved data, too much regularization, too few features | Very deep trees, huge unregularized NN, tiny dataset, noisy labels |
| **How to reduce it** | Increase capacity, add useful features, lower $\lambda$, train longer | More data, regularization (L1/L2/dropout), pruning, bagging/ensembles, early stopping |
| **When to prioritize fixing** | When even training performance fails your target | When training performance is strong but generalization drops sharply |

> **Spoken takeaway:** Bias is systematic error from oversimplifying (misses the target consistently); variance is instability from overfitting noise (scattered predictions across different training sets).

---

### 21. Overfitting vs Underfitting

| Dimension | Overfitting | Underfitting |
| --- | --- | --- |
| **Core diagnosis** | Memorizes training data & noise; fails to generalize | Fails to learn even the underlying pattern in training data |
| **Error signature** | Low train loss / high train score, **high val loss / low val score** | **High train loss** AND **high val loss** (small gap, both bad) |
| **Dominant error source** | High **variance** | High **bias** |
| **Example** | Degree-15 polynomial fitting 10 noisy points | Straight line fitting a sine wave |
| **Top fixes** | More data, regularization (L1/L2/dropout), simpler model, early stopping, CV | Richer model/features, less regularization, longer training, better preprocessing |
| **When to watch for it** | Validation loss curves upward while training loss keeps falling | Both curves flatten early at an unacceptable error floor |

> **Spoken takeaway:** Underfitting means both train and validation scores are poor (too simple); overfitting means train looks amazing while validation lags behind (memorizing noise).

---

### 22. Precision vs Recall

| Dimension | Precision | Recall (Sensitivity / TPR) |
| --- | --- | --- |
| **Formula** | $\frac{TP}{TP + FP}$ | $\frac{TP}{TP + FN}$ |
| **Core question** | *"Of everything I predicted positive, how many truly are?"* | *"Of all actual positives, how many did I catch?"* |
| **Error penalized** | **False Positives (FP)** — false alarms | **False Negatives (FN)** — missed positives |
| **Effect of raising threshold** | Usually **increases** (stricter positive bar → fewer FPs) | **Decreases** (more positives get missed → more FNs) |
| **Classic examples** | Spam filter (don't block real emails), recommendations, auto-fraud account freeze | Cancer screening, critical fraud detection, safety alerts, RAG retrieval top-$k$ |
| **When to use each** | Optimize Precision when **false alarms are costly** | Optimize Recall when **missing a real positive is dangerous/costly** (balance via **F1** or **$F_\beta$**) |

> **Spoken takeaway:** Precision guards against false alarms ("when I say yes, am I right?"); Recall guards against misses ("did I catch every real yes?")—and you trade them off by moving the probability threshold.

---

### 23. ROC-AUC vs PR-AUC

| Dimension | ROC-AUC | PR-AUC (Average Precision) |
| --- | --- | --- |
| **Axes plotted** | **TPR (Recall)** vs **FPR** $= \frac{FP}{FP + TN}$ across thresholds | **Precision** vs **Recall** across thresholds |
| **Uses True Negatives (TN)?** | **Yes** (inside FPR) | **No** (ignores abundant TNs) |
| **Random baseline score** | Always **0.50** (independent of class balance) | Equals **positive prevalence** (e.g., 0.01 if 1% positive!) |
| **Behavior on imbalanced data** | Can look **deceptively optimistic** (millions of TNs keep FPR tiny) | **Much more informative** — exposes surges in False Positives immediately |
| **What it summarizes** | Ranking quality: probability a random positive scores above a random negative | Ranking quality *specifically* for finding the positive class cleanly |
| **When to use each** | Balanced classes or when FP cost vs TN volume genuinely matters | **Heavily imbalanced** tasks (fraud, rare disease, anomaly detection, retrieval) |

> **Spoken takeaway:** ROC-AUC is always 0.5 for random guessing and can look flattering on imbalanced datasets because of huge True Negatives; PR-AUC focuses solely on the positive class and exposes false-positive blowups.

---

### 24. Batch vs Stochastic vs Mini-Batch Gradient Descent

| Dimension | Batch GD | Stochastic GD (SGD) | Mini-Batch GD |
| --- | --- | --- | --- |
| **Samples per update** | All $N$ samples | **1** sample | **$B$** samples (e.g., 32, 64, 128, 256) |
| **Gradient noise** | Zero (exact true dataset gradient) | Very high (noisy zig-zag updates) | Moderate (smooth enough, noise helps escape sharp minima/saddles) |
| **Speed per step** | Slowest (scans whole dataset for 1 step) | Fastest per step (instant update) | Fast via vectorized GPU/TPU parallelism |
| **Convergence path** | Smooth monotonic drop (on convex loss) | Erratic oscillation around minimum | Smooth-ish convergence with tuned LR schedule |
| **Memory footprint** | Huge (entire dataset/activations in RAM) | Tiny | Tunable via batch size $B$ (fits VRAM) |
| **When to use each** | Tiny datasets fitting easily in memory, exact convex optimization | Streaming/online updates where data arrives one example at a time | **Default for almost all deep learning** and large-scale ML training |

> **Spoken takeaway:** Batch GD is exact but too slow and memory-heavy; SGD is instant but noisy; mini-batch GD hits the sweet spot of GPU parallelism, memory control, and stable convergence.

---
### 25. CNN vs RNN vs LSTM vs Transformer

| Dimension | CNN | RNN | LSTM | Transformer |
| --- | --- | --- | --- | --- |
| **Core inductive bias** | Local spatial filters + translation equivariance | Sequential recurrence ($h_t$ from $h_{t-1}, x_t$) | Gated sequential memory (forget/input/output gates + cell state) | Global self-attention across all pairs of tokens |
| **Parallelism during training** | High (convolutions run in parallel) | Low (strict step-by-step $t=1 \dots T$) | Low (still sequential across time) | **Very high** (entire sequence processed in parallel) |
| **Long-range dependencies** | Needs deep stacks or dilation to widen receptive field | Poor (**vanishing/exploding gradients**) | Much better than vanilla RNN via additive cell state highway | **Best** — $O(1)$ path length between any two tokens |
| **Compute scaling w.r.t. length $T$** | $O(T \cdot k)$ (kernel size $k$) | $O(T)$ | $O(T)$ | **$O(T^2)$** for standard dense attention (KV-cache helps decode) |
| **Primary domains** | Images, vision, spectrograms, 1D local signals | Simple short sequences (mostly legacy) | Medium time-series, streaming audio/edge low-memory tasks | LLMs, NLP, multimodal, code, vision (ViT), audio (Whisper) |
| **When to use each** | Efficient vision / spatial edge models with strong locality | Rarely chosen today outside teaching or tiny recurrent baselines | Resource-constrained streaming time-series / on-device sequences | Large-scale language, multimodal, and long-context modeling |

> **Spoken takeaway:** CNNs exploit local spatial grids, RNNs read sequentially and forget long context, LSTMs add gates to retain memory longer, and Transformers replace recurrence with parallel self-attention that connects any two tokens directly at $O(T^2)$ cost.

---

### 26. Encoder-Only vs Decoder-Only vs Encoder-Decoder Models

| Dimension | Encoder-Only | Decoder-Only | Encoder-Decoder (Seq2Seq) |
| --- | --- | --- | --- |
| **Attention mask** | **Bidirectional** (each token sees left + right context) | **Causal / masked** (each token sees only past tokens) | Bidirectional encoder + causal decoder with **cross-attention** |
| **Training objective** | Masked Language Modeling (MLM), contrastive learning | Next-token prediction (autoregressive CLM) | Span corruption / denoising or source→target sequence generation |
| **Canonical examples** | BERT, RoBERTa, DeBERTa, embedding models (BGE, E5) | GPT, Claude, Gemini, Llama, Mistral, Qwen | T5, Flan-T5, BART, Whisper (audio→text), NMT models |
| **Strength** | Deep whole-sequence understanding & compact embeddings | Open-ended text generation, reasoning, few-shot/in-context learning | Clean separation when input & output lengths/modalities differ sharply |
| **Weakness** | Not naturally generative | Less efficient per parameter for pure classification/retrieval vs small encoders | Two stacks to serve/tune; less dominant at massive LLM scale |
| **When to use each** | Classification, NER, reranking, **dense embeddings for RAG** | Chatbots, coding, summarization, RAG synthesis, tool-using agents | Machine translation, audio transcription, structured seq2seq conversion |

> **Spoken takeaway:** Encoder-only models (BERT) read bidirectionally for understanding and embeddings; decoder-only models (GPT/Llama) predict the next token for generation and agents; encoder-decoder models (T5/Whisper) excel when mapping one sequence or modality cleanly to another.

---

### 27. Tokenization vs Embedding

| Dimension | Tokenization | Embedding |
| --- | --- | --- |
| **What it does** | Splits raw text into discrete chunks (**tokens**) and maps each to an integer **ID** | Maps each token ID (or whole chunk) to a dense floating-point **vector** in $\mathbb{R}^d$ |
| **Input → Output** | String → `[15496, 995, ...]` (variable-length list of discrete IDs) | Token ID / text → `[0.12, -0.44, 0.87, ...]` (dense continuous vector) |
| **Algorithm examples** | BPE, WordPiece, Unigram / SentencePiece | Lookup embedding matrix (in LLM), bi-encoder models (`text-embedding-3`, BGE, E5) |
| **Captures meaning/similarity?** | **No** — ID `402` and `403` have zero semantic relationship | **Yes** — semantically similar texts lie close in vector space (cosine similarity) |
| **Learned or fixed?** | Built from corpus subword frequencies; **frozen** during LLM inference/fine-tuning | Learned during training via gradient descent |
| **When to use each** | Preprocessing step for *every* Transformer/LLM (also governs context window & billing!) | Semantic search, RAG retrieval, clustering, classification features, LLM input layer |

> **Spoken takeaway:** Tokenization chops text into integer IDs the model can index (and bills you by), while embeddings turn those IDs or chunks into dense vectors where meaning becomes geometric distance.

---

### 28. Dense vs Sparse Retrieval

| Dimension | Dense Retrieval (Semantic / Vector) | Sparse Retrieval (Lexical / Keyword) |
| --- | --- | --- |
| **Representation** | Low-dim dense vectors (e.g., 384–3072 floats, mostly non-zero) | High-dim sparse vectors (vocab-sized 50k+, mostly zeros) |
| **Matching mechanism** | Cosine / dot-product / L2 similarity via ANN index (HNSW, IVF) | Exact term overlap + term frequency/rarity weighting (**BM25**, TF-IDF) |
| **Strength** | Captures **synonyms, paraphrase, intent** ("car" matches "automobile") | Captures **exact IDs, SKUs, error codes, acronyms, rare proper nouns** |
| **Weakness** | Can miss exact alphanumeric strings; higher embedding + index cost; domain drift | Fails on vocabulary mismatch ("heart attack" misses "myocardial infarction") |
| **Cold start / zero-shot** | Needs a good embedding model (domain-specific terms can degrade) | Works immediately with zero ML model training |
| **When to use each** | Conceptual Q&A, natural-language search, fuzzy paraphrased queries | Part numbers, legal citations, logs, exact names — **best: combine both (Hybrid + RRF + Reranker)** |

> **Spoken takeaway:** Sparse retrieval (BM25) nails exact keywords and codes, while dense retrieval nails meaning and paraphrases—production RAG almost always fuses both via Hybrid Search.

---

### 29. Vector Database vs Relational Database

| Dimension | Vector Database | Relational Database (RDBMS) |
| --- | --- | --- |
| **Core data type** | High-dimensional embedding vectors (+ JSON metadata payload) | Structured rows, typed columns, foreign keys |
| **Primary query** | **Approximate Nearest Neighbor (ANN)** similarity search ("top-$k$ closest") | **Exact** predicate matching, `JOIN`s, `GROUP BY`, range queries |
| **Index structures** | HNSW, IVF, PQ (DiskANN) | B-tree, Hash, GIN/GiST (note: `pgvector` adds HNSW/IVF inside Postgres!) |
| **Exactness guarantee** | **Approximate** (trades small recall loss for sub-10ms latency) | **Exact** deterministic results |
| **Transactions / ACID** | Often weaker or eventually consistent (tuned for read-heavy ANN) | Full **ACID** transactions & referential integrity |
| **Examples** | Qdrant, Milvus, Pinecone, Weaviate, Chroma | PostgreSQL (`+ pgvector`), MySQL, SQL Server |
| **When to use each** | Massive-scale RAG (tens/hundreds of millions of vectors), semantic search, recommendations | Source-of-truth entities, billing, permissions, strict joins (**start with `pgvector` for smaller scale!**) |

> **Spoken takeaway:** Relational DBs give exact SQL joins and ACID guarantees; vector DBs specialize in fast approximate nearest-neighbor search over embeddings—and at moderate scale, PostgreSQL with `pgvector` lets you keep both in one place.

---

### 30. RAG vs Fine-Tuning

| Dimension | RAG (Retrieval-Augmented Generation) | Fine-Tuning (SFT / LoRA / DPO) |
| --- | --- | --- |
| **Primary problem solved** | Injecting **external, fresh, private, verifiable knowledge** at query time | Teaching **behavior, tone, format, domain style, or specialized reasoning** |
| **Knowledge freshness** | **Instant** — update/delete index docs with zero retraining | **Static** — knowledge baked into weights until next training run |
| **Hallucination / citations** | Grounded in retrieved chunks; supports source citations & access control (RBAC) | Still hallucinates facts; cannot natively cite or enforce per-user document ACLs |
| **Cost & iteration speed** | Fast to build, cheaper upfront, ongoing retrieval/token latency | Expensive dataset curation + GPU training; lower runtime prompt tokens once trained |
| **Failure modes** | Bad chunking, weak retrieval, missed context, lost-in-the-middle | Catastrophic forgetting, overfitting to style, stale/memorized facts |
| **When to use each** | Changing company docs, support bots, regulated Q&A needing citations & permissions | Strict JSON/SQL output schemas, brand voice, niche task distillation, shrinking a huge prompt into a smaller fast model (**often combine both!**) |

> **Spoken takeaway:** Use RAG to give the model *facts* (fresh, private, cited), and use fine-tuning to teach the model *form and behavior* (tone, format, specialized task skill)—they solve different problems and complement each other.

---

### 31. Tool Calling vs Agents

| Dimension | Tool Calling (Function Calling) | Agents |
| --- | --- | --- |
| **Scope** | Single **capability**: model emits structured JSON args to invoke a tool | Full **control loop**: model plans, calls tools, inspects observations, retries, and decides when to stop |
| **Control flow** | Usually **1 turn** (or fixed app-orchestrated sequence) | **Dynamic multi-step loop** (ReAct: Reason → Act → Observe → Repeat) |
| **State & memory** | Stateless (app runs function and passes result back once) | Tracks multi-step state, intermediate results, errors, and stop conditions |
| **Reliability & cost** | Predictable latency, low token spend, easy to test | Variable latency/cost, risk of infinite loops or compounding errors |
| **Guardrails needed** | Schema validation, allowlists, auth checks | All of those **plus** `max_steps`, token/cost budgets, HITL approvals, evals |
| **When to use each** | Extracting parameters, looking up one DB record, calling a weather/calculator API | Open-ended tasks where the exact sequence of steps depends on intermediate tool outputs |

> **Spoken takeaway:** Tool calling is the *hands* (one structured function invocation); an agent is the *loop* that uses tool calls repeatedly, reads the outputs, and decides what to do next until the goal is met.

---

### 32. Agentic Workflow vs Traditional Workflow

| Dimension | Agentic Workflow | Traditional (Deterministic) Workflow |
| --- | --- | --- |
| **Path decision** | **LLM-driven** branching, tool choice, retries, and loops at runtime | **Hard-coded** `if/else`, DAGs, state machines, cron/Airflow pipelines |
| **Predictability** | Non-deterministic (same input can take different paths) | **100% deterministic** and repeatable |
| **Best input type** | Ambiguous, unstructured, natural language, varying multi-step goals | Well-defined structured rules, strict SLAs, repeatable ETL/CRUD |
| **Latency & cost** | Higher & variable (multiple LLM calls per run) | Low, fast, predictable (no LLM calls on routing) |
| **Testing & debugging** | Trajectory evals, trace observability (LangSmith/OTel), regression suites | Standard unit/integration tests and assertions |
| **When to use each** | Research, triage, coding assistants, exception handling across unstructured tools | Payments, auth, ETL, invoicing, known business rules (**start deterministic; add agency only at ambiguous steps**) |

> **Spoken takeaway:** Use traditional code whenever you already know the exact steps; use agentic steps only where ambiguity requires runtime reasoning—and wrap them in deterministic guardrails.

---

### 33. LangChain vs LangGraph

| Dimension | LangChain | LangGraph |
| --- | --- | --- |
| **Core abstraction** | Composable **chains/runnables (LCEL)** & integrations (loaders, splitters, retrievers, models) | Stateful **directed cyclic graphs** (nodes, conditional edges, shared typed `State`) |
| **Loops & branching** | Primarily linear / DAG pipelines (awkward for complex cyclic retries) | **First-class cycles**, conditional routing, parallel fan-out/fan-in |
| **State & persistence** | Basic memory wrappers (historically thin for complex multi-step apps) | Built-in **checkpointers**, thread persistence, resume, time-travel debugging |
| **Human-in-the-loop (HITL)** | Manual wiring outside the chain | Native `interrupt()` / pause-and-resume approval workflows |
| **Relationship** | Ecosystem toolkit (model wrappers, document loaders, tool adapters) | Orchestration runtime (works **with or without** LangChain components) |
| **When to use each** | Simple linear RAG pipelines, quick prototypes, standardized model/loader connectors | Production multi-step agents, retry/reflection loops, long-running stateful or HITL workflows |

> **Spoken takeaway:** LangChain gives you the building blocks and linear chains; LangGraph gives you the stateful graph engine for cyclic loops, persistence, retries, and human-in-the-loop agent orchestration.

---

### 34. MCP vs Function Calling

| Dimension | MCP (Model Context Protocol) | Function Calling (Tool Calling) |
| --- | --- | --- |
| **What layer it is** | **Standardized integration protocol** (client ↔ server over JSON-RPC: stdio / Streamable HTTP) | **LLM API feature** (model outputs structured JSON matching a tool schema) |
| **Who defines/executes it** | External **MCP Server** exposes tools, resources, and prompts; **any** MCP client discovers them | **Your application** defines schemas per provider and executes the function locally |
| **Portability / reuse** | **Write once, plug into many** AI hosts (IDEs, desktop apps, custom agents) — "USB-C for AI" | Coupled to each app's glue code & provider schema shape (OpenAI/Anthropic/Gemini) |
| **Capabilities beyond tools** | **Tools** + **Resources** (read-only context/files) + **Prompts** (reusable templates) + capability discovery | Tools/functions only (plus structured output mode) |
| **How they relate** | **Complementary!** Host discovers MCP tools → feeds their schemas to the LLM → LLM uses function calling → host invokes MCP server | Trigger mechanism inside the model itself |
| **When to use each** | Sharing reusable integrations (GitHub, Jira, DB, Slack) across multiple agents/hosts cleanly | Tightly scoped, single-app internal functions where a full MCP server would be overkill |

> **Spoken takeaway:** Function calling is *how the LLM asks to run a tool*; MCP is the *standardized USB-C protocol* for discovering, securing, and connecting those tools across different apps and hosts—they work together, not against each other.

---

### 35. Data Drift vs Concept Drift

| Dimension | Data Drift (Covariate Shift) | Concept Drift |
| --- | --- | --- |
| **Mathematical shift** | **$P(X)$ changes**, while $P(y \mid X)$ stays roughly the same | **$P(y \mid X)$ changes** (same input $X$ now maps to a different true label $y$!) |
| **Plain-English meaning** | The *inputs* arriving in production look different from training | The *relationship / meaning* between inputs and outcomes has changed |
| **Concrete example** | Sudden wave of younger shoppers or new camera lighting changing image pixels | Fraudsters invent a new pattern using normal-looking transactions; inflation shifts what "fair price" means |
| **How quickly you detect it** | **Fast & label-free** — compare feature distributions (PSI, KS test, Jensen–Shannon) | **Harder / slower** — needs delayed ground-truth labels (or error proxies & shadow checks) |
| **Remediation** | Re-weight/collect fresh input data, inspect ETL/schema bugs, retrain if model extrapolates poorly | **Retrain / adapt on recent labeled data** (old labels may actively hurt!), shorter sliding window |
| **When to suspect each** | Input stats/embeddings shift even before labels arrive (always rule out data pipeline bugs first!) | Input distributions look totally stable, yet live accuracy/conversion drops |

> **Spoken takeaway:** Data drift means the *inputs* changed ($P(X)$ shifted) — detectable without labels via PSI or KS tests; concept drift means the *rules of the world* changed ($P(y \mid X)$ shifted) — requiring fresh labels and retraining.

---
## Part 2 — All Required Formulas Explained (Section 7)

*(All worked numerical examples below are step-by-step arithmetic-verified.)*

---

### Formula 1. Linear Regression Prediction & Loss (MSE Cost)

**Formulas**
$$\hat{y}^{(i)} = w^T x^{(i)} + b$$
$$J(w, b) = \frac{1}{m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)^2 \qquad \left(\text{sometimes } \frac{1}{2m}\sum_{i=1}^{m}\left(\hat{y}^{(i)} - y^{(i)}\right)^2 \text{ so the } 2 \text{ cancels in } \frac{\partial J}{\partial w}\right)$$

- **Plain-English intuition:** Draw the straight line (or hyperplane) whose average **squared** vertical distance to the actual data points is as small as possible. Squaring makes all errors positive, penalizes big misses harshly, and keeps the loss smooth and convex.
- **Symbols:**
  - $x^{(i)}$: input feature vector for sample $i$
  - $w$: learned weight (slope) vector; $b$: bias (intercept)
  - $y^{(i)}$: true target; $\hat{y}^{(i)}$: predicted target
  - $m$: number of training examples
  - $J(w, b)$: MSE cost function to minimize
- **Worked example:** Given 3 points $(1, 3), (2, 5), (3, 8)$ and candidate line $\hat{y} = 2x + 1$ ($w = 2, b = 1$):
  - Predictions: $\hat{y} = [3, 5, 7]$
  - Residuals $(\hat{y} - y)$: $[0, 0, -1]$ → squared errors: $[0, 0, 1]$
  - $\text{MSE} = \frac{0 + 0 + 1}{3} = \frac{1}{3} \approx 0.3333$ (with $\frac{1}{2m}$ factor: $J = \frac{1}{6} \approx 0.1667$)
- **Interview takeaway / trap:** Squaring makes MSE **sensitive to outliers** and **convex** (one global minimum for linear regression). Also, $\frac{1}{2m}$ doesn't change the optimal $(w, b)$—it's just a calculus convenience.

---

### Formula 2. Logistic Regression, Sigmoid & Binary Cross-Entropy

**Formulas**
$$z = w^T x + b, \qquad \hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}$$
$$\mathcal{L}_{\text{BCE}}(y, \hat{p}) = -\frac{1}{m} \sum_{i=1}^{m} \Big[\, y^{(i)} \ln(\hat{p}^{(i)}) + \big(1 - y^{(i)}\big) \ln\!\big(1 - \hat{p}^{(i)}\big) \,\Big]$$

- **Plain-English intuition:** First compute a linear score $z$ (the **log-odds**), squash it with sigmoid into a probability in $(0, 1)$, then use Binary Cross-Entropy (Log Loss) to punish confident *wrong* predictions exponentially harder than mild misses.
- **Symbols:**
  - $z$: logit (linear score / log-odds $\ln\frac{p}{1-p}$)
  - $\sigma(z)$: sigmoid function mapping $(-\infty, +\infty) \to (0, 1)$
  - $\hat{p}^{(i)}$: predicted probability that $y^{(i)} = 1$
  - $y^{(i)} \in \{0, 1\}$: true binary label
  - $\ln$: natural logarithm (base $e$)
- **Worked example:**
  - *Single sample:* Let $z = 0.5x - 1$. At $x = 4$, $z = 1.0$:
    - $\hat{p} = \sigma(1) = \frac{1}{1 + e^{-1}} \approx \frac{1}{1 + 0.367879} \approx 0.7311$
    - If true $y = 1$: loss $= -\ln(0.731059) \approx 0.3133$ (low penalty — right direction).
    - If true $y = 0$: loss $= -\ln(1 - 0.731059) = -\ln(0.268941) \approx 1.3133$ (much higher penalty).
    - If the model was confidently wrong ($z = -2 \Rightarrow \hat{p} \approx 0.1192$, yet $y = 1$): loss $= -\ln(0.119203) \approx 2.1269$!
  - *Batch of 3:* $(y, \hat{p}) = (1, 0.8), (0, 0.2), (1, 0.6)$:
    - Losses: $-\ln(0.8) = 0.223144$, $-\ln(0.8) = 0.223144$, $-\ln(0.6) = 0.510826$
    - Mean BCE $= \frac{0.223144 + 0.223144 + 0.510826}{3} = \frac{0.957114}{3} \approx 0.3190$
- **Interview takeaway / trap:** **Why not use MSE for logistic regression?** Because $\sigma(z)$ wrapped inside MSE is **non-convex** (bad local minima) and saturating sigmoid kills gradients when confident-and-wrong. BCE cancels the sigmoid derivative, keeping the objective **convex** with clean gradient $(\hat{p} - y)x$.

---

### Formula 3. MSE, MAE, RMSE & R-Squared ($R^2$)

**Formulas**
$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}, \qquad \text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$
$$R^2 = 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}} = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}$$

- **Plain-English intuition:**
  - **MAE:** average absolute miss (same units, treats every error linearly — robust to outliers).
  - **MSE:** average squared miss (squared units, hammers large errors).
  - **RMSE:** square root of MSE (back in original target units, still sensitive to large errors).
  - **$R^2$:** fraction of target variance your model explains *compared to just predicting the mean $\bar{y}$*.
- **Symbols:** $n$ = sample count; $y_i$ = actual; $\hat{y}_i$ = predicted; $\bar{y}$ = mean of actual $y_i$; $SS_{\text{res}}$ = residual sum of squares; $SS_{\text{tot}}$ = total sum of squares.
- **Worked example:** $y = [10, 15, 20, 25]$, $\hat{y} = [12, 14, 18, 28]$ ($n = 4$, $\bar{y} = 17.5$):
  - Errors $y_i - \hat{y}_i = [-2, 1, 2, -3]$
  - $|e| = [2, 1, 2, 3]$ (sum $= 8$) → **MAE** $= 8/4 = 2.00$
  - $e^2 = [4, 1, 4, 9]$ (sum $= 18 = SS_{\text{res}}$) → **MSE** $= 18/4 = 4.50$
  - **RMSE** $= \sqrt{4.5} \approx 2.1213$ *(note $\text{RMSE} \ge \text{MAE}$ always!)*
  - $y_i - \bar{y} = [-7.5, -2.5, 2.5, 7.5]$ → squared $= [56.25, 6.25, 6.25, 56.25]$ (sum $= 125.0 = SS_{\text{tot}}$)
  - **$R^2$** $= 1 - \frac{18}{125} = 1 - 0.144 = 0.856$ (model explains 85.6% of variance).
- **Interview takeaway / trap:** **$R^2$ can be negative** on test data when a model performs *worse* than simply predicting the constant mean $\bar{y}$. Also, adding useless features always inflates training $R^2$—use **Adjusted $R^2$** or **validation RMSE/MAE**.

---

### Formula 4. Confusion Matrix & Classification Metrics

**Concrete 2×2 Confusion Matrix ($N = 200$ total)**

| | **Predicted Positive (1)** | **Predicted Negative (0)** | **Row Total** |
| --- | :---: | :---: | :---: |
| **Actual Positive (1)** | **TP = 80** | **FN = 20** (Type II error) | 100 |
| **Actual Negative (0)** | **FP = 10** (Type I error) | **TN = 90** | 100 |
| **Column Total** | 90 | 110 | **200** |

**Formulas & Worked Calculations (all from the matrix above)**
- **Accuracy** $= \frac{TP + TN}{TP + TN + FP + FN} = \frac{80 + 90}{200} = \frac{170}{200} = \mathbf{0.8500\ (85.0\%)}$
- **Precision** $= \frac{TP}{TP + FP} = \frac{80}{80 + 10} = \frac{80}{90} \approx \mathbf{0.8889\ (88.9\%)}$
- **Recall (Sensitivity / TPR)** $= \frac{TP}{TP + FN} = \frac{80}{80 + 20} = \frac{80}{100} = \mathbf{0.8000\ (80.0\%)}$
- **Specificity (TNR)** $= \frac{TN}{TN + FP} = \frac{90}{90 + 10} = \frac{90}{100} = \mathbf{0.9000\ (90.0\%)}$ *(note: $\text{FPR} = 1 - \text{Specificity} = 0.10$)*
- **F1-Score** (harmonic mean of Precision & Recall):
  $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2TP}{2TP + FP + FN} = \frac{2(80)}{2(80) + 10 + 20} = \frac{160}{190} \approx \mathbf{0.8421\ (84.2\%)}$$

- **Plain-English intuition:** Accuracy checks overall correctness; Precision checks alarm trustworthiness; Recall checks positive coverage; Specificity checks negative coverage; F1 uses the **harmonic mean** so a terrible score in *either* Precision or Recall pulls F1 down sharply (unlike a simple average).
- **Symbols:** $TP$ = true positive, $TN$ = true negative, $FP$ = false positive (false alarm), $FN$ = false negative (miss).
- **Interview takeaway / trap:** **Accuracy paradox:** if 99% of transactions are legitimate, predicting "not fraud" for everyone gets **99% accuracy** with **0% recall**. Never quote accuracy alone on imbalanced data.

---

### Formula 5. Entropy & Information Gain (Decision Trees)

**Formulas**
$$H(S) = -\sum_{c=1}^{C} p_c \log_2(p_c)$$
$$\text{IG}(S, A) = H(S) - \sum_{v \in \text{values}(A)} \frac{|S_v|}{|S|} H(S_v)$$

- **Plain-English intuition:** **Entropy** measures impurity/disorder in bits ($0$ = completely pure, all one class; $1$ = 50/50 coin flip for binary classes). **Information Gain** is how much impurity drops after splitting on feature $A$—decision trees pick the split with the highest IG.
- **Symbols:** $S$ = node dataset; $p_c$ = fraction of class $c$ in $S$; $A$ = candidate feature/split; $S_v$ = subset routed to branch $v$; $|S_v|/|S|$ = fraction of rows going to branch $v$.
- **Worked example (binary split):**
  - Parent $S$: 10 samples (`6+`, `4−`):
    $$H(S) = -\left(0.6\log_2 0.6 + 0.4\log_2 0.4\right) = 0.442179 + 0.528771 = \mathbf{0.970951\text{ bits}}$$
  - Split on feature $A$ into **Left** (6 samples: `5+`, `1−`) and **Right** (4 samples: `1+`, `3−`):
    - $H(\text{Left}) = -\left(\frac{5}{6}\log_2\frac{5}{6} + \frac{1}{6}\log_2\frac{1}{6}\right) = 0.219195 + 0.430827 = 0.650022$
    - $H(\text{Right}) = -\left(\frac{1}{4}\log_2\frac{1}{4} + \frac{3}{4}\log_2\frac{3}{4}\right) = 0.500000 + 0.311278 = 0.811278$
  - Weighted child entropy:
    $$\frac{6}{10}(0.650022) + \frac{4}{10}(0.811278) = 0.390013 + 0.324511 \approx \mathbf{0.714525\text{ bits}}$$
  - **Information Gain:** $\text{IG}(S, A) = 0.970951 - 0.714525 = \mathbf{0.256426\text{ bits}}$ *(26.4% impurity reduction!)*
- **Interview takeaway / trap:** Raw IG **favors high-cardinality features** (like `user_id` creating 1-row pure leaves). Mitigate with **Gain Ratio** (C4.5) or depth/min-samples pruning. Most production libraries (scikit-learn) default to **Gini impurity** ($1 - \sum p_c^2$) because it avoids `log2` and gives nearly identical splits.

---

### Formula 6. Euclidean Distance, Cosine Similarity & Dot Product

**Formulas**
$$d_E(\mathbf{a}, \mathbf{b}) = \|\mathbf{a} - \mathbf{b}\|_2 = \sqrt{\sum_{i=1}^{d}(a_i - b_i)^2}$$
$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{d} a_i b_i, \qquad \cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \,\|\mathbf{b}\|_2}$$

- **Plain-English intuition:** **Euclidean distance** measures straight-line gap between tips (sensitive to vector length/magnitude). **Cosine similarity** measures the angle between arrows ignoring length ($+1$ same direction, $0$ orthogonal/unrelated, $-1$ opposite). **Dot product** blends *both* angle and magnitude ($\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\|\mathbf{b}\|\cos\theta$).
- **Symbols:** $\mathbf{a}, \mathbf{b} \in \mathbb{R}^d$; $\|\mathbf{a}\|_2 = \sqrt{\sum a_i^2}$ is the L2 norm (length); $\theta$ is the angle between vectors.
- **Worked example:** Let $\mathbf{a} = (3, 4)$ ($\|\mathbf{a}\| = 5$), $\mathbf{b} = (6, 8)$ ($\|\mathbf{b}\| = 10$), $\mathbf{c} = (-4, 3)$ ($\|\mathbf{c}\| = 5$), $\mathbf{d} = (5, 12)$ ($\|\mathbf{d}\| = 13$):
  - **$\mathbf{a}$ vs $\mathbf{b}$ (same direction, double length):**
    - $\mathbf{a}\cdot\mathbf{b} = 3(6)+4(8) = \mathbf{50}$
    - $d_E = \sqrt{(3-6)^2 + (4-8)^2} = \sqrt{9+16} = \mathbf{5.0000}$
    - $\cos(\theta) = \frac{50}{5 \times 10} = \mathbf{1.0000}$ *(identical meaning/direction despite non-zero Euclidean distance!)*
  - **$\mathbf{a}$ vs $\mathbf{c}$ (orthogonal):**
    - $\mathbf{a}\cdot\mathbf{c} = 3(-4)+4(3) = \mathbf{0}$
    - $d_E = \sqrt{(3-(-4))^2 + (4-3)^2} = \sqrt{49+1} = \sqrt{50} \approx \mathbf{7.0711}$
    - $\cos(\theta) = \frac{0}{5 \times 5} = \mathbf{0.0000}$
  - **$\mathbf{a}$ vs $\mathbf{d}$ (close angle, very different length):**
    - $\mathbf{a}\cdot\mathbf{d} = 15+48 = \mathbf{63}$, $d_E = \sqrt{4+64} = \sqrt{68} \approx \mathbf{8.2462}$, $\cos(\theta) = \frac{63}{5\times 13} = \frac{63}{65} \approx \mathbf{0.9692}$
- **Interview takeaway / trap:** Notice **$\mathbf{a}$ is farther from $\mathbf{d}$ than from $\mathbf{c}$ in Euclidean distance** ($8.25 > 7.07$), yet **far closer in cosine similarity** ($0.969 > 0.000$)! When embeddings are **L2-normalized** ($\|\mathbf{a}\| = \|\mathbf{b}\| = 1$), cosine similarity, dot product, and squared Euclidean distance ($2 - 2\cos\theta$) all give the **exact same ranking**.

---

### Formula 7. Gradient Descent Update Rule

**Formula**
$$w_{t+1} = w_t - \eta \, \nabla_w J(w_t)$$

- **Plain-English intuition:** Stand on a loss hill, measure which direction slopes steepest *upward* (the gradient), and take a step of size $\eta$ in the **opposite** (downhill) direction. Repeat until the slope approaches zero.
- **Symbols:** $w_t$ = parameter(s) at step $t$; $\eta > 0$ = learning rate; $\nabla_w J(w_t)$ = gradient (partial derivative vector of loss $J$ w.r.t. $w$).
- **Worked example (2 iterations):** Minimize $J(w) = (w - 3)^2$ (minimum is $w^* = 3$), derivative $\frac{dJ}{dw} = 2(w - 3)$. Start at $w_0 = 0$, learning rate $\eta = 0.2$:
  - **Start:** $w_0 = 0.00$, loss $J(0) = (0 - 3)^2 = \mathbf{9.00}$
  - **Iteration 1:**
    - Gradient: $g_0 = 2(0 - 3) = -6.00$
    - Update: $w_1 = 0 - 0.2(-6.00) = \mathbf{1.20}$ → new loss $J(1.20) = (-1.80)^2 = \mathbf{3.24}$
  - **Iteration 2:**
    - Gradient: $g_1 = 2(1.20 - 3) = -3.60$
    - Update: $w_2 = 1.20 - 0.2(-3.60) = \mathbf{1.92}$ → new loss $J(1.92) = (-1.08)^2 = \mathbf{1.1664}$
  *(Notice the error shrinks by factor $1 - 2\eta = 0.6$ every step!)*
- **Interview takeaway / trap:** Notice the minus sign! And on $J(w) = (w - 3)^2$, $\eta = 0.5$ lands at $w^* = 3$ in **1 step**, $\eta = 0.8$ **oscillates** across $3$ ($0 \to 4.8 \to 1.92$), and $\eta > 1.0$ **diverges to infinity**.

---

### Formula 8. L1 (Lasso) & L2 (Ridge) Regularization Objectives

**Formulas**
$$J_{\text{L1}}(w) = J_{\text{base}}(w) + \lambda \sum_{j=1}^{p} |w_j|$$
$$J_{\text{L2}}(w) = J_{\text{base}}(w) + \lambda \sum_{j=1}^{p} w_j^2$$
*(Elastic Net combines both: $\lambda_1 \sum |w_j| + \lambda_2 \sum w_j^2$. Note: bias/intercept $b$ is **not** regularized!)*

- **Plain-English intuition:** Add a "complexity tax" to the loss function so the model can't blow up weights to chase noise. L1 taxes absolute size (pushing small weights to exact **0**); L2 taxes squared size (punishing huge weights harder while leaving tiny weights non-zero).
- **Symbols:** $J_{\text{base}}(w)$ = data loss (e.g., MSE or BCE); $\lambda \ge 0$ = regularization strength hyperparameter (often `alpha` in scikit-learn, `C = 1/λ` in `LogisticRegression`); $p$ = number of feature weights.
- **Worked example ($\lambda = 0.2$):** Compare **Model A** (dense: $w = [3, -1, 0.5]$, MSE $= 1.00$) vs **Model B** (sparse: $w = [3.2, 0, 0]$, MSE $= 1.15$):
  - **L1 norms:** $\|w_A\|_1 = 3 + 1 + 0.5 = 4.5$; $\|w_B\|_1 = 3.2 + 0 + 0 = 3.2$
    - $J_{\text{L1}}(A) = 1.00 + 0.2(4.5) = \mathbf{1.900}$
    - $J_{\text{L1}}(B) = 1.15 + 0.2(3.2) = \mathbf{1.790}$ ← **L1 prefers sparser Model B!**
  - **L2 squared norms:** $\|w_A\|_2^2 = 9 + 1 + 0.25 = 10.25$; $\|w_B\|_2^2 = 3.2^2 + 0 + 0 = 10.24$
    - $J_{\text{L2}}(A) = 1.00 + 0.2(10.25) = \mathbf{3.050}$ ← **L2 still prefers Model A!**
    - $J_{\text{L2}}(B) = 1.15 + 0.2(10.24) = \mathbf{3.198}$
- **Interview takeaway / trap:** **Always standardize/scale features before L1 or L2!** Otherwise a feature measured in millimeters (tiny weight) vs kilometers (huge weight) gets taxed unfairly. Also remember scikit-learn's `C` parameter is **inverse** regularization (smaller `C` = stronger penalty).

---

### Formula 9. Scaled Dot-Product Attention

**Formula**
$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

- **Plain-English intuition:** Every token asks a question (**Query**), checks how well it matches every token's label (**Key**) via dot product, scales down by $\sqrt{d_k}$ so softmax doesn't saturate, converts scores to weights summing to 1 (**softmax**), and outputs a weighted blend of **Values**.
- **Symbols:** $Q \in \mathbb{R}^{n \times d_k}$ (queries), $K \in \mathbb{R}^{m \times d_k}$ (keys), $V \in \mathbb{R}^{m \times d_v}$ (values), $d_k$ = key/query dimension per head, `softmax` applied **row-wise**.
- **Worked 2×2 example** ($n = m = 2$, $d_k = 2$, $\sqrt{d_k} = \sqrt{2} \approx 1.414214$):
  $$Q = \begin{bmatrix}1 & 0\\ 1 & 1\end{bmatrix}, \quad K = \begin{bmatrix}1 & 0\\ 0 & 1\end{bmatrix}, \quad V = \begin{bmatrix}2 & 4\\ 6 & 8\end{bmatrix}$$
  1. **Raw scores $QK^T$:**
     $$QK^T = \begin{bmatrix}1 & 0\\ 1 & 1\end{bmatrix}\begin{bmatrix}1 & 0\\ 0 & 1\end{bmatrix} = \begin{bmatrix}1 & 0\\ 1 & 1\end{bmatrix}$$
  2. **Scale by $\frac{1}{\sqrt{2}}$:**
     $$\frac{QK^T}{\sqrt{2}} = \begin{bmatrix}0.707107 & 0.000000\\ 0.707107 & 0.707107\end{bmatrix}$$
  3. **Row-wise softmax** ($e^{0.707107} \approx 2.028115$, $e^0 = 1.0$, row-1 sum $= 3.028115$):
     $$A = \begin{bmatrix}2.028115 / 3.028115 & 1.0 / 3.028115\\ 0.5 & 0.5\end{bmatrix} \approx \begin{bmatrix}0.669762 & 0.330238\\ 0.500000 & 0.500000\end{bmatrix}$$
  4. **Weighted blend $A \cdot V$:**
     - Row 1: $[0.669762(2)+0.330238(6),\; 0.669762(4)+0.330238(8)] \approx \mathbf{[3.3210,\; 5.3210]}$ *(full precision: $[3.320954,\; 5.320954]$)*
     - Row 2: $[0.5(2)+0.5(6),\; 0.5(4)+0.5(8)] = \mathbf{[4.0000,\; 6.0000]}$
- **Interview takeaway / trap:** **Why divide by $\sqrt{d_k}$?** If $q, k$ components are zero-mean unit-variance, $q \cdot k$ has variance **$d_k$** (std $\sqrt{d_k}$). Without scaling, large $d_k$ (e.g., 128) pushes scores to extreme values where softmax saturates to near-one-hot and **gradients vanish**. Also note: decoder causal masking sets future entries to $-\infty$ *before* softmax so they become exact `0`.

---

### Formula 10. IQR & Z-Score for Outlier Detection

**Formulas**
$$\text{IQR} = Q_3 - Q_1, \qquad \text{Lower Fence} = Q_1 - 1.5 \cdot \text{IQR}, \qquad \text{Upper Fence} = Q_3 + 1.5 \cdot \text{IQR}$$
$$z = \frac{x - \mu}{\sigma} \qquad (\text{common flag: } |z| > 3)$$

- **Plain-English intuition:** **IQR** uses quartiles (resistant to extreme points) to flag values far outside the middle 50% box. **Z-score** counts how many standard deviations a point lies from the mean (works best for roughly bell-shaped data without extreme skew).
- **Symbols:** $Q_1, Q_3$ = 25th and 75th percentiles; $\mu$ = mean; $\sigma$ = standard deviation (use sample $s$ with $n-1$ when estimating from a sample).
- **Worked example:** Sorted dataset ($n = 8$): $[10, 12, 13, 14, 15, 16, 18, 40]$
  - **IQR method (median-of-halves):** Lower half $[10,12,13,14] \Rightarrow Q_1 = 12.5$; upper half $[15,16,18,40] \Rightarrow Q_3 = 17.0$
    - $\text{IQR} = 17.0 - 12.5 = 4.5$
    - Lower fence $= 12.5 - 1.5(4.5) = \mathbf{5.75}$; Upper fence $= 17.0 + 1.5(4.5) = \mathbf{23.75}$
    - Check: **`40 > 23.75` → flagged as outlier!** *(Note: NumPy linear interpolation gives $Q_1=12.75, Q_3=16.5, \text{IQR}=3.75$, fences $[7.125, 22.125]$ — also flags `40`.)*
  - **Z-score method:**
    - Mean $\mu = \frac{10+12+13+14+15+16+18+40}{8} = \frac{138}{8} = \mathbf{17.25}$
    - $\sum (x_i - 17.25)^2 = 52.5625 + 27.5625 + 18.0625 + 10.5625 + 5.0625 + 1.5625 + 0.5625 + 517.5625 = 633.5$
    - Population $\sigma = \sqrt{633.5/8} = \sqrt{79.1875} \approx \mathbf{8.8987}$ *(sample $s = \sqrt{633.5/7} = \sqrt{90.5} \approx 9.5131$)*
    - $z(40) = \frac{40 - 17.25}{8.8987} \approx \mathbf{+2.5565}$ *(with sample $s$: $+2.3914$)*; $z(10) = \frac{10 - 17.25}{8.8987} \approx \mathbf{-0.8147}$
- **Interview takeaway / trap:** Look at that **masking effect**! `40` is blatantly anomalous and IQR catches it easily (`40 > 23.75`), yet it **misses `|z| > 3`** because `40` itself inflated $\mu$ (from ~14 to 17.25) and $\sigma$! In skewed production data, prefer **IQR** or **Modified Z-score** (median + MAD).

---

### Formula 11. Bonus Production Formulas: RRF & PSI

#### 11a. Reciprocal Rank Fusion (RRF — Hybrid Search)
$$\text{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k + \text{rank}_r(d)}$$
- **Plain-English intuition:** Combine ranked lists from incompatible retrievers (e.g., BM25 scores `[0..20]` + cosine scores `[-1..1]`) using **rank position only**—no fragile score normalization needed. Constant $k$ (standard `k = 60`) dampens the advantage of being #1 vs #3 while rewarding docs appearing near the top across *multiple* retrievers.
- **Symbols:** $d$ = document; $\mathcal{R}$ = set of retrievers; $\text{rank}_r(d)$ = 1-based rank of $d$ in retriever $r$ (omit term if absent); $k$ = smoothing constant (typically `60`).
- **Worked example ($k = 60$):**
  - Doc A (BM25 #1, Dense #3): $\frac{1}{61} + \frac{1}{63} = 0.016393 + 0.015873 = \mathbf{0.032266}$ ← **#1 overall!**
  - Doc B (BM25 #5, Dense #1): $\frac{1}{65} + \frac{1}{61} = 0.015385 + 0.016393 = \mathbf{0.031778}$ ← #2
  - Doc C (BM25 #2, absent in Dense): $\frac{1}{62} = \mathbf{0.016129}$ ← #3
- **Interview takeaway / trap:** RRF throws away raw score confidence gaps—if BM25 had one *exact* SKU hit far ahead of everything else, pair RRF with a **cross-encoder reranker** on the top 20–50 fused candidates.

#### 11b. Population Stability Index (PSI — Data Drift Monitoring)
$$\text{PSI} = \sum_{i=1}^{B} (A_i - E_i) \ln\!\left(\frac{A_i}{E_i}\right)$$
- **Plain-English intuition:** Measures how much a feature's (or prediction score's) bucketed distribution shifted from baseline training (**Expected**) to production (**Actual**). Always $\ge 0$ (`0` = identical histograms).
- **Symbols:** $B$ = number of bins (often 10 quantile bins); $E_i$ = baseline/training proportion in bin $i$; $A_i$ = production/actual proportion in bin $i$. *(Clip tiny floor like `1e-6` to avoid `ln(0)` or division by zero!)*
- **Worked example (4 bins):** Baseline $E = [0.25, 0.25, 0.25, 0.25]$, Production $A = [0.10, 0.20, 0.30, 0.40]$:
  - Bin 1: $(0.10 - 0.25)\ln(0.10/0.25) = (-0.15)(-0.916291) = 0.137444$
  - Bin 2: $(0.20 - 0.25)\ln(0.20/0.25) = (-0.05)(-0.223144) = 0.011157$
  - Bin 3: $(0.30 - 0.25)\ln(0.30/0.25) = (+0.05)(+0.182322) = 0.009116$
  - Bin 4: $(0.40 - 0.25)\ln(0.40/0.25) = (+0.15)(+0.470004) = 0.070501$
  - **Total PSI** $= 0.137444 + 0.011157 + 0.009116 + 0.070501 = \mathbf{0.2282}$
- **Rule-of-thumb thresholds:** `< 0.10` = stable (no major shift); `0.10–0.25` = **moderate shift (investigate!)**; `>= 0.25` = **major shift (retrain / fix pipeline)**.
- **Interview takeaway / trap:** High PSI flags **data drift** ($P(X)$ changed), *not* necessarily degraded accuracy—and it **misses concept drift** ($P(y|X)$ changed with unchanged inputs). Also sensitive to bin count/edges, so fix bin edges on the baseline set.

---

## Part 3 — Essential Conceptual Distinctions (End of Section 7)

### 1. Statistical/Model Bias vs Dataset/Fairness Bias

| Aspect | Statistical / Model Bias | Dataset / Prediction (Fairness, Sampling, Selection) Bias |
| --- | --- | --- |
| **Meaning** | Systematic error from oversimplifying assumptions (part of bias–variance trade-off) | Unrepresentative data, historical skew, leakage, or disparate error rates across groups |
| **Example** | Fitting a straight line to curved data (underfitting) | Training a hiring model on historically skewed résumés, or surveying only paying users (**survivorship/selection bias**) |
| **Primary fix** | Increase model capacity, add better features, reduce regularization | Stratified/diverse sampling, label audits, debiasing constraints, subgroup metric evals (disparate impact, equalized odds) |
| **Interview trap** | *Don't conflate the two!* When asked "What is bias in ML?", clarify **both** meanings in 1 sentence before answering | Adding more parameters will **not** fix dataset bias—it just memorizes the skew more accurately |

---

### 2. Gradient Descent & Learning-Rate Behavior

| Learning Rate ($\eta$) | Loss Curve Behavior | Symptom / Outcome | Fix |
| --- | --- | --- | --- |
| **Too low** | Smooth, painfully slow downward creep | Exhausts compute budget before converging; may stall in flat plateaus | Raise $\eta$, use Adam/adaptive optimizer, add warmup + cosine decay |
| **Just right** | Steep initial drop, smoothly flattening near minimum | Reaches strong low loss reliably | Keep schedule; optionally decay $\eta$ near end to settle cleanly |
| **Too high (oscillating)** | Sawtooth/bouncy curve jumping across the valley walls | Stops improving or hovers well above the minimum | Lower $\eta$ (e.g., $\div 3$ or $\div 10$), add LR decay or gradient clipping |
| **Way too high (diverging)** | Loss shoots **upward** exponentially → `NaN` / `Inf` | Weights explode; training crashes | Immediately cut $\eta$, check feature scaling, inspect exploding gradients / clip norms |

---

### 3. Loss Functions vs Optimizers

- **Loss function** (*what* to minimize — defines the scoreboard): measures how wrong predictions are against labels (MSE, MAE, Cross-Entropy, Huber, InfoNCE). Changing the loss changes *what solution is optimal* (e.g., MAE → median, MSE → mean).
- **Optimizer** (*how* to minimize it — defines the navigation algorithm): updates weights using gradients (SGD, SGD+Momentum, RMSProp, Adam, AdamW). It decides step sizes, direction smoothing, and per-parameter scaling.
- **One-liner:** *"The loss function defines the terrain; the optimizer decides how you walk downhill."*

---

### 4. Early Stopping vs Regularization

- **Explicit regularization (L1, L2, Dropout, Weight Decay):** modifies the **objective or architecture** to constrain parameter capacity throughout training (e.g., shrinking weights or randomly masking neurons).
- **Early stopping:** acts as **implicit regularization** via training **time** — halts training right when validation loss stops improving, before weights finish memorizing noise.
- **Best practice:** They are **complementary**, not mutually exclusive. Use weight decay/dropout to shape model smoothness, *and* checkpoint the best validation epoch with early stopping to avoid wasting epochs and overfitting late in training. *(In linear regression trained with GD, early stopping actually behaves remarkably similarly to L2 shrinkage!)*

---

### 5. Outliers vs Noise

- **Outliers:** rare, extreme observations lying far from the bulk of data. They can be **real signal** (e.g., a legitimate \$50,000 fraud purchase or viral traffic spike) *or* **data bugs** (sensor glitch, missing `-999` sentinel, extra zero). Never blindly delete them—investigate domain meaning first!
- **Noise:** pervasive, small-to-moderate random fluctuations across *many* observations (measurement jitter, human label disagreement, irreducible variance $\epsilon$). You can't "delete" noise rows; you handle it via regularization, averaging/ensembles, larger datasets, or robust losses (MAE/Huber).
- **One-liner:** *"Outliers are rare extremes (bug or precious signal—always inspect!); noise is background static spread everywhere."*

---

### 6. Model Parameters vs Hyperparameters

| Aspect | Model Parameters | Hyperparameters |
| --- | --- | --- |
| **Who sets them?** | **Learned from data** automatically during training | **Chosen by the engineer / search** *before* training starts |
| **Saved inside model artifact?** | Yes (weights, biases, tree split thresholds, embeddings) | Recorded in config / MLflow (not optimized by backprop) |
| **Examples** | Linear weights $w$, bias $b$, CNN filters, LLM transformer weights | Learning rate $\eta$, batch size, `max_depth`, $\lambda$ (L1/L2), $k$ in k-NN, dropout rate, epochs, top-$k$ in RAG |
| **How tuned?** | Gradient descent / OLS / greedy tree splitting | Grid/Random/Bayesian search (Optuna) on a **validation set** (never the final test set!) |

---

### 7. Training Loss vs Validation Loss (4 Curve Patterns)

| Pattern | Training Loss | Validation Loss | Diagnosis | Primary Action |
| --- | --- | --- | --- | --- |
| **1. Underfitting** | High & flat (barely drops) | High & flat (tracks close to train) | Model lacks capacity, bad features, too much regularization, or LR too small | Add capacity/features, lower $\lambda$, tune LR, verify labels aren't corrupted |
| **2. Good Fit** | Drops smoothly & stabilizes low | Drops alongside train & stabilizes close (tiny gap) | Well-calibrated generalization | Checkpoint best weights; evaluate once on untouched test set |
| **3. Overfitting** | Drops continuously toward ~0 | Drops, **bottoms out, then climbs upward** (widening gap) | Model memorizing training noise | Early stop at val minimum, add data, dropout/L1/L2/weight decay, simplify model |
| **4. Data Issue / Leakage** | Normal or high | **Suspiciously lower than train**, wildly erratic spikes, or unrealistically ~0 on epoch 1 | **Val < Train** → train-time dropout/heavy augmentation, easier val split, *or* **target leakage**! Erratic spikes → bad LR, tiny val set, or corrupt batches | Audit split & pipeline for leakage first; check `model.eval()` mode, inspect outlier batches, verify class balance |

---

### 8. Why and How to Stop Training

- **Why stop?** Prevent **overfitting** (late memorization raises validation loss), avoid **wasting GPU/cloud budget** on flat diminishing returns, and preserve the **best generalizing checkpoint** rather than the *last* epoch's weights.
- **How to stop cleanly (practical checklist):**
  - **Best-checkpoint saving:** always save the weights at the lowest validation loss (or highest target metric, e.g., PR-AUC / F1), *not* the final epoch.
  - **`patience`:** wait $P$ consecutive epochs (e.g., 5–10) with no improvement before aborting—prevents stopping early on a tiny noisy bump.
  - **`min_delta`:** require improvement to exceed a meaningful threshold (e.g., `val_loss < best - 1e-4`) so floating-point noise doesn't reset patience forever.
  - **Val-loss plateau + LR scheduler:** pair `ReduceLROnPlateau` (lower LR first to see if loss drops again) with early stopping (`patience` > scheduler patience).
  - **Compute / wall-clock budget:** hard cap on `max_epochs`, tokens, or GPU-hours, paired with **warmup** so noisy first epochs don't falsely trigger stopping.
