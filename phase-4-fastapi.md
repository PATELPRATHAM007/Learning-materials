# Phase 4: FastAPI — Complete Interview Prep Guide

> **Target Roles:** Python Developer · Backend Developer · AI Engineer  
> **Stack Baseline:** Python 3.11+ · FastAPI 0.115+ · Pydantic v2 · SQLAlchemy 2.0 (async) · Starlette · Uvicorn · `pwdlib` (Argon2id) · PyJWT  
> **How to Use This Guide:** Read **A** for crisp definitions and mental models, run or trace **B** to lock in syntax, practice saying **C** and **D** out loud in first person, use **E** for system-design and debugging follow-ups, and review **Short Recap** before your interview.

---

## Table of Contents

- [4.1 ASGI vs WSGI](#41-asgi-vs-wsgi)
- [4.2 Routing and Dependency Injection](#42-routing-and-dependency-injection)
- [4.3 Pydantic and Validators](#43-pydantic-and-validators)
- [4.4 Request/Response Lifecycle](#44-requestresponse-lifecycle)
- [4.5 `async` and `await`](#45-async-and-await)
- [4.6 SQLAlchemy ORM](#46-sqlalchemy-orm)
- [4.7 Authentication and JWT](#47-authentication-and-jwt)
- [4.8 Middleware and Exception Handling](#48-middleware-and-exception-handling)
- [4.9 Background Tasks](#49-background-tasks)
- [4.10 Lifespan Events](#410-lifespan-events)
- [4.11 FastAPI vs Django vs Flask](#411-fastapi-vs-django-vs-flask)
- [Complete Capstone Mini App](#complete-capstone-mini-app)
- [Phase 4 Quick Reference Summary](#phase-4-quick-reference-summary)
- [Phase 4 Mixed Interview Test (10 Questions)](#phase-4-mixed-interview-test-10-questions)

---

## 4.1 ASGI vs WSGI

### A. Concept and Definition

**Proper Definition:**
- **WSGI (Web Server Gateway Interface, PEP 3333):** A Python standard defining a **synchronous**, request-response interface between a web server (like Gunicorn or uWSGI) and a Python web application (like Flask or traditional Django). Each call has the signature `app(environ, start_response)` and returns an iterable of bytes.
- **ASGI (Asynchronous Server Gateway Interface):** The modern successor to WSGI defining an **asynchronous**, event-driven interface between an ASGI server (like Uvicorn, Hypercorn, or Daphne) and a Python web application (like Starlette, FastAPI, or async Django). Each call is a coroutine with the signature `async def app(scope, receive, send) -> None`.

**Easy Explanation:**  
Think of WSGI like a single-line post office counter: one worker picks up a letter (`environ`), works on it from start to finish without helping anyone else, hands back the reply (`start_response` + body), and only then moves to the next customer. If the worker waits 2 seconds for a database or LLM API response, that worker sits idle doing nothing. To handle 100 waiting customers simultaneously, you need 100 workers or threads.

ASGI is like a skilled waiter with a notepad running on an **event loop**: they take Table 1's order, send it to the kitchen (`await`), and immediately walk over to Table 2, Table 3, and Table 4 while the kitchen cooks. One worker can juggle thousands of I/O-bound connections at once — plus persistent two-way connections like WebSockets and Server-Sent Events (SSE), which WSGI was never built for.

#### Why ASGI Exists
1. **High concurrency for I/O-bound workloads:** Modern APIs call databases, Redis, HTTP microservices, vector stores, and LLM APIs where most time is spent waiting on the network.
2. **Long-lived & streaming protocols:** WebSockets, SSE (crucial for streaming LLM tokens), and HTTP/2 need bidirectional, non-blocking message passing.
3. **Standardized app lifecycle:** ASGI natively defines `lifespan` events (`startup` and `shutdown`) to initialize and clean up shared resources like connection pools and ML models.

#### ASGI vs WSGI Comparison Table

| Dimension | WSGI | ASGI |
| :--- | :--- | :--- |
| **Execution model** | Synchronous (one request per worker/thread) | Asynchronous (`async`/`await` on an event loop) |
| **Callable signature** | `def app(environ, start_response) -> Iterable[bytes]` | `async def app(scope, receive, send) -> None` |
| **Protocols supported** | HTTP/1.x request-response only | HTTP/1.x, HTTP/2, WebSockets, SSE, lifespan |
| **Lifecycle events** | Not standardized in the spec | Built-in `lifespan.startup` / `lifespan.shutdown` |
| **Concurrency model** | Multi-process / multi-thread workers | Cooperative multitasking on an event loop (plus multiple worker processes for CPU cores) |
| **Streaming / Long polling** | Awkward; holds a worker/thread open for the whole connection | Native and cheap; yields control while waiting |
| **Typical servers** | Gunicorn (sync/gthread), uWSGI | Uvicorn, Hypercorn, Daphne, Granian |
| **Typical frameworks** | Flask, Django (classic) | FastAPI, Starlette, Litestar, Quart, Django Channels / async Django |
| **CPU-bound tasks** | Needs multiple processes (still limited by GIL per process) | Needs multiple processes / process pool / task queue (event loop must NOT be blocked) |

#### How Starlette, Uvicorn, and Gunicorn + UvicornWorker Fit Together

- **Starlette:** Lightweight ASGI web framework/toolkit. FastAPI is built *on top of* Starlette (`class FastAPI(Starlette)`). Starlette provides routing, middleware, WebSockets, background tasks, `TestClient`, static files, and the ASGI plumbing. FastAPI adds Pydantic validation, dependency injection, automatic OpenAPI/Swagger docs, and security utilities.
- **Uvicorn:** A fast ASGI **server** built on `uvloop` (a Cython wrapper around `libuv`, the same loop Node.js uses) and `httptools` (fast HTTP parser). It owns the socket, parses HTTP/WebSocket bytes, creates `scope`/`receive`/`send`, and invokes your FastAPI app.
- **Gunicorn + `UvicornWorker`:** Gunicorn is a mature **process manager** (pre-fork worker model). On its own, Gunicorn speaks WSGI. Pairing it with `UvicornWorker` (`-k uvicorn.workers.UvicornWorker` or the standalone `uvicorn-worker` package `-k uvicorn_worker.UvicornWorker`) lets Gunicorn manage multiple OS processes (e.g., 4 workers on a 4-core box, auto-restarting crashed workers, graceful reloads) while each worker runs a Uvicorn ASGI event loop inside. *(Note: Uvicorn itself also supports `--workers N` directly, which is often preferred in containers or Kubernetes where the orchestrator manages scaling and health checks.)*

#### Event Loop Basics (How ASGI Works Internally)
An **`asyncio` event loop** runs in a single thread per process. It keeps a queue of ready tasks and uses OS-level I/O multiplexing (`epoll` on Linux, `kqueue` on macOS, `IOCP` on Windows) to watch thousands of sockets at once:
1. A coroutine runs until it hits `await some_io()`.
2. It registers its socket/future with the event loop and **suspends** itself, returning control to the loop.
3. The loop picks another coroutine whose I/O is ready (or whose timer fired) and runs it.
4. When the OS signals that bytes arrived on socket #1, the loop wakes up coroutine #1 right where it paused.

#### How ASGI Handles the 3 Event Types (`scope["type"]`)

| `scope["type"]` | Incoming Events (`await receive()`) | Outgoing Events (`await send(...)`) | Purpose |
| :--- | :--- | :--- | :--- |
| **`"http"`** | `http.request` (`body`, `more_body`), `http.disconnect` | `http.response.start` (`status`, `headers`), `http.response.body` (`body`, `more_body`) | Standard HTTP requests, chunked uploads, streaming responses, SSE |
| **`"websocket"`** | `websocket.connect`, `websocket.receive` (`text`/`bytes`), `websocket.disconnect` | `websocket.accept`, `websocket.send` (`text`/`bytes`), `websocket.close` | Bidirectional real-time chat, live notifications, audio/token streaming |
| **`"lifespan"`** | `lifespan.startup`, `lifespan.shutdown` | `lifespan.startup.complete` / `.failed`, `lifespan.shutdown.complete` / `.failed` | Load DB pools, Redis, HTTP clients, ML models once per worker before accepting traffic |

#### When to Use, Advantages, Disadvantages, Common Mistakes
- **When to use ASGI:** I/O-heavy REST APIs, microservices calling external APIs/LLMs, WebSockets, SSE streaming, high concurrent connections.
- **When WSGI is still fine:** Simple internal admin tools, CRUD apps dominated by fast synchronous ORM queries with modest traffic, teams heavily invested in Django's mature sync ecosystem.
- **Advantages of ASGI:** Massive concurrency with low memory per connection, native streaming/WebSockets, standard lifespan hooks, clean modern typing with FastAPI.
- **Disadvantages of ASGI:** Easy to accidentally block the event loop with sync code; slightly steeper debugging mental model (async stack traces, `MissingGreenlet`); async libraries needed across the stack (e.g., `asyncpg`, `httpx`).
- **Common Mistakes:**
  1. Confusing **Gunicorn** (process manager / WSGI server) with **Uvicorn** (ASGI server) or thinking FastAPI is a server (FastAPI is an *app*; it needs Uvicorn/Hypercorn to serve traffic).
  2. Assuming `async` makes CPU-bound work faster (it does not — one event loop uses one CPU core and one thread).
  3. Running `uvicorn app:app --reload` in production (reload mode is single-process, adds file-watcher overhead, and can stall/leak memory).
  4. Opening 100 workers blindly on a 2-core container (wastes RAM and causes context-switching; each worker also duplicates ML models and DB connection pools!).

---

### B. Practical Example

A raw ASGI 3.0 application handling all three event types (`lifespan`, `http`, `websocket`) without any framework — seeing this once removes all mystery about how FastAPI works under the hood.

```python
# raw_asgi_demo.py
# Run with: uvicorn raw_asgi_demo:app --port 8000
import json


async def app(scope, receive, send):
    event_type = scope["type"]

    if event_type == "lifespan":
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                print("Startup: initialize DB pool / ML model")
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                print("Shutdown: close DB pool / flush logs")
                await send({"type": "lifespan.shutdown.complete"})
                return

    elif event_type == "http":
        # Read request body (may arrive in multiple chunks)
        body_chunks = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body_chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                break

        payload = json.dumps({
            "method": scope["method"],
            "path": scope["path"],
            "body_length": sum(len(c) for c in body_chunks),
        }).encode("utf-8")

        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"application/json")],
        })
        await send({
            "type": "http.response.body",
            "body": payload,
            "more_body": False,
        })

    elif event_type == "websocket":
        message = await receive()
        if message["type"] == "websocket.connect":
            await send({"type": "websocket.accept"})

        while True:
            event = await receive()
            if event["type"] == "websocket.disconnect":
                break
            if event["type"] == "websocket.receive":
                text = event.get("text", "")
                await send({
                    "type": "websocket.send",
                    "text": f"echo: {text}",
                })
```

**Line-by-Line Explanation of Important Lines:**
- `async def app(scope, receive, send):` — Every ASGI 3.0 app (including FastAPI itself) exposes this exact coroutine interface.
- `scope["type"]` — Dictionary carrying connection metadata (`"http"`, `"websocket"`, `"lifespan"`, plus `method`, `path`, `headers`, `query_string`).
- `await receive()` — Async function returning the next event dict from the client/server (request body chunk, WS frame, or lifespan signal).
- `more_body` — Lets HTTP requests and responses stream in chunks without buffering gigabytes into memory.
- `await send({"type": "http.response.start", ...})` followed by `http.response.body` — ASGI splits headers and body into separate messages, enabling streaming and SSE natively.
- `lifespan.startup.complete` / `lifespan.shutdown.complete` — The server waits for this acknowledgment before accepting traffic (startup) or exiting (shutdown).

**Expected Behavior:**
- On startup, Uvicorn prints `Startup: initialize DB pool / ML model`.
- `GET /health` returns HTTP `200` with `{"method": "GET", "path": "/health", "body_length": 0}`.
- Connecting with a WebSocket client and sending `"hello"` replies `"echo: hello"`.
- On `Ctrl+C`, Uvicorn sends `lifespan.shutdown`, waits for `lifespan.shutdown.complete`, prints the shutdown line, and exits cleanly.

---

### C. Interview Questions and Answers

1. **[Basic] What is the difference between WSGI and ASGI?**  
   > "WSGI is Python's older, synchronous server-app interface — one worker handles one HTTP request from start to finish before moving to the next, which is how Flask and traditional Django work. ASGI is the async successor used by FastAPI and Starlette. It uses `async def app(scope, receive, send)` on an event loop, so a single worker can handle many concurrent I/O-bound requests and natively supports WebSockets, streaming/SSE, and standardized lifespan events."  
   *Deeper note:* WSGI's `environ` is a dict of CGI-style strings and returns an iterable synchronously; ASGI uses structured event dictionaries passed via `receive()` and `send()` coroutines.

2. **[Basic] What roles do FastAPI, Starlette, Uvicorn, and Gunicorn play?**  
   > "FastAPI is the web framework layer that gives us Pydantic validation, dependency injection, and OpenAPI docs, and it's built directly on Starlette, which provides the core ASGI toolkit like routing, middleware, and WebSockets. Uvicorn is the actual ASGI server that opens sockets, runs the `uvloop` event loop, and speaks HTTP to our app. In production, people often run Gunicorn with `UvicornWorker` as a process manager so multiple Uvicorn event-loop processes share traffic across CPU cores and automatically restart if one crashes."  
   *Deeper note:* On modern Gunicorn deployments, the standalone `uvicorn-worker` package (`uvicorn_worker.UvicornWorker`) is recommended because `uvicorn.workers.UvicornWorker` is deprecated in newer Uvicorn releases; alternatively, `uvicorn --workers N` or 1 Uvicorn process per Kubernetes pod is standard.

3. **[Intermediate] How does ASGI handle HTTP, WebSockets, and lifespan events through one single function?**  
   > "Every connection or lifecycle hook passes a `scope` dictionary with a `type` field — `'http'`, `'websocket'`, or `'lifespan'`. For HTTP, the app receives `http.request` chunks and sends `http.response.start` followed by `http.response.body`. For WebSockets, it receives `websocket.connect`, sends `websocket.accept`, and loops over `websocket.receive` and `websocket.send` frames until `websocket.disconnect`. For lifespan, it handles `lifespan.startup` and `lifespan.shutdown` messages before traffic starts and after traffic stops."  
   *Deeper note:* This uniform message-passing design is why pure ASGI middleware can inspect HTTP, WebSocket, and lifespan traffic cleanly without buffering whole response bodies.

4. **[Advanced/Scenario] You deploy FastAPI behind Gunicorn with 4 `UvicornWorker` processes, and each worker handles 500 concurrent requests. Does that mean you need 2,000 OS threads?**  
   > "No — not for async I/O-bound endpoints. Each of the 4 Gunicorn workers is a separate OS process running its own single-threaded `asyncio` event loop. That loop uses OS multiplexing like `epoll` to track all 500 sockets inside that single thread and only runs Python code when a socket is ready. We only use threads if we run synchronous `def` endpoints or `run_in_threadpool`, which go to AnyIO's threadpool — 40 threads per worker by default."  
   *Deeper note:* Watch out for database connection pools and memory multiplier: 4 workers × a pool of 20 connections = 80 total DB connections, and 4 workers × a 1 GB ML model = 4 GB RAM!

---

### D. Cross-Questions and Answers

- **If the interviewer asks: "Why does `gunicorn -k uvicorn.workers.UvicornWorker` beat just increasing `--workers` on Uvicorn?"**  
  > "Historically Gunicorn offered battle-tested pre-fork process supervision, graceful reloads, timeout killing of hung workers, and richer hooks/config. That said, in Kubernetes where each pod runs one container and the orchestrator handles restarts and horizontal scaling, running a single Uvicorn process per pod (1 CPU limit) is often cleaner because you avoid double process managers and get predictable memory limits."

- **If the interviewer asks: "If ASGI is single-threaded per worker, can it use all 8 CPU cores on my server?"**  
  > "Not with a single worker process — Python's event loop runs on one thread and uses one core. To use all 8 cores, we run multiple worker processes (typically `1` per core or tuned after load testing for memory/DB limits), or offload heavy CPU work to a `ProcessPoolExecutor` or external Celery workers."

- **If the interviewer asks: "Can you run a Flask app on Uvicorn?"**  
  > "Not directly, because Flask implements WSGI, not ASGI. You'd need an adapter like `asgiref`'s `WsgiToAsgi` or `a2wsgi` — though it still runs Flask synchronously in a threadpool, so you don't gain true async I/O benefits inside Flask itself."

- **If the interviewer asks: "How does streaming an LLM response over SSE work with ASGI?"**  
  > "The server sends `http.response.start` with `content-type: text/event-stream`, then keeps sending `http.response.body` events with `more_body=True` as each token arrives from the LLM API. Between tokens, the coroutine awaits the upstream stream and yields the event loop to other users, so streaming 200 concurrent users doesn't tie up 200 threads."

---

### E. Practical and Scenario-Based Questions

1. **Right-sizing workers in production (memory + DB connection math):**  
   *Scenario:* Your FastAPI service embeds a 1.5 GB sentence-transformer model and uses an async SQLAlchemy pool of `pool_size=15, max_overflow=10`. Your container has 4 vCPUs and 4 GB RAM, and Postgres `max_connections` is 100. How many workers should you start?  
   *Answer:* If you run 4 workers blindly, memory hits `4 × 1.5 GB = 6 GB` → instant OOMKill, and peak DB connections hit `4 × 25 = 100`, leaving zero headroom for migrations/admin/other pods. Fix it by either (a) running 1–2 workers with lower pool size, (b) moving the embedding model into a dedicated inference service (Triton/vLLM/ONNX) so API workers stay lightweight (~100 MB each), or (c) putting PgBouncer in front of Postgres.

2. **WebSocket disconnects and horizontal scaling:**  
   *Scenario:* You scale a FastAPI WebSocket chat app from 1 worker to 4 workers (or 3 pods). Suddenly users on worker A don't receive messages sent by users on worker B. Why and how do you fix it?  
   *Answer:* Each worker process has its own in-memory list of active WebSocket connections. You need a shared pub/sub broker like Redis Pub/Sub, NATS, or Kafka: when user A sends a message, worker A publishes it to Redis; all workers subscribe to the channel and forward the message to their locally connected clients.

3. **Graceful shutdown and Kubernetes `preStop`:**  
   *Scenario:* During rolling deploys, clients see intermittent 502 errors.  
   *Answer:* When Kubernetes sends `SIGTERM`, Uvicorn stops accepting new connections and waits up to `--timeout-graceful-shutdown` for in-flight requests to finish before running `lifespan.shutdown`. Add a small `preStop` sleep (e.g., 5 seconds) so ingress/load balancer removes the pod from rotation before Uvicorn closes sockets, and ensure `terminationGracePeriodSeconds` is longer than your graceful shutdown timeout.

4. **Observing event loop lag:**  
   *Scenario:* Latency spikes even though CPU is at 30%. How do you confirm it's event loop starvation?  
   *Answer:* Add a lightweight background coroutine that sleeps for `0.1s` (`await asyncio.sleep(0.1)`) and measures actual elapsed wall time using `time.monotonic()`. Any excess (`elapsed - 0.1`) is event loop lag, exported as a Prometheus histogram. You can also turn on `PYTHONASYNCIODEBUG=1` in staging to log callbacks taking longer than 100 ms.

---

### Short Recap

- **WSGI** = sync, HTTP request-response only (`environ, start_response`); **ASGI** = async, HTTP + WebSockets + SSE + lifespan (`scope, receive, send`).
- **FastAPI** is built on **Starlette** (ASGI framework); **Uvicorn** is the ASGI server (`uvloop`); **Gunicorn + `UvicornWorker`** (or `--workers N` / k8s pods) scales across CPU cores.
- One worker = one single-threaded event loop = thousands of concurrent I/O waits, **not** parallel CPU execution.
- Always do the **worker multiplier math** for RAM (loaded models) and DB connections (`workers × pool_size`).

---

## 4.2 Routing and Dependency Injection

### A. Concept and Definition

**Proper Definition:**
- **Routing:** Mapping an incoming HTTP method and URL path (e.g., `GET /v1/orders/{order_id}`) to a specific Python handler function (path operation). In FastAPI, **`APIRouter`** lets you group related routes, prefixes, tags, responses, and shared dependencies into modular files and attach them to the main `FastAPI` app with `app.include_router()`.
- **Dependency Injection (DI):** A design pattern where a function receives the resources it needs (DB session, current user, config, pagination params, service client) from the framework instead of creating or importing them globally. In FastAPI, DI is declared declaratively with **`Depends()`** (preferably via `Annotated[T, Depends(fn)]`).

**Easy Explanation:**  
Instead of writing `db = SessionLocal()`, parsing the `Authorization` header, checking JWT validity, and verifying admin role inside every single endpoint, you write small reusable helper functions (`get_db`, `get_current_user`, `require_admin`) and declare them as parameters. FastAPI automatically inspects your route signature, figures out which helpers depend on which other helpers, runs each one in the right order, hands the results to your endpoint, and cleans up resources afterward.

#### Parameter Types in FastAPI Routing

| Parameter Source | How FastAPI Infers / Declares It | Example |
| :--- | :--- | :--- |
| **Path** | Name appears in the URL template (`{item_id}`), or explicit `Path(...)` | `@router.get("/items/{item_id}")` → `item_id: int` |
| **Query** | Scalar type (`str`, `int`, `bool`, `list[str]`) *not* in the URL path, or explicit `Query(...)` | `skip: int = 0, limit: int = 20` |
| **Header** | Explicit `Header(...)` (auto-converts `x_request_id` ↔ `X-Request-Id` when `convert_underscores=True`) | `x_tenant_id: Annotated[str, Header()]` |
| **Cookie** | Explicit `Cookie(...)` | `session_id: Annotated[str | None, Cookie()] = None` |
| **Body** | Pydantic `BaseModel` (or `Body(...)`) | `payload: OrderCreate` |
| **Form / File** | `Form(...)`, `UploadFile`, `File(...)` | `file: UploadFile` (requires `python-multipart`) |

*Tip:* FastAPI also supports binding a Pydantic model directly to query params (`Annotated[FilterParams, Query()]`) or headers (`Annotated[CommonHeaders, Header()]`) in FastAPI 0.115+!

#### How `Depends()` Works Internally (Interview-Level)
1. **At startup (route registration):** FastAPI inspects the endpoint's signature using `inspect.signature` and resolves `typing.Annotated` / default values into a tree called a **`Dependant`** graph (each node tracks its callable, parameters, security scopes, sub-dependencies, `use_cache`, and whether it is a coroutine, generator, async generator, or plain sync function).
2. **At request time (`solve_dependencies`):** FastAPI walks the `Dependant` tree depth-first:
   - **Sub-dependencies first:** If `get_current_user` depends on `get_db`, FastAPI runs `get_db` first, caches its result, and passes it into `get_current_user`.
   - **Per-request caching (`use_cache=True` by default):** FastAPI stores resolved values in a request-scoped dictionary keyed by `(call, tuple(security_scopes))` (specifically a `DependencyCacheKey`). If both the endpoint and `get_current_user` depend on `get_db`, `get_db` executes **only once per request**, sharing the exact same session! Setting `use_cache=False` forces re-execution each time (rare, e.g., generating a fresh nonce or independent sub-transaction).
   - **Sync vs async execution:** `async def` dependencies run directly on the event loop; plain `def` dependencies run in AnyIO's threadpool.
   - **`yield` dependencies (setup/teardown):** FastAPI wraps generator and async generator dependencies inside an **`AsyncExitStack`**. Code before `yield` runs during setup; code after `yield` runs in teardown (like closing a DB session), even if the endpoint raised an exception. *(Note: in FastAPI 0.106.0+, teardown runs after the response is sent and before `BackgroundTasks`.)*
3. **Global & router-level dependencies:** Passed via `FastAPI(dependencies=[Depends(...)])`, `APIRouter(dependencies=[Depends(...)])`, or `@router.get(..., dependencies=[Depends(...)])`. Their return values are ignored — great for auth gates, API key checks, rate limiting, or feature-flag checks that don't need to inject an object into the endpoint signature.
4. **Testing with `app.dependency_overrides`:** FastAPI stores a dict mapping `original_callable -> fake_callable`. Before running each node, FastAPI checks `dependency_overrides`. In tests, you swap `get_db` for an in-memory/rollback test session or `get_current_user` for a mock user without monkey-patching imports! Always call `app.dependency_overrides.clear()` in test teardown.

#### Route Matching Order Matters!
Starlette matches routes **top-to-bottom in registration order**. If you define `/users/{user_id}` *before* `/users/me`, a request to `/users/me` matches `/users/{user_id}` with `user_id="me"` and fails integer validation with `422`. Always put static paths (`/users/me`) *above* dynamic paths (`/users/{user_id}`).

#### Common Mistakes
1. Putting `Annotated[Session, Depends(get_db)]` vs forgetting `Depends` (FastAPI would try to parse it as a body/query param and fail).
2. Mutating a default argument or forgetting to call `app.dependency_overrides.clear()` between pytest tests (causes flaky cross-test contamination).
3. Raising `HTTPException` *after* `yield` inside a `yield` dependency (in modern FastAPI 0.106.0+, the HTTP response has **already been sent** by the time teardown runs, so raising `HTTPException` there cannot change the response status!).
4. Defining a class/callable dependency with mutable instance state shared across requests.

---

### B. Practical Example

```python
# routers/orders.py
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Path, Query, status


# --- Shared dependencies ---
class FakeSession:
    def __init__(self, trace_id: str):
        self.trace_id = trace_id
        self.closed = False

    def __repr__(self) -> str:
        return f"<FakeSession trace={self.trace_id} closed={self.closed}>"


async def get_trace_id(
    x_trace_id: Annotated[str, Header()] = "unknown",
) -> str:
    return x_trace_id


async def get_db(
    trace_id: Annotated[str, Depends(get_trace_id)],
) -> AsyncGenerator[FakeSession, None]:
    # Setup: runs BEFORE endpoint
    db = FakeSession(trace_id=trace_id)
    print(f"[setup] opened {db}")
    try:
        yield db
    finally:
        # Teardown: runs AFTER response is sent (FastAPI >= 0.106)
        db.closed = True
        print(f"[teardown] closed {db}")


async def get_current_user(
    db: Annotated[FakeSession, Depends(get_db)],  # Reuses SAME cached FakeSession!
    authorization: Annotated[str | None, Header()] = None,
) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
        )
    return {"id": 42, "role": "admin", "session_obj_id": id(db)}


def require_role(required_role: str):
    # Parameterized dependency factory (closure)
    async def _checker(
        user: Annotated[dict, Depends(get_current_user)],
    ) -> dict:
        if user["role"] != required_role:
            raise HTTPException(status_code=403, detail="Forbidden")
        return user

    return _checker


# Reusable type aliases (cleanest FastAPI pattern)
DBSession = Annotated[FakeSession, Depends(get_db)]
CurrentUser = Annotated[dict, Depends(get_current_user)]


# --- Router with prefix, tags, and router-level dependency ---
router = APIRouter(
    prefix="/v1/orders",
    tags=["orders"],
    dependencies=[Depends(get_trace_id)],  # Runs for every route in this router
)


# Static route MUST come before /{order_id}
@router.get("/summary")
async def get_summary(user: CurrentUser):
    return {"user_id": user["id"], "total_orders": 5}


@router.get("/{order_id}")
async def get_order(
    order_id: Annotated[int, Path(ge=1, description="Positive order ID")],
    db: DBSession,
    user: CurrentUser,
    include_items: Annotated[bool, Query()] = False,
):
    return {
        "order_id": order_id,
        "include_items": include_items,
        "same_db_instance": id(db) == user["session_obj_id"],
        "trace_id": db.trace_id,
    }


@router.delete("/{order_id}", dependencies=[Depends(require_role("admin"))])
async def delete_order(order_id: int, db: DBSession):
    return {"deleted": order_id, "trace_id": db.trace_id}


app = FastAPI(title="DI Demo")
app.include_router(router)
```

**Line-by-Line Explanation of Important Lines:**
- `DBSession = Annotated[FakeSession, Depends(get_db)]` — Modern FastAPI style (avoids `= Depends(...)` default-value quirks and makes the dependency reusable across routes and routers).
- `get_current_user` and `get_order` both depend on `get_db` — Because `use_cache=True` by default, FastAPI runs `get_db` **once**, so `same_db_instance` evaluates to `True`.
- `require_role("admin")` — Factory pattern returning a dependency function, great for RBAC checks with parameters.
- `router = APIRouter(prefix="/v1/orders", ..., dependencies=[Depends(get_trace_id)])` — Organizes endpoints by domain and applies cross-cutting checks at the router level.
- `@router.get("/summary")` placed before `@router.get("/{order_id}")` — Prevents `"summary"` from being captured as `order_id` and throwing a `422`.

**Expected Output for `GET /v1/orders/7?include_items=true` with headers `Authorization: Bearer abc` and `X-Trace-Id: req-99`:**
```json
{
  "order_id": 7,
  "include_items": true,
  "same_db_instance": true,
  "trace_id": "req-99"
}
```
Console logs show `[setup] opened <FakeSession trace=req-99 closed=False>` once, then `[teardown] closed <FakeSession trace=req-99 closed=True>` once after the response is sent.

**How you override it in pytest:**
```python
from fastapi.testclient import TestClient

async def override_get_user():
    return {"id": 999, "role": "admin", "session_obj_id": 0}

app.dependency_overrides[get_current_user] = override_get_user
try:
    client = TestClient(app)
    res = client.get("/v1/orders/summary")
    assert res.status_code == 200
    assert res.json()["user_id"] == 999
finally:
    app.dependency_overrides.clear()
```

---

### C. Interview Questions and Answers

1. **[Basic] What is `Depends()` in FastAPI and why is it better than calling helper functions directly inside an endpoint?**  
   > "`Depends()` is FastAPI's built-in dependency injection mechanism. Instead of manually creating DB sessions or decoding JWTs inside every route, I declare them in the function signature and FastAPI resolves them automatically. It eliminates boilerplate, enforces consistent auth/validation, caches shared dependencies within a single request, documents security requirements in OpenAPI automatically, and lets me swap real dependencies with fakes in tests using `app.dependency_overrides`."  
   *Deeper note:* FastAPI also supports class-based dependencies (`Depends(PaginationParams)`) where `__init__` parameters become query/header/path params automatically.

2. **[Intermediate] If an endpoint and a sub-dependency both use `Depends(get_db)`, how many DB sessions are opened for that request?**  
   > "Just one. By default, `Depends()` sets `use_cache=True`, so FastAPI caches the resolved return value per request keyed by the callable and its security scopes. Both the endpoint and the sub-dependency receive the exact same `Session` object, which is critical so they share the same transaction boundary. If I truly needed a fresh call each time, I'd pass `use_cache=False`."  
   *Deeper note:* Caching is strictly **per request**, never global across different users' requests.

3. **[Intermediate] How do `yield` dependencies work when the endpoint raises an exception?**  
   > "FastAPI wraps `yield` dependencies inside an `AsyncExitStack`. If the endpoint raises an exception, FastAPI sends that exception back into the generator at the `yield` point, so my `except` block can roll back a transaction and my `finally` block still closes the session. I should re-raise the exception if I catch it — otherwise FastAPI treats it as handled — and I should avoid raising a new `HTTPException` after `yield` because in FastAPI 0.106+ the response has already been sent."  
   *Deeper note:* Actually, if an exception happens *during the endpoint* (before the response is sent), FastAPI throws it into the generator so you can catch/transform or rollback; if teardown runs *after* a normal response was already sent, you cannot return a new HTTP status from after `yield`.

4. **[Advanced/Scenario] How would you structure a large FastAPI codebase with 50+ endpoints across multiple domains?**  
   > "I split by feature/domain using `APIRouter` — e.g., `app/domains/users/router.py`, `schemas.py`, `service.py`, `models.py`, and `dependencies.py` — and register them in `main.py` under `/api/v1`. Cross-cutting auth or tenant checks go in router-level `dependencies=[...]`. Business logic lives in service classes or pure functions that take an injected DB session and external clients, so routes stay thin HTTP adapters and tests can override dependencies cleanly."

---

### D. Cross-Questions and Answers

- **If the interviewer asks: "What's the difference between `Annotated[User, Depends(get_user)]` and `user: User = Depends(get_user)`?"**  
  > "Behaviorally they work the same in FastAPI, but `Annotated` is the recommended style. It keeps the parameter's Python type clean if you call the function directly in unit tests, avoids the subtle bug where a default value can't precede a non-default parameter, and lets you define reusable aliases like `CurrentUser = Annotated[User, Depends(get_user)]`."

- **If the interviewer asks: "Can a `yield` dependency be a plain sync `def` function inside an `async def` endpoint?"**  
  > "Yes. FastAPI runs the sync generator's setup and teardown in AnyIO's threadpool via `contextmanager_in_threadpool` so it won't block the event loop — though for high-throughput async apps, keeping I/O dependencies as `async def` with async drivers is still cleaner and avoids threadpool contention."

- **If the interviewer asks: "What if you have a dependency on a class with `__call__` instead of a function?"**  
  > "FastAPI supports any callable — functions, classes, and instances implementing `__call__`. That's super handy for parameterized dependencies like `RoleChecker(['admin', 'editor'])`, where `__init__` takes the config and `async def __call__(self, user: CurrentUser)` runs per request."

- **If the interviewer asks: "Wait — if you override `get_db` with `app.dependency_overrides`, does it also override sub-dependencies inside routers?"**  
  > "Yes, as long as the key in `dependency_overrides` is the exact same function object that was passed to `Depends(...)`. That's why factory functions returning fresh closures each call can't easily be overridden by a single key unless you store the returned callable."

---

### E. Practical and Scenario-Based Questions

1. **Duplicate DB calls or duplicate external auth calls:**  
   *Scenario:* Profiling shows `get_current_user` calls the Auth microservice twice per request even though `use_cache=True`. Why?  
   *Answer:* Check if one route uses `Security(get_current_user, scopes=["read"])` and another uses `Security(get_current_user, scopes=["write"])` — cache keys include `scopes`! Or check if a wrapper lambda/closure created a new function object on each call, or if `use_cache=False` was accidentally set.

2. **Route shadowing bug (`/users/me` returning 422):**  
   *Scenario:* `GET /users/me` suddenly returns `422 Unprocessable Entity: Input should be a valid integer` for `user_id`.  
   *Answer:* `/users/{user_id}` was registered before `/users/me` (either in the same file or via an earlier `include_router`). Move static routes above dynamic parameter routes and add an automated test for `/users/me`.

3. **FastAPI `yield` dependency + `BackgroundTasks` crash (`Session is closed`):**  
   *Scenario:* After upgrading FastAPI past 0.106.0, a background job writing audit logs throws `ObjectDeletedError` / `InvalidRequestError: Session is closed`.  
   *Answer:* In FastAPI 0.106.0+, `yield` dependency teardown runs **before** `BackgroundTasks`. Fix it by passing plain IDs/data (like `order_id`) to the background task and opening a fresh session inside the task itself.

4. **Test isolation with `TestClient` and `dependency_overrides`:**  
   *Scenario:* Individual pytest files pass, but running the whole suite fails on auth tests with `200` instead of `401`.  
   *Answer:* An earlier test set `app.dependency_overrides[get_current_user] = mock_user` and never called `app.dependency_overrides.clear()` in a `yield` fixture teardown. Always wrap overrides in a pytest fixture with `try/finally` or `yield` + `clear()`.

---

### Short Recap

- **`APIRouter`** splits large APIs by domain with shared `prefix`, `tags`, and router-level `dependencies`.
- FastAPI maps path, query, header, cookie, body, and form/file params automatically via type hints and `Annotated`.
- **`Depends()`** builds a `Dependant` tree at startup, resolves sub-dependencies depth-first, **caches results per request** (`use_cache=True`), and wraps `yield` setup/teardown in an `AsyncExitStack`.
- Always register **static routes before dynamic routes** (`/users/me` before `/users/{id}`) and **clear `app.dependency_overrides`** after tests.

---

## 4.3 Pydantic and Validators

### A. Concept and Definition

**Proper Definition:**  
**Pydantic (v2)** is a Python data validation, parsing, and serialization library built on top of a Rust core (**`pydantic-core`**). You declare schemas as subclasses of **`BaseModel`** using standard Python type hints; at runtime, Pydantic validates incoming data against those types, coerces or rejects invalid values, raises structured `ValidationError`s, and serializes Python objects back to dicts or JSON.

**Easy Explanation:**  
Think of Pydantic as a strict customs officer sitting at the entrance and exit of your API. On the way *in*, it checks that the JSON matches your contract (email looks right, age is positive, no unexpected hacker fields like `is_admin: true`). On the way *out*, it filters your database object down to *only* the safe fields meant for the client (so `hashed_password` or internal flags never leak). Because Pydantic v2 runs its validation engine in Rust, it is ~5–20× faster than v1.

#### Standard Schema Separation Pattern (Never Use One Model for Everything!)

| Schema Type | Purpose | Key Fields / Config |
| :--- | :--- | :--- |
| **`UserBase`** | Shared common fields | `email`, `full_name` |
| **`UserCreate` (Request)** | Creating a resource (`POST`) | Inherits `UserBase` + `password` (`min_length=8`); `extra="forbid"` |
| **`UserUpdate` (Request)** | Partial updates (`PATCH`) | All fields optional (`None` default); serialize with `model_dump(exclude_unset=True)` |
| **`UserPublic` / `UserRead` (Response)** | Returning data to clients | `id`, `email`, `full_name`, `created_at` (**NO `hashed_password`!**); `from_attributes=True` |
| **`UserInDB` (Internal)** | Internal representation / ORM model | Includes `hashed_password`, `is_active`, `role` — never returned directly |

#### Core Pydantic v2 Tools
- **`Field(...)`:** Adds constraints (`gt`, `ge`, `lt`, `le`, `min_length`, `max_length`, `pattern`), defaults (`default_factory=list`), aliases (`alias="firstName"`), and OpenAPI metadata (`description`, `examples`).
- **`@field_validator("field_name", mode="before" | "after" | "wrap" | "plain")`:** Validates/transforms a single field (or `"*"` for all fields). Must be a `@classmethod`.
  - `mode="before"`: Runs on raw input *before* Pydantic's built-in type parsing (e.g., `.strip()` strings, turn `""` into `None`).
  - `mode="after"` (default): Runs on the already-parsed, typed value (e.g., enforce password complexity or reject reserved usernames).
  - `mode="wrap"`: Wraps around Pydantic's validation (can inspect input, call `handler(v)`, modify output, or catch errors).
  - `mode="plain"`: Completely replaces Pydantic's built-in validation for that field.
- **`@model_validator(mode="before" | "after" | "wrap")`:** Cross-field validation touching the entire model — e.g., `password == confirm_password`, or `end_date > start_date`, or "at least one of `email` or `phone` must be provided". With `mode="after"`, it is a normal instance method taking `self` and returning `self`!
- **`model_config = ConfigDict(...)`:** Replaces Pydantic v1's inner `class Config:`.
  - `from_attributes=True`: Lets Pydantic read attributes from SQLAlchemy ORM objects (`user.email`), replacing v1's `orm_mode=True`.
  - `extra="forbid"`: Rejects unknown keys with `422` (great for catching client typos and preventing mass-assignment attacks; options: `"ignore"` [default], `"forbid"`, `"allow"`).
  - `str_strip_whitespace=True`: Strips leading/trailing whitespace on all string fields.
  - `strict=True`: Disables automatic type coercion (`"123"` will NOT coerce to `int`).
  - `frozen=True`: Makes model instances immutable and hashable (useful for settings/value objects).
  - `populate_by_name=True`: Accepts either the Python field name or its `alias`.
- **Serialization (`model_dump` / `model_dump_json`):**
  - `model.model_dump()` → Python `dict` (replaces v1 `.dict()`).
  - `model.model_dump(exclude_unset=True)` → Only fields actually sent by the client (**essential for `PATCH` updates!**).
  - `model.model_dump(exclude_none=True)` → Omits keys whose value is `None`.
  - `model.model_dump(by_alias=True)` → Uses external JSON camelCase aliases.
  - `model.model_dump_json()` → Fast Rust-powered JSON string directly (replaces v1 `.json()`).
  - `Model.model_validate(obj)` / `Model.model_validate_json(raw)` → Replaces v1 `.parse_obj()` / `.parse_raw()`.
- **`response_model` vs return type annotation (`-> UserPublic`):** In FastAPI, declaring `-> UserPublic` (or `response_model=UserPublic`) validates, **filters out extra fields** (like `hashed_password`), converts ORM objects via `from_attributes=True`, and generates the OpenAPI response schema.

#### Coercion (Lax Mode) vs Strict Mode
- **Lax mode (default in Pydantic):** Coerces compatible values — e.g., `"42"` → `42` (`int`), `"true"` → `True` (`bool`), `"2026-01-15"` → `datetime.date(2026, 1, 15)`. Great for query params and forgiving JSON APIs where HTTP transports strings.
- **Strict mode (`ConfigDict(strict=True)` or per-field `StrictInt`, `StrictStr`, `Field(strict=True)`):** Rejects `"42"` when `int` is expected. Note: even in strict mode, JSON input validated via `model_validate_json` allows ISO date strings → `date`, whereas `model_validate` on Python dicts demands an actual `date` instance.

#### Common Mistakes
1. **Using v1 syntax in v2** (`@validator`, `@root_validator`, `class Config: orm_mode = True`, `.dict()`, `.json()`).
2. **Returning an ORM object directly without a response schema** — leaks `hashed_password`, tokens, or internal columns, or crashes JSON serialization!
3. **Forgetting `exclude_unset=True` on `PATCH`** — overwrites existing DB columns with `None`!
4. **Mutable default values** (`tags: list[str] = []` — in Pydantic it actually copies per instance safely, though `Field(default_factory=list)` is still cleaner and clearer).
5. **Running DB queries inside a Pydantic validator** — validators are synchronous and pure data checks; keep DB checks (like "email already exists") in your service/endpoint layer.

---

### B. Practical Example

```python
# schemas/user.py
from datetime import datetime
from typing import Annotated

from fastapi import FastAPI
from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)


class UserBase(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    email: EmailStr
    full_name: str = Field(min_length=2, max_length=100)


class UserCreate(UserBase):
    # Reject unknown fields like {"is_admin": true}
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    password: str = Field(min_length=8, max_length=128)
    confirm_password: str
    accepted_terms: StrictBool  # Must be actual JSON true/false, not "true" or 1

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("password", mode="after")
    @classmethod
    def check_password_strength(cls, value: str) -> str:
        if not any(ch.isdigit() for ch in value):
            raise ValueError("Password must contain at least one digit")
        return value

    @model_validator(mode="after")
    def passwords_must_match(self) -> "UserCreate":
        if self.password != self.confirm_password:
            raise ValueError("password and confirm_password do not match")
        if not self.accepted_terms:
            raise ValueError("You must accept the terms")
        return self


class UserUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    full_name: str | None = Field(default=None, min_length=2, max_length=100)
    bio: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def at_least_one_field(self) -> "UserUpdate":
        if not self.model_fields_set:
            raise ValueError("Provide at least one field to update")
        return self


class UserPublic(UserBase):
    # Allow reading attributes from SQLAlchemy ORM instances
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    # Notice: hashed_password and is_admin are intentionally NOT here!


# Pretend ORM object returned from SQLAlchemy
class FakeUserORM:
    def __init__(self):
        self.id = 1
        self.email = "alice@example.com"
        self.full_name = "Alice Smith"
        self.hashed_password = "$argon2id$SECRET_HASH_DO_NOT_LEAK"
        self.is_admin = True
        self.created_at = datetime(2026, 12, 1, 10, 0, 0)


app = FastAPI()


@app.post("/users", response_model=UserPublic, status_code=201)
async def create_user(payload: UserCreate):
    # Safe to inspect payload.model_dump(exclude={"confirm_password"})
    orm_user = FakeUserORM()
    orm_user.email = payload.email
    orm_user.full_name = payload.full_name
    # FastAPI validates orm_user via UserPublic and STRIPS hashed_password & is_admin
    return orm_user


@app.patch("/users/{user_id}", response_model=UserPublic)
async def update_user(user_id: int, payload: UserUpdate):
    updates = payload.model_dump(exclude_unset=True)
    # Only fields sent in the request body appear in `updates`
    orm_user = FakeUserORM()
    for field, val in updates.items():
        setattr(orm_user, field, val)
    return orm_user
```

**Line-by-Line Explanation of Important Lines:**
- `extra="forbid"` — Blocks mass-assignment payloads like `{"role": "admin"}` or client typos with a `422`.
- `accepted_terms: StrictBool` — Rejects `"true"` or `1`; requires real JSON boolean `true`.
- `@field_validator("email", mode="before")` — Lowercases before `EmailStr` validation runs.
- `@model_validator(mode="after")` on `UserCreate` — Sees *all* already-validated fields on `self` so it can compare `self.password` vs `self.confirm_password`.
- `self.model_fields_set` — Tracks which fields were explicitly provided in the JSON input, distinguishing omitted fields from fields explicitly sent as `null`.
- `response_model=UserPublic` + `from_attributes=True` — Converts `FakeUserORM` and silently drops `hashed_password` and `is_admin`.

**Expected Behavior:**
- Sending `{"email": "  ALICE@Example.com ", "full_name": "Alice", "password": "Password1", "confirm_password": "Password1", "accepted_terms": true}` returns `201`:
  ```json
  {"email": "alice@example.com", "full_name": "Alice", "id": 1, "created_at": "2026-12-01T10:00:00"}
  ```
  `hashed_password` and `is_admin` are stripped automatically.
- Sending `"accepted_terms": "true"` or an extra `"is_admin": true` returns HTTP `422` with exact field-level error details.
- Sending `PATCH /users/1` with `{"bio": null}` gives `updates == {"bio": None}` (clears `bio`, leaves `full_name` untouched!).

---

### C. Interview Questions and Answers

1. **[Basic] What is the difference between `@field_validator` and `@model_validator` in Pydantic v2?**  
   > "`@field_validator` runs on one specific field (or `'*'` for each field individually) and is a `@classmethod`. I use it for things like normalizing emails or checking password complexity. `@model_validator` runs at the whole-model level so it can compare multiple fields together — for example, checking that `start_date < end_date` or `password == confirm_password`. In `mode='after'`, it's a normal method receiving `self`."  
   *Deeper note:* In `mode='before'`, `@model_validator` is a `@classmethod` receiving the raw input dict before individual fields are parsed.

2. **[Basic] Why shouldn't you return your SQLAlchemy ORM model directly from a FastAPI endpoint?**  
   > "Two reasons: security and serialization stability. Returning an ORM object directly risks leaking sensitive fields like `hashed_password`, internal flags, or PII if a developer forgets to exclude them — and even worse, future columns added to the DB automatically leak to clients. Defining a separate response schema like `UserPublic` with `from_attributes=True` acts as an explicit allow-list and prevents lazy-loading crashes during JSON serialization."  
   *Deeper note:* Even if you use `response_model=UserPublic`, Pydantic only accesses the attributes declared on `UserPublic`.

3. **[Intermediate] What is the difference between `model_dump(exclude_unset=True)` and `model_dump(exclude_none=True)`?**  
   > "In a `PATCH` request, suppose `bio` is nullable. If the client sends `{"bio": null}`, they explicitly want to clear their bio. `exclude_none=True` would drop `bio` and break clearing it! `exclude_unset=True` looks at `model_fields_set` — it keeps `{"bio": None}` because the client sent it, while dropping `full_name` because the client omitted it."  
   *Deeper note:* That distinction is one of the most common real-world `PATCH` API bugs.

4. **[Advanced/Scenario] Explain Pydantic v2's coercion vs strict mode. When would you turn strict mode on?**  
   > "By default Pydantic uses lax mode, so `'42'` coerces to `42` and `'1'` coerces to `True`. That's helpful for query params and tolerant APIs, but dangerous in financial, permission, or boolean config payloads — or structured LLM outputs where `'true'` or `1` might mask a prompt bug. I enable `strict=True` (globally via `ConfigDict` or per field via `StrictInt`/`StrictBool`) on critical write endpoints, webhook payloads, and internal service-to-service contracts."

---

### D. Cross-Questions and Answers

- **If the interviewer asks: "What's the difference between `response_model=UserPublic` and return type hint `-> UserPublic` in FastAPI?"**  
  > "For most cases they behave identically in modern FastAPI — both validate, filter, and document the response. I use `response_model=` when I want to return an ORM instance or a dict whose runtime type doesn't match `UserPublic` (without mypy/pyright complaining), or when I need `response_model_exclude_unset=True` / `response_model_exclude_none=True` / `response_model_by_alias=False`."

- **If the interviewer asks: "What happens if an output object fails `response_model` validation?"**  
  > "FastAPI raises `ResponseValidationError` and returns HTTP `500 Internal Server Error` (never `422`!), because invalid *output* is a server bug, not a client error."

- **If the interviewer asks: "How do you validate a discriminated union — say an API accepting either a card payment or a bank transfer?"**  
  > "I define separate models with a `Literal` tag field (`kind: Literal['card']` vs `kind: Literal['bank']`) and combine them using `Annotated[CardPayment | BankPayment, Field(discriminator='kind')]`. Pydantic v2 routes straight to the matching model in O(1) and returns crisp errors instead of dumping errors from every union branch."

- **If the interviewer asks: "What changed from Pydantic v1 to v2 that boosted performance?"**  
  > "Validation and JSON serialization moved to `pydantic-core`, written in Rust. API names were also unified under `model_*` (`model_dump`, `model_validate`, `model_config = ConfigDict(...)`), `@validator` became `@field_validator`, and `@root_validator` became `@model_validator`."

---

### E. Practical and Scenario-Based Questions

1. **Mass assignment vulnerability:**  
   *Scenario:* A security audit flags that users can send `{"role": "admin"}` in `PATCH /profile` and elevate privileges.  
   *Answer:* Use a dedicated `ProfileUpdate` schema containing *only* user-editable fields (`full_name`, `bio`) and set `model_config = ConfigDict(extra="forbid")`. Never blindly pass raw request dicts (`**payload`) into SQLAlchemy `.update()` or model constructors.

2. **Preventing sensitive field leakage across nested responses:**  
   *Scenario:* `GET /orders/1` returns `order.user`, and someone notices `hashed_password` slipped into the nested JSON.  
   *Answer:* Ensure every *nested* field on `OrderPublic` also uses a public schema (`user: UserPublic`, never `user: Any` or `dict`). Add a contract test asserting `"hashed_password" not in response.text` (and check OpenAPI JSON schema in CI!).

3. **Slow validation on huge responses (50,000 items):**  
   *Scenario:* An analytics endpoint returning 50,000 rows spends 400 ms just inside FastAPI's response serialization.  
   *Answer:* Make sure you're on Pydantic v2; avoid re-validating data you already validated; use `ORJSONResponse` for faster JSON encoding; better yet, **paginate** the endpoint (cursor-based pagination) or stream NDJSON/CSV instead of returning 50,000 rows in one JSON blob.

4. **Using Pydantic for structured AI/LLM outputs:**  
   *Scenario:* An LLM occasionally returns `"confidence": "high"` instead of `0.9` or wraps JSON in unexpected keys.  
   *Answer:* Define a strict Pydantic schema with `Field(ge=0.0, le=1.0)`, `extra="forbid"`, and pass `Model.model_json_schema()` to the LLM's structured-output/tool-calling API. Validate the output with `Model.model_validate_json(...)` and trigger a bounded retry sending back Pydantic's `err.errors()` message when validation fails.

---

### Short Recap

- **Pydantic v2** uses Rust (`pydantic-core`) for fast validation, parsing, and JSON serialization.
- Always separate **Create / Update / Public Response / Internal DB** schemas; use `extra="forbid"` on writes and `from_attributes=True` on responses so `hashed_password` never leaks.
- **`@field_validator`** validates one field; **`@model_validator`** handles cross-field logic.
- Use **`model_dump(exclude_unset=True)`** for `PATCH` updates (preserves explicit `null` values).
- **Lax mode** coerces (`"42"` → `42`); **strict mode** rejects type mismatches.

---
## 4.4 Request/Response Lifecycle

### A. Concept and Definition

**Proper Definition:**  
The **FastAPI request/response lifecycle** is the exact ordered sequence of stages an HTTP request passes through — from arriving as raw TCP bytes at the ASGI server (Uvicorn), traversing middleware, routing, dependency resolution, validation, endpoint execution, response serialization, returning through middleware in reverse order, running `yield` dependency teardown, and executing background tasks.

**Easy Explanation:**  
Imagine a request entering an onion. It passes through the outer skin (**Uvicorn → ASGI → Middleware "before"**), hits the center (**Routing → `Depends` setup → Validation → Your endpoint**), gets wrapped into a clean box (**Response serialization**), walks back *out* through the middleware layers in **reverse order** (**Middleware "after"**), gets shipped to the client, and *then* cleanup happens (**`yield` teardown** and **`BackgroundTasks`**).

#### Step-by-Step FastAPI Request Flow

1. **Uvicorn (TCP / HTTP Parsing):** Accepts the socket connection, parses HTTP method, path, headers, and query string using `httptools`, builds the ASGI `scope` dict plus `receive` / `send` callables.
2. **ASGI Entry (`FastAPI.__call__`):** Hands `(scope, receive, send)` into Starlette's middleware stack.
3. **Middleware (Inbound / Request Phase):** Executes outermost → innermost middleware added to the app. *(Remember: the **last** middleware added via `app.add_middleware(...)` wraps everything else and runs **first** on the way in!)* Middleware can add `request.state.request_id`, enforce CORS, check headers, or short-circuit early (e.g., returning `429 Too Many Requests` before routing even runs).
4. **Routing (`Starlette.Router`):** Matches method + URL path top-to-bottom against registered routes (returns `404` if no path matches, `405` if path matches a different HTTP method).
5. **Dependency Resolution (`Depends` Setup):** Walks the `Dependant` tree depth-first (sub-dependencies first), honors `use_cache=True`, and enters any `yield` dependencies inside an `AsyncExitStack` (setup code before `yield` runs here). **Note:** FastAPI parses parameters needed *by* each dependency before calling it, and may abort early with `401`/`403`/`422`.
6. **Body / Param Parsing & Pydantic Validation:** Reads the request body via `receive()`, parses JSON/form data, extracts path/query/header/cookie params, and validates everything with Pydantic v2 (`pydantic-core`). If validation fails, raises `RequestValidationError` → HTTP `422` (endpoint never runs).
7. **Endpoint Execution:**
   - **`async def` endpoint:** Runs directly as a coroutine on the `asyncio` event loop.
   - **Plain `def` endpoint:** Offloaded via `anyio.to_thread.run_sync()` to AnyIO's worker threadpool (default 40 threads per worker) so sync I/O doesn't freeze the event loop.
8. **Response Serialization (`response_model` / JSON encoding):** Validates the return value against `response_model` (or return annotation), filters out undeclared fields, converts ORM objects (`from_attributes=True`), applies `jsonable_encoder` (or fast Pydantic serialization), and creates a Starlette `Response` (e.g., `JSONResponse`). If the *output* fails validation, raises `ResponseValidationError` → HTTP `500`.
9. **Middleware (Outbound / Response Phase):** Walks back through middleware in **reverse order** (innermost → outermost) — e.g., adding `X-Process-Time` header, `X-Request-Id`, CORS headers, or logging status code and latency.
10. **Response Sent to Client:** ASGI sends `http.response.start` and `http.response.body` events over the socket.
11. **`yield` Dependency Teardown & `BackgroundTasks` Execution (CRITICAL VERSION NOTE!):**
    - **Before FastAPI 0.106.0:** `BackgroundTasks` ran inside `Response.__call__`, *before* `yield` dependency teardown finished (so people used to pass open DB sessions into background tasks).
    - **FastAPI 0.106.0+ (current behavior):** `yield` dependency teardown (code *after* `yield` inside `finally:`) runs **immediately after the response is sent and *before* `BackgroundTasks` execute!** Always highlight this version shift in interviews: because teardown closes the DB session first, passing a yielded DB session into `BackgroundTasks` will crash with *"Session is closed"*. Pass plain IDs instead and open a new session inside the task.
    - *(Exception handling note: if an `HTTPException`, `RequestValidationError`, or unhandled exception occurs in steps 4–8, Starlette's `ExceptionMiddleware` / `ServerErrorMiddleware` catches it and turns it into a response before outbound middleware logs it; `yield` deps still receive the exception at `yield` so rollback runs!)*

#### Middleware Order ("Onion Model")
```text
app.add_middleware(MiddlewareA)  # added 1st -> INNER layer
app.add_middleware(MiddlewareB)  # added 2nd -> OUTER layer

Request flow:  MiddlewareB (in) → MiddlewareA (in) → Route → MiddlewareA (out) → MiddlewareB (out)
```

#### Common Mistakes
1. **Expecting `add_middleware` to run in FIFO order** (it wraps like an onion, so last-added runs first on request, last on response).
2. **Expecting middleware to see resolved `Depends()` values** (middleware runs *before* routing and DI!).
3. **Reading `await request.body()` in `BaseHTTPMiddleware`** without careful handling (can stall streaming or exhaust the body stream — see 4.8).
4. **Assuming `yield` teardown can modify the HTTP response** after the endpoint returns (in FastAPI 0.106+, the response is already sent when teardown runs).
5. **Passing a yielded DB session to `BackgroundTasks`** (closed before the task starts in FastAPI 0.106+!).

---

### B. Practical Example

Run this single file and watch the exact order printed in your terminal on every request!

```python
# lifecycle_trace.py
# Run: uvicorn lifecycle_trace:app --port 8000
# Test: curl -X POST http://127.0.0.1:8000/items -H "Content-Type: application/json" -d '{"name":"widget"}'
import time
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, Request
from pydantic import BaseModel

app = FastAPI()


class ItemIn(BaseModel):
    name: str


class ItemOut(BaseModel):
    name: str
    status: str


@app.middleware("http")
async def middleware_a(request: Request, call_next):
    # Registered 1st -> INNER layer (runs 2nd on IN, 1st on OUT)
    print("2. [middleware_a - inner] request IN")
    response = await call_next(request)
    print("6. [middleware_a - inner] response OUT")
    return response


@app.middleware("http")
async def middleware_b(request: Request, call_next):
    # Registered 2nd -> OUTER layer (runs 1st on IN, last on OUT)
    print("1. [middleware_b - outer] request IN")
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    print("7. [middleware_b - outer] response OUT")
    return response


async def get_resource() -> AsyncGenerator[str, None]:
    print("3. [Depends yield] SETUP (open DB session)")
    try:
        yield "db-session-handle"
    finally:
        print("8. [Depends yield] TEARDOWN (close DB session)")


def write_audit_log(item_name: str):
    print(f"9. [BackgroundTask] audit logged for '{item_name}'")


@app.post("/items", response_model=ItemOut)
async def create_item(
    payload: ItemIn,
    background_tasks: BackgroundTasks,
    db: Annotated[str, Depends(get_resource)],
):
    print(f"4. [Endpoint] running with payload={payload.name}, db={db}")
    background_tasks.add_task(write_audit_log, payload.name)
    print("5. [Endpoint] returning dict (will be serialized via ItemOut)")
    return {"name": payload.name, "status": "created", "internal_secret": "stripped"}
```

**Line-by-Line Explanation of Important Lines:**
- `@app.middleware("http")` — Starlette wraps each newly registered middleware around the previous stack, so `middleware_b` (registered *second*) runs **first** on the way in and **last** on the way out!
- Exact runtime order for `POST /items`:
  1. `middleware_b` IN (registered last = outermost)
  2. `middleware_a` IN (registered first = innermost)
  3. `get_resource` SETUP (code before `yield`)
  4. Endpoint runs & schedules `write_audit_log`
  5. Response serialized via `ItemOut` (`internal_secret` stripped)
  6. `middleware_a` OUT
  7. `middleware_b` OUT (adds `X-Process-Time-Ms`)
  8. Response bytes sent to client
  9. `get_resource` TEARDOWN (FastAPI 0.106+: runs *after* response sent, *before* background tasks!)
  10. `write_audit_log` runs!
- Notice how registering `CORSMiddleware` *last* ensures CORS headers are attached even on responses generated by earlier middleware (like auth or error middleware).

---

### C. Interview Questions and Answers

1. **[Basic] Walk me through what happens when a `POST /users` request hits a FastAPI application.**  
   > "Uvicorn accepts the TCP connection and parses the HTTP request into ASGI `scope`, `receive`, and `send`. The request enters Starlette's middleware stack from outermost to innermost. Next, the router matches `POST /users`. FastAPI resolves any `Depends()` dependencies depth-first — running setup code for `yield` dependencies — and parses/validates params and the JSON body with Pydantic v2 (returning `422` if invalid). Then the endpoint runs directly on the event loop if it's `async def`, or in AnyIO's threadpool if it's plain `def`. FastAPI serializes and filters the return value via `response_model`, walks back out through middleware in reverse order, sends the HTTP response, tears down `yield` dependencies, and executes `BackgroundTasks`."  
   *Deeper note:* In FastAPI versions ≥ 0.106.0, `yield` teardown happens *before* `BackgroundTasks`; before 0.106.0, it happened after.

2. **[Intermediate] What order do two middleware functions run in if you register `A` first and `B` second?**  
   > "They follow an onion model where the last middleware registered is the outermost layer. So `B` runs first on the request, then `A`, then the route handler; on the way back, `A` runs first and `B` runs last. That's why I register `CORSMiddleware` or request-ID/logging middleware last so it wraps everything, including early returns from inner middleware."

3. **[Intermediate] If Pydantic validation fails on the request body, do `Depends()` and middleware still execute?**  
   > "Middleware always runs because it wraps routing and validation. For `Depends()`, FastAPI resolves sub-dependencies and body/parameter validation together inside `solve_dependencies` so it can collect all errors before returning a single `422`. Sub-dependencies whose own parameters succeed can still execute (and clean up via `yield`), while the endpoint function itself never runs on a `422`."  
   *Deeper note:* A great interview distinction: **endpoint** code never runs on `422`, **middleware** always runs, and `Depends` callables that don't depend on the failing field can still run before FastAPI raises `RequestValidationError`.

4. **[Advanced/Scenario] You want to log the authenticated `user_id` inside your request-logging middleware. Why is `request.state.user_id` empty in middleware when you set it in `get_current_user`? Wait — or *is* it?**  
   > "Good catch — in the **request** phase (before `await call_next(request)`), `Depends(get_current_user)` hasn't run yet, so `request.state.user_id` is empty. But in the **response** phase (after `await call_next(request)` returns), the endpoint and `Depends` *have* run, so reading `getattr(request.state, 'user_id', None)` works for structured access logs after the request finishes!"

---

### D. Cross-Questions and Answers

- **If the interviewer asks: "What HTTP status code does FastAPI return for invalid input vs invalid output?"**  
  > "`422 Unprocessable Entity` for invalid request input (`RequestValidationError` — client's fault), and `500 Internal Server Error` for invalid response output (`ResponseValidationError` — server bug)."

- **If the interviewer asks: "Where do `404` and `405` happen in the lifecycle?"**  
  > "Inside the routing step. If no route pattern matches the path, Starlette returns `404 Not Found`. If a route pattern matches the path (e.g., `/items`) but only allows `POST` and you sent `GET`, Starlette returns `405 Method Not Allowed`."

- **If the interviewer asks: "What happens if an endpoint raises an unhandled `ValueError` — does `yield` dependency teardown still run?"**  
  > "Yes. Because `yield` dependencies are managed by `AsyncExitStack`, Python sends the exception into the generator at the `yield` line. Your `except` block can roll back the DB transaction and your `finally` block still closes the connection. Then `ServerErrorMiddleware` turns the uncaught exception into a `500` response."

---

### E. Practical and Scenario-Based Questions

1. **Latency debugging by lifecycle stage:**  
   *Scenario:* An endpoint takes 1.2 seconds total, but your SQL query log shows 20 ms. Where do you measure next?  
   *Answer:* Time each stage separately: (1) event loop lag / middleware time (`X-Process-Time`), (2) dependency resolution (`get_current_user` calling an external JWKS/OAuth endpoint or uncached DB query), (3) request body parsing/upload, (4) external HTTP/LLM calls inside the handler, (5) response serialization of huge nested Pydantic objects.

2. **Double-logging or missing `X-Request-Id` on `500` errors:**  
   *Scenario:* When an endpoint crashes with `ZeroDivisionError`, your `BaseHTTPMiddleware` logs don't capture the `500` status cleanly or headers are missing.  
   *Answer:* Starlette's `ServerErrorMiddleware` sits *outside* user middleware! When an uncaught exception escapes `await call_next(request)`, `call_next` raises instead of returning a `500` response. Wrap `await call_next(request)` in `try/except`, or register an exception handler / use pure ASGI middleware to ensure the response status and `X-Request-Id` are always captured and logged.

3. **Background task racing with DB commit:**  
   *Scenario:* Your endpoint adds a background task `notify_worker(order.id)`, and occasionally the background task runs `SELECT * FROM orders WHERE id = ...` and finds nothing!  
   *Answer:* If you flushed or deferred `commit()` until *after* the endpoint returned (e.g., committing in a `yield` dependency or forgetful code) — or if using read replicas — the row may not be visible yet. Commit the transaction **before** sending the response / scheduling the task (or before the background task queries), and read from the primary DB if immediate consistency is needed.

---

### Short Recap

- Lifecycle: **Uvicorn → ASGI → Middleware (in) → Routing → `Depends` setup → Validation → Endpoint (`async` loop or `def` threadpool) → Response serialization → Middleware (out) → Send Response → `yield` teardown → `BackgroundTasks`** (FastAPI 0.106.0+).
- Middleware wraps like an **onion**: last added = outermost (runs first on request, last on response).
- Invalid request = **`422`**; invalid `response_model` output = **`500`**.
- **Never** pass a `yield`-managed DB session into `BackgroundTasks` on FastAPI 0.106+ — pass IDs and open a fresh session.

---

## 4.5 `async` and `await`

### A. Concept and Definition

**Proper Definition:**
- **`async def`** defines a **coroutine function** — calling it returns a coroutine object rather than immediately running its body.
- **`await`** suspends the currently running coroutine until an *awaitable* (another coroutine, `Task`, or `Future`) completes, yielding control back to the **`asyncio` event loop** so other tasks can make progress on the same thread.
- **Cooperative Multitasking:** Unlike OS threads (preemptive multitasking, where the OS interrupts threads at any moment), `asyncio` only switches tasks at explicit `await` points.

**Easy Explanation:**  
Imagine a chef boiling pasta (`await wait_for_water()`), chopping onions, and making sauce in one kitchen. With **synchronous** code, the chef stands staring at the cold pot for 10 minutes before touching a single onion. With **`async`/`await`**, the chef turns on the stove, says "ping me when it boils" (`await`), and immediately chops onions and makes sauce. **Crucial rule:** `async`/`await` only helps when *waiting on I/O* (network, DB, LLM API, disk via async wrapper). It does **NOT** make chopping onions faster — if one chef spends 5 solid seconds running pure Python math without ever hitting `await`, *nobody* else in the restaurant gets served!

#### Sync vs Async Comparison Table

| Feature | Synchronous (`def`) | Asynchronous (`async def`) |
| :--- | :--- | :--- |
| **Multitasking style** | Preemptive (OS threads / processes) | Cooperative (event loop switches at `await`) |
| **Best suited for** | Simple CRUD, sync libraries, CPU work (with processes) | High-concurrency I/O (APIs, DB, Redis, LLMs, WebSockets) |
| **Memory per concurrent task** | Heavy (MBs per OS thread stack) | Tiny (a few KB per coroutine) |
| **Race conditions** | Can happen between any two bytecode lines | Rare between awaits (still possible *across* `await` points!) |
| **FastAPI execution** | Runs in **AnyIO threadpool** (default 40 threads/worker) | Runs **directly on the event loop** (single thread/worker) |
| **Risk when mixing** | Exhausts threadpool under slow I/O (41st request waits) | Blocking call freezes the **ENTIRE worker** (every user stalls!) |

#### Core `asyncio` Primitives
- **Coroutine:** Result of calling `async def foo()`. Does nothing until awaited or wrapped in a `Task`.
- **`asyncio.create_task(coro)`:** Schedules a coroutine to run concurrently on the event loop right away and returns a `Task`.
- **`asyncio.gather(*coros, return_exceptions=False)`:** Runs multiple awaitables concurrently and collects results in order. Good for fanning out (e.g., fetch user profile + embeddings + feature flags simultaneously).
- **`asyncio.TaskGroup()` (Python 3.11+, preferred for structured concurrency):** Async context manager (`async with asyncio.TaskGroup() as tg:`) where `tg.create_task(...)` ensures that if one task fails, sibling tasks are cleanly cancelled and errors are surfaced via `ExceptionGroup`.

#### How FastAPI Runs `def` vs `async def`
- **`async def endpoint(...)`:** FastAPI assumes you *only* call non-blocking async code inside it, so it runs directly on the single-threaded event loop.
- **`def endpoint(...)`:** FastAPI automatically runs it inside AnyIO's external threadpool (`anyio.to_thread.run_sync`, default limit = **40 threads** per worker process). That way, calling `requests.get()` or a sync SQLAlchemy query inside `def` won't freeze other async endpoints — **until** all 40 threads are busy!

#### What Happens When Blocking Code Runs Inside `async def`? (HUGE Interview Favorite!)
Suppose you accidentally call any of these inside `async def`:
- `time.sleep(5)`
- `requests.get("https://slow-api.com")`
- Sync DB driver (`psycopg2`, sync `sqlalchemy.orm.Session`, `pymongo`)
- Large synchronous `open(...).read()` / file compression
- CPU-heavy work (image resizing, bcrypt/Argon2 on large batches, NumPy/PyTorch inference, large JSON regex)

**What happens:** Because the event loop is single-threaded and cooperative, it **never gets control back** until the blocking call returns. For the entire duration (say 5 seconds):
- **ALL** other requests on that worker freeze — even `/health` checks fail and Kubernetes may restart your pod!
- WebSockets stop sending/receiving pings and disconnect.
- Tail latency (`p95` / `p99`) explodes from 50 ms to 5,000+ ms.

#### Exact Fixes for Every Kind of Blocking Code

| Blocking Cause | Wrong (Inside `async def`) | Right Fix |
| :--- | :--- | :--- |
| Sleep / delay | `time.sleep(2)` | `await asyncio.sleep(2)` |
| HTTP calls | `requests.get(url)` | `await httpx.AsyncClient.get(url)` (reuse client via lifespan!) |
| Postgres / DB | `psycopg2` / sync `Session` | `asyncpg` + SQLAlchemy `AsyncSession` (or `psycopg` v3 async) |
| Redis | sync `redis.Redis` | `redis.asyncio.Redis` |
| File I/O | huge sync `open().read()` | `aiofiles` or `run_in_threadpool` (or stream chunks) |
| Sync-only SDK (no async API) | calling it straight in `async def` | Change route to `def` OR `await anyio.to_thread.run_sync(...)` / `fastapi.concurrency.run_in_threadpool(...)` |
| CPU-heavy work (ML inference, PDF parsing, video encoding) | calling in `async def` *or* threadpool (GIL still blocks!) | `ProcessPoolExecutor` via `loop.run_in_executor(...)` OR offload to **Celery / worker queue / dedicated inference server** |

#### Common Mistakes
1. Declaring `async def` on an endpoint purely out of habit while calling sync `requests` or sync SQLAlchemy inside it (**strictly worse** than using plain `def`!).
2. Creating a brand-new `httpx.AsyncClient()` on every request instead of sharing one in `lifespan` (loses TCP/TLS keep-alive pooling).
3. Forgetting `await` on a coroutine (`RuntimeWarning: coroutine '...' was never awaited`).
4. Doing sequential `await` calls inside a loop when calls are independent (`for url in urls: await fetch(url)`) instead of `asyncio.gather()` / `TaskGroup` (with a semaphore to cap concurrency!).
5. Assuming `run_in_threadpool` fixes CPU-bound Python work (in standard CPython, the GIL still limits CPU-bound threads to one core).

---

### B. Practical Example

```python
# async_patterns.py
import asyncio
import time
from concurrent.futures import ProcessPoolExecutor

import httpx
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool

app = FastAPI()
cpu_pool = ProcessPoolExecutor(max_workers=2)


def blocking_legacy_sdk(x: int) -> str:
    # Simulates a sync-only third-party SDK doing I/O
    time.sleep(0.3)
    return f"legacy-{x}"


def cpu_heavy_hash_work(n: int) -> int:
    # Pure CPU work: releases event loop only when run in another process
    total = 0
    for i in range(n):
        total += (i * i) % 97
    return total


# 1) Plain `def`: FastAPI automatically runs this in AnyIO's threadpool
@app.get("/sync-ok")
def sync_endpoint():
    time.sleep(0.3)  # Blocks ONE thread, NOT the event loop
    return {"mode": "threadpool"}


# 2) BAD example (DO NOT DO IN PROD): freezes the entire worker for 3s!
@app.get("/async-blocked")
async def bad_async_endpoint():
    time.sleep(3)  # Freezes /health and EVERY other user on this worker!
    return {"mode": "event-loop-frozen"}


# 3) Concurrent non-blocking fan-out with TaskGroup + Semaphore
@app.get("/fanout")
async def fanout_endpoint():
    semaphore = asyncio.Semaphore(5)  # Protect upstream APIs from thundering herd

    async def fetch_delay(client: httpx.AsyncClient, sec: float):
        async with semaphore:
            # In real code, reuse a shared client stored on app.state (see 4.10)
            resp = await client.get(f"https://httpbin.org/delay/{sec}")
            return resp.status_code

    async with httpx.AsyncClient(timeout=5.0) as client:
        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(fetch_delay(client, 1)) for _ in range(3)]

    # Takes ~1s total instead of ~3s sequentially!
    return {"statuses": [t.result() for t in tasks]}


# 4) Safely wrapping sync I/O inside an async route
@app.get("/wrapped-sync-io")
async def wrapped_sync_io():
    result = await run_in_threadpool(blocking_legacy_sdk, 42)
    return {"result": result}


# 5) Safely offloading CPU-bound work to a ProcessPoolExecutor
@app.get("/cpu-work")
async def cpu_endpoint():
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(cpu_pool, cpu_heavy_hash_work, 5_000_000)
    return {"checksum": result}
```

**Line-by-Line Explanation of Important Lines:**
- `def sync_endpoint()` — FastAPI runs plain `def` functions in AnyIO's threadpool; safe for sync libraries, bounded by thread count (default 40).
- `async def bad_async_endpoint()` — Calling `time.sleep(3)` blocks the event loop thread so zero other coroutines run during those 3 seconds.
- `asyncio.Semaphore(5)` — Caps concurrent outbound calls so a fan-out over 100 items doesn't DDoS an upstream service or hit rate limits.
- `async with asyncio.TaskGroup() as tg:` — Python 3.11+ structured concurrency: runs all 3 HTTP requests simultaneously (~1s total instead of ~3s) and cancels siblings cleanly if one throws.
- `await run_in_threadpool(...)` — Bridges a sync-only I/O library inside an `async def` route without blocking the loop.
- `loop.run_in_executor(cpu_pool, ...)` — Sends pure CPU computation to a separate OS process, bypassing both the event loop block and the GIL (for heavy/long jobs in prod, prefer Celery or a dedicated microservice!).

---

### C. Interview Questions and Answers

1. **[Basic] How does FastAPI decide whether to run an endpoint on the event loop or in a threadpool?**  
   > "FastAPI inspects whether the path operation is declared with `async def` or plain `def`. If it's `async def`, FastAPI runs it directly on the `asyncio` event loop. If it's plain `def`, FastAPI automatically dispatches it to AnyIO's worker threadpool (40 threads per worker by default) so synchronous code doesn't freeze the event loop."  
   *Deeper note:* The exact same rule applies to dependencies (`Depends`).

2. **[Intermediate] What happens if you call `time.sleep(5)` or `requests.get()` inside an `async def` FastAPI endpoint?**  
   > "Because the event loop runs on a single thread and only switches tasks at `await` points, calling a synchronous blocking function holds that thread hostage for the whole 5 seconds. Every other coroutine on that worker — including `/health` checks, WebSockets, and fast cache hits — freezes until it returns. To fix it, I replace `time.sleep` with `await asyncio.sleep`, `requests` with `httpx.AsyncClient`, sync DB drivers with `asyncpg` / `AsyncSession`, or if the library has no async version, I either make the endpoint plain `def` or wrap the call with `run_in_threadpool`."

3. **[Intermediate] When should you use `asyncio.TaskGroup()` instead of `asyncio.gather()`?**  
   > "I prefer `TaskGroup` (Python 3.11+) for structured concurrency because if one child task fails, it automatically cancels the remaining sibling tasks and doesn't leave orphan background tasks leaking, raising an `ExceptionGroup`. I still use `asyncio.gather(..., return_exceptions=True)` when I want *partial success* — for example, querying 3 vector indexes and still returning results if 1 times out."

4. **[Advanced/Scenario] You wrote an `async def` RAG endpoint that calls an async OpenAI client and runs a local PyTorch reranker on CPU for 400 ms. Under 10 concurrent users, latency jumps to 4 seconds. Why and how do you fix it?**  
   > "The async OpenAI call yields the event loop nicely, but the local PyTorch reranker is CPU-bound synchronous work running right on the event loop, serializing all 10 requests (`10 × 400 ms = 4 s`) and blocking every other endpoint. Even `run_in_threadpool` wouldn't help much for pure Python CPU work because of the GIL (though PyTorch C++ ops sometimes release it). The clean production fix is moving the reranker to a dedicated model server (e.g., Triton, ONNX Runtime service, or GPU microservice) called via `httpx.AsyncClient`, or running it in a `ProcessPoolExecutor` / Celery worker queue for smaller scale."

---

### D. Cross-Questions and Answers

- **If the interviewer asks: "If you have a sync library, is it better to use `def` endpoints or `async def` + `run_in_threadpool`?"**  
  > "If the *entire* endpoint is synchronous, just write `def` — it's simpler and FastAPI runs it in the threadpool automatically. I only use `async def` + `run_in_threadpool` when the endpoint *mixes* true async calls (like `await redis.get` or `await httpx_client.post`) with one unavoidable sync SDK call."

- **If the interviewer asks: "What happens when 100 slow requests hit a plain `def` endpoint at the same time?"**  
  > "By default, AnyIO's threadpool has 40 threads per worker. The first 40 requests occupy all threads; requests 41 through 100 queue up waiting for a free thread — and worse, any *other* `def` endpoint on the same worker (including sync `def` dependencies!) also stalls waiting for that shared pool. You can tune `total_tokens` on AnyIO's default thread limiter carefully, but the real fix is migrating I/O-bound routes to true async."

- **If the interviewer asks: "Can race conditions still happen in single-threaded `asyncio`?"**  
  > "Yes! Not inside a single uninterrupted block between awaits, but **across** `await` points. For example, reading a shared dict value, awaiting an HTTP call, and then writing back can interleave with another coroutine modifying that key. Use `asyncio.Lock` for shared in-memory state — or atomic DB transactions/Redis ops across workers."

- **If the interviewer asks: "Why does `uvicorn` complain or why shouldn't you use `asyncio.get_event_loop()` anymore?"**  
  > "In Python 3.10+, `asyncio.get_event_loop()` emits deprecation warnings when no running loop is set. Inside an `async def`, always call `asyncio.get_running_loop()`."

---

### E. Practical and Scenario-Based Questions

1. **Kubernetes readiness probe timeouts under load:**  
   *Scenario:* Pod passes `/health` when idle, but under traffic bursts Kubernetes marks the pod unhealthy and restarts it even though RAM is fine.  
   *Answer:* Almost always event loop starvation — some `async def` route is calling blocking I/O (`requests`, sync ORM, `boto3`, large PDF parsing, or CPU work). Enable `PYTHONASYNCIODEBUG=1` in staging to flag slow callbacks, run `py-spy` / event-loop lag metrics in prod, and move blocking calls out of the event loop.

2. **Rate-limiting fan-out calls inside an AI pipeline:**  
   *Scenario:* You embed 500 document chunks concurrently with `asyncio.gather()` and immediately hit OpenAI `429 Too Many Requests`.  
   *Answer:* Batch chunks per API call (most embedding APIs take arrays) AND wrap concurrency in an `asyncio.Semaphore(max_concurrent)` with exponential backoff + jitter on `429`/`5xx` (e.g., via `tenacity`).

3. **Tuning `httpx.AsyncClient` connection pools and timeouts:**  
   *Scenario:* Under load, `httpx` throws `PoolTimeout` or hangs forever on a stuck upstream API.  
   *Answer:* Always configure explicit timeouts (`httpx.Timeout(connect=3.0, read=15.0, write=5.0, pool=5.0)`) and pool limits (`httpx.Limits(max_connections=100, max_keepalive_connections=20)`), and reuse a single client per worker created in `lifespan`.

---

### Short Recap

- `async`/`await` gives high concurrency for **I/O-bound** work via cooperative switching on a single-threaded event loop — **not** faster CPU math.
- FastAPI runs `async def` directly on the event loop and plain `def` in **AnyIO's threadpool** (default 40 threads/worker).
- **Blocking code inside `async def`** (`time.sleep`, `requests.get`, sync DB, CPU loops) freezes the **entire worker**, including `/health` checks.
- Fix with `httpx.AsyncClient`, `asyncpg`/`AsyncSession`, `run_in_threadpool` (sync I/O), or `ProcessPoolExecutor`/Celery/model server (CPU work).

---

## 4.6 SQLAlchemy ORM

### A. Concept and Definition

**Proper Definition:**  
**SQLAlchemy** is Python's most widely used SQL toolkit and Object-Relational Mapper (ORM). It lets you map Python classes to relational database tables, compose SQL queries safely using Python expressions (Core + ORM), manage connection pools and transactions, and — in **SQLAlchemy 2.0** — use full type annotations (`Mapped`, `mapped_column`) alongside native `asyncio` support (`AsyncEngine`, `AsyncSession`, `async_sessionmaker`).

**Easy Explanation:**  
SQLAlchemy sits between your Python objects and PostgreSQL/MySQL/SQLite. Instead of hand-writing repetitive raw SQL strings (and risking SQL injection), you define a `User` class, open an `AsyncSession` per request, run `await session.execute(select(User).where(...))`, and SQLAlchemy handles parameterized SQL generation, object hydration, relationship loading, and transaction commits/rollbacks.

#### Key SQLAlchemy 2.0 Building Blocks

| Component | Purpose | Lifecycle / Scope |
| :--- | :--- | :--- |
| **`create_async_engine()`** | Owns the DB dialect + **connection pool** (`pool_size`, `max_overflow`, `pool_pre_ping`) | **One per worker process** (created at startup / module, disposed at shutdown) |
| **`async_sessionmaker`** | Factory creating fresh `AsyncSession` objects bound to the engine | One factory per app; call `async with AsyncSessionLocal() as session:` |
| **`AsyncSession`** | Unit-of-work / identity map holding pending changes for **one transaction/request** | **One per request** (NOT thread-safe / NOT shared across concurrent tasks!) |
| **`DeclarativeBase`** | Base class for ORM models (`class Base(DeclarativeBase): pass`) | Class hierarchy root; exposes `Base.metadata` for Alembic |
| **`Mapped[T]` / `mapped_column()`** | SQLAlchemy 2.0 typed column declarations (replaces untyped `Column()`) | Full mypy/IDE type inference (nullable inferred from `str | None`!) |
| **`relationship(..., back_populates=...)`** | Links two ORM classes bi-directionally across a foreign key | Synchronizes Python references on both sides |

#### The Async Trap: `MissingGreenlet` & N+1 Queries
- **What is the N+1 problem?** You fetch 50 orders (1 query), then loop `for order in orders: print(order.items)` — triggering 50 *extra* SQL queries (51 total!).
- **What is `MissingGreenlet` in async SQLAlchemy?** In sync SQLAlchemy, accessing an unloaded relationship (`order.items`) silently fires a lazy `SELECT` query behind the scenes. **In async SQLAlchemy, implicit lazy I/O is forbidden** because attribute access (`order.items`) isn't `await`ed! So accessing an unloaded relationship — OR accessing an expired attribute like `user.id` right after `await session.commit()` — crashes with **`sqlalchemy.exc.MissingGreenlet`**!
- **Exact Fixes:**
  1. **Eager loading** with **`selectinload()`** (great for 1-to-many / many-to-many: fires 1 extra `SELECT ... WHERE order_id IN (...)` query — **no row duplication!**) or **`joinedload()`** (great for many-to-1 / 1-to-1: single SQL `LEFT OUTER JOIN` — remember `.unique()` when using `joinedload` on collections!).
  2. Set **`expire_on_commit=False`** on `async_sessionmaker(...)` so columns already loaded in memory stay readable after `commit()` without triggering a hidden DB refresh.
  3. Explicitly set `lazy="raise"` on relationships (optional strict guardrail) so accidental lazy loads fail immediately in tests.

#### Transaction Methods Compared (Interview Classic!)

| Method | What It Does | Writes to DB? | Ends Transaction? |
| :--- | :--- | :--- | :--- |
| **`session.add(obj)`** | Marks a new object as pending in the session identity map | No | No |
| **`await session.flush()`** | Sends pending `INSERT`/`UPDATE`/`DELETE` SQL to DB within the **current** transaction (populates auto-increment `id`s!) | Yes (uncommitted; invisible to other sessions) | **No** (still rollback-able!) |
| **`await session.commit()`** | Flushes pending changes AND permanently commits the transaction (expires attrs unless `expire_on_commit=False`) | Yes (durable) | **Yes** |
| **`await session.rollback()`** | Discards all uncommitted changes (including flushed SQL) and resets the session | Reverts DB transaction | **Yes** |
| **`await session.refresh(obj)`** | Re-runs `SELECT` to reload server-generated fields (`updated_at`, defaults, relationships) into `obj` | Read only | No |
| **`async with session.begin():`** | Context manager that auto-commits on success and auto-rolls back on any exception | Auto | Yes |

#### Alembic Migrations (Briefly)
- **Alembic** is SQLAlchemy's official schema migration tool. Never rely on `Base.metadata.create_all()` in production — it only creates missing tables and **cannot** alter columns, add indexes, or handle rollbacks safely.
- Workflow:
  1. `alembic init -t async alembic` (scaffolds async `env.py`; point `target_metadata = Base.metadata`).
  2. Change your SQLAlchemy models.
  3. `alembic revision --autogenerate -m "add orders table"` → **ALWAYS review the generated script!** (Autogenerate misses renames, some constraints, and data migrations.)
  4. `alembic upgrade head` (run as a dedicated CI/CD or Kubernetes init/job step — **never** inside app startup when running multiple pods!).
  5. `alembic downgrade -1` (rollback when needed; test both up and down in staging!).

#### Common Mistakes
1. Sharing one `AsyncSession` across concurrent `asyncio.gather()` tasks (**not concurrency-safe** — give each task its own session).
2. Forgetting `expire_on_commit=False` on `async_sessionmaker` → immediate `MissingGreenlet` when returning `user` after `await session.commit()`.
3. Forgetting `selectinload`/`joinedload` → N+1 queries (sync) or `MissingGreenlet` (async).
4. Using `create_all()` in production instead of Alembic, or calling `alembic upgrade head` inside every worker's `lifespan` (race condition!).
5. Forgetting `pool_pre_ping=True` on long-lived DB engines (causes `ConnectionResetError` after idle DB restarts/failovers).

---

### B. Practical Example

```python
# db_models_and_crud.py
from collections.abc import AsyncGenerator
from datetime import datetime
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
from sqlalchemy import ForeignKey, String, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, selectinload

DATABASE_URL = "postgresql+asyncpg://app:secret@localhost:5432/shop"

engine = create_async_engine(
    DATABASE_URL,
    pool_size=10,          # Persistent connections per worker
    max_overflow=5,        # Burst headroom above pool_size
    pool_pre_ping=True,    # Checks dead connections before checkout
    echo=False,            # True only for local SQL debugging
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,  # Prevents MissingGreenlet when accessing fields post-commit
    autoflush=False,
)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    orders: Mapped[list["Order"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )


class Order(Base):
    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    total_cents: Mapped[int]

    user: Mapped[User] = relationship(back_populates="orders")


# --- Pydantic schemas ---
class OrderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    total_cents: int


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: str
    orders: list[OrderOut] = []


# --- FastAPI Dependency ---
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


DB = Annotated[AsyncSession, Depends(get_db)]
app = FastAPI()


@app.post("/users/{email}/orders", response_model=UserOut, status_code=201)
async def create_user_with_order(email: str, total_cents: int, db: DB):
    user = User(email=email)
    db.add(user)
    try:
        # flush() sends INSERT inside current tx so user.id is generated right away!
        await db.flush()
        db.add(Order(user_id=user.id, total_cents=total_cents))
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(status_code=409, detail="Email already exists")

    # Reload with selectinload so Pydantic reading user.orders triggers NO lazy load
    stmt = (
        select(User)
        .options(selectinload(User.orders))
        .where(User.id == user.id)
    )
    loaded_user = (await db.execute(stmt)).scalar_one()
    return loaded_user


@app.get("/users", response_model=list[UserOut])
async def list_users(db: DB, limit: int = 20, offset: int = 0):
    # 2 queries total (users + orders WHERE user_id IN (...)), NO N+1, NO MissingGreenlet!
    stmt = (
        select(User)
        .options(selectinload(User.orders))
        .order_by(User.id)
        .limit(limit)
        .offset(offset)
    )
    result = await db.execute(stmt)
    return result.scalars().all()
```

**Line-by-Line Explanation of Important Lines:**
- `pool_pre_ping=True` — Runs a tiny ping before reusing an idle pooled connection so dead sockets after DB failover don't fail user requests.
- `expire_on_commit=False` — Keeps loaded attributes readable after `await db.commit()` without triggering async lazy reloads.
- `Mapped[int]` / `mapped_column(...)` — SQLAlchemy 2.0 typed API; replaces legacy `Column(...)`.
- `await db.flush()` before creating `Order(user_id=user.id, ...)` — Generates `user.id` while keeping BOTH inserts inside **one atomic transaction**! If the order insert fails, rollback reverts the user insert too.
- `selectinload(User.orders)` — Fetches all orders for the returned users in **one** extra `SELECT ... WHERE user_id IN (...)` query, avoiding both N+1 and `MissingGreenlet`.
- `ondelete="CASCADE"` + `cascade="all, delete-orphan"` — Keeps DB-level and ORM-level deletes consistent.

**Expected SQL for `GET /users?limit=20`:**
1. `SELECT users.id, users.email, users.created_at FROM users ORDER BY users.id LIMIT $1 OFFSET $2`
2. `SELECT orders.user_id, orders.id, orders.total_cents FROM orders WHERE orders.user_id IN ($1, $2, ...)`

---

### C. Interview Questions and Answers

1. **[Basic] What is the difference between `flush()`, `commit()`, `rollback()`, and `refresh()` in SQLAlchemy?**  
   > "`flush()` sends my pending ORM SQL statements to the database inside the *current* transaction so I get generated primary keys like `user.id`, but nothing is permanent yet and other connections can't see it. `commit()` flushes and permanently saves the transaction. `rollback()` undoes all uncommitted changes, including anything flushed. `refresh(obj)` runs a `SELECT` to pull updated database state — like server defaults or `updated_at` triggers — back into the Python object."

2. **[Intermediate] What causes the `MissingGreenlet` error in async SQLAlchemy, and how do you fix it?**  
   > "In async SQLAlchemy, Python attribute access like `user.orders` or `user.email` cannot run hidden `await` database queries. So `MissingGreenlet` happens whenever code tries to lazily load an unloaded relationship or read an attribute that was expired after `commit()`. I fix it in two ways: use explicit eager loading (`selectinload` for one-to-many, `joinedload` for many-to-one), and set `expire_on_commit=False` on `async_sessionmaker`."

3. **[Intermediate] Explain `selectinload()` vs `joinedload()` and when you pick each.**  
   > "`joinedload()` emits a single `LEFT OUTER JOIN` query. It's ideal for many-to-one or one-to-one relationships (like `order.user`) because each row stays 1:1. For one-to-many collections (like `user.orders`), `joinedload()` duplicates parent columns across every child row (a Cartesian explosion if nested) and requires `.unique()`. So for collections I prefer `selectinload()`, which runs two clean queries: first the parents, then `WHERE parent_id IN (...)`."

4. **[Advanced/Scenario] You need to create an Order, decrement Inventory atomically, and prevent two users from buying the last item simultaneously. How do you do that with SQLAlchemy 2.0?**  
   > "I run both steps inside a single transaction (`async with session.begin():`) and prevent race conditions using either **pessimistic locking** — `select(Inventory).where(...).with_for_update()` — or an **atomic conditional UPDATE**: `UPDATE inventory SET qty = qty - :n WHERE product_id = :id AND qty >= :n RETURNING qty`. Checking the returned row guarantees no overselling even across multiple FastAPI pods, without holding locks longer than necessary."  
   *Deeper note:* Conditional `UPDATE` is faster and avoids lock contention on hot SKUs compared to `SELECT ... FOR UPDATE`.

---

### D. Cross-Questions and Answers

- **If the interviewer asks: "What's the difference between `session.execute(select(...)).scalars().all()` and `session.scalars(select(...)).all()`?"**  
  > "In SQLAlchemy 2.0, `session.scalars(stmt)` is simply a clean shorthand for `session.execute(stmt).scalars()` when you're selecting a single ORM entity or single column. When selecting multiple columns like `(User, func.count(Order.id))`, you still use `execute(stmt).all()`."

- **If the interviewer asks: "Should you commit inside `get_db()` automatically after `yield`, or explicitly inside your route/service?"**  
  > "I prefer explicit commits in my endpoint/service layer (`await db.commit()` or `async with db.begin():`) and having `get_db()` only manage session lifecycle and rollback on exception. Auto-committing in `get_db()` makes read-only `GET` endpoints send unnecessary commits, hides transaction boundaries, and in FastAPI 0.106+ runs *after the response was already sent*, meaning a DB commit failure (like a unique constraint violation) couldn't return `409` to the client!"

- **If the interviewer asks: "Why shouldn't you use `Base.metadata.create_all()` in production?"**  
  > "It only creates tables that don't exist yet. It won't add/rename/drop columns, change types, add indexes, or track schema versions. Alembic handles versioned, reviewable, reversible migrations."

---

### E. Practical and Scenario-Based Questions

1. **PgBouncer + `asyncpg` prepared statement error:**  
   *Scenario:* After placing PgBouncer in **transaction pooling** mode in front of Postgres, your FastAPI app throws `DuplicatePreparedStatementError`.  
   *Answer:* `asyncpg` caches prepared statements per connection, which breaks when PgBouncer switches underlying server connections between transactions. Fix by disabling statement caching in SQLAlchemy's `connect_args={"statement_cache_size": 0}` (and `prepared_statement_cache_size=0` where applicable).

2. **`QueuePool limit of size 10 overflow 5 reached, connection timed out`:**  
   *Scenario:* Under load, SQLAlchemy exhausts its connection pool.  
   *Answer:* Check for (a) long transactions holding a DB connection open while calling slow external APIs or LLMs (**never** call OpenAI inside an open DB transaction — commit/release first!), (b) missing `async with` / unclosed sessions in background tasks, or (c) too-small pool size relative to concurrency (or too many workers × pool size exhausting Postgres `max_connections`).

3. **Slow offset pagination at page 10,000:**  
   *Scenario:* `GET /events?offset=200000&limit=50` takes 3 seconds.  
   *Answer:* `OFFSET 200000` forces Postgres to scan and discard 200,000 rows. Switch to **keyset / cursor pagination**: `WHERE (created_at, id) < (:cursor_ts, :cursor_id) ORDER BY created_at DESC, id DESC LIMIT 50` backed by a composite index on `(created_at DESC, id DESC)`.

---

### Short Recap

- Use **SQLAlchemy 2.0** typed style: `DeclarativeBase`, `Mapped`, `mapped_column`, `select()`, and `async_sessionmaker(expire_on_commit=False)`.
- **One `AsyncEngine` per worker**, **one `AsyncSession` per request/task** (never share a session across concurrent tasks).
- Fix **N+1** and **`MissingGreenlet`** with `selectinload()` (collections) and `joinedload()` (single parent), plus `expire_on_commit=False`.
- **`flush()`** writes inside the current tx (populates IDs); **`commit()`** persists; **`rollback()`** reverts; **`refresh()`** reloads from DB.
- Use **Alembic** in CI/CD for migrations, never `create_all()` in prod, and **never** hold DB transactions open across LLM/HTTP calls.

---
## 4.7 Authentication and JWT

### A. Concept and Definition

**Proper Definition:**
- **Authentication (AuthN):** Verifying *who* the caller is (e.g., email + password login, API key, OAuth2/OIDC, JWT).
- **Authorization (AuthZ):** Verifying *what* an authenticated caller is allowed to do (roles, permissions, OAuth2 scopes, resource ownership).
- **JWT (JSON Web Token, RFC 7519):** A compact, URL-safe, **signed** (not encrypted!) token with three Base64URL-encoded parts: **`header.payload.signature`**. A server verifies the signature using a secret (`HS256`) or public key (`RS256`/`EdDSA`) so it can trust the claims inside the payload without hitting the DB on every request.

**Easy Explanation:**  
Think of logging in like checking in at a hotel or concert: you show your ID and password *once* at the desk (password verified against Argon2id hash), and the staff hands you a tamper-proof wristband (**access token**) that expires soon (e.g., 15 minutes) plus a sealed voucher (**refresh token**) stored carefully so you can get a new wristband without re-typing your password. **Remember:** anyone can Base64-decode a JWT payload and *read* it — the signature only prevents **tampering**, not **reading**! Never put passwords, SSNs, or secrets inside a JWT payload.

#### Password Hashing: `pwdlib` (Argon2id) vs `bcrypt` vs `passlib`
- FastAPI's official docs now recommend **`pwdlib` (`pip install "pwdlib[argon2]"`)** with **`PasswordHash.recommended()`** (uses **Argon2id**, OWASP's top recommendation — memory-hard and GPU-resistant).
- **Why not `passlib`?** `passlib` is effectively unmaintained and breaks with newer `bcrypt` versions on Python 3.12+.
- **Why prefer Argon2id over `bcrypt`?** `bcrypt` silently truncates passwords longer than **72 bytes** and is less tunable against GPU/ASIC memory attacks than Argon2id.
- **Never** hash passwords with MD5, SHA-1, or plain SHA-256 — they are way too fast for attackers to brute-force!
- **Performance tip:** Argon2id hashing is intentionally slow & CPU/memory-heavy (~50–150 ms). In high-traffic async FastAPI apps, run `hash()` and `verify()` via **`run_in_threadpool`** (or inside a plain `def` login route) so you don't block the event loop!

#### Key JWT Claims to Know

| Claim | Meaning | Why It Matters |
| :--- | :--- | :--- |
| **`sub`** | Subject (usually string user ID, e.g., `"42"`) | Identifies *who* owns the token (always a `str` per RFC 7519 — `PyJWT` enforces this!) |
| **`iat`** | Issued At (Unix UTC timestamp) | Auditing, detecting tokens issued before a password reset |
| **`exp`** | Expiration Time (Unix UTC timestamp) | Limits blast radius if token is stolen; validator rejects expired tokens |
| **`jti`** | JWT ID (unique UUID per token) | Enables **revocation / denylist**, refresh token rotation, and replay detection |
| **`type` (custom)** | `"access"` vs `"refresh"` | Prevents attackers from sending a long-lived refresh token to a normal API endpoint! |
| **`role` / `scopes` (custom)** | e.g., `"admin"` or `["docs:read", "docs:write"]` | Fast RBAC / OAuth2 scope checks (re-check DB for ultra-sensitive operations!) |
| **`iss` / `aud`** | Issuer / Audience | Prevents tokens issued for Service A from being accepted by Service B |

#### Access Token vs Refresh Token (Cross-Reference)

| Property | Access Token | Refresh Token |
| :--- | :--- | :--- |
| **Lifespan** | Short (**5–15 minutes**) | Long (**7–30 days**) |
| **Sent on** | Every API request (`Authorization: Bearer <token>`) | Only to `POST /auth/refresh` |
| **Validation** | Stateless signature + `exp` + `type="access"` (optional Redis denylist) | Signature + `exp` + `type="refresh"` + **server-side DB/Redis lookup** |
| **Storage (Web)** | Memory (SPA variable) or short-lived HttpOnly cookie | `HttpOnly`, `Secure`, `SameSite=Lax/Strict` cookie (**never `localStorage`** for XSS safety!) |
| **Revocation** | Wait out short expiry, or Redis `jti` denylist / `token_version` | Delete/revoke record in DB/Redis immediately |
| **Rotation** | Replaced on refresh | **Rotate on every use!** (issue new refresh token + invalidate old `jti`) |

#### Refresh Token Rotation & Reuse Detection
1. Client sends `refresh_token_1` (`jti=A`) to `POST /auth/refresh`.
2. Server looks up `jti=A` in DB/Redis:
   - If valid & unused → mark `jti=A` as used/revoked, store new `jti=B` (same `family_id`), return new `(access_token, refresh_token_2)`.
   - If `jti=A` was **already used/revoked** → **token theft alarm!** Revoke the *entire token family* (`family_id`) so both attacker and victim must re-login cleanly.

#### `OAuth2PasswordBearer` & RBAC with `Depends` / `Security`
- **`OAuth2PasswordBearer(tokenUrl="/auth/login")`** is a FastAPI dependency class that extracts the token string from the `Authorization: Bearer <token>` header (returning `401` if missing) and wires the **Authorize** padlock button inside Swagger UI (`/docs`).
- **RBAC (Role-Based Access Control):** Chain dependencies: `get_current_user` → `require_roles("admin", "manager")` (or use FastAPI's `Security(get_current_user, scopes=["docs:write"])` + `SecurityScopes` to declare required OAuth2 scopes directly in OpenAPI).
- **Important nuance:** Always verify **resource ownership** (`if doc.owner_id != user.id and user.role != "admin": raise 403`) — RBAC alone does NOT stop IDOR (Insecure Direct Object Reference)!

#### Common Mistakes
1. Using `HS256` with a weak hardcoded secret like `"secret"` (use ≥ 32 random bytes from env/secrets manager, or `RS256`/`EdDSA` for microservices).
2. Accepting `alg: "none"` or trusting the token header's `alg` — **always** pass explicit `algorithms=["HS256"]` (whitelist) to `jwt.decode()`.
3. Putting sensitive data inside the JWT payload (remember: Base64 ≠ encryption!).
4. Not checking `type == "access"` on API routes (a stolen refresh token shouldn't work as an API access token!).
5. Skipping `run_in_threadpool` for Argon2/bcrypt verification on high-concurrency login endpoints.
6. Confusing `401 Unauthorized` (not authenticated / invalid or expired token) with `403 Forbidden` (authenticated, but lacks permission/role/ownership).

---

### B. Practical Example

```python
# auth_jwt.py
# pip install fastapi "pwdlib[argon2]" PyJWT python-multipart
import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated
from uuid import uuid4

import jwt
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.concurrency import run_in_threadpool
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm, SecurityScopes
from pydantic import BaseModel
from pwdlib import PasswordHash

SECRET_KEY = secrets.token_urlsafe(32)  # Load from env/secret manager in prod!
ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = 15
REFRESH_TOKEN_DAYS = 7

password_hash = PasswordHash.recommended()  # Argon2id

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/auth/login",
    scopes={"docs:read": "Read documents", "docs:write": "Create/edit documents"},
)

# Mock stores (use Postgres + Redis in production!)
FAKE_USERS = {
    "alice@example.com": {
        "id": "u-1",
        "email": "alice@example.com",
        "hashed_password": password_hash.hash("StrongPass123!"),
        "role": "editor",
        "scopes": ["docs:read", "docs:write"],
        "is_active": True,
    }
}
ACTIVE_REFRESH_JTIS: dict[str, dict] = {}  # jti -> {"user_id": ..., "family_id": ...}


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshRequest(BaseModel):
    refresh_token: str


class UserPublic(BaseModel):
    id: str
    email: str
    role: str
    scopes: list[str]


def create_token(*, sub: str, token_type: str, expires_delta: timedelta, extra: dict | None = None) -> tuple[str, str]:
    now = datetime.now(UTC)
    jti = str(uuid4())
    payload = {
        "sub": sub,
        "type": token_type,
        "jti": jti,
        "iat": now,
        "exp": now + expires_delta,
        **(extra or {}),
    }
    encoded = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return encoded, jti


def decode_token(token: str, expected_type: str) -> dict:
    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],  # Always whitelist algorithms!
            options={"require": ["sub", "exp", "iat", "jti", "type"]},
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expired",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if payload["type"] != expected_type:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Wrong token type")
    return payload


async def get_current_user(
    security_scopes: SecurityScopes,
    token: Annotated[str, Depends(oauth2_scheme)],
) -> UserPublic:
    payload = decode_token(token, expected_type="access")
    user_id = payload["sub"]
    token_scopes = payload.get("scopes", [])

    # Look up user (in prod: check DB or cached user record + token_version/active flag)
    user = next((u for u in FAKE_USERS.values() if u["id"] == user_id), None)
    if not user or not user["is_active"]:
        raise HTTPException(status_code=401, detail="User inactive or not found")

    for scope in security_scopes.scopes:
        if scope not in token_scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Missing required scope: {scope}",
                headers={"WWW-Authenticate": f'Bearer scope="{security_scopes.scope_str}"'},
            )
    return UserPublic(**{k: user[k] for k in ("id", "email", "role", "scopes")})


def require_role(*allowed_roles: str):
    async def _guard(user: Annotated[UserPublic, Depends(get_current_user)]) -> UserPublic:
        if user.role not in allowed_roles:
            raise HTTPException(status_code=403, detail="Insufficient role")
        return user
    return _guard


app = FastAPI()


@app.post("/auth/login", response_model=TokenPair)
async def login(form: Annotated[OAuth2PasswordRequestForm, Depends()]):
    user = FAKE_USERS.get(form.username.lower())
    # Run Argon2id verify in threadpool so event loop stays responsive!
    valid = user is not None and await run_in_threadpool(
        password_hash.verify, form.password, user["hashed_password"]
    )
    if not valid:
        raise HTTPException(status_code=401, detail="Invalid email or password")

    access, _ = create_token(
        sub=user["id"],
        token_type="access",
        expires_delta=timedelta(minutes=ACCESS_TOKEN_MINUTES),
        extra={"role": user["role"], "scopes": user["scopes"]},
    )
    refresh, r_jti = create_token(
        sub=user["id"],
        token_type="refresh",
        expires_delta=timedelta(days=REFRESH_TOKEN_DAYS),
    )
    ACTIVE_REFRESH_JTIS[r_jti] = {"user_id": user["id"], "family_id": str(uuid4())}
    return TokenPair(access_token=access, refresh_token=refresh)


@app.post("/auth/refresh", response_model=TokenPair)
async def refresh_tokens(body: RefreshRequest):
    payload = decode_token(body.refresh_token, expected_type="refresh")
    old_jti = payload["jti"]
    record = ACTIVE_REFRESH_JTIS.pop(old_jti, None)
    if record is None:
        # Already rotated/revoked -> possible theft! (In prod: revoke whole family_id too)
        raise HTTPException(status_code=401, detail="Refresh token revoked or reused")

    user = next((u for u in FAKE_USERS.values() if u["id"] == record["user_id"]), None)
    if not user or not user["is_active"]:
        raise HTTPException(status_code=401, detail="User inactive")

    access, _ = create_token(
        sub=user["id"],
        token_type="access",
        expires_delta=timedelta(minutes=ACCESS_TOKEN_MINUTES),
        extra={"role": user["role"], "scopes": user["scopes"]},
    )
    new_refresh, new_jti = create_token(
        sub=user["id"],
        token_type="refresh",
        expires_delta=timedelta(days=REFRESH_TOKEN_DAYS),
    )
    ACTIVE_REFRESH_JTIS[new_jti] = {"user_id": user["id"], "family_id": record["family_id"]}
    return TokenPair(access_token=access, refresh_token=new_refresh)


@app.get("/docs/me")
async def read_docs(
    user: Annotated[UserPublic, Security(get_current_user, scopes=["docs:read"])],
):
    return {"owner": user.email, "items": ["doc-1", "doc-2"]}


@app.delete("/admin/users/{user_id}")
async def admin_delete(
    user_id: str,
    admin: Annotated[UserPublic, Depends(require_role("admin"))],
):
    return {"deleted": user_id, "by": admin.email}
```

**Line-by-Line Explanation of Important Lines:**
- `PasswordHash.recommended()` — Uses Argon2id via `pwdlib` (modern FastAPI standard).
- `await run_in_threadpool(password_hash.verify, ...)` — Offloads CPU/memory-hard Argon2id check off the event loop.
- `algorithms=[ALGORITHM]` and `options={"require": [...]}` — Stops algorithm-confusion attacks and rejects tokens missing critical claims.
- `if payload["type"] != expected_type:` — Prevents refresh tokens from being accepted on normal API endpoints (and vice versa).
- `ACTIVE_REFRESH_JTIS.pop(old_jti, None)` — Rotates refresh tokens on every refresh so each refresh token is strictly single-use.
- `Security(get_current_user, scopes=["docs:read"])` — Enforces OAuth2 scopes *and* documents them in Swagger UI.

---

### C. Interview Questions and Answers

1. **[Basic] Is a JWT encrypted? What happens if someone intercepts it?**  
   > "No — a standard JWT (JWS) is only Base64URL-encoded and cryptographically **signed**. Anyone who gets the token can decode the header and payload and read every claim. The signature only guarantees the token wasn't tampered with. That's why we never store secrets or PII in a JWT, we always transmit tokens over HTTPS, and we keep access tokens short-lived."

2. **[Intermediate] How do you log out or immediately revoke a user's stateless JWT if they are compromised?**  
   > "JWTs are stateless, so deleting it on the client alone doesn't invalidate it on the server. I handle immediate revocation in one of three ways: (1) keep access tokens very short-lived (5–15 min) and revoke the stored refresh token in DB/Redis; (2) keep a small **Redis denylist** of revoked `jti` IDs with TTL equal to the token's remaining lifetime; or (3) store a `token_version` integer on the user (cached in Redis) and increment it on logout-all or password change, rejecting any token whose `ver` doesn't match."

3. **[Intermediate] Why use both an access token and a refresh token, and what is refresh token rotation?**  
   > "Access tokens are sent on every request so they need to be short-lived (e.g., 15 minutes) to minimize damage if leaked. Refresh tokens give users a smooth session (days/weeks) without re-logging in, are stored in `HttpOnly; Secure; SameSite` cookies, and are validated against the server. With **rotation**, every call to `/auth/refresh` invalidates the old refresh token's `jti` and issues a brand-new one. If a revoked `jti` ever shows up again, we know someone stole it and revoke the entire token family."

4. **[Advanced/Scenario] You have 5 FastAPI microservices. Should all 5 share the same `HS256` secret key?**  
   > "No. With symmetric `HS256`, every service that *verifies* tokens holds the secret needed to *mint* tokens — so compromising one low-risk microservice lets an attacker forge admin tokens for the entire platform! I use asymmetric signing like **`RS256` or `EdDSA`**: only the Auth service holds the private key to sign tokens, and the other 4 services fetch the public key from a JWKS endpoint (cached in memory with key-ID `kid` rotation) to verify tokens."

---

### D. Cross-Questions and Answers

- **If the interviewer asks: "What's the difference between `401` and `403`?"**  
  > "`401 Unauthorized` really means *unauthenticated* — missing, malformed, or expired token. `403 Forbidden` means *authenticated*, we know who you are, but you lack the role, scope, or ownership to access this resource."

- **If the interviewer asks: "Why `pwdlib` + Argon2id instead of `passlib` + `bcrypt`?"**  
  > "FastAPI's official docs now recommend `pwdlib` with Argon2id because `passlib` is no longer actively maintained (and has compatibility issues with newer `bcrypt` releases), while Argon2id is memory-hard (resists GPU cracking better) and avoids `bcrypt`'s 72-byte password truncation limit."

- **If the interviewer asks: "Where should a React frontend store JWTs — `localStorage` or cookies?"**  
  > "For browser apps, `HttpOnly; Secure; SameSite=Lax` cookies are safer against XSS because JavaScript can't read them (just remember CSRF protection if using `SameSite=None` or cross-origin setups!). Storing refresh tokens in `localStorage` exposes them to any injected JS snippet."

---

### E. Practical and Scenario-Based Questions

1. **Login endpoint causes site-wide latency spike during a credential-stuffing burst:**  
   *Answer:* Argon2id/bcrypt intentionally consumes heavy CPU/RAM per request. (a) Run verification in `run_in_threadpool` (or a dedicated auth worker), (b) add Redis/IP+email rate limiting (`429`) and CAPTCHA/lockout on repeated failures, and (c) keep a constant dummy hash verification when the email isn't found to prevent timing-based user enumeration!

2. **Preventing IDOR even with valid JWT + role:**  
   *Scenario:* User A (`role="user"`) requests `GET /documents/99` belonging to User B and gets it.  
   *Answer:* Never trust just `get_current_user`! Scope queries by owner (`select(Doc).where(Doc.id == doc_id, Doc.owner_id == user.id)`) — returning `404` or `403` if not owned.

3. **Zero-downtime JWT signing key rotation:**  
   *Answer:* Tag each JWT header with `kid` (Key ID). Publish both old and new public keys in JWKS (or keep old/new verification keys temporarily). Sign *new* tokens with the new key, verify against the key matching `kid`, and remove the old key once the longest access/refresh TTL has elapsed.

---

### Short Recap

- **JWT** = `header.payload.signature` (Base64 **signed**, NOT encrypted!). Always whitelist `algorithms=[...]` and check `type` + `exp` + `sub` + `jti`.
- Hash passwords with **`pwdlib` (Argon2id)** and run `hash`/`verify` in **`run_in_threadpool`**.
- Short-lived **access tokens** (5–15 min) + server-tracked **refresh tokens** with **rotation and family revocation**.
- Use **`OAuth2PasswordBearer`** + `Depends(get_current_user)` + `Security(..., scopes=[...])` + query-level ownership checks; prefer **`RS256`/`EdDSA` + JWKS** across microservices.

---

## 4.8 Middleware and Exception Handling

### A. Concept and Definition

**Proper Definition:**
- **Middleware:** A wrapper around the entire ASGI app (or HTTP layer) that runs code *before* every request reaches the router and *after* the endpoint returns a response (useful for CORS, request IDs, timing, security headers, logging, rate limiting).
- **Exception Handling:** Catching expected application errors (`HTTPException`, custom domain exceptions), input validation failures (`RequestValidationError`), or unexpected crashes (`Exception`), and converting them into consistent, safe JSON error responses with proper HTTP status codes.

**Easy Explanation:**  
Middleware is like airport security — *every* passenger walks through it on the way in and on the way out. Exception handlers are like the safety net under the circus stage — whenever something goes wrong inside a route, instead of crashing or leaking a raw Python traceback (with file paths and secrets!), FastAPI catches it and returns a clean, standardized JSON envelope like `{"error": "ORDER_NOT_FOUND", "message": "...", "request_id": "..."}`.

#### `BaseHTTPMiddleware` vs Pure ASGI Middleware (Huge Senior Interview Question!)

| Feature | Starlette `BaseHTTPMiddleware` / `@app.middleware("http")` | Pure ASGI Middleware (`__call__(self, scope, receive, send)`) |
| :--- | :--- | :--- |
| **Ease of writing** | Very simple (`request, call_next`) | Slightly more verbose (handles raw ASGI messages) |
| **Performance overhead** | Higher (spawns an extra AnyIO task group & memory stream per request!) | **Fastest** — near-zero overhead |
| **Protocols supported** | HTTP only | HTTP, WebSockets, **and** lifespan! |
| **Streaming responses / SSE** | **Gotcha!** Can buffer/delay streams or hit bugs on client disconnect | Streams chunks cleanly with zero buffering |
| **Reading `request.body()`** | **Gotcha!** Consuming body can hang or require monkey-patching `receive` | Cleanly intercepts/replays `http.request` chunks |
| **`ContextVar` propagation** | Older versions had subtle reset bugs across tasks | Predictable — executes in the same task |
| **When to use** | Simple prototypes, tiny header additions (when no streaming/body read) | **Production middleware** (logging, request ID, timing, metrics, auth gates, SSE APIs) |

#### Built-in & Standard Middleware
- **`CORSMiddleware`:** Handles Cross-Origin Resource Sharing preflight `OPTIONS` requests and attaches `Access-Control-Allow-*` headers. **Gotcha:** NEVER combine `allow_origins=["*"]` with `allow_credentials=True`! Browsers reject it (and Starlette reflects the `Origin` header dangerously in some configs) — always specify exact allowed origins in production!
- **`TrustedHostMiddleware`:** Blocks HTTP Host-header spoofing attacks.
- **`GZipMiddleware`:** Compresses large responses (note: skip compressing SSE streams or tiny JSON < 1 KB; often done at Nginx/CDN layer instead).

#### Exception Handling Layer in FastAPI
1. **`HTTPException(status_code=..., detail=..., headers=...)`:** Standard FastAPI/Starlette way to return HTTP errors from routes/dependencies.
2. **Custom Domain Exceptions + `@app.exception_handler(MyError)`:** Keeps your **service layer HTTP-agnostic**! Services raise `InsufficientFundsError` or `EntityNotFoundError` (pure Python), and FastAPI maps them to `402`/`404` JSON responses in one central place — making services reusable from Celery, CLI scripts, and tests!
3. **Overriding `RequestValidationError`:** Customize FastAPI's default `422` shape to match your company's standard error envelope (or log malformed requests).
4. **Catch-all `@app.exception_handler(Exception)`:** Logs the full traceback server-side with `request_id` and returns a **safe generic `500` JSON** to the client (never leak stack traces, SQL strings, or env vars!). Note: in Starlette, `ServerErrorMiddleware` wraps user middleware and runs the handler registered for `Exception` / `500`.

#### Common Mistakes
1. Using `allow_origins=["*"]` + `allow_credentials=True` in `CORSMiddleware`.
2. Calling `await request.body()` inside `BaseHTTPMiddleware` (exhausts stream / hangs downstream route).
3. Putting `@app.middleware("http")` in front of SSE/streaming endpoints and wondering why tokens arrive all at once instead of streaming!
4. Raising `HTTPException` deep inside repository/service layers (couples business logic to HTTP).
5. Returning `str(exc)` in a `500` handler (leaks internal DB hostnames, SQL queries, or file paths to attackers!).

---

### B. Practical Example

```python
# middleware_and_errors.py
import logging
import time
from contextvars import ContextVar
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logger = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Request-scoped correlation ID accessible anywhere (even deep inside services!)
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


# --- 1) Pure ASGI Middleware (production-recommended!) ---
class RequestContextMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Reuse incoming X-Request-Id if present, else generate one
        headers = dict(scope.get("headers", []))
        req_id = headers.get(b"x-request-id", b"").decode() or str(uuid4())
        token = request_id_ctx.set(req_id)

        # Make available via request.state.request_id too
        scope.setdefault("state", {})["request_id"] = req_id
        start = time.perf_counter()
        status_code = 500  # fallback if exception escapes

        async def send_wrapper(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                resp_headers = list(message.get("headers", []))
                elapsed_ms = (time.perf_counter() - start) * 1000
                resp_headers.append((b"x-request-id", req_id.encode()))
                resp_headers.append((b"x-process-time-ms", f"{elapsed_ms:.2f}".encode()))
                message = {**message, "headers": resp_headers}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info(
                "req_id=%s method=%s path=%s status=%s duration_ms=%.2f",
                req_id, scope["method"], scope["path"], status_code, elapsed_ms,
            )
            request_id_ctx.reset(token)


# --- 2) Domain Exception (HTTP-agnostic!) ---
class DomainError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400):
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class OrderNotFoundError(DomainError):
    def __init__(self, order_id: int):
        super().__init__("ORDER_NOT_FOUND", f"Order {order_id} was not found", status_code=404)


app = FastAPI()

# Remember onion order: add CORSMiddleware & RequestContextMiddleware LAST so they wrap everything!
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://app.example.com"],  # Explicit allow-list, NOT "*" with credentials!
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-Request-Id"],
)
app.add_middleware(RequestContextMiddleware)


# --- 3) Centralized Exception Handlers ---
def error_envelope(code: str, message: str, details=None) -> dict:
    return {
        "error": {"code": code, "message": message, "details": details},
        "request_id": request_id_ctx.get(),
    }


@app.exception_handler(DomainError)
async def domain_error_handler(request: Request, exc: DomainError):
    return JSONResponse(
        status_code=exc.status_code,
        content=error_envelope(exc.code, exc.message),
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # Clean, safe summary (don't echo huge raw input payloads!)
    clean_errors = [
        {"field": ".".join(str(p) for p in err["loc"]), "issue": err["msg"]}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=error_envelope("VALIDATION_ERROR", "Invalid request parameters", clean_errors),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error req_id=%s", request_id_ctx.get())
    return JSONResponse(
        status_code=500,
        content=error_envelope("INTERNAL_ERROR", "An unexpected error occurred"),
    )


class OrderIn(BaseModel):
    amount_cents: int


@app.get("/orders/{order_id}")
async def get_order(order_id: int):
    if order_id != 1:
        raise OrderNotFoundError(order_id)
    return {"id": 1, "amount_cents": 2500}


@app.post("/orders")
async def create_order(payload: OrderIn):
    if payload.amount_cents <= 0:
        raise HTTPException(status_code=400, detail="Amount must be positive")
    return {"created": True, "amount_cents": payload.amount_cents}
```

**Line-by-Line Explanation of Important Lines:**
- `if scope["type"] != "http":` — Lets WebSockets and lifespan pass straight through untouched.
- `send_wrapper(message)` — Intercepts `http.response.start` to inject `X-Request-Id` and `X-Process-Time-Ms` **without buffering the body**, so SSE and large file downloads stream cleanly!
- `request_id_ctx: ContextVar[str]` + `reset(token)` — Safe across concurrent async requests in the same worker thread (unlike a global variable!).
- `RequestContextMiddleware` added **last** — Ensures every response (even `404`, `422`, `500`, and CORS preflight) gets logged with its `X-Request-Id`.
- `validation_error_handler` — Strips verbose/sensitive raw `input` values from Pydantic errors and wraps them in a uniform `error_envelope`.

**Expected Response for `GET /orders/99`:**
```json
{
  "error": { "code": "ORDER_NOT_FOUND", "message": "Order 99 was not found", "details": null },
  "request_id": "e4c1c2f0-..."
}
```
Response headers include `X-Request-Id` and `X-Process-Time-Ms`.

---

### C. Interview Questions and Answers

1. **[Basic] What is middleware in FastAPI, and what are three common use cases?**  
   > "Middleware wraps the entire app and executes on every HTTP request and response before routing and after the handler returns. My top use cases are: (1) attaching and logging a correlation `X-Request-Id` plus request latency, (2) CORS configuration via `CORSMiddleware`, and (3) security headers or early rate-limiting/payload-size checks."

2. **[Intermediate] Why do many engineers avoid Starlette's `BaseHTTPMiddleware` in production?**  
   > "Two reasons: performance and subtle bugs. `BaseHTTPMiddleware` wraps every request in an extra AnyIO task group and memory stream, adding noticeable overhead at high RPS. More importantly, it can buffer or complicate **streaming/SSE responses** (crucial in LLM apps), mishandle reading `request.body()`, and only works for HTTP (not WebSockets or lifespan). Writing a small **pure ASGI middleware** avoids all of those issues."

3. **[Intermediate] Why define custom domain exceptions + `@app.exception_handler` instead of raising `HTTPException` everywhere?**  
   > "Raising `HTTPException` inside service or repository functions ties business logic to HTTP. If I later call that same service from a Celery worker, CLI job, or gRPC endpoint, `HTTPException` makes no sense. Raising pure Python domain errors like `OrderNotFoundError` and translating them at the FastAPI boundary gives me clean separation of concerns and one consistent JSON error format across the whole API."

4. **[Advanced/Scenario] Your frontend says CORS works on `200` responses, but *fails with a CORS error* whenever the API returns a `500`. Why?**  
   > "In Starlette, `ServerErrorMiddleware` sits **outside** `CORSMiddleware`! When an unhandled exception reaches `ServerErrorMiddleware`, it generates a `500` response *after* `CORSMiddleware` was already bypassed, so `Access-Control-Allow-Origin` is missing — and the browser hides the real `500` behind a misleading CORS error. Registering an `@app.exception_handler(Exception)` (or handling exceptions inside an inner error middleware) ensures the `500` JSON response flows back *through* `CORSMiddleware` and receives proper CORS headers."  
   *Deeper note:* That is a classic real-world production bug interviewers love!

---

### D. Cross-Questions and Answers

- **If the interviewer asks: "When should you use middleware vs a global `Depends()`?"**  
  > "Middleware for pure HTTP/transport concerns that apply uniformly to *every* path (CORS, request ID, timing, security headers, gzip). `Depends()` for route/router-scoped concerns needing FastAPI features — auth, DB sessions, OpenAPI documentation, validation, or returning values into endpoints."

- **If the interviewer asks: "How do you trace a single request ID across FastAPI logs *and* outbound `httpx` calls?"**  
  > "Store it in a `ContextVar` inside pure ASGI middleware, attach a logging filter that reads `request_id_ctx.get()` into every log line, and pass `headers={'X-Request-Id': request_id_ctx.get()}` in my outbound `httpx` event hook (or better yet, adopt OpenTelemetry trace/span IDs!)."

---

### E. Practical and Scenario-Based Questions

1. **Streaming LLM tokens suddenly wait 10 seconds and arrive all at once:**  
   *Answer:* Check for `BaseHTTPMiddleware` or `GZipMiddleware` buffering the response, or Nginx `proxy_buffering on;` (set header `X-Accel-Buffering: no` for SSE). Replace `BaseHTTPMiddleware` with pure ASGI middleware.

2. **CORS error only on `POST` with `Authorization` header (while `GET` works):**  
   *Answer:* `POST` with `Authorization` or `Content-Type: application/json` triggers a browser **preflight `OPTIONS`** request. Verify `allow_methods` includes `OPTIONS`/`POST` and `allow_headers` explicitly lists `Authorization` and `Content-Type` (don't forget `allow_origins` must match exact scheme + host + port!).

---

### Short Recap

- Prefer **pure ASGI middleware** over `BaseHTTPMiddleware` for production performance, streaming/SSE, and WebSockets.
- **Never** set `allow_origins=["*"]` with `allow_credentials=True`; add `CORSMiddleware` and request-ID middleware **last** (outermost).
- Raise **custom domain exceptions** in services and translate them via `@app.exception_handler`; override `RequestValidationError` for uniform `422` envelopes; never leak stack traces on `500`.
- Classic CORS gotcha: unhandled `500`s bypass `CORSMiddleware` unless caught inside an exception handler!

---

## 4.9 Background Tasks

### A. Concept and Definition

**Proper Definition:**
- **FastAPI `BackgroundTasks`:** A lightweight, **in-process** helper (built on Starlette) that schedules functions to execute *after* the HTTP response has been sent to the client — inside the **same worker process** and memory space as the FastAPI server.
- **Distributed Task Queue (Celery / Dramatiq / ARQ / Taskiq + Redis or RabbitMQ):** A separate **out-of-process** architecture where the API pushes serialized job messages onto a durable **message broker** (Redis/RabbitMQ/SQS), and independent **worker processes/containers** pull, execute, retry, and monitor those jobs asynchronously.

**Easy Explanation:**  
`BackgroundTasks` is like a waiter jotting down "wipe Table 4 after handing them the bill" on their own sticky note — fast and zero setup, **but** if the waiter passes out (process crashes or pod restarts), that sticky note vanishes forever! Celery/Redis is like clipping a ticket onto the kitchen's order rail — even if the waiter restarts, the cooks keep working through tickets, retry burnt dishes, and you can hire 10 extra cooks without hiring more waiters.

#### `BackgroundTasks` vs Celery / Redis / Message Queue (EXACT Comparison Table)

| Dimension | FastAPI `BackgroundTasks` | Celery / ARQ / RabbitMQ / Redis Queue |
| :--- | :--- | :--- |
| **Execution location** | **Same process** as FastAPI API worker | Separate **worker processes / containers** |
| **Message broker needed?** | No (in-memory Python list) | Yes (Redis, RabbitMQ, SQS, Kafka, Postgres queue) |
| **Durability (crash/deploy safety)** | **None** — pod restart / OOM / crash **loses all pending tasks!** | **High** (with persistent broker + `acks_late=True`) |
| **Retries & backoff** | **None** (must hand-roll fragile loops) | Built-in retries, exponential backoff, jitter |
| **Dead-letter queue (DLQ)** | **None** | Native (failed jobs routed for inspection/replay) |
| **Horizontal worker scaling** | Coupled to API pods — cannot scale independently | Scale API pods and GPU/CPU worker pods independently |
| **Task status tracking / polling** | None out of the box | Native result backend (Redis/DB) + `job_id` status endpoint |
| **Scheduled / periodic jobs** | None (use cron / Celery Beat) | Built-in (`Celery Beat`, `APScheduler`) |
| **CPU/GPU-heavy isolation** | **Dangerous!** Shares CPU, RAM, and GIL/threadpool with API traffic | Isolated — heavy jobs never slow down user HTTP requests |
| **Setup & ops complexity** | Zero (built into FastAPI) | Moderate/High (broker, workers, monitoring like Flower/Prometheus) |
| **Best examples** | Fire-and-forget audit log, tiny notification ping, cache warm, non-critical email | PDF OCR, video transcoding, LLM batch extraction, generating 10k embeddings, billing/invoices |

#### Real Risks of Misusing `BackgroundTasks`
1. **Task loss on crash / deploy / OOMKill:** Any in-memory queued task disappears silently when Uvicorn restarts or Kubernetes scales down.
2. **Resource starvation:** Sync background tasks run in AnyIO's shared **40-thread pool** — 40 slow background tasks freeze ALL plain `def` API routes! Async background tasks share the **event loop** — blocking inside one freezes the whole API!
3. **No retries or DLQ:** If SendGrid returns a transient `503`, the email is gone forever unless you write custom persistence.
4. **No visibility:** If a background task raises an exception, the client already received `200 OK` and you won't notice unless you wire logging/Sentry.
5. **Closed DB session bug (FastAPI 0.106+):** As covered in 4.4, `yield` dependencies tear down *before* `BackgroundTasks` run — never pass the request's `db` session!

#### Best Practice Rule of Thumb
- Ask yourself two questions:
  1. **"Is it okay if this task silently disappears during a deploy?"**
  2. **"Does it finish in < 1 second without heavy CPU/RAM?"**
- If **YES to both** → `BackgroundTasks` is totally fine.
- If **NO to either** → Use **Celery / ARQ / SQS + worker pool** (and for critical DB-to-queue consistency, use the **Transactional Outbox Pattern**!).

---

### B. Practical Example

```python
# background_vs_celery.py
# Shows BOTH: (1) lightweight BackgroundTasks, and (2) durable Celery job dispatch
from fastapi import BackgroundTasks, FastAPI, status
from pydantic import BaseModel

app = FastAPI()


# --- Pattern 1: FastAPI BackgroundTasks (fast, non-critical, opens OWN DB session!) ---
def send_welcome_email_stub(user_id: int, email: str) -> None:
    # Rule: Never pass the request's yielded DB session here (closed on FastAPI >= 0.106)!
    # If DB access is needed, open a fresh session with AsyncSessionLocal() / SessionLocal().
    print(f"[BackgroundTasks] sending welcome email to {email} (user_id={user_id})")


class SignupIn(BaseModel):
    email: str


@app.post("/signup", status_code=status.HTTP_201_CREATED)
async def signup(payload: SignupIn, background_tasks: BackgroundTasks):
    user_id = 101  # Saved & COMMITTED in DB before scheduling task!
    # Also note: sync functions go to AnyIO threadpool; async def runs on event loop
    background_tasks.add_task(send_welcome_email_stub, user_id, payload.email)
    return {"user_id": user_id, "message": "Account created"}


# --- Pattern 2: Celery Worker Queue (heavy, durable, retryable PDF OCR / Embedding job) ---
# tasks/celery_app.py (conceptual runnable setup when Redis is running)
"""
from celery import Celery

celery_app = Celery(
    "doc_pipeline",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/1",
)
celery_app.conf.update(
    task_acks_late=True,          # Ack AFTER task finishes so worker crash re-queues it
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1, # Don't hoard slow LLM/OCR tasks on one worker
)

@celery_app.task(
    bind=True,
    autoretry_for=(ConnectionError, TimeoutError),
    retry_backoff=True,           # Exponential backoff: 1s, 2s, 4s...
    retry_jitter=True,
    max_retries=5,
)
def ingest_pdf_and_embed(self, document_id: str, s3_key: str) -> dict:
    # 1. Download PDF from S3
    # 2. Run OCR / chunking (heavy CPU)
    # 3. Call embedding API (rate-limited, retryable)
    # 4. Upsert vectors into pgvector/Qdrant idempotently (keyed by doc_id + chunk_idx)
    return {"document_id": document_id, "chunks_indexed": 42, "status": "completed"}
"""


class IngestRequest(BaseModel):
    document_id: str
    s3_key: str


@app.post("/documents/ingest", status_code=status.HTTP_202_ACCEPTED)
async def enqueue_document_ingestion(req: IngestRequest):
    # Return 202 Accepted immediately with a job_id for polling/WebSocket updates!
    # In real app: task = ingest_pdf_and_embed.delay(req.document_id, req.s3_key)
    fake_job_id = f"job-{req.document_id}"
    return {
        "job_id": fake_job_id,
        "status": "queued",
        "status_url": f"/jobs/{fake_job_id}",
    }
```

**Line-by-Line Explanation of Important Lines:**
- `status_code=202` (`Accepted`) — Proper REST semantics for long-running async jobs: "We accepted your work; check `/jobs/{job_id}` for completion."
- `send_welcome_email_stub(user_id, payload.email)` — Passes primitive values, **not** an ORM object or DB session.
- `task_acks_late=True` + `worker_prefetch_multiplier=1` — Critical Celery production settings for long AI/OCR jobs so a crashed worker re-queues the job and one busy worker doesn't hoard 4 jobs while others sit idle.
- `autoretry_for=...`, `retry_backoff=True`, `retry_jitter=True` — Handles transient network/LLM `429`/`5xx` failures automatically without thundering herd.
- **Idempotency** (`doc_id + chunk_idx`) — With at-least-once delivery, a job *can* run twice; upsert cleanly so retries don't duplicate vectors!

---

### C. Interview Questions and Answers

1. **[Basic] How does FastAPI's `BackgroundTasks` work, and when is it a good choice?**  
   > "`BackgroundTasks` lets me queue a function to run *after* FastAPI sends the HTTP response, inside the same worker process. It's great for tiny, fast, non-critical jobs where occasional loss is acceptable — like writing a non-critical audit log, sending a quick webhook ping, or invalidating a warm cache — because it needs zero extra infrastructure."

2. **[Intermediate] Why shouldn't you use `BackgroundTasks` for PDF OCR, video processing, or batch LLM embeddings?**  
   > "Four reasons: (1) **durability** — if the pod crashes or redeploys mid-job, the task vanishes permanently; (2) **resource contention** — heavy CPU/RAM or slow I/O competes directly with live HTTP traffic and can starve the threadpool or OOM the API pod; (3) **reliability** — there are no retries, exponential backoff, or dead-letter queues; and (4) **scaling** — I can't scale GPU/OCR workers separately from lightweight API pods. For all of those, I push a job to Celery/ARQ backed by Redis or RabbitMQ and return `202 Accepted` with a `job_id`."

3. **[Advanced/Scenario] You save an `Order` in Postgres and then call `celery_task.delay(order.id)`. What happens if Postgres commits, and then Redis is briefly unreachable — and how do you guarantee zero lost jobs?**  
   > "That's the classic dual-write problem. To guarantee zero lost jobs, I use the **Transactional Outbox Pattern**: inside the *same* Postgres transaction that inserts the `Order`, I insert a row into an `outbox_events` table (`status='pending'`, payload `{order_id}`). Once committed, a lightweight relay/poller (or Debezium CDC) reads pending outbox rows, publishes them to Celery/Kafka/SQS, and marks them published. Consumers stay idempotent because delivery is at-least-once."

---

### D. Cross-Questions and Answers

- **If the interviewer asks: "Are there async-native alternatives to Celery for FastAPI?"**  
  > "Yes — **ARQ** (Redis + `asyncio`), **Taskiq**, and **Temporal** (for durable multi-step AI agent/RAG workflows!). Celery is battle-tested and great for Python sync/CPU workers; Temporal shines when a pipeline has 10 durable steps with long waits or human-in-the-loop approvals."

- **If the interviewer asks: "What happens if `background_tasks.add_task()` raises an unhandled exception?"**  
  > "The client already got `200 OK`. Starlette lets the exception propagate inside the ASGI server task, which logs a traceback (and disconnects/aborts cleanly) without retrying. Always wrap background tasks with structured logging, Sentry alerts, and explicit error handling."

- **If the interviewer asks: "Notice `celery_task.delay()` itself is synchronous network I/O! Inside an `async def` FastAPI route, is that safe?"**  
  > "Good catch! Calling Celery's `.delay()` talks to Redis/RabbitMQ synchronously (normally < 1–2 ms, but can stall for seconds during a broker blip). For strict async correctness, wrap `.delay()` in `run_in_threadpool` — or use an async broker client like `aiormq` / `arq` / `redis.asyncio`!"

---

### E. Practical and Scenario-Based Questions

1. **Duplicate emails or duplicate vector embeddings from Celery retries:**  
   *Answer:* Because `task_acks_late=True` gives **at-least-once** execution, make every task **idempotent**: track a `sent_notifications` unique key in DB before emailing, and use deterministic vector IDs (`sha256(doc_id + chunk_index)`) when upserting into Qdrant/pgvector.

2. **One slow 10-minute PDF blocks 500 fast 2-second emails in Celery:**  
   *Answer:* Use **separate queues** (`celery -Q emails` vs `celery -Q pdf_ocr`) with dedicated worker pools so heavy jobs never starve fast latency-sensitive queues.

---

### Short Recap

- **`BackgroundTasks`** = in-process, zero setup, runs **after response** (and after `yield` teardown on FastAPI 0.106+), **no retries, no DLQ, lost on crash**.
- **Celery / ARQ / Message Queue** = out-of-process workers, durable, retries/backoff/DLQ, independent scaling — required for **PDF OCR, LLM batch jobs, embeddings, payments, critical emails**.
- Return **`202 Accepted` + `job_id`** for async workflows; make tasks **idempotent** and use separate queues for fast vs heavy work.
- Remember the **Transactional Outbox Pattern** to avoid Postgres-vs-broker dual-write loss.

---
## 4.10 Lifespan Events

### A. Concept and Definition

**Proper Definition:**  
**Lifespan events** in FastAPI are ASGI-native startup and shutdown hooks defined via an **`@asynccontextmanager async def lifespan(app: FastAPI)`** function passed to `FastAPI(lifespan=lifespan)`. Code **before `yield`** runs once per worker process *before* the server accepts HTTP/WebSocket traffic; code **after `yield`** runs once when the server shuts down gracefully.

**Easy Explanation:**  
Think of opening and closing a café. You don't buy a new espresso machine every time a customer walks in (that's creating a DB engine, `httpx.AsyncClient`, or loading a 500 MB embedding model *inside an endpoint*!). Instead, you unlock the shop, turn on the espresso machine once (**before `yield`**), serve thousands of customers reusing that warm machine (**via `app.state` + `Depends`**), and cleanly turn it off and lock up at closing time (**after `yield`**).

#### Why `lifespan` Replaced `@app.on_event("startup" / "shutdown")`
1. **Single cohesive scope:** Related setup and teardown live right next to each other in one `async with` / `try ... finally` block — no hunting across two separate functions or module globals.
2. **Typed shared resources:** You can hold local references cleanly (e.g., `engine`, `redis`, `http_client`, `embedder`) and attach them to **`app.state`**, making teardown safe even if an earlier startup step raises an error.
3. **Deprecation:** `@app.on_event("startup")` and `@app.on_event("shutdown")` are **deprecated** in FastAPI (and note: if you pass `lifespan=` to `FastAPI(...)`, `@app.on_event` handlers will **not** run at all!).
4. **Testing support:** `with TestClient(app) as client:` triggers lifespan startup on enter and shutdown on exit! (Without `with`, lifespan doesn't run in `TestClient(app)`!)

#### What Belongs in `lifespan` (and What Does NOT!)

| Initialize ONCE in `lifespan` | Do NOT Put in `lifespan` |
| :--- | :--- |
| SQLAlchemy `AsyncEngine` (disposed on shutdown) | A single `AsyncSession` (sessions are **per request**, NOT global!) |
| `redis.asyncio.Redis` client / connection pool | Running Alembic DB migrations in multi-pod prod (race condition!) |
| Shared `httpx.AsyncClient` (reuses TCP/TLS keep-alive!) | Per-user mutable state or request caches |
| ML / embedding / reranker model (loaded once per worker) | Blocking infinitely without timeout (blocks readiness probe!) |
| Warm-up inference call (avoids cold-start spike on first user) | One-off heavy batch scripts |

#### Common Mistakes
1. **Creating `httpx.AsyncClient()` or `create_async_engine()` inside an endpoint** → leaks sockets, destroys connection pooling, adds 100+ ms TLS handshake latency on every call!
2. **Forgetting `try ... finally` around `yield`**, or forgetting `await client.aclose()` / `await engine.dispose()` on shutdown → dropped connections, unclosed sockets, dangling GPU memory.
3. **Not using `with TestClient(app) as client:` in pytest** → tests crash with `AttributeError: 'State' object has no attribute 'http_client'` because lifespan never ran!
4. **Loading a huge ML model inside `lifespan` with `--workers 4`** → loads **4 copies** of the model into RAM/VRAM! (Either reduce workers or move the model to a dedicated inference server like Triton/vLLM.)
5. **Passing `lifespan` AND keeping legacy `@app.on_event` decorators** → FastAPI silently ignores `@app.on_event` handlers once `lifespan=` is provided!

---

### B. Practical Example

```python
# lifespan_demo.py
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Request


class DummyEmbeddingModel:
    """Represents a heavy embedding/ML model loaded once at startup."""
    def __init__(self, model_name: str):
        self.model_name = model_name
        print(f"[startup] loading model {model_name} into memory...")

    def encode(self, text: str) -> list[float]:
        # Tiny deterministic stand-in vector
        return [float(len(text)), 0.42, 0.99]

    def unload(self) -> None:
        print(f"[shutdown] unloading model {self.model_name}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- STARTUP (runs BEFORE accepting any traffic) ---
    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=3.0, read=15.0, write=5.0, pool=5.0),
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
    )
    embedder = DummyEmbeddingModel("bge-small-en-v1.5")

    # Store shared clients/models on app.state (avoid messy module globals!)
    app.state.http_client = http_client
    app.state.embedder = embedder
    print("[startup] resources ready -> accepting traffic")

    try:
        yield  # App runs and serves requests while paused here
    finally:
        # --- SHUTDOWN (runs after in-flight requests finish) ---
        await http_client.aclose()
        embedder.unload()
        print("[shutdown] graceful cleanup complete")


app = FastAPI(title="Lifespan Demo", lifespan=lifespan)


# Inject app.state resources via Depends -> super easy to override in pytest!
def get_http_client(request: Request) -> httpx.AsyncClient:
    return request.app.state.http_client


def get_embedder(request: Request) -> DummyEmbeddingModel:
    return request.app.state.embedder


@app.get("/health/ready")
async def readiness(request: Request):
    ready = hasattr(request.app.state, "embedder") and hasattr(request.app.state, "http_client")
    return {"ready": ready}


@app.post("/embed")
async def embed_text(
    text: str,
    embedder: Annotated[DummyEmbeddingModel, Depends(get_embedder)],
):
    return {"model": embedder.model_name, "vector": embedder.encode(text)}
```

**Line-by-Line Explanation of Important Lines:**
- `@asynccontextmanager async def lifespan(app: FastAPI):` — Matches ASGI `lifespan.startup` (before `yield`) and `lifespan.shutdown` (after `yield`).
- `app.state.http_client = http_client` — Reuses one connection pool across thousands of requests (eliminates repeated TCP/TLS handshakes).
- `try: yield finally:` — Guarantees `aclose()` and cleanup run cleanly during graceful shutdown.
- `get_http_client` / `get_embedder` via `Depends` — Reading `app.state` inside a dependency instead of directly inside routes keeps endpoints testable via `app.dependency_overrides`.

**Testing note (important!):**
```python
from fastapi.testclient import TestClient

def test_embed():
    with TestClient(app) as client:  # `with` block triggers lifespan startup & shutdown!
        r = client.post("/embed", params={"text": "hello"})
        assert r.status_code == 200
        assert r.json()["vector"][0] == 5.0
```

---

### C. Interview Questions and Answers

1. **[Basic] What is the `lifespan` context manager in FastAPI and why did it replace `@app.on_event`?**  
   > "`lifespan` is an `@asynccontextmanager async def` function passed to `FastAPI(lifespan=...)`. Everything before `yield` runs once at worker startup before accepting requests — ideal for initializing DB pools, Redis, `httpx.AsyncClient`, or ML models — and everything after `yield` runs at shutdown to close them gracefully. It replaced the deprecated `@app.on_event('startup'/'shutdown')` hooks because setup and teardown live cleanly in one scope with proper `try/finally` safety and shared state via `app.state`."

2. **[Intermediate] Why should you share `httpx.AsyncClient` and ML models on `app.state` instead of creating them inside endpoints?**  
   > "Creating `httpx.AsyncClient` per request throws away TCP/TLS keep-alive pooling and can exhaust ephemeral ports under load. Loading an ML or embedding model per request would turn a 20 ms request into a 5-second request and spike RAM. Initializing them once in `lifespan` amortizes startup cost across the whole worker lifetime, and reading them from `app.state` through `Depends()` keeps them easy to mock in tests."

3. **[Advanced/Scenario] Your Kubernetes pod takes 45 seconds to load an ML model in `lifespan`. How do you handle health checks and deploys without pods getting killed in a crash loop?**  
   > "Until `lifespan` hits `yield`, Uvicorn does **not** accept HTTP traffic — so a tight `livenessProbe` will kill the pod mid-startup! I configure a **`startupProbe`** with a generous timeout (e.g., `failureThreshold: 30, periodSeconds: 3` → 90s budget), keep `livenessProbe` lightweight (doesn't touch external DBs), and have `readinessProbe` (`/health/ready`) return `200` only when the model is loaded and warm. Better yet, at higher scale I decouple the model into its own inference service (vLLM/Triton/ONNX) so API pods start in under 2 seconds."

---

### D. Cross-Questions and Answers

- **If the interviewer asks: "What happens if an exception is raised *before* `yield` inside `lifespan`?"**  
  > "Uvicorn receives `lifespan.startup.failed`, logs the traceback, and refuses to start — which is actually *good* (fail-fast) so a broken pod missing its DB connection or model never serves bad traffic. Note that code *after* `yield` won't run unless you handle partial startup cleanup in an `except` block before `yield`."

- **If the interviewer asks: "If you have 4 Gunicorn workers, how many times does `lifespan` run?"**  
  > "Four times — once inside **each** worker process! That's why each worker gets its own non-fork-shared DB pool, Redis client, and `httpx.AsyncClient` (never share an open socket/async engine across `fork()`!), and why you must multiply loaded ML model RAM by the worker count."

- **If the interviewer asks: "Why didn't my `lifespan` run when I used `TestClient(app)` in pytest?"**  
  > "You have to use `TestClient(app)` as a **context manager**: `with TestClient(app) as client:`. Calling `client = TestClient(app)` directly skips ASGI lifespan events."

---

### E. Practical and Scenario-Based Questions

1. **Combining FastAPI with a sub-application or multiple cleanup tasks safely:**  
   *Answer:* Use `contextlib.AsyncExitStack` inside `lifespan` when managing many dynamic resources (multiple DB engines, Kafka producer, Redis, OpenTelemetry exporter) so even if the 4th resource fails during startup, resources 1–3 still cleanly close in reverse order!

2. **Model hot-reloading without dropping requests:**  
   *Answer:* Load the new model version into a background object (or fetch from S3/registry), run a tiny warm-up check, then atomically swap the pointer (`app.state.embedder = new_model`) instead of mutating weights in place. Keep in mind RAM spikes briefly to `2×` model size during the swap.

---

### Short Recap

- Use **`@asynccontextmanager async def lifespan(app)`** instead of deprecated `@app.on_event("startup"/"shutdown")`.
- Initialize **once per worker**: DB `AsyncEngine`, Redis pool, `httpx.AsyncClient`, ML/embedding models — store on **`app.state`** and inject via **`Depends`**.
- **Never** store an `AsyncSession` or per-user state in `lifespan`; always wrap `yield` in `try/finally` and test with **`with TestClient(app) as client:`**.
- Remember: `lifespan` runs **once per worker process**!

---

## 4.11 FastAPI vs Django vs Flask

### A. Concept and Definition

**Proper Definition:**  
**FastAPI**, **Django**, and **Flask** are the three dominant Python web frameworks:
- **FastAPI:** Modern, async-first ASGI API framework built on Starlette + Pydantic, designed for typed, high-performance APIs with automatic OpenAPI/Swagger documentation.
- **Django:** Full-stack, "batteries-included" framework (primarily WSGI, with growing ASGI/async support) offering its own ORM, migrations, admin panel, auth, forms, templates, and security defaults out of the box.
- **Flask:** Minimal WSGI microframework built on Werkzeug + Jinja2, giving you bare routing/request plumbing and letting you pick every extension yourself.

**Easy Explanation:**  
- **Django** is a **fully furnished house**: kitchen, plumbing, security alarm, and admin office already installed — fast to move in for content-heavy web apps and SaaS back-offices, a bit opinionated if you want to swap furniture.
- **Flask** is an **empty lot with a toolbox**: ultra-simple to start a tiny app, total freedom, but in large projects you end up assembling and maintaining 10 third-party plugins yourself.
- **FastAPI** is a **precision sports car built for modern APIs & AI services**: built-in async/WebSockets/SSE, instant Pydantic validation, automatic interactive Swagger docs, great typing, and clean DI — though you still choose your own ORM (SQLAlchemy/SQLModel), migrations (Alembic), and admin UI.

#### Comprehensive Comparison Table

| Dimension | FastAPI | Django (+ DRF / Ninja) | Flask |
| :--- | :--- | :--- | :--- |
| **Core architecture** | ASGI (Starlette + Pydantic v2) | WSGI primary (+ ASGI/async support in 4.x/5.x) | WSGI (Werkzeug + Jinja2) |
| **Batteries included** | API-focused (validation, DI, OpenAPI, security utils); bring your own ORM/admin | **Everything built in** (ORM, migrations, auth, admin, forms, templates, CSRF, sessions) | **Minimal** (routing, templates, cookies); rely on extensions (`Flask-SQLAlchemy`, etc.) |
| **Async support** | **Native, first-class** (`async def`, WebSockets, SSE) | Partial/growing (async views & some async ORM; ecosystem/admin still largely sync) | Limited (`async def` routes run via sync adapter / worker; use Quart for true ASGI) |
| **Built-in ORM & migrations** | None (pair with **SQLAlchemy 2.0 + Alembic** or SQLModel) | **Built-in Django ORM + `makemigrations`/`migrate`** (huge productivity boost!) | None (typically SQLAlchemy + Flask-Migrate) |
| **Validation & API docs** | **Native Pydantic v2 + auto OpenAPI/Swagger/ReDoc** | Via **DRF** serializers or **Django Ninja** (uses Pydantic!) + `drf-spectacular` | Manual / extensions (`marshmallow`, `pydantic`, `flask-smorest`, `flasgger`) |
| **Built-in Admin Panel** | None (use SQLAdmin / custom React admin) | **Best-in-class built-in Admin Panel** | None (use Flask-Admin) |
| **Learning curve** | Low–Moderate (if comfortable with typing & `async`) | Moderate–High (conventions, ORM, middleware, DRF) | **Very low** (simplest "hello world") |
| **Performance (I/O-bound)** | **Very high** (ASGI + `uvloop` + Rust `pydantic-core`) | Moderate (synchronous overhead; faster with careful optimization/ASGI) | Moderate (WSGI; depends on Gunicorn workers/threads) |
| **Server-rendered HTML / Templates** | Possible (Jinja2), not its main strength | **Strong** (templates, forms, CSRF, HTMX pairs great) | Good (Jinja2 built in) |
| **Ecosystem maturity** | Modern, massive in APIs & **AI/ML/LLM** | 18+ years, rock-solid enterprise plugins | 14+ years, massive legacy footprint |
| **Best use cases** | Microservices, REST/JSON APIs, **LLM/RAG/AI gateways**, SSE streaming, WebSockets, high-concurrency I/O | Full-stack SaaS, CMS, e-commerce, internal back-offices, fintech monoliths needing rapid admin + auth | Small prototypes, simple internal services, legacy maintenance, ultra-custom lightweight web apps |

#### How to Choose in an Interview (Decision Framework + AI/RAG Microservices!)
- **Pick FastAPI when:** Building high-concurrency REST/JSON APIs, microservices, **AI/LLM/RAG gateways** (streaming tokens over SSE/WebSockets, calling vector DBs + OpenAI + rerankers concurrently with `asyncio`, enforcing structured Pydantic schemas on LLM outputs), or teams that want auto-generated OpenAPI contracts for frontend/mobile teams.
- **Pick Django when:** Building a **database-centric monolith**, CMS, marketplace, B2B SaaS, or internal tool where **built-in Admin Panel + Auth + ORM + Migrations + CSRF/security defaults** saves months of engineering time. *(Bonus point: mention **Django Ninja** if a team loves Django's ORM/Admin but wants FastAPI-style typing and Pydantic docs!)*
- **Pick Flask when:** Maintaining an existing Flask codebase, writing a tiny 2-endpoint wrapper/webhook with strictly sync libraries, or teaching/prototyping fast without async complexity.
- **Hybrid Real-World Pattern (sounds super senior!):** Many AI SaaS companies run **Django** for the core user/billing/admin monolith AND **FastAPI** as a dedicated **AI/RAG microservice** that handles token streaming, async fan-out across vector stores + LLM APIs, and Pydantic-validated agent tool calls!

#### Common Mistakes in Interviews
1. Saying *"FastAPI is always better because it's faster"* (ignores developer velocity, built-in Admin, ORM maturity, and team skills — for many CRUD apps, DB latency dominates framework overhead anyway!).
2. Forgetting that **FastAPI lacks a built-in ORM, migrations, and admin panel** (so you spend initial setup time wiring SQLAlchemy + Alembic + auth).
3. Claiming Django has zero async support (Django 4.x/5.x supports ASGI, async views, and async ORM methods like `aget()` / `acreate()` — though its ecosystem is still largely sync).

---

### B. Practical Example — Side-by-Side Comparison (Validated POST Endpoint)

**FastAPI (typed validation, status code, OpenAPI docs, async — all built in):**
```python
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()

class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

@app.post("/chat")
async def chat(req: ChatRequest):
    return {"reply": f"Echo: {req.prompt}", "temp": req.temperature}
```

**Flask (needs manual parsing/checks or extra extensions like `pydantic`/`flask-smorest`):**
```python
from flask import Flask, jsonify, request

app = Flask(__name__)

@app.post("/chat")
def chat():
    data = request.get_json(silent=True) or {}
    prompt = data.get("prompt", "")
    temp = data.get("temperature", 0.2)
    if not isinstance(prompt, str) or not (1 <= len(prompt) <= 4000):
        return jsonify({"error": "invalid prompt"}), 400
    if not isinstance(temp, (int, float)) or not (0.0 <= temp <= 2.0):
        return jsonify({"error": "invalid temperature"}), 400
    return jsonify({"reply": f"Echo: {prompt}", "temp": temp})
```

**Django (standard view needs URL wiring + manual parsing; usually paired with DRF or Django Ninja):**
```python
# views.py (without DRF/Ninja — real projects add serializers + urls.py + CSRF/auth config)
import json
from django.http import JsonResponse
from django.views.decorators.http import require_POST

@require_POST
def chat(request):
    data = json.loads(request.body)
    prompt = data.get("prompt", "")
    if not (1 <= len(prompt) <= 4000):
        return JsonResponse({"error": "invalid prompt"}, status=400)
    return JsonResponse({"reply": f"Echo: {prompt}", "temp": data.get("temperature", 0.2)})
```

---

### C. Interview Questions and Answers

1. **[Basic] Compare FastAPI, Django, and Flask — when would you choose each?**  
   > "FastAPI is an async-first ASGI framework ideal for APIs, microservices, and AI/LLM backends because it gives me native `async`/WebSockets/SSE, Pydantic v2 validation, dependency injection, and automatic OpenAPI docs. Django is batteries-included with a built-in ORM, migrations, auth, and a fantastic Admin panel — I pick Django when building a full-stack SaaS or content-heavy monolith where moving fast with admin tools matters most. Flask is a minimal WSGI microframework that I'd choose mostly for tiny synchronous services or maintaining an existing Flask codebase."

2. **[Intermediate] Why has FastAPI become the default framework for AI / LLM / RAG microservices?**  
   > "Four practical reasons: (1) **SSE/WebSocket streaming** via ASGI lets one worker stream LLM tokens to hundreds of users simultaneously without tying up threads; (2) **`asyncio` concurrency** shines when a RAG pipeline fans out to a vector DB, BM25 search, Redis cache, and LLM API at the same time; (3) **Pydantic v2** is already the standard for LLM structured outputs, tool-calling schemas, and request/response guardrails; and (4) **auto-generated OpenAPI docs** make integration with React/Next.js frontends and agent clients effortless."

3. **[Advanced/Scenario] You're hired to build a brand-new B2B SaaS with user accounts, teams, billing, a customer-support admin portal, *and* a real-time AI document Q&A feature. Which framework(s) do you pick?**  
   > "I wouldn't force one tool to do everything poorly. For an MVP with a small team, I'd either start with **Django + Django Ninja** (or DRF) so I get Admin, Auth, ORM, and migrations on day one, and put the streaming AI Q&A endpoint in a small **FastAPI** microservice — OR, if the team is strongest in FastAPI and the UI is a separate Next.js app, build FastAPI + SQLAlchemy 2.0 + Alembic + Clerk/Auth0 and add an internal admin tool (SQLAdmin/Retool). That balances day-one shipping speed with streaming AI performance."

---

### D. Cross-Questions and Answers

- **If the interviewer asks: "Isn't FastAPI just 'better Flask'?"**  
  > "For new JSON APIs, mostly yes — FastAPI keeps Flask's light feel while adding ASGI, typing, Pydantic validation, DI, and OpenAPI docs out of the box. The only cases Flask still wins are very simple sync-only internal apps, deep existing Flask extension ecosystems, or teams that want zero `async` complexity."

- **If the interviewer asks: "In real apps, is framework speed (FastAPI vs Django) usually your bottleneck?"**  
  > "Usually no! For normal CRUD apps, the database query or external API call takes 50 ms while the framework takes 1–5 ms. FastAPI's real win isn't shaving 2 ms off CPU routing — it's **non-blocking I/O concurrency** (when waiting on slow LLMs/APIs), **streaming**, and **developer productivity** from strict typing + automatic validation + OpenAPI."

---

### E. Practical and Scenario-Based Questions

1. **Migrating a slow Flask ML API to FastAPI:**  
   *Scenario:* A legacy Flask app calls 3 external AI APIs sequentially (1.5s each = 4.5s total) and times out under load.  
   *Answer:* Don't do a big-bang rewrite — peel off the hottest high-concurrency route into a FastAPI service behind your reverse proxy/API gateway, replace `requests` with a lifespan-managed `httpx.AsyncClient`, run the 3 independent calls concurrently with `asyncio.TaskGroup()` (4.5s → ~1.5s!), and validate inputs/outputs with Pydantic v2.

2. **Choosing SQLModel vs SQLAlchemy 2.0 + Pydantic with FastAPI:**  
   *Answer:* SQLModel (by FastAPI's creator) reduces boilerplate for small/medium apps by combining Pydantic + SQLAlchemy, but for complex production apps (custom joins, advanced migrations, strict separation of DB vs API schemas, fine-grained SQLAlchemy 2.0 features), I still prefer explicit **SQLAlchemy 2.0 + separate Pydantic v2 schemas**.

---

### Short Recap

- **FastAPI** = ASGI, async-first, Pydantic v2 + auto Swagger/OpenAPI, best for **APIs, microservices, streaming LLM/RAG gateways**.
- **Django** = batteries-included (ORM, migrations, auth, **Admin panel**), best for **SaaS monoliths & back-offices**.
- **Flask** = minimal WSGI microframework, best for **tiny sync services or legacy maintenance**.
- Real-world senior pattern: **Django monolith** (core business/admin) + **FastAPI AI/RAG microservice** (async fan-out + SSE streaming).

---

## Complete Capstone Mini App

This self-contained runnable example ties together **every major concept from Phase 4**:
- **`lifespan`** (engine creation/disposal + schema bootstrap for demo + shared `httpx.AsyncClient`)
- **Pydantic v2** (separate `Create` / `Public` / `Token` schemas, `extra="forbid"`, `from_attributes=True`, `@field_validator`)
- **SQLAlchemy 2.0 async** (`DeclarativeBase`, `Mapped`, `mapped_column`, `async_sessionmaker(expire_on_commit=False)`, `selectinload`)
- **JWT + `pwdlib` (Argon2id)** (`OAuth2PasswordBearer`, `run_in_threadpool` password hashing/verify, `sub`/`iat`/`exp`/`jti`/`type`)
- **`Depends()`** (`get_db` with `yield` rollback, `get_current_user`, per-request session caching)
- **Pure ASGI middleware** (correlation `X-Request-Id` + latency header)
- **`BackgroundTasks`** (receives primitive `note_id` only, NOT the closed request `db` session!)

```python
# capstone_notes_api.py
# Install: pip install fastapi uvicorn "sqlalchemy[asyncio]" aiosqlite "pwdlib[argon2]" PyJWT python-multipart httpx "pydantic[email]"
# Run:     uvicorn capstone_notes_api:app --reload
# Docs:    http://127.0.0.1:8000/docs
import secrets
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Annotated
from uuid import uuid4

import httpx
import jwt
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator
from pwdlib import PasswordHash
from sqlalchemy import ForeignKey, String, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, selectinload

# --- Config ---
# Use "postgresql+asyncpg://..." in production; SQLite keeps this demo zero-setup!
DATABASE_URL = "sqlite+aiosqlite:///./capstone_demo.db"
SECRET_KEY = secrets.token_urlsafe(32)  # Read from environment in prod!
ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = 15

password_hash = PasswordHash.recommended()  # Argon2id
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


# --- SQLAlchemy 2.0 ORM Models ---
class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    notes: Mapped[list["Note"]] = relationship(
        back_populates="owner", cascade="all, delete-orphan"
    )


class Note(Base):
    __tablename__ = "notes"

    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(120))
    body: Mapped[str] = mapped_column(String(2000))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    owner: Mapped[User] = relationship(back_populates="notes")


# --- Pydantic v2 Schemas ---
class UserCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    email: EmailStr
    password: str = Field(min_length=8, max_length=128)

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, v: object) -> object:
        return v.strip().lower() if isinstance(v, str) else v


class NoteCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=120)
    body: str = Field(min_length=1, max_length=2000)


class NotePublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    body: str
    created_at: datetime


class UserPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: EmailStr
    created_at: datetime
    notes: list[NotePublic] = []
    # hashed_password intentionally excluded!


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


# --- Lifespan (Engine + HTTP Client created ONCE per worker) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = create_async_engine(DATABASE_URL, pool_pre_ping=True)
    session_factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False
    )
    http_client = httpx.AsyncClient(timeout=10.0)

    # Demo convenience only! Use Alembic migrations in production!
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.http_client = http_client
    try:
        yield
    finally:
        await http_client.aclose()
        await engine.dispose()


# --- Pure ASGI Request-ID + Timing Middleware ---
class RequestMetaMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        req_id = str(uuid4())
        start = time.perf_counter()

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                elapsed_ms = (time.perf_counter() - start) * 1000
                headers.append((b"x-request-id", req_id.encode()))
                headers.append((b"x-process-time-ms", f"{elapsed_ms:.2f}".encode()))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_wrapper)


app = FastAPI(title="Capstone Notes API", lifespan=lifespan)
app.add_middleware(RequestMetaMiddleware)


# --- Dependencies ---
async def get_db(request: Request) -> AsyncGenerator[AsyncSession, None]:
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with session_factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


DB = Annotated[AsyncSession, Depends(get_db)]


def create_access_token(user_id: int) -> str:
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "type": "access",
        "jti": str(uuid4()),
        "iat": now,
        "exp": now + timedelta(minutes=ACCESS_TOKEN_MINUTES),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


async def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    db: DB,  # Cached per request with endpoint's DB dependency!
) -> User:
    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
            options={"require": ["sub", "type", "exp", "iat", "jti"]},
        )
        if payload["type"] != "access":
            raise jwt.InvalidTokenError("Not an access token")
        user_id = int(payload["sub"])
    except (jwt.InvalidTokenError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


# --- Background Task (opens its OWN session if DB work is needed!) ---
async def log_note_created(session_factory: async_sessionmaker[AsyncSession], note_id: int):
    # Safe on FastAPI >= 0.106 because it does NOT reuse the closed request DB session!
    async with session_factory() as session:
        note = await session.get(Note, note_id)
        if note:
            print(f"[BackgroundTask] indexed audit log for note_id={note.id} title={note.title!r}")


# --- Endpoints ---
@app.post("/auth/register", response_model=UserPublic, status_code=201)
async def register(payload: UserCreate, db: DB):
    hashed = await run_in_threadpool(password_hash.hash, payload.password)
    user = User(email=payload.email, hashed_password=hashed)
    db.add(user)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(status_code=409, detail="Email already registered")

    # Eagerly load empty notes collection so Pydantic never triggers lazy load!
    stmt = select(User).options(selectinload(User.notes)).where(User.id == user.id)
    return (await db.execute(stmt)).scalar_one()


@app.post("/auth/login", response_model=TokenOut)
async def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DB):
    stmt = select(User).where(User.email == form.username.strip().lower())
    user = (await db.execute(stmt)).scalar_one_or_none()
    valid = user is not None and await run_in_threadpool(
        password_hash.verify, form.password, user.hashed_password
    )
    if not valid:
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    return TokenOut(access_token=create_access_token(user.id))


@app.get("/users/me", response_model=UserPublic)
async def get_me(current_user: CurrentUser, db: DB):
    stmt = (
        select(User)
        .options(selectinload(User.notes))
        .where(User.id == current_user.id)
    )
    return (await db.execute(stmt)).scalar_one()


@app.post("/notes", response_model=NotePublic, status_code=201)
async def create_note(
    payload: NoteCreate,
    request: Request,
    background_tasks: BackgroundTasks,
    current_user: CurrentUser,
    db: DB,
):
    note = Note(owner_id=current_user.id, title=payload.title, body=payload.body)
    db.add(note)
    await db.commit()
    # Pass note.id + session_factory (NOT `db`!) into BackgroundTasks
    background_tasks.add_task(log_note_created, request.app.state.session_factory, note.id)
    return note
```

---

## Phase 4 Quick Reference Summary

### Full Request/Response Lifecycle Diagram (Mermaid)

```mermaid
flowchart TD
    A["Client HTTP Request"] --> B["Uvicorn ASGI Server (scope, receive, send)"]
    B --> C["Middleware IN (Outermost -> Innermost)"]
    C --> D["Starlette Router (404 / 405 if unmatched)"]
    D --> E["Depends() Graph Setup (use_cache=True, yield before-code)"]
    E --> F["Param & Body Parsing + Pydantic v2 Validation (422 if invalid)"]
    F --> G{"Endpoint Type"}
    G -- "async def" --> H["Runs Directly on asyncio Event Loop"]
    G -- "plain def" --> I["Runs in AnyIO Threadpool (default 40 threads)"]
    H --> J["Response Serialization (response_model; 500 if output invalid)"]
    I --> J
    J --> K["Middleware OUT (Innermost -> Outermost)"]
    K --> L["HTTP Response Sent to Client"]
    L --> M["yield Dependency Teardown (FastAPI >= 0.106.0)"]
    M --> N["BackgroundTasks Execution (open fresh DB session!)"]
```

### Compact ASCII Flow (Fast Revision)

```text
Client -> Uvicorn (ASGI) -> Middleware (IN: last-added runs first)
       -> Router -> Depends() setup (yield before) -> Pydantic v2 validate (422)
       -> Endpoint (async def = event loop | def = AnyIO 40-thread pool)
       -> response_model filter/serialize (500 on error)
       -> Middleware (OUT: reverse order) -> Send HTTP Response
       -> yield teardown (FastAPI >= 0.106) -> BackgroundTasks
```

### Top 10 FastAPI Production Gotchas Checklist

1. **Blocking inside `async def`** (`time.sleep`, `requests.get`, sync DB, CPU loops) freezes the **entire worker**, including `/health`.
2. **Worker multiplier math:** `workers × pool_size` DB connections and `workers × ML_model_RAM` memory.
3. **Middleware onion order:** The *last* middleware registered runs *first* on request and *last* on response.
4. **Pure ASGI middleware > `BaseHTTPMiddleware`:** Avoid buffering SSE streams and body-consumption hangs.
5. **FastAPI 0.106+ `yield` vs `BackgroundTasks`:** `yield` teardown runs **before** `BackgroundTasks` — pass IDs, never a yielded DB session!
6. **Pydantic `PATCH` updates:** Use `model_dump(exclude_unset=True)`, NOT `exclude_none=True`, and always set `extra="forbid"` on write schemas.
7. **Async SQLAlchemy `MissingGreenlet`:** Always set `expire_on_commit=False` and eager-load relationships with `selectinload` / `joinedload`.
8. **JWT security:** Signed ≠ encrypted; whitelist `algorithms=[...]`; check `type == "access"`; use `pwdlib` (Argon2id) inside `run_in_threadpool`; catch unhandled `500`s inside `CORSMiddleware`.
9. **Static routes before dynamic routes:** Put `/users/me` *before* `/users/{user_id}` or get `422`.
10. **Lifespan testing:** Always use `with TestClient(app) as client:` so startup/shutdown hooks actually run; keep `lifespan` for pools/clients/models, **not** Alembic or per-request sessions.

---

## Phase 4 Mixed Interview Test (10 Questions)

Try answering each question out loud before reading the model answer!

1. **[Basic — ASGI]** What are the three arguments of an ASGI 3.0 callable, and what three `scope["type"]` values does FastAPI/Starlette handle?  
   *Model Answer:* `async def app(scope, receive, send)`. The three types are `"http"`, `"websocket"`, and `"lifespan"`.

2. **[Basic — Routing]** Why does `GET /users/me` return `422` when `@app.get("/users/{user_id:int}")` (or `user_id: int`) is defined above it?  
   *Model Answer:* Starlette matches routes top-to-bottom in registration order. `/users/{user_id}` matches first with `user_id="me"`, which fails `int` validation with `422`. Fix by registering `/users/me` *before* `/users/{user_id}`.

3. **[Intermediate — DI]** Suppose both `get_current_user` and the endpoint declare `Depends(get_db)`. How many times does `get_db` execute per request, and how can you override that behavior?  
   *Model Answer:* Once, because `Depends()` defaults to `use_cache=True` and caches results per request (keyed by callable + security scopes). To force re-execution each time, pass `use_cache=False`.

4. **[Intermediate — Pydantic v2]** Look at this snippet — find the two bugs:
   ```python
   class ProfilePatch(BaseModel):
       bio: str | None = None
       role: str | None = None

   @app.patch("/me")
   async def update_me(payload: ProfilePatch, user: CurrentUser, db: DB):
       for k, v in payload.model_dump(exclude_none=True).items():
           setattr(user, k, v)
   ```
   *Model Answer:* (1) **Mass-assignment bug:** exposing `role` without `extra="forbid"` lets users promote themselves to `"admin"`. Remove `role` and add `model_config = ConfigDict(extra="forbid")`. (2) **`exclude_none=True` bug:** prevents clients from clearing `bio` with `{"bio": null}` (use `exclude_unset=True`). (Bonus: also missing `await db.commit()` and response schema!)

5. **[Intermediate — Async]** An `async def` endpoint calls `requests.get("https://partner.example/slow")` (takes 4s). How does that affect a completely unrelated `async def /health` endpoint on the same Uvicorn worker?  
   *Model Answer:* It freezes `/health` for the full 4 seconds because `requests.get` blocks the single-threaded `asyncio` event loop without hitting `await`. Replace with a lifespan-shared `httpx.AsyncClient` (or change the route to `def` / wrap with `run_in_threadpool`).

6. **[Intermediate — SQLAlchemy]** Why does returning `user` with nested `user.orders` after `await db.commit()` raise `MissingGreenlet` in async SQLAlchemy?  
   *Model Answer:* Async SQLAlchemy forbids implicit lazy loading during attribute access (because it can't `await`). Accessing expired columns post-commit or unloaded relationships triggers `MissingGreenlet`. Fix with `expire_on_commit=False` on `async_sessionmaker` and explicit eager loading via `selectinload(User.orders)`.

7. **[Scenario — Lifecycle + BackgroundTasks]** After upgrading FastAPI to 0.115+, a background task passed `db: DB` from a `yield` dependency starts throwing `Session is closed`. Why?  
   *Model Answer:* Since FastAPI 0.106.0, `yield` dependency teardown executes *after* the response is sent and **before** `BackgroundTasks`. Pass primitive IDs (e.g., `order.id`) and open a fresh `AsyncSession` inside the background task.

8. **[Scenario — Middleware + CORS]** Your React app gets CORS errors **only** when FastAPI hits an unhandled `ZeroDivisionError` (`500`), while `200` and `404` work fine. Why and how do you fix it?  
   *Model Answer:* Starlette's `ServerErrorMiddleware` sits *outside* `CORSMiddleware`, so unhandled exceptions bypass `CORSMiddleware` and lack `Access-Control-Allow-Origin`. Register an `@app.exception_handler(Exception)` returning a safe JSON `500` response (and log traceback server-side) so the response travels back through `CORSMiddleware`.

9. **[Scenario — Auth & Security]** Why is symmetric `HS256` risky in a 6-microservice FastAPI architecture, and what should you use instead?  
   *Model Answer:* With `HS256`, every service verifying JWTs also holds the signing secret — compromising one service lets an attacker forge admin tokens for all services. Use asymmetric **`RS256` or `EdDSA`**: only the Auth service holds the private key; other services verify using the public key fetched via JWKS (cached with `kid` rotation).

10. **[Code/Architecture — Background vs Celery + Lifespan]** You are building an AI PDF-ingestion API: upload a 50-page PDF, run OCR, chunk, call OpenAI embeddings, store vectors in Qdrant, and email the user when done. Name the right FastAPI building blocks for each piece.  
    *Model Answer:*
    - **FastAPI endpoint:** `POST /documents` validates upload/metadata (Pydantic v2), saves metadata to Postgres (SQLAlchemy 2.0) + file to S3/object storage, dispatches a **Celery/ARQ job** (NOT `BackgroundTasks` — OCR + embeddings are heavy, slow, and need retries/DLQ/independent scaling), and returns **`202 Accepted` + `job_id`**.
    - **`lifespan`:** Initializes shared `AsyncEngine`, Redis client, S3/Qdrant async clients, and `httpx.AsyncClient` once per worker on `app.state`.
    - **Status / streaming:** Client polls `GET /jobs/{job_id}` (or subscribes via SSE/WebSocket backed by Redis Pub/Sub).
    - **Reliability:** Idempotent vector upserts (`sha256(doc_id + chunk_idx)`), `task_acks_late=True`, exponential backoff on `429`/`5xx`, and separate queues for OCR vs emails.
