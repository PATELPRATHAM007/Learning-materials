# Phase 3: Django and Django REST Framework — Interview Prep Guide

> **Goal:** Build clear, interview-ready mastery of Django and Django REST Framework (DRF) — from MVT internals and SQL-to-ORM fluency to JWT auth, N+1 optimization, transactions, Celery, Redis, and WebSockets via Django Channels.
> **Audience:** Python Developer, Backend Developer, and AI Engineer candidates with practical backend experience.
> **Related Phases:** [Phase 4: FastAPI](./phase-4-fastapi.md) · [Phase 5: Databases & Backend Engineering](./phase-5-database-backend.md) · [Comparisons & Formulas](./comparisons-and-formulas.md)

---

## Contents

- [3.1 Django Architecture (MVT)](#31-django-architecture-mvt)
- [3.2 Project and App Structure](#32-project-and-app-structure)
- [3.3 Models and ORM](#33-models-and-orm)
- [3.4 QuerySets and Complex ORM Queries](#34-querysets-and-complex-orm-queries)
- [3.5 `Q` and `F` Objects](#35-q-and-f-objects)
- [3.6 Relationships and Database Optimization](#36-relationships-and-database-optimization)
- [3.7 Serializers and Validators](#37-serializers-and-validators)
- [3.8 `APIView`, `GenericAPIView`, and `ViewSets`](#38-apiview-genericapiview-and-viewsets)
- [3.9 Authentication and JWT](#39-authentication-and-jwt)
- [3.10 Permissions and Throttling](#310-permissions-and-throttling)
- [3.11 Middleware and Signals](#311-middleware-and-signals)
- [3.12 Pagination, Filtering, and Searching](#312-pagination-filtering-and-searching)
- [3.13 Transactions and `select_related` / `prefetch_related`](#313-transactions-and-select_related--prefetch_related)
- [3.14 Caching, Celery, and Redis](#314-caching-celery-and-redis)
- [3.15 Django Channels and WebSockets](#315-django-channels-and-websockets)
- [Phase 3 Quick Reference Summary](#phase-3-quick-reference-summary)
- [Phase 3 Mixed Interview Test](#phase-3-mixed-interview-test)

---

## 3.1 Django Architecture (MVT)

### A. Concept and Definition

**Proper Definition:**
Django follows the **Model–View–Template (MVT)** architectural pattern, a variation of **Model–View–Controller (MVC)** where the framework itself handles the controller layer through URL routing, middleware, and request dispatching.

**Easy Explanation:**
Think of MVT like a restaurant:
- **URLConf (part of Django's Controller)** is the host checking where a guest wants to sit.
- **View** is the chef taking the request, talking to the pantry (Model), and preparing the result.
- **Model** is the pantry/recipe book managing data structure, validation rules, and database queries.
- **Template** (or DRF **Serializer/Renderer** for APIs) is the plating that presents the food to the customer.

#### Why Django Exists & How It Works
- **What:** A batteries-included Python web framework built around "don't repeat yourself" (DRY) and explicit configuration.
- **Why:** Removes boilerplate for routing, ORM, admin, auth, migrations, CSRF/XSS protection, and serialization so teams ship reliable backends faster.
- **Types / Flavors:**
  - Classic server-rendered Django (View returns HTML via Template).
  - API-first Django with DRF (View returns JSON via Serializer).
  - Async / real-time Django via ASGI and Django Channels (WebSockets, streaming responses).
- **When to Use:** Data-heavy backends, admin-rich platforms, SaaS APIs, fintech/enterprise systems, AI platform backends managing users, billing, prompts, documents, and Celery jobs. (Compare with FastAPI for ultra-lightweight async microservices in [Phase 4: FastAPI](./phase-4-fastapi.md).)
- **Advantages:** Mature ecosystem, strong security defaults, powerful ORM + migrations, built-in admin, clear conventions.
- **Disadvantages:** Heavier footprint for tiny services, sync-first heritage (some ORM operations remain sync or use `sync_to_async`), easy to hurt performance with careless ORM queries.
- **Common Mistakes:** Putting heavy business logic in views or serializers instead of service modules; confusing MVC "View" with Django "View"; assuming Django automatically prevents N+1 queries.

#### MVT vs MVC Comparison Table

| Layer / Concern | MVC (Classic) | Django MVT | Responsibility |
|---|---|---|---|
| Data & DB rules | Model | **Model** | Tables, fields, constraints, ORM queries, domain rules |
| Presentation | View | **Template** (HTML) / **Serializer** (JSON API) | Formatting output shown to the user or client |
| Business & request logic | Controller | **View** | Receives `HttpRequest`, calls Model/services, returns `HttpResponse` |
| Routing & dispatch | Framework / Router | **Django Framework (`URLConf` + Middleware)** | Matches URL to View and wraps request/response lifecycle |

#### Complete Django HTTP Request–Response Flow (Internal Working)

```text
Client (Browser / Mobile / Service)
  │
  ▼  HTTP request
Web Server / Reverse Proxy (Nginx / Load Balancer)
  │
  ▼  WSGI (Gunicorn/uWSGI) or ASGI (Uvicorn/Daphne)
Django Handler (WSGIHandler / ASGIHandler)
  │  Builds HttpRequest object
  ▼
Middleware — Request Phase (TOP → DOWN in settings.MIDDLEWARE)
  │  SecurityMiddleware → SessionMiddleware → CommonMiddleware
  │  → CsrfViewMiddleware → AuthenticationMiddleware → Custom...
  │  (Can short-circuit and return an HttpResponse immediately!)
  ▼
URL Resolver (ROOT_URLCONF → urls.py → include() → path()/re_path())
  │  Extracts path kwargs, resolves view callable + runs process_view() hooks
  ▼
View (FBV / CBV / DRF APIView / ViewSet)
  │  Runs DRF auth, permissions, throttling (if DRF)
  │  Calls Service Layer / Serializer / ORM
  ▼
Model / ORM  ──►  SQL Query  ──►  Database (PostgreSQL / MySQL / SQLite)
  │  ◄──  QuerySet / Model instances  ◄──  DB rows
  ▼
Template Engine (HTML)  OR  DRF Serializer + JSONRenderer (API)
  │  Builds HttpResponse / DRF Response
  ▼
Middleware — Response Phase (BOTTOM → UP in reverse order)
  │  Adds headers (CORS, cookies, security headers), logs latency
  │  (process_exception() runs if view raised an unhandled exception)
  ▼
WSGI / ASGI Server  ──►  Reverse Proxy  ──►  Client (HTTP response)
```

### B. Practical Example

```python
# orders/models.py
from django.db import models

class Order(models.Model):
    reference = models.CharField(max_length=32, unique=True)
    amount_cents = models.PositiveIntegerField()
    status = models.CharField(max_length=16, default="pending")

    def __str__(self) -> str:
        return f"{self.reference} ({self.status})"


# orders/views.py
from django.http import JsonResponse, HttpRequest
from django.shortcuts import get_object_or_404
from .models import Order

def order_detail_view(request: HttpRequest, ref: str) -> JsonResponse:
    if request.method != "GET":
        return JsonResponse({"error": "Method not allowed"}, status=405)

    order = get_object_or_404(Order, reference=ref)
    return JsonResponse({
        "reference": order.reference,
        "amount_cents": order.amount_cents,
        "status": order.status,
    })


# config/urls.py
from django.urls import path
from orders.views import order_detail_view

urlpatterns = [
    path("orders/<str:ref>/", order_detail_view, name="order-detail"),
]
```

**Line-by-line explanation of key lines:**
- `class Order(models.Model)`: Defines the **Model**; maps to the `orders_order` DB table.
- `path("orders/<str:ref>/", order_detail_view, ...)`: **URLConf** extracts `ref` as a string and passes it to the view.
- `request: HttpRequest`: Created by `WSGIHandler`/`ASGIHandler` and enriched by middleware (e.g., `request.user` added by `AuthenticationMiddleware`).
- `get_object_or_404(Order, reference=ref)`: Runs `SELECT ... WHERE reference = %s` via the ORM; raises `Http404` if missing, which Django turns into a 404 response.
- `JsonResponse({...})`: Wraps serialized JSON in an `HttpResponse` with `Content-Type: application/json`, which travels back up through middleware in reverse order.

**Expected behavior:**
- `GET /orders/ORD-101/` → `200 OK` with `{"reference": "ORD-101", "amount_cents": 4900, "status": "pending"}`.
- `GET /orders/UNKNOWN/` → `404 Not Found`.
- `POST /orders/ORD-101/` → `405 Method Not Allowed`.

### C. Interview Questions and Answers

- **Basic:** *What is MVT in Django, and how is it different from MVC?*
  "MVT stands for Model–View–Template. The Model handles database schema and queries, the Template handles HTML presentation, and the View handles request logic and fetches data from the Model. Unlike classic MVC where you write the Controller yourself, Django itself acts as the controller through URL routing, middleware, and request dispatching."
  *(Deeper note: When using DRF for REST APIs, serializers and renderers replace templates as the presentation layer.)*

- **Intermediate:** *Walk me through what happens in Django from the moment an HTTP request hits the server until the response leaves.*
  "The request enters through a reverse proxy like Nginx into a WSGI or ASGI server such as Gunicorn or Uvicorn. Django converts it into an `HttpRequest` and runs every middleware's request phase top-down—handling security headers, sessions, CSRF, and authentication. Next, the URL resolver matches `ROOT_URLCONF` to find the view, executes any `process_view` hooks, and invokes the view. The view coordinates business logic, runs ORM queries against the database, and returns an `HttpResponse` or DRF `Response` rendered via a template or serializer. Finally, the response walks back up through middleware in reverse order so headers, cookies, and logging are applied before returning to the client."
  *(Deeper note: If a view raises an exception, `process_exception` runs in reverse middleware order before Django returns an error response.)*

- **Advanced / Scenario:** *Where should business logic live in a large Django project—views, models, or serializers?*
  "I keep views and serializers thin: views handle HTTP parsing, auth, and responses, while serializers handle input/output representation and validation. Simple invariant logic tied to a single row—like checking if an order can transition to `paid`—belongs on the model. Multi-step workflows that touch several models, transactions, or external services like Stripe or Celery go into a dedicated `services.py` layer, and complex reusable read queries go into custom `QuerySet`/`Manager` classes or a `selectors.py` module. That separation makes testing easier and keeps APIs, Celery tasks, and management commands reusing the same logic."
  *(Deeper note: This mirrors the HackSoft Django Styleguide pattern widely used in production teams.)*

### D. Cross-Questions and Answers

- *Can a middleware stop a request before it ever reaches the view?*
  "Yes. If a middleware returns an `HttpResponse` during its request phase—for example, a rate limiter returning `429` or an auth middleware returning `401`—Django skips remaining lower middleware and the view, then sends that response straight back up through the outer middleware layers."
- *In DRF, is authentication done in Django middleware or inside the view?*
  "Django's `AuthenticationMiddleware` attaches session users at the middleware layer, but DRF authentication classes—like JWT—run inside `APIView.dispatch()` → `initial()` right before permissions and throttling. That is why `request.user` can still be `AnonymousUser` inside middleware when a client uses a Bearer JWT."
- *Does Django support `async def` views on WSGI?*
  "Yes, Django wraps async views with `async_to_sync` when running under WSGI, so they work functionally—but you lose non-blocking concurrency per worker. For real async concurrency, streaming, or WebSockets, you run Django under ASGI."

### E. Practical and Scenario-Based Questions

1. **Scenario (Production Debugging):** A client reports slow API latency (`~2s`), but DB queries take only `20ms`. How do you isolate which layer in the MVT lifecycle is slow?
   - **Approach:** Add timing logs or OpenTelemetry spans around middleware, view execution, serializer serialization, and DB queries. Check if slow middleware (e.g., remote session lookup, synchronous logging/audit HTTP call), expensive serializer nested loops, or worker saturation (all Gunicorn sync workers blocked) is the culprit.
2. **Scenario (Scale & Architecture):** You're adding an LLM document-chat endpoint that streams tokens to the browser. Does classic WSGI MVT work well?
   - **Approach:** Sync WSGI holds one worker thread/process per open stream, starving concurrent users. Move streaming endpoints to ASGI with `StreamingHttpResponse` (SSE) or Django Channels WebSockets, or offload generation to FastAPI/workers if high concurrency is needed.
3. **Scenario (Testing):** How do you test request flow behavior without spinning up Nginx/Gunicorn?
   - **Approach:** Use Django's `Client` / DRF's `APIClient`, which executes the full middleware → URLConf → view → response stack in-process, vs `RequestFactory`, which bypasses middleware and URL routing for isolated view unit tests.

### Short Recap

- **MVT = Model (data) + View (logic) + Template/Serializer (presentation)**; Django's URLConf and middleware fulfill the Controller role.
- Request flow: **Server (WSGI/ASGI) → Middleware (top-down) → URLConf → View → ORM/DB → Template/Serializer → Middleware (bottom-up)**.
- DRF auth/permissions/throttling run inside the view layer (`initial()`), **after** Django middleware.
- Keep views and serializers thin; move multi-model workflows into `services.py` and complex queries into custom `QuerySet`/`selectors.py`.
- Use **ASGI** for async I/O, streaming, and WebSockets; sync WSGI blocks a worker per slow request.

---

## 3.2 Project and App Structure

### A. Concept and Definition

**Proper Definition:**
A Django **project** is the top-level configuration container holding global settings, root URL routing, and server entry points, while a Django **app** is a modular, focused Python package that implements one cohesive business domain (e.g., `users`, `billing`, `orders`).

**Easy Explanation:**
Think of the **project** as the whole office building (electricity, security, lobby directory), and each **app** as a department inside it (HR, Billing, Support). One project can contain many apps, and well-designed apps have clear boundaries and minimal circular dependencies.

#### Key Files & Folders Explained

| File / Folder | Scope | Purpose |
|---|---|---|
| `manage.py` | Root | CLI entry point setting `DJANGO_SETTINGS_MODULE` to run server, migrations, shell, tests |
| `settings.py` (or `settings/`) | Project | Global config: `INSTALLED_APPS`, `MIDDLEWARE`, `DATABASES`, `CACHES`, DRF, secrets |
| `urls.py` (root) | Project | Root `URLConf`; delegates prefixes to app `urls.py` files using `include()` |
| `wsgi.py` | Project | Sync entry point exposing `application` callable for Gunicorn / uWSGI |
| `asgi.py` | Project | Async entry point exposing `application` callable for Uvicorn / Daphne / Channels |
| `models.py` (or `models/`) | App | Database schema classes, custom managers/QuerySets, constraints |
| `views.py` (or `views/`) | App | HTTP/API handlers (FBVs, CBVs, DRF `APIView`/`ViewSet`) |
| `serializers.py` | App | DRF input validation and JSON input/output mapping |
| `admin.py` | App | Registers models and customizes Django Admin UI |
| `apps.py` | App | `AppConfig` metadata (`name`, `default_auto_field`, `ready()` hook for signals/checks) |
| `migrations/` | App | Auto-generated versioned schema change files tracked in Git |
| `services.py` / `selectors.py` | App (best practice) | Write workflows (transactions, external APIs) and reusable read queries |
| `permissions.py` / `filters.py` / `tasks.py` | App (best practice) | App-specific DRF permissions, `django-filter` sets, Celery tasks |
| `tests/` | App | Unit, API, and integration tests split by feature |

#### Split Settings (Dev / Staging / Prod)
Keeping one giant `settings.py` with `if DEBUG:` branches risks leaking dev settings into production. Instead, turn `settings.py` into a package:
- `settings/base.py` — shared defaults (`INSTALLED_APPS`, `MIDDLEWARE`, `REST_FRAMEWORK`, `AUTH_USER_MODEL`).
- `settings/dev.py` — `from .base import *`, `DEBUG = True`, console email backend, debug toolbar, permissive CORS.
- `settings/staging.py` — mirrors prod (`DEBUG = False`), staging DB/Redis URLs, verbose logging or test payment keys.
- `settings/prod.py` — `DEBUG = False`, strict `ALLOWED_HOSTS`, `SECURE_SSL_REDIRECT`, HSTS, secure cookies, env-sourced secrets, JSON logging, Sentry.

#### Best Practices & Common Mistakes
- **Always define a custom `AUTH_USER_MODEL` before your first migration** — changing it mid-project is painful because every foreign key and migration references it.
- **Load secrets from environment variables** (e.g., `django-environ` or `os.environ`), never commit `SECRET_KEY` or DB passwords.
- **Avoid fat `apps.py` / circular imports** — import models inside methods or signals cleanly inside `AppConfig.ready()`.
- **Common Mistakes:** Making one giant `core` app for everything; committing `.env` or SQLite dev files; forgetting to commit `migrations/`; running `makemigrations` on prod servers instead of committing migrations in Git and running `migrate` in deploy pipelines; using `import *` lazily in prod overrides without understanding list mutation (`INSTALLED_APPS += [...]`).

### B. Practical Example

```text
myplatform/
├── manage.py
├── pyproject.toml
├── config/
│   ├── __init__.py
│   ├── asgi.py
│   ├── wsgi.py
│   ├── urls.py
│   ├── celery.py
│   └── settings/
│       ├── __init__.py
│       ├── base.py
│       ├── dev.py
│       ├── staging.py
│       └── prod.py
└── apps/
    ├── users/
    │   ├── apps.py
    │   ├── models.py
    │   ├── serializers.py
    │   ├── views.py
    │   ├── urls.py
    │   ├── admin.py
    │   ├── migrations/
    │   └── tests/
    └── documents/
        ├── apps.py
        ├── models.py
        ├── services.py
        ├── selectors.py
        ├── tasks.py
        ├── serializers.py
        ├── views.py
        ├── urls.py
        └── migrations/
```

```python
# config/settings/base.py
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
SECRET_KEY = os.environ["DJANGO_SECRET_KEY"]
ALLOWED_HOSTS = []

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "rest_framework",
    "apps.users",
    "apps.documents",
]

AUTH_USER_MODEL = "users.User"

# config/settings/prod.py
from .base import *  # noqa: F403,F401

DEBUG = False
ALLOWED_HOSTS = os.environ["ALLOWED_HOSTS"].split(",")
SESSION_COOKIE_SECURE = True
CSRF_COOKIE_SECURE = True
SECURE_HSTS_SECONDS = 31536000
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

# apps/users/apps.py
from django.apps import AppConfig

class UsersConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "apps.users"
    label = "users"

    def ready(self) -> None:
        from . import signals  # noqa: F401
```

**Line-by-line explanation of key lines:**
- `BASE_DIR = Path(__file__).resolve().parent.parent.parent`: Points to the repo root because `base.py` sits three levels deep (`config/settings/base.py`).
- `os.environ["DJANGO_SECRET_KEY"]`: Fails fast at startup if the secret is missing, rather than silently using an insecure fallback.
- `AUTH_USER_MODEL = "users.User"`: Uses `<app_label>.<ModelName>` matching `UsersConfig.label`.
- `SECURE_PROXY_SSL_HEADER`: Tells Django to trust the HTTPS scheme header set by Nginx/ALB so redirects and absolute URLs use `https://`.
- `def ready(self): from . import signals`: Registers signal receivers once Django's app registry is fully loaded.

**Expected behavior:**
- Running `DJANGO_SETTINGS_MODULE=config.settings.dev python manage.py runserver` boots dev mode.
- Running `DJANGO_SETTINGS_MODULE=config.settings.prod gunicorn config.wsgi:application` enforces HTTPS cookies, strict hosts, and fails immediately if `DJANGO_SECRET_KEY` or `ALLOWED_HOSTS` is unset.

### C. Interview Questions and Answers

- **Basic:** *What is the difference between a Django project and a Django app?*
  "A project is the full web application configuration—settings, root URL routing, WSGI/ASGI entry points, and shared infrastructure. An app is a focused module inside the project that owns one domain, such as users, orders, or notifications, with its own models, views, serializers, migrations, and tests. One project typically contains multiple apps."

- **Intermediate:** *How do you structure settings across dev, staging, and production environments?*
  "I split `settings.py` into a `settings/` package containing `base.py`, `dev.py`, `staging.py`, and `prod.py`, and select the environment via `DJANGO_SETTINGS_MODULE`. Shared configuration goes into `base.py`, while environment-specific flags like `DEBUG`, `ALLOWED_HOSTS`, cookie security, email backends, and logging live in each override file. Secrets such as `SECRET_KEY`, database URLs, and API keys always come from environment variables or a secret manager, never from Git."
  *(Deeper note: Another clean pattern is a single `settings.py` driven strictly by Twelve-Factor environment variables; teams choose split settings when env-specific Python structures like middleware or loggers differ meaningfully.)*

- **Advanced / Scenario:** *Why is `AppConfig.ready()` important, and what mistake can break startup or cause duplicate work there?*
  "`ready()` runs once per app after Django initializes the app registry, so it is the right place to import signal receivers or run system checks. A common mistake is running database queries inside `ready()`, which slows startup, fails during `migrate` before tables exist, or breaks management commands. Also, in dev autoreload or multiple imports, missing `dispatch_uid` or importing signals twice can accidentally register duplicate receivers."

### D. Cross-Questions and Answers

- *Why should you copy or override lists like `MIDDLEWARE` safely when using split settings?*
  "Because `from .base import *` copies the reference to mutable lists from `base.py`. Using `MIDDLEWARE = [*MIDDLEWARE, "debug_toolbar.middleware.DebugToolbarMiddleware"]` creates a new list instead of mutating `base.MIDDLEWARE` in place, which prevents subtle leakage if both modules are inspected in tests."
- *What happens if you switch to a custom `AUTH_USER_MODEL` after initial migrations already ran?*
  "Django raises inconsistent migration history errors because `admin`, `auth`, and existing apps already created foreign keys pointing to `auth.User`. You have to rewrite/squash migrations and migrate DB tables manually, which is very risky in production—so always set it on day one."
- *What is the difference between `wsgi.py` and `asgi.py`?*
  "`wsgi.py` exposes a synchronous callable (`environ`, `start_response`) for traditional request/response servers like Gunicorn. `asgi.py` exposes an async callable supporting HTTP, WebSockets, and long-lived connections via servers like Uvicorn or Daphne."

### E. Practical and Scenario-Based Questions

1. **Scenario (Deployment Failure):** A production deploy starts throwing `DisallowedHost` for legitimate traffic behind an AWS ALB health check. How do you fix it?
   - **Approach:** Add the real domain names to `ALLOWED_HOSTS`. Never set `ALLOWED_HOSTS = ["*"]` in production (opens HTTP Host header poisoning). Either configure ALB health check with a proper `Host` header or allow only the health-check path safely via middleware/host check if IPs rotate dynamically.
2. **Scenario (Team Scale / Modularity):** Two apps (`orders` and `users`) keep throwing circular `ImportError`s. How do you untangle them?
   - **Approach:** Use string references in model relations (`"users.User"`), move cross-app orchestration into a service layer, invert dependencies with domain events/explicit service calls, or extract shared value objects into a small `common` module (never a dumping-ground god app).
3. **Scenario (CI/CD Check):** How do you guarantee nobody forgets to generate a migration after changing `models.py`?
   - **Approach:** Run `python manage.py makemigrations --check --dry-run` in CI; it exits non-zero if model changes have no corresponding migration file.

### Short Recap

- **Project** = global config (`settings/`, root `urls.py`, `wsgi.py`/`asgi.py`); **App** = cohesive domain module.
- Use **split settings** (`base.py`, `dev.py`, `staging.py`, `prod.py`) with env-sourced secrets and fail-fast checks.
- Always configure a **custom `AUTH_USER_MODEL`** before your very first migration.
- Commit **`migrations/`** to Git and gate PRs with `makemigrations --check --dry-run`.
- Never execute DB queries inside `AppConfig.ready()`—use it mainly for registering signals and startup checks.

---

## 3.3 Models and ORM

### A. Concept and Definition

**Proper Definition:**
A Django **Model** is a Python class inheriting from `django.db.models.Model` that defines a database table's schema and domain behavior. The Django **ORM (Object-Relational Mapper)** translates Python class definitions and `QuerySet` method calls into parameterized SQL queries and maps returned rows back into Python objects.

**Easy Explanation:**
Instead of hand-writing repetitive `CREATE TABLE` and `SELECT * FROM ...` strings everywhere, you describe your table as a Python class and ask for data in Python (`Order.objects.filter(status="paid")`). Django generates safe, SQL-injection-resistant queries and gives you typed Python objects back.

#### Common Model Fields

| Category | Key Django Fields | Notes / Common Options |
|---|---|---|
| Identifiers | `AutoField`, `BigAutoField`, `UUIDField` | `BigAutoField` is default PK; `UUIDField(default=uuid.uuid4, editable=False)` hides sequential IDs |
| Text | `CharField(max_length=...)`, `TextField`, `EmailField`, `SlugField` | `EmailField` adds validation; avoid `null=True` on string fields (use `blank=True, default=""`) |
| Numbers | `IntegerField`, `PositiveIntegerField`, `BigIntegerField`, `DecimalField(max_digits, decimal_places)`, `FloatField` | **Always use `DecimalField` for money**, never `FloatField` |
| Dates / Time | `DateField`, `DateTimeField`, `DurationField` | `auto_now_add=True` (on insert), `auto_now=True` (on `.save()` — skipped by `.update()`!) |
| Boolean | `BooleanField` | Explicit `default=True/False` or `null=True` if tri-state |
| Structured | `JSONField` | Native `jsonb` on PostgreSQL; supports key lookups like `meta__tier="pro"` |
| Files / Network | `FileField`, `ImageField`, `URLField`, `GenericIPAddressField` | `FileField` stores only the path in DB, not file bytes |
| Relationships | `ForeignKey`, `OneToOneField`, `ManyToManyField` | Covered in detail in [3.6](#36-relationships-and-database-optimization) |

#### Important `Meta` Options
- `db_table`: Custom table name instead of `<app_label>_<model_name>`.
- `ordering`: Default `ORDER BY` (use carefully—adds sorting cost to every query and affects `GROUP BY`!).
- `indexes`: List of `models.Index(...)` (single, composite, partial, functional).
- `constraints`: DB-level rules (`UniqueConstraint`, `CheckConstraint`).
- `verbose_name` / `verbose_name_plural`: Human-readable names in Django Admin.
- `abstract = True`: Base class providing shared fields (`created_at`, `updated_at`) without creating its own table.
- `proxy = True`: Subclass altering Python behavior/default manager without creating a new table.

#### Migrations (Internal Working)
1. `python manage.py makemigrations`: Compares current `models.py` state against the existing migration graph and generates a Python migration file (`0002_add_index.py`) with `operations` (`CreateModel`, `AddField`, `AlterField`, `RunPython`, `RunSQL`).
2. `python manage.py migrate`: Checks the `django_migrations` table in the database, runs unapplied migrations in dependency order, and records each applied migration. (On PostgreSQL, DDL migrations run inside transactions by default unless `atomic = False`, which is needed for `CREATE INDEX CONCURRENTLY`.)
3. `python manage.py sqlmigrate app 0002`: Prints the exact SQL that a migration will execute—essential for production review.

#### Lazy Evaluation & QuerySet Caching (Crucial!)
- **Lazy Evaluation:** Creating or chaining a `QuerySet` (`qs = Order.objects.filter(status="paid").order_by("-created_at")`) does **zero** database queries. SQL runs only when the QuerySet is **evaluated** via:
  - Iteration (`for o in qs:`)
  - Slicing with a step or indexing (`qs[0]`, `qs[::2]`)
  - `list(qs)`, `len(qs)`, `bool(qs)` (or `if qs:`)
  - `repr(qs)` (e.g., printing in shell)
  - Terminal methods: `.first()`, `.last()`, `.get()`, `.count()`, `.exists()`, `.aggregate()`, `.update()`, `.delete()`
- **QuerySet Caching:** Once a QuerySet is fully evaluated (e.g., iterated or passed to `list(qs)`), Django caches the resulting model instances on `qs._result_cache`. Looping over `qs` a second time hits memory, **not** the DB.
  - **Trap 1:** Slicing an unevaluated QuerySet (`qs[:5]`) returns a new QuerySet and does **not** populate `qs`'s cache.
  - **Trap 2:** `bool(qs)` loads **all rows** into the cache just to check if one exists! Use `qs.exists()` when you only need a boolean.
  - **Trap 3:** `len(qs)` loads **all rows** into memory; use `qs.count()` if you won't iterate the rows anyway (otherwise iterate first, then call `len(qs)` to reuse cache).
  - **Trap 4:** `.iterator()` bypasses the QuerySet cache (good for memory on huge batches, bad if you loop twice).

#### SQL vs Django ORM Side-by-Side (Schema & Basic Lifecycle)

| Operation | Raw SQL (PostgreSQL) | Django ORM |
|---|---|---|
| Create table | `CREATE TABLE orders_order (id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY, reference VARCHAR(32) UNIQUE NOT NULL, total NUMERIC(10,2) NOT NULL);` | Define `class Order(models.Model)` + `makemigrations` + `migrate` |
| Simple read | `SELECT id, reference, total FROM orders_order WHERE status = 'paid';` | `Order.objects.filter(status="paid")` *(lazy until evaluated)* |
| Count rows | `SELECT COUNT(*) FROM orders_order WHERE status = 'paid';` | `Order.objects.filter(status="paid").count()` |
| Check existence | `SELECT 1 FROM orders_order WHERE reference = 'ORD-1' LIMIT 1;` | `Order.objects.filter(reference="ORD-1").exists()` |
| Single row fetch | `SELECT * FROM orders_order WHERE id = 42;` | `Order.objects.get(pk=42)` |

### B. Practical Example

```python
import uuid
from decimal import Decimal
from django.db import models
from django.db.models import Q

class TimeStampedModel(models.Model):
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        abstract = True


class Product(TimeStampedModel):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    sku = models.CharField(max_length=32, unique=True)
    name = models.CharField(max_length=120)
    price = models.DecimalField(max_digits=10, decimal_places=2)
    is_active = models.BooleanField(default=True)

    class Meta:
        db_table = "catalog_product"
        constraints = [
            models.CheckConstraint(
                condition=Q(price__gte=Decimal("0.00")),  # Django 5.1+ (use check= on <=5.0)
                name="product_price_non_negative",
            ),
        ]
        indexes = [
            models.Index(fields=["is_active", "price"], name="idx_product_active_price"),
        ]

    def __str__(self) -> str:
        return f"{self.sku} - {self.name}"
```

```python
# Demonstrating lazy evaluation & QuerySet caching
qs = Product.objects.filter(is_active=True)   # 0 SQL queries executed
qs = qs.filter(price__lte=Decimal("50.00"))   # Still 0 SQL queries

# First evaluation: executes 1 SQL SELECT and caches results in qs._result_cache
first_pass = [p.sku for p in qs]
# Second loop on the SAME qs: 0 SQL queries (served from cache!)
second_pass = [p.name for p in qs]

# Better existence & count checks when rows aren't needed:
has_any = Product.objects.filter(is_active=True).exists()  # SELECT 1 ... LIMIT 1
total = Product.objects.filter(is_active=True).count()     # SELECT COUNT(*) ...
```

**Line-by-line explanation of key lines:**
- `abstract = True`: Shares `created_at`/`updated_at` columns across models without creating a `TimeStampedModel` DB table.
- `DecimalField(max_digits=10, decimal_places=2)`: Prevents binary floating-point rounding bugs (e.g., `0.1 + 0.2 != 0.3`).
- `CheckConstraint(condition=Q(price__gte=...))`: Enforces non-negative prices inside PostgreSQL itself—even if someone bypasses Django via raw SQL or `.update()`.
- `qs = Product.objects.filter(...)`: Builds an immutable QuerySet clone holding a `Query` AST; no connection hits the DB until iteration/evaluation.
- `exists()` vs `bool(qs)`: `exists()` runs `SELECT 1 ... LIMIT 1` and returns a boolean without instantiating Python model objects.

**Expected SQL generated for `qs` evaluation:**
```sql
SELECT "catalog_product"."created_at", "catalog_product"."updated_at",
       "catalog_product"."id", "catalog_product"."sku",
       "catalog_product"."name", "catalog_product"."price",
       "catalog_product"."is_active"
FROM "catalog_product"
WHERE ("catalog_product"."is_active" = true AND "catalog_product"."price" <= 50.00);
```

### C. Interview Questions and Answers

- **Basic:** *What does "lazy evaluation" mean for Django QuerySets?*
  "Lazy evaluation means creating or chaining QuerySet methods like `filter()`, `exclude()`, or `order_by()` does not hit the database right away. Django only builds the SQL query in memory and sends it to the database when you actually evaluate the QuerySet—such as iterating over it, calling `list()`, slicing with a step, or invoking terminal methods like `first()`, `count()`, or `exists()`. This lets you compose complex filters cleanly and run just one optimized SQL query at the end."

- **Intermediate:** *How does QuerySet caching work, and what are common mistakes with `if qs:` and `len(qs)`?*
  "The first time you iterate over a QuerySet completely, Django stores the fetched model instances inside the QuerySet's internal `_result_cache`, so subsequent loops over that same variable don't re-query the DB. The classic mistake is writing `if qs:` when you only want to check whether rows exist, because `bool(qs)` evaluates the entire QuerySet and loads every row into memory—you should use `qs.exists()` instead. Similarly, use `qs.count()` if you only need the number, but use `len(qs)` if you are already going to iterate over `qs` so you avoid an extra `SELECT COUNT(*)` query."

- **Advanced / Scenario:** *How do you safely rename or drop a column on a high-traffic table with zero downtime?*
  "A single `RenameField` or `RemoveField` breaks old app containers still running during a rolling deploy because Django's default `SELECT` lists every column defined in `models.py`. I use the expand-and-contract pattern: first add the new nullable column and deploy code that dual-writes to both and reads the new one; second backfill historical rows in small batches using a non-blocking script or `RunPython`; third make the new column required if needed and stop referencing the old column; and finally remove the old column in a later deploy using `SeparateDatabaseAndState` if Django state and DB schema need decoupling."
  *(Deeper note: On PostgreSQL, always inspect `sqlmigrate` output—adding a column with a volatile default or adding a non-concurrent index can lock writes.)*

### D. Cross-Questions and Answers

- *What is the difference between `null=True` and `blank=True`?*
  "`null=True` is database-level—it allows the column to store SQL `NULL`. `blank=True` is validation-level—it allows Django forms and DRF serializers to accept an empty value. For `CharField` and `TextField`, Django convention avoids `null=True` so you don't end up with two ways to represent 'empty' (`NULL` and `''`)."
- *Does `auto_now=True` update when you run `Model.objects.filter(...).update(status="paid")`?*
  "No. `auto_now` runs inside `Field.pre_save()`, which only executes on `instance.save()`. Bulk `.update()` writes SQL directly, so you must explicitly pass `updated_at=timezone.now()`."
- *When would you use `abstract = True` vs multi-table inheritance vs `proxy = True`?*
  "Use `abstract` to share common columns without joins (separate table per child). Use `proxy` when you want custom Python methods or a default manager on the exact same table. Avoid multi-table inheritance in high-scale tables because every query performs implicit `JOIN`s between parent and child tables."

### E. Practical and Scenario-Based Questions

1. **Scenario (Production Outage):** A migration adds an index to a 50-million-row `events` table in PostgreSQL, and suddenly all API writes freeze. What went wrong and how do you prevent it?
   - **Approach:** Regular `CREATE INDEX` acquires a `SHARE` lock that blocks `INSERT`/`UPDATE`/`DELETE`. On PostgreSQL, use `AddIndexConcurrently` (from `django.contrib.postgres.operations`) inside a migration with `atomic = False`, and set a safe `lock_timeout` so migrations fail cleanly instead of piling up locks.
2. **Scenario (Memory Spike):** A cron job loops over 2 million `AuditLog` rows and gets OOM-killed. Why?
   - **Approach:** Standard QuerySet evaluation caches all 2 million model instances in `_result_cache`. Fix by streaming with `.iterator(chunk_size=2000)` (note: with `prefetch_related` in Django 4.1+, `iterator(chunk_size=...)` works in chunks) or keyset batching (`WHERE id > last_id ORDER BY id LIMIT 2000`) plus `.values_list()`/`.only()`.
3. **Scenario (Integrity):** Two concurrent requests created duplicate active subscriptions even though the view checked `Subscription.objects.filter(user=u, active=True).exists()`. Why?
   - **Approach:** App-level checks have a check-then-act race condition. Enforce it in PostgreSQL with a partial `UniqueConstraint(fields=["user"], condition=Q(active=True), name="uniq_active_sub_per_user")` and catch `IntegrityError`.

### Short Recap

- **Models** map to DB tables; enforce invariants with DB-level `UniqueConstraint` and `CheckConstraint`, and always use **`DecimalField`** for money.
- **QuerySets are lazy** (SQL executes only on evaluation) and **cache results** after full evaluation.
- Avoid `bool(qs)` for existence checks (use `.exists()`); choose `.count()` vs `len(qs)` based on whether you also iterate the rows.
- **`null=True`** is DB-level; **`blank=True`** is validation-level. Avoid `null=True` on text fields.
- Zero-downtime migrations use **expand-and-contract**, `sqlmigrate` inspection, and `AddIndexConcurrently` (`atomic = False`) on large PostgreSQL tables.

---

## 3.4 QuerySets and Complex ORM Queries

### A. Concept and Definition

**Proper Definition:**
A Django **`QuerySet`** represents a lazy, composable collection of database queries built around a specific model. Chaining methods (`filter`, `exclude`, `annotate`, `order_by`, `values`) produces a new refined `QuerySet` without mutating the original or executing SQL until evaluated.

**Easy Explanation:**
Think of a `QuerySet` like a SQL query builder that stays in Python until you ask for the results. Every method adds a clause (`WHERE`, `JOIN`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, `OFFSET`)—and knowing what SQL Django actually generates separates junior developers from senior backend engineers.

#### Complete SQL ↔ Django ORM Side-by-Side Reference

Assuming models: `Customer(id, name, country)`, `Order(id, customer_id, status, amount, created_at)`, `OrderItem(id, order_id, product_id, qty, unit_price)`.

| Operation | Raw SQL (PostgreSQL) | Django ORM |
|---|---|---|
| **SELECT** (all / specific cols) | `SELECT * FROM orders_order;` / `SELECT id, amount FROM orders_order;` | `Order.objects.all()` / `Order.objects.values("id", "amount")` or `.only("id", "amount")` |
| **WHERE** | `SELECT * FROM orders_order WHERE status = 'paid' AND amount >= 100;` | `Order.objects.filter(status="paid", amount__gte=100)` |
| **AND** | `WHERE status = 'paid' AND amount > 50` | `Order.objects.filter(status="paid", amount__gt=50)` or `.filter(Q(status="paid") & Q(amount__gt=50))` |
| **OR** | `WHERE status = 'paid' OR status = 'shipped'` | `Order.objects.filter(Q(status="paid") \| Q(status="shipped"))` or `filter(status__in=["paid", "shipped"])` |
| **NOT** | `WHERE NOT (status = 'cancelled')` | `Order.objects.exclude(status="cancelled")` or `.filter(~Q(status="cancelled"))` |
| **INSERT (single)** | `INSERT INTO orders_order (customer_id, status, amount) VALUES (1, 'pending', 49.99) RETURNING id;` | `Order.objects.create(customer_id=1, status="pending", amount=Decimal("49.99"))` |
| **INSERT (bulk)** | `INSERT INTO orders_order (...) VALUES (...), (...), (...);` | `Order.objects.bulk_create([Order(...), Order(...)], batch_size=500)` *(skips `save()` & signals!)* |
| **UPDATE (single)** | `UPDATE orders_order SET status = 'paid' WHERE id = 10;` | `o = Order.objects.get(pk=10); o.status = "paid"; o.save(update_fields=["status"])` |
| **UPDATE (bulk conditional)** | `UPDATE orders_order SET status = 'expired' WHERE status = 'pending' AND created_at < ...;` | `Order.objects.filter(status="pending", created_at__lt=cutoff).update(status="expired")` *(skips `save()`, `auto_now`, signals!)* |
| **UPDATE (bulk different values)** | `UPDATE orders_order SET amount = CASE id WHEN 1 THEN 20 WHEN 2 THEN 35 END WHERE id IN (1, 2);` | `Order.objects.bulk_update(orders_list, ["amount"], batch_size=500)` *(skips `save()` & signals!)* |
| **DELETE** | `DELETE FROM orders_order WHERE status = 'draft';` | `Order.objects.filter(status="draft").delete()` *(returns `(count, per_model_dict)`; runs Django collector + `pre_delete`/`post_delete`)* |
| **ORDER BY** | `SELECT * FROM orders_order ORDER BY created_at DESC, amount ASC;` | `Order.objects.order_by("-created_at", "amount")` |
| **LIMIT & OFFSET** | `SELECT * FROM orders_order ORDER BY id LIMIT 10 OFFSET 20;` | `Order.objects.order_by("id")[20:30]` *(slicing: `[start:stop]`)* |
| **GROUP BY** | `SELECT status, COUNT(*) AS total FROM orders_order GROUP BY status;` | `Order.objects.values("status").annotate(total=Count("id"))` |
| **GROUP BY & HAVING** | `SELECT customer_id, SUM(amount) AS spend FROM orders_order GROUP BY customer_id HAVING SUM(amount) > 500;` | `Order.objects.values("customer_id").annotate(spend=Sum("amount")).filter(spend__gt=500)` *(filter **after** `annotate` = `HAVING`!)* |
| **INNER JOIN (FK)** | `SELECT o.*, c.* FROM orders_order o INNER JOIN orders_customer c ON o.customer_id = c.id WHERE c.country = 'US';` | `Order.objects.select_related("customer").filter(customer__country="US")` |
| **LEFT OUTER JOIN (reverse / nullable)** | `SELECT c.*, o.* FROM orders_customer c LEFT OUTER JOIN orders_order o ON o.customer_id = c.id;` | `Customer.objects.filter(orders__amount__gt=100).distinct()` *(note `.distinct()` to remove duplicate rows!)* |
| **Aggregate (table summary)** | `SELECT COUNT(*), SUM(amount), AVG(amount) FROM orders_order WHERE status = 'paid';` | `Order.objects.filter(status="paid").aggregate(cnt=Count("id"), total=Sum("amount"), avg=Avg("amount"))` *(returns a `dict` immediately)* |
| **Annotate (per-row computed)** | `SELECT c.*, COUNT(o.id) AS order_count FROM orders_customer c LEFT JOIN orders_order o ON o.customer_id = c.id GROUP BY c.id;` | `Customer.objects.annotate(order_count=Count("orders"))` *(returns a `QuerySet` with extra attribute per object)* |
| **Subquery + OuterRef** | `SELECT c.*, (SELECT o.amount FROM orders_order o WHERE o.customer_id = c.id ORDER BY o.created_at DESC LIMIT 1) AS latest_amount FROM orders_customer c;` | `latest = Order.objects.filter(customer=OuterRef("pk")).order_by("-created_at"); Customer.objects.annotate(latest_amount=Subquery(latest.values("amount")[:1]))` |
| **Exists** | `SELECT c.*, EXISTS(SELECT 1 FROM orders_order o WHERE o.customer_id = c.id AND o.status = 'paid') AS has_paid FROM orders_customer c;` | `paid = Order.objects.filter(customer=OuterRef("pk"), status="paid"); Customer.objects.annotate(has_paid=Exists(paid))` |

#### Key Distinction: `aggregate()` vs `annotate()`
- **`aggregate()`** collapses the entire QuerySet into **one summary dictionary** and **executes SQL immediately**.
- **`annotate()`** attaches a calculated field to **each object** (or each group when preceded by `.values(...)`) and **remains lazy**.
- **Rule of `values()` + `annotate()` ordering:**
  - `.filter(status="paid").values("customer").annotate(total=Sum("amount"))` → `WHERE status='paid' GROUP BY customer_id`.
  - `.values("customer").annotate(total=Sum("amount")).filter(total__gt=500)` → `GROUP BY customer_id HAVING SUM(amount) > 500`.
  - Putting `.filter()` **before** `.annotate()` filters input rows (`WHERE`); putting `.filter()` **after** `.annotate()` on an aggregated alias filters groups (`HAVING`).

#### Common Mistakes
- Forgetting `[:1]` inside a scalar `Subquery(...)` → DB error: *"more than one row returned by a subquery used as an expression"*.
- Multiple `annotate(Count(...))` across two different reverse relations without `distinct=True` → Cartesian product inflates both counts! (Fix with `Count("orders", distinct=True)` or `Subquery`.)
- Assuming `Model.Meta.ordering` doesn't affect `values().annotate()` — in older Django or unexpected column groupings it can add extra `GROUP BY` columns; call `.order_by()` explicitly to clear default ordering when grouping.
- Passing `filter=Q(...)` conditionally to aggregates (`Count("orders", filter=Q(orders__status="paid"))`) is far cleaner and faster than chaining extra joins.

### B. Practical Example

```python
from decimal import Decimal
from django.db.models import Avg, Count, Exists, OuterRef, Q, Subquery, Sum
from orders.models import Customer, Order

# 1. GROUP BY + HAVING: High-value customers by country
vip_groups = (
    Order.objects.filter(status="paid")                     # WHERE
    .values("customer_id", "customer__name")                # GROUP BY
    .annotate(order_count=Count("id"), total=Sum("amount")) # Aggregates
    .filter(total__gte=Decimal("500.00"))                   # HAVING
    .order_by("-total")[:10]                                # ORDER BY + LIMIT 10
)

# 2. Aggregate (single summary dict, runs immediately)
stats = Order.objects.filter(status="paid").aggregate(
    paid_count=Count("id"),
    revenue=Sum("amount"),
    avg_order=Avg("amount"),
)
# -> {'paid_count': 124, 'revenue': Decimal('18450.00'), 'avg_order': Decimal('148.79')}

# 3. Subquery + OuterRef + Exists (avoids duplicate join rows and N+1!)
latest_order_qs = (
    Order.objects.filter(customer_id=OuterRef("pk"))
    .order_by("-created_at")
)
paid_order_qs = Order.objects.filter(customer_id=OuterRef("pk"), status="paid")

customers = Customer.objects.annotate(
    latest_amount=Subquery(latest_order_qs.values("amount")[:1]),
    has_paid_order=Exists(paid_order_qs),
    paid_orders_count=Count("orders", filter=Q(orders__status="paid")),
).filter(has_paid_order=True)
```

**Line-by-line explanation of key lines:**
- `.filter(status="paid").values(...)`: Placing `.filter()` before `.values().annotate()` creates a `WHERE` clause before grouping, reducing rows scanned.
- `.filter(total__gte=Decimal("500.00"))`: Filtering on the annotated alias `total` after `.annotate()` compiles to SQL `HAVING SUM(...) >= 500.00`.
- `OuterRef("pk")`: References the outer `Customer.id` column inside the correlated subquery.
- `latest_order_qs.values("amount")[:1]`: Guarantees the subquery returns at most 1 column and 1 row (`LIMIT 1`).
- `Exists(paid_order_qs)`: Compiles to SQL `EXISTS(SELECT 1 ...)`—stops scanning as soon as one matching row is found (much faster than `Count > 0` for boolean checks).

**Expected SQL (for `customers`):**
```sql
SELECT "orders_customer"."id", "orders_customer"."name", "orders_customer"."country",
       (SELECT U0."amount" FROM "orders_order" U0
        WHERE U0."customer_id" = "orders_customer"."id"
        ORDER BY U0."created_at" DESC LIMIT 1) AS "latest_amount",
       EXISTS(SELECT 1 AS "a" FROM "orders_order" U0
              WHERE (U0."customer_id" = "orders_customer"."id" AND U0."status" = 'paid')
              LIMIT 1) AS "has_paid_order",
       COUNT("orders_order"."id") FILTER (WHERE "orders_order"."status" = 'paid') AS "paid_orders_count"
FROM "orders_customer"
LEFT OUTER JOIN "orders_order" ON ("orders_customer"."id" = "orders_order"."customer_id")
WHERE EXISTS(SELECT 1 AS "a" FROM "orders_order" U0
             WHERE (U0."customer_id" = "orders_customer"."id" AND U0."status" = 'paid')
             LIMIT 1)
GROUP BY "orders_customer"."id";
```

### C. Interview Questions and Answers

- **Basic:** *What is the difference between `aggregate()` and `annotate()` in Django?*
  "`aggregate()` computes summary statistics across the entire QuerySet and immediately executes SQL, returning a plain Python dictionary—for example, total revenue across all paid orders. `annotate()` attaches computed values to each row (or each group when used after `values()`) and returns a lazy QuerySet so you can keep filtering or ordering on the annotated field."

- **Intermediate:** *How do you write SQL `GROUP BY` and `HAVING` in the Django ORM?*
  "You group columns with `.values(...)`, calculate grouped metrics with `.annotate(...)`, and then place `.filter(...)` on the annotated alias *after* `.annotate()`. Filters placed before `.annotate()` become `WHERE` clauses, while filters on aggregated aliases placed after `.annotate()` become `HAVING` clauses. For example: `Order.objects.filter(status='paid').values('customer').annotate(total=Sum('amount')).filter(total__gt=500)`."

- **Advanced / Scenario:** *Why would you prefer `Subquery` + `Exists` over joining tables directly with `annotate(Count(...))`?*
  "When you annotate across two different one-to-many relations—like `orders` and `support_tickets`—joining both tables produces a Cartesian product per customer, which silently multiplies counts and sums. Even for a single relation, `Exists` is much faster than `Count > 0` because the database stops scanning at the first match. Using `Subquery` and `OuterRef` keeps each metric isolated so aggregates stay mathematically accurate and duplicate rows disappear."

### D. Cross-Questions and Answers

- *What happens if you slice a QuerySet with `qs[10000:10020]` on a large table?*
  "Django emits `LIMIT 20 OFFSET 10000`. PostgreSQL still scans and discards the first 10,000 rows, so deep offsets get progressively slower. For feeds or exports, switch to cursor/keyset pagination (`WHERE id > last_id ORDER BY id LIMIT 20`)."
- *Does `bulk_create()` return primary keys on the created instances?*
  "On PostgreSQL (and modern SQLite 3.35+ / Django 4.2+), yes, Django uses `RETURNING id`. On some older backends like MySQL (unless specific conditions apply), primary keys aren't populated. Either way, `bulk_create()` bypasses `Model.save()`, `auto_now`, and `pre_save`/`post_save` signals."
- *Why do duplicate objects sometimes appear after `Customer.objects.filter(orders__amount__gt=100)`?*
  "Because the ORM creates a `JOIN` to `orders_order`. If a customer has 3 orders over 100, SQL returns 3 joined rows for that customer. Calling `.distinct()` (or rewriting with `Exists(...)`) eliminates the duplicates."

### E. Practical and Scenario-Based Questions

1. **Scenario (Silent Bug):** A dashboard query `User.objects.annotate(order_cnt=Count("orders"), ticket_cnt=Count("tickets"))` reports a user has 12 orders and 12 tickets when they actually have 4 orders and 3 tickets. Fix it.
   - **Approach:** Classic Cartesian join multiplication (`4 × 3 = 12`). Fix immediately with `Count("orders", distinct=True)` and `Count("tickets", distinct=True)`, or better yet for large datasets, replace both with scalar `Subquery` counts wrapped in `Coalesce(..., 0)`.
2. **Scenario (Bulk Performance):** Updating 50,000 rows via a Python `for obj in qs: obj.save()` takes 45 seconds. How do you speed it up?
   - **Approach:** If all rows get the same value or an `F()` expression, use one `qs.update(...)`. If each row has a different computed value, modify objects in memory and run `Model.objects.bulk_update(objs, ["field"], batch_size=1000)`. Remember to update `updated_at` manually and handle any side effects that `save()`/signals normally ran.
3. **Scenario (Query Debugging):** How do you inspect the exact SQL Django generated for a QuerySet?
   - **Approach:** Use `print(qs.query)` for quick inspection, `qs.explain(analyze=True)` (on PostgreSQL) to check actual execution plans and index usage, and `connection.queries` (only when `DEBUG=True`) or `django-debug-toolbar` in dev.

### Short Recap

- **Filter before `values().annotate()` = `WHERE`; filter on aggregate alias after `annotate()` = `HAVING`.**
- **`aggregate()`** returns a dict immediately; **`annotate()`** returns a lazy QuerySet with per-row/group values.
- **`bulk_create()`, `bulk_update()`, and `.update()`** are fast SQL shortcuts that **skip `save()`, `auto_now`, and signals**.
- Use **`Subquery` + `OuterRef` + `Exists`** to avoid Cartesian-product count bugs and speed up existence checks.
- Always append `[:1]` inside scalar `Subquery` expressions and watch for duplicates on reverse-relation joins (`.distinct()`).

---

## 3.5 `Q` and `F` Objects

### A. Concept and Definition

**Proper Definition:**
- **`Q` object (`django.db.models.Q`):** Encapsulates a SQL `WHERE` condition as a composable Python object so you can combine filters using boolean logic (`&` AND, `|` OR, `~` NOT).
- **`F` object (`django.db.models.F`):** Represents a reference to a database column's value (or annotated expression) directly inside a query, letting the database compare or compute values without pulling them into Python memory.

**Easy Explanation:**
- Normal `.filter(a=1, b=2)` can only do `AND`. **`Q` objects** unlock `OR`, `NOT`, and nested parentheses `(A OR B) AND NOT C`.
- Normal `obj.views += 1; obj.save()` reads into Python, adds 1, and writes back—if two users hit the page together, one increment gets lost! **`F("views") + 1`** pushes the math directly into SQL (`SET views = views + 1`), making it atomic and race-condition-free.

#### Why & When to Use
- **Use `Q` objects for:** Search across multiple columns, dynamic optional filters (`query &= Q(...)`), complex boolean grouping, conditional aggregation (`Count("id", filter=Q(...))`), and `CheckConstraint`/`UniqueConstraint` conditions.
- **Use `F` objects for:**
  - Atomic counters / balance updates (`stock=F("stock") - qty`).
  - Preventing lost-update race conditions.
  - Comparing two columns in a `filter()` (`filter(sold__gte=F("target"))`).
  - Computed expressions in `annotate()` (`total=F("qty") * F("unit_price")`).
  - Controlling `NULL` sorting (`order_by(F("published_at").desc(nulls_last=True))`).

#### Common Mistakes
- **Forgetting `refresh_from_db()` after using `F()` on `instance.save()`:** After `product.views = F("views") + 1; product.save()`, `product.views` holds the `CombinedExpression` object in Python—not the updated integer! Call `product.refresh_from_db(fields=["views"])` if you need the new number.
- **Using Python `and` / `or` / `not` instead of `&` / `|` / `~`:** Python's `and`/`or` short-circuit on truthiness instead of building a SQL AST!
- **Negative stock race condition with `F()` alone:** `stock=F("stock") - 1` avoids lost updates, **but** without `WHERE stock >= 1` (or a `CheckConstraint`), two requests can still drive stock to `-1`! Always guard with a conditional `.filter(stock__gte=qty).update(stock=F("stock") - qty)` and check the returned `rows_updated`.
- **Mixing positional `Q()` after keyword args:** In Python syntax, `Q(...)` positional args must come **before** keyword arguments (`filter(Q(...) | Q(...), is_active=True)`).

### B. Practical Example

```python
from django.db import models
from django.db.models import DecimalField, ExpressionWrapper, F, Q
from orders.models import Order, OrderItem, Product

# 1. Complex Q boolean logic: (status='paid' OR status='shipped') AND NOT is_flagged AND (country='US' OR amount>=500)
orders = Order.objects.filter(
    (Q(status="paid") | Q(status="shipped"))
    & ~Q(is_flagged=True)
    & (Q(customer__country="US") | Q(amount__gte=500))
)
# Equivalent SQL WHERE:
# WHERE (status = 'paid' OR status = 'shipped')
#   AND NOT is_flagged
#   AND (customer.country = 'US' OR amount >= 500)

# 2. Safe atomic stock decrement (prevents BOTH lost updates AND negative stock!)
updated = Product.objects.filter(pk=42, stock__gte=3).update(
    stock=F("stock") - 3
)
if updated == 0:
    raise ValueError("Insufficient stock or product not found")
# Equivalent SQL:
# UPDATE catalog_product SET stock = stock - 3 WHERE id = 42 AND stock >= 3;

# 3. Referencing another column in WHERE (comparing two DB fields)
low_stock_products = Product.objects.filter(stock__lte=F("reorder_threshold"))
# Equivalent SQL:
# SELECT * FROM catalog_product WHERE stock <= reorder_threshold;

# 4. F() inside annotate() with explicit output_field
items = OrderItem.objects.annotate(
    line_total=ExpressionWrapper(
        F("quantity") * F("unit_price"),
        output_field=DecimalField(max_digits=12, decimal_places=2),
    )
)
# Equivalent SQL:
# SELECT *, (quantity * unit_price) AS line_total FROM orders_orderitem;

# 5. Dynamic Q building for search filters
def search_products(q_text: str | None = None, min_price=None):
    filters = Q(is_active=True)
    if q_text:
        filters &= Q(name__icontains=q_text) | Q(sku__iexact=q_text)
    if min_price is not None:
        filters &= Q(price__gte=min_price)
    return Product.objects.filter(filters)
```

**Line-by-line explanation of key lines:**
- `(Q(...) | Q(...)) & ~Q(...)`: Bitwise operators build a nested boolean expression tree preserved with parentheses in SQL.
- `Product.objects.filter(pk=42, stock__gte=3).update(stock=F("stock") - 3)`: Executes as a single atomic SQL `UPDATE`. PostgreSQL locks the row for the duration of the statement, decrements `stock` only if `stock >= 3`, and returns `1` (success) or `0` (insufficient stock).
- `ExpressionWrapper(..., output_field=DecimalField(...))`: Required when multiplying mixed types (`IntegerField * DecimalField`) so Django knows the result type in Python.
- `filters &= Q(...) | Q(...)`: Parentheses are handled automatically when combining `Q` objects with `&=`.

**Expected behavior:**
- If `stock` starts at `5` and two concurrent requests try to buy `3` items each:
  - Request A gets `updated = 1` (`stock` becomes `2`).
  - Request B sees `stock = 2 < 3`, gets `updated = 0`, and raises `ValueError` — **zero lost updates, zero overselling**.

### C. Interview Questions and Answers

- **Basic:** *What are `Q` and `F` objects in Django?*
  "`Q` objects wrap SQL `WHERE` conditions so you can combine them with `OR` (`|`), `AND` (`&`), and `NOT` (`~`) instead of only implicit `AND`s in `filter()`. `F` objects reference database column values directly inside queries, allowing you to compare two columns or perform atomic arithmetic on the database server without loading values into Python first."

- **Intermediate:** *How do `F` objects prevent race conditions when updating a counter or inventory?*
  "If you do `obj.stock -= 1; obj.save()` in Python, two concurrent requests can both read `10`, both subtract `1`, and both write `9`—losing one decrement. Using `Product.objects.filter(pk=id, stock__gte=1).update(stock=F('stock') - 1)` sends a single atomic SQL `UPDATE` where the database reads the latest row value under a row lock, verifies the condition, and subtracts `1` in one step. Checking the returned affected-row count also prevents overselling."
  *(Deeper note: For complex multi-step business logic across several tables, pair `transaction.atomic()` with `select_for_update()` — covered in [3.13](#313-transactions-and-select_related--prefetch_related).)*

- **Advanced / Scenario:** *What happens if you assign `F("views") + 1` to a model instance and call `save()`, and then immediately read `obj.views`? What about if you call `obj.save()` a second time?*
  "Immediately after `save()`, `obj.views` in Python still holds the `CombinedExpression` (`F('views') + 1`), not the integer—you have to call `obj.refresh_from_db(fields=['views'])` to load the actual updated number. Worse, if you forget and call `obj.save()` a second time, Django re-applies `views = views + 1` and silently double-increments the counter! That's why `.update()` is safer and clearer for `F()` updates."

### D. Cross-Questions and Answers

- *Why does `Q(a=1) or Q(b=2)` fail to produce a SQL `OR`?*
  "Because Python's `or` keyword evaluates truthiness of the first `Q` object—which is truthy—and simply returns `Q(a=1)` without even looking at `Q(b=2)`. You must use the bitwise operator `|` (and `&`, `~`) which Django overloads on `Q`."
- *Is `F("count") + 1` faster than `select_for_update()`?*
  "For a single-table atomic update, yes—one round-trip `UPDATE` with a brief implicit row lock beats `BEGIN → SELECT FOR UPDATE → UPDATE → COMMIT` (multiple round-trips holding the lock longer). Use `select_for_update()` when Python code must inspect the locked row to decide multiple table mutations."
- *Can you combine `F()` expressions with `NULL` values?*
  "In SQL, `NULL + 1` evaluates to `NULL`. Always ensure nullable numeric columns use `default=0` or wrap with `Coalesce(F('col'), Value(0)) + 1`."

### E. Practical and Scenario-Based Questions

1. **Scenario (Flash Sale Oversell):** During a flash sale, 1,000 users click "Buy" simultaneously on a product with `stock = 50`. Using `if product.stock > 0: product.stock -= 1; product.save()` results in 180 orders created. Fix it.
   - **Approach:** Replace read-modify-write with `rows = Product.objects.filter(pk=pid, stock__gte=qty).update(stock=F("stock") - qty)` inside `transaction.atomic()`, add a PostgreSQL `CheckConstraint(condition=Q(stock__gte=0), name="stock_non_negative")` as a safety net, and only create the `Order` if `rows == 1`.
2. **Scenario (Dynamic Search API):** Build a safe dynamic search filter where clients pass optional `q`, `tags`, `min_price`, `in_stock`.
   - **Approach:** Start with `q_obj = Q()`, incrementally combine `q_obj &= ...` with explicit field allowlists (never pass raw user keys directly into `filter(**request.GET.dict())` to avoid exposing private relation lookups like `author__password__startswith`!).
3. **Scenario (Signal Awareness):** After updating balances with `Wallet.objects.filter(...).update(balance=F("balance") + amt)`, your audit-log `post_save` signal stopped firing. Why?
   - **Approach:** `.update()` runs bulk SQL directly and bypasses `save()` and signals. Write the audit ledger entry explicitly inside the same `transaction.atomic()` service function!

### Short Recap

- **`Q` objects:** Use **`&`, `|`, `~`** (never Python `and`/`or`/`not`) for complex/dynamic `WHERE` logic.
- **`F` objects:** Push column comparisons and atomic math (`SET x = x - 1`) to the DB, preventing lost-update race conditions.
- Guard conditional `F()` updates (e.g., `filter(stock__gte=qty).update(...)`) and check the returned row count to avoid negative balances.
- Calling `save()` with an `F()` attribute leaves the expression object in memory; call `refresh_from_db()` or prefer `.update()`.
- Remember `Q(...)` positional args go **before** keyword args in `.filter()`, and wrap mixed-type `F()` math in `ExpressionWrapper(..., output_field=...)`.

---

## 3.6 Relationships and Database Optimization

### A. Concept and Definition

**Proper Definition:**
Django models express relational database associations via three relationship fields—`ForeignKey` (many-to-one), `OneToOneField` (one-to-one), and `ManyToManyField` (many-to-many)—and provide schema-level indexes/constraints plus QuerySet projection methods (`only`, `defer`, `values`, `values_list`, `iterator`) to minimize I/O, memory, and round-trips.

**Easy Explanation:**
Good schema design defines how tables connect and what happens when a parent row is deleted. Good optimization ensures you create the right indexes, fetch only the columns you need, stream large datasets without blowing RAM, and detect the infamous **N+1 query problem** before it reaches production.

#### The 3 Relationship Fields

| Field | SQL Implementation | When to Use | Key Options |
|---|---|---|---|
| **`ForeignKey`** (Many-to-One) | Column `<name>_id` + FK constraint (auto-indexed by Django!) | An `Order` belongs to one `Customer`; a `Customer` has many `Orders` | `on_delete`, `related_name`, `db_index` (default `True`) |
| **`OneToOneField`** (One-to-One) | Column `<name>_id` + FK + `UNIQUE` constraint | `UserProfile` extends `User` with optional/heavy columns | `on_delete`, `related_name`, `primary_key` |
| **`ManyToManyField`** (Many-to-Many) | Hidden join table `(a_id, b_id)` with unique pair constraint | `Student` ↔ `Course`; `User` ↔ `Role` | `through="Enrollment"` (for extra columns like `enrolled_at`, `role`, `grade`) |

#### `on_delete` Variants (Frequently Asked!)

| Option | Behavior When Parent Is Deleted | Typical Use Case |
|---|---|---|
| `models.CASCADE` | Deletes all child rows too | `OrderItem` when `Order` is deleted |
| `models.PROTECT` | Raises `ProtectedError`, blocks delete | `Order` referencing `Customer` / financial records |
| `models.RESTRICT` | Like `PROTECT`, **except** allows deletion if child is also being deleted via `CASCADE` in the same operation | Complex diamond FK graphs |
| `models.SET_NULL` | Sets FK column to `NULL` (requires `null=True`) | `Document.assigned_to` when a `User` leaves |
| `models.SET_DEFAULT` | Sets FK to `default=...` (requires `default`) | Reassigning tasks to a default queue |
| `models.SET(fn_or_val)` | Sets FK to a value or callable return value | Audit/archive placeholder user |
| `models.DO_NOTHING` | Django does nothing (DB raises integrity error unless DB has custom rules) | Legacy/externally managed DB constraints |

#### Indexes & Constraints
- **`db_index=True`:** Quick single-column B-tree index on a field (note: `primary_key=True`, `unique=True`, and `ForeignKey` already create indexes automatically on PostgreSQL/most DBs).
- **`Meta.indexes`:** Full control over:
  - **Composite indexes:** `Index(fields=["tenant_id", "created_at"])` — **leftmost prefix rule** applies (`tenant_id` alone uses it; `created_at` alone does not!).
  - **Partial indexes:** `Index(fields=["created_at"], condition=Q(status="pending"), name="idx_pending_created")` — tiny, blazing-fast index for active queues.
  - **GIN / Hash / Functional indexes** (PostgreSQL): e.g., `GinIndex` for `JSONField` or full-text search.
- **`Meta.constraints`:** Enforces integrity inside the DB (`UniqueConstraint` including conditional unique constraints, `CheckConstraint`).

#### QuerySet Projection & Memory Tools

| Method | Returns | Effect / Trade-off |
|---|---|---|
| `only("id", "name")` | Model instances (deferred others) | Loads only listed columns; **TRAP:** accessing a deferred field triggers 1 extra SQL query per row (N+1)! |
| `defer("big_json", "body")` | Model instances (excludes listed) | Skips heavy blobs unless accessed; same lazy-load N+1 trap if accessed in a loop |
| `values("id", "name")` | `QuerySet` of `dict`s | No model-instance overhead; fast for JSON/reporting/grouping |
| `values_list("id", flat=True)` | `QuerySet` of tuples (or scalars with `flat=True`) | Minimal memory, ideal for ID lists |
| `iterator(chunk_size=1000)` | Generator of model instances | Disables `_result_cache`; constant RAM for batch scripts/exports |

#### The N+1 Query Problem & Detection
- **What it is:** 1 query fetches `N` parent rows, then inside a loop (or DRF serializer!) accessing a related object (`order.customer.name` or `order.items.all()`) triggers **1 query per row**, totaling **`1 + N` queries**. With `N = 500`, one API endpoint fires **501 DB round-trips**!
- **Detection tools:**
  1. **`django-debug-toolbar`** (local dev): Shows exact query count, duplicate queries, and stack traces per request.
  2. **`self.assertNumQueries(N)` / `pytest-django`'s `django_assert_num_queries`:** Locks query counts in automated tests so N+1 regressions fail CI immediately!
  3. **Logging / APM:** `django.db.backends` logger, Sentry Performance, OpenTelemetry, `nplusone` package (auto-warns on N+1 in dev/test).
- **Fix:** `select_related()` (FK / OneToOne) and `prefetch_related()` / `Prefetch()` (reverse FK / M2M) — deep dive with SQL in [3.13](#313-transactions-and-select_related--prefetch_related).

### B. Practical Example

```python
from django.db import models
from django.db.models import Q

class Organization(models.Model):
    name = models.CharField(max_length=120)

class User(models.Model):
    email = models.EmailField(unique=True)

class Membership(models.Model):  # Explicit M2M "through" model
    ROLE_CHOICES = [("owner", "Owner"), ("member", "Member")]
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="memberships")
    org = models.ForeignKey(Organization, on_delete=models.CASCADE, related_name="memberships")
    role = models.CharField(max_length=16, choices=ROLE_CHOICES, default="member")
    joined_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["user", "org"], name="uniq_user_org"),
        ]
        indexes = [
            models.Index(
                fields=["org", "role"],
                condition=Q(role="owner"),
                name="idx_org_owners_partial",
            ),
        ]

class OrgWithMembers(models.Model):
    title = models.CharField(max_length=120)
    members = models.ManyToManyField(
        User,
        through="Membership",  # Custom join table with extra metadata!
        related_name="joined_orgs",
    )
```

```python
# Test catching N+1 regressions automatically in CI
from django.test import TestCase

class OrderAPITest(TestCase):
    def test_order_list_has_constant_query_count(self):
        # Create 20 orders in setup...
        with self.assertNumQueries(2):  # e.g. 1 COUNT + 1 SELECT...JOIN (or 1 SELECT + 1 prefetch)
            res = self.client.get("/api/orders/")
        self.assertEqual(res.status_code, 200)
```

```python
# Fast, memory-safe projection examples
active_ids = list(User.objects.filter(is_active=True).values_list("id", flat=True))
summaries = User.objects.only("id", "email").iterator(chunk_size=1000)
for u in summaries:
    # Accessing u.email = 0 extra queries; accessing a deferred field triggers 1 query PER ROW!
    send_digest(u.id, u.email)
```

**Line-by-line explanation of key lines:**
- `through="Membership"`: Replaces Django's implicit two-column join table with a real model storing `role` and `joined_at`. (Note: with a custom `through` model, you create rows via `Membership.objects.create(...)` instead of `.add()`, unless extra fields have defaults or `through_defaults` is passed.)
- `UniqueConstraint(fields=["user", "org"])`: Guarantees a user cannot join the same org twice—even under race conditions.
- `Index(fields=["org", "role"], condition=Q(role="owner"))`: Partial index keeps only owner rows in the B-tree, saving disk and write overhead.
- `self.assertNumQueries(2)`: Fails the test if someone later adds an un-prefetched field inside a serializer and query count jumps from `2` to `22`.
- `values_list("id", flat=True)`: Returns flat IDs `[1, 2, 3]` instead of tuples `[(1,), (2,), (3,)]` or heavy model objects.

### C. Interview Questions and Answers

- **Basic:** *What are the three relationship types in Django, and when do you use a `through` model with `ManyToManyField`?*
  "Django provides `ForeignKey` for many-to-one, `OneToOneField` for one-to-one, and `ManyToManyField` for many-to-many relationships. By default, `ManyToManyField` creates a hidden join table with just the two foreign keys. Whenever the relationship itself carries extra data—like a user's `role`, `joined_at` timestamp, or `status` in an organization—I define an explicit `through` model so I can store those columns, add constraints, and query the join table directly."

- **Intermediate:** *What is the N+1 query problem, how does it happen in Django/DRF, and how do you catch it?*
  "N+1 happens when one query fetches `N` rows and then a loop or DRF serializer triggers an additional query for each row to fetch a related object or deferred column—so 100 items generate 101 queries. I catch it during development with `django-debug-toolbar` and lock it down in automated tests using `assertNumQueries` or `django_assert_num_queries` so any regression breaks CI. I fix it with `select_related()` for single-value relations and `prefetch_related()` for multi-value relations."

- **Advanced / Scenario:** *What is the trap with `only()` / `defer()`, and when would you pick `values()` instead?*
  "`only()` and `defer()` still return model instances, and accessing any field that wasn't fetched triggers a lazy single-row `SELECT` per object—turning a single optimization into a massive N+1 bug. That often happens when a model method or serializer reads a deferred field unexpectedly. For read-only endpoints, exports, or aggregations where I don't need model methods, `values()` or `values_list()` is safer and noticeably faster because it skips model instantiation and returns plain dicts or tuples."

### D. Cross-Questions and Answers

- *What happens if you use `on_delete=models.CASCADE` on a `User` who has financial `Invoice` records?*
  "Deleting the user would wipe out their invoices, violating accounting and audit requirements. For financial or legal records, use `on_delete=models.PROTECT` (or soft-delete the user by setting `is_active=False` and anonymizing PII while keeping invoices intact)."
- *Does every field need an index?*
  "No. Indexes speed up reads (`WHERE`, `JOIN`, `ORDER BY`), but every extra index slows down `INSERT`, `UPDATE`, and `DELETE` and consumes disk/RAM. Index high-selectivity columns used in frequent filters/joins, and use composite or partial indexes matched to real query plans (`EXPLAIN ANALYZE`)."
- *How do you index a JSON key lookup or case-insensitive `email` lookup on PostgreSQL?*
  "Use a `GinIndex` for general `JSONField` containment queries, or a functional index like `Index(Lower('email'), name='idx_user_email_lower')` (or `UniqueConstraint(Lower('email'), ...)` for case-insensitive uniqueness)."

### E. Practical and Scenario-Based Questions

1. **Scenario (Production Slowdown):** An API listing 500 chat sessions takes 3.2 seconds and DB CPU is at 90%. Logs show 501 identical `SELECT ... FROM users WHERE id = %s` queries. Fix & prevent.
   - **Approach:** Add `.select_related("owner")` in the ViewSet's `get_queryset()`. Add an `assertNumQueries` test with at least 2 vs 10 records to confirm query count stays `O(1)` regardless of row count.
2. **Scenario (Index Planning):** A multi-tenant SaaS queries `WHERE tenant_id = ? AND status = ? ORDER BY created_at DESC LIMIT 20` on a 20M-row table. Which index should you create?
   - **Approach:** A composite B-tree index `Index(fields=["tenant_id", "status", "-created_at"], name="idx_tenant_status_created")` (equality columns first, sort column last)—or partial indexes if one status (like `'pending'`) dominates active queries. Verify with `EXPLAIN (ANALYZE, BUFFERS)` (see [Phase 5: Databases & Backend Engineering](./phase-5-database-backend.md)).
3. **Scenario (Over-fetching):** A table has a 200KB `extracted_text` column queried only on the detail endpoint, not the list endpoint. How do you optimize list endpoints?
   - **Approach:** Call `.defer("extracted_text")` (or `.only(...)` / `.values(...)`) on the list queryset and use a dedicated lightweight `ListSerializer` so neither Postgres nor Python touches that column until detail view.

### Short Recap

- Use **`PROTECT`** for financial/audit FKs, **`SET_NULL`** for optional ownership, **`CASCADE`** for true owned children, and **`through`** models for M2M metadata.
- Add **composite indexes** (equality cols first, range/sort last) and **partial indexes**; never over-index write-heavy tables.
- **`only()`/`defer()`** can cause N+1 if you touch a deferred field in a loop; **`values()`/`values_list()`** skips model overhead for read-only payloads.
- **`iterator(chunk_size=...)`** disables QuerySet caching so batch jobs use constant RAM.
- Catch **N+1 queries** with `django-debug-toolbar` in dev and `assertNumQueries` in CI tests.

---

## 3.7 Serializers and Validators

### A. Concept and Definition

**Proper Definition:**
A DRF **Serializer** translates complex Python/Django data types (like `Model` instances and `QuerySet`s) into native Python primitives ready for JSON rendering (**serialization**), and parses/validates incoming JSON payloads back into validated Python dicts or model instances (**deserialization**).

**Easy Explanation:**
Think of a serializer as a strict customs officer at the edge of your API.
- **Going out (DB → Client):** Converts Django objects into clean JSON and hides private fields (like `password_hash`).
- **Coming in (Client → DB):** Checks types, required fields, custom rules, and cross-field rules before anything touches your models or database.

#### `Serializer` vs `ModelSerializer`

| Feature | `serializers.Serializer` | `serializers.ModelSerializer` |
|---|---|---|
| Field definitions | Declared explicitly one by one | Auto-generated from the Django `Model` |
| Validators | Added manually | Auto-adds `UniqueValidator`, `max_length`, etc. from model |
| `create()` / `update()` | Must implement yourself | Built-in default implementations |
| Best for | Custom endpoints (login, password reset, AI prompt requests, non-model data, strict DTOs) | Standard CRUD resources closely tied to a single model |
| Risk | More boilerplate | Easy to expose unintended fields if you carelessly use `fields = "__all__"` |

#### Complete Serializer Validation Flow (Internal Working)

```text
Incoming JSON dict  ──►  serializer = OrderSerializer(data=request.data)
                              │
                              ▼
                  serializer.is_valid(raise_exception=True)
                              │
              ┌───────────────▼────────────────┐
              │    1. to_internal_value(data)  │
              │       For each writable field: │
              │       • field.get_value()      │
              │       • field.run_validation() │
              │         ├─ empty/null/required │
              │         ├─ field.to_internal_value() (type conversion)
              │         └─ field.validators    (built-in + custom validators=[...])
              │       • validate_<field_name>(value)
              └───────────────┬────────────────┘
                              │  (collects field errors)
                              ▼
              ┌────────────────────────────────┐
              │ 2. Serializer-level validators │
              │    (Meta.validators: e.g.      │
              │     UniqueTogetherValidator)   │
              └───────────────┬────────────────┘
                              │
                              ▼
              ┌────────────────────────────────┐
              │ 3. validate(attrs)             │
              │    Cross-field validation      │
              │    (e.g. end_date > start_date)│
              └───────────────┬────────────────┘
                              │
                 ┌────────────┴────────────┐
                 ▼ (errors)                ▼ (valid)
     serializer.errors / 400      serializer.validated_data
                                           │
                                           ▼
                                  serializer.save(**extra)
                                    ├─ no instance ──► create(validated_data)
                                    └─ has instance ──► update(instance, validated_data)
```

*(Note: DRF **does NOT** call `model.full_clean()` automatically during `ModelSerializer.save()`! Model-level `clean()` logic only runs in Django Admin/Forms or if you call it explicitly.)*

#### Key Features You Must Know
- **`read_only=True`:** Included in output JSON, ignored on input (e.g., `id`, `created_at`, `status`).
- **`write_only=True`:** Accepted on input, never returned in output (e.g., `password`, `api_secret`).
- **`source="..."`:** Maps a field name to a different attribute, dotted relation path (`source="customer.email"`), or model method (`source="get_full_name"`).
- **`SerializerMethodField`:** Always read-only; calls `get_<field_name>(self, obj)`. **Warning:** easy source of N+1 queries if it hits DB relations that weren't prefetched!
- **Nested serializers:**
  - Read-only nested output works out of the box (`customer = CustomerSummarySerializer(read_only=True)`).
  - Writable nested serializers require **custom `create()` / `update()`** (DRF raises `AssertionError` otherwise!). Often cleaner in APIs to accept `customer_id = PrimaryKeyRelatedField(write_only=True, source="customer")` on write and return nested `customer` on read.
- **`context`:** Extra dictionary passed into serializer (e.g., `{"request": request}`); DRF generic views pass `request`, `format`, and `view` automatically, whereas manual instantiation inside `APIView` or another view requires passing `context={"request": request}` explicitly!

#### Common Mistakes
- Using `fields = "__all__"` on user/sensitive models (accidentally exposing `is_staff`, `password`, or internal flags — mass assignment vulnerability!).
- Accessing `serializer.data` before `is_valid()` on deserialization, or forgetting `many=True` for querysets.
- Doing DB queries inside `SerializerMethodField` for list views (causes N+1!).
- Assuming `partial=True` skips `validate()`—it only skips `required=True` checks for omitted fields, so inside `validate(attrs)` always guard with `attrs.get("field", getattr(self.instance, "field", None))`.

### B. Practical Example

```python
from decimal import Decimal
from django.db import transaction
from rest_framework import serializers
from orders.models import Order, OrderItem

def validate_positive(value: Decimal) -> None:
    if value <= 0:
        raise serializers.ValidationError("Value must be greater than zero.")


class OrderItemSerializer(serializers.ModelSerializer):
    product_sku = serializers.CharField(source="product.sku", read_only=True)

    class Meta:
        model = OrderItem
        fields = ["id", "product", "product_sku", "quantity", "unit_price"]
        read_only_fields = ["id"]


class OrderSerializer(serializers.ModelSerializer):
    # Read: nested summary | Write: explicit items list
    items = OrderItemSerializer(many=True)
    customer_email = serializers.EmailField(source="customer.email", read_only=True)
    item_count = serializers.SerializerMethodField()
    promo_code = serializers.CharField(write_only=True, required=False, allow_blank=True)
    discount = serializers.DecimalField(
        max_digits=10, decimal_places=2, default=Decimal("0.00"), validators=[validate_positive]
    )

    class Meta:
        model = Order
        fields = [
            "id", "customer_email", "status", "total_amount",
            "discount", "promo_code", "items", "item_count", "created_at",
        ]
        read_only_fields = ["id", "status", "created_at"]

    def get_item_count(self, obj: Order) -> int:
        # Uses prefetched cache when view calls prefetch_related("items")!
        return len(obj.items.all())

    def validate_discount(self, value: Decimal) -> Decimal:
        # Field-level validation (runs after field validators)
        if value > Decimal("1000.00"):
            raise serializers.ValidationError("Discount cannot exceed 1000.00.")
        return value

    def validate(self, attrs: dict) -> dict:
        # Object-level / cross-field validation
        discount = attrs.get("discount", getattr(self.instance, "discount", Decimal("0.00")))
        total = attrs.get("total_amount", getattr(self.instance, "total_amount", Decimal("0.00")))
        if discount > total:
            raise serializers.ValidationError({"discount": "Discount cannot exceed total amount."})
        return attrs

    def create(self, validated_data: dict) -> Order:
        items_data = validated_data.pop("items")
        validated_data.pop("promo_code", None)
        user = self.context["request"].user

        with transaction.atomic():
            order = Order.objects.create(customer=user, **validated_data)
            OrderItem.objects.bulk_create([
                OrderItem(order=order, **item) for item in items_data
            ])
        return order
```

**Line-by-line explanation of key lines:**
- `product_sku = serializers.CharField(source="product.sku", read_only=True)`: Traverses the FK cleanly; view must `select_related("items__product")` to avoid N+1.
- `len(obj.items.all())` inside `get_item_count`: Uses `len(...all())` instead of `.count()`! Calling `.count()` hits the DB **even if `items` was already prefetched**, whereas `len(obj.items.all())` reuses the prefetch cache.
- `validate_discount` → `validate`: Field-level validation runs first (inside `to_internal_value`), then cross-field `validate(attrs)`.
- `getattr(self.instance, ...)`: Safely supports `PATCH` (`partial=True`) updates where only some fields are sent.
- `validated_data.pop("items")` + `transaction.atomic()`: Writable nested serializers require custom `create()`; wrapping in a transaction ensures partial failures don't leave orphan orders.

### C. Interview Questions and Answers

- **Basic:** *What is the difference between `Serializer` and `ModelSerializer`?*
  "`ModelSerializer` automatically inspects a Django model to generate fields, basic validators, and default `create()` and `update()` methods—making it ideal for standard CRUD endpoints. A plain `Serializer` requires declaring every field manually, which is better when the API shape doesn't map cleanly to one model—such as login requests, webhooks, search parameters, or LLM prompt payloads."

- **Intermediate:** *Explain the exact order of execution when `serializer.is_valid()` and `serializer.save()` are called.*
  "When `is_valid()` runs, DRF first calls `to_internal_value()` on each writable field: converting types, checking `required`/`null`, running field-level `validators=[...]`, and executing any `validate_<field_name>()` method. After all fields succeed, DRF runs serializer-level `Meta.validators` (like `UniqueTogetherValidator`) and then `validate(attrs)` for cross-field rules. If everything passes, the cleaned dictionary is available in `validated_data`. Calling `serializer.save()` then invokes `create()` if no instance was passed, or `update()` if an existing instance was passed."
  *(Deeper note: DRF intentionally skips `model.full_clean()`, so validation rules must live in serializer validators, service checks, and DB constraints.)*

- **Advanced / Scenario:** *Why can `SerializerMethodField` silently destroy API performance, and how do you avoid it?*
  "In a list endpoint returning 100 items, `get_<field>(self, obj)` runs 100 times. If it executes a query like `obj.items.count()` or accesses an un-prefetched FK `obj.customer.name`, it fires 100 extra SQL queries. To prevent that, I compute counts or flags in the queryset using `annotate()`/`Exists()`/`Subquery`, or use `select_related()`/`prefetch_related()` in the view and call `len(obj.items.all())` instead of `.count()`, and protect the endpoint with `assertNumQueries`."

### D. Cross-Questions and Answers

- *What happens if you pass `partial=True` to a serializer during a `PATCH` request?*
  "DRF skips the `required` check for fields omitted from `request.data`, so clients can send just `{"status": "cancelled"}`. However, type checks, field validators, `validate_<field>`, and `validate()` still run—so `validate()` must fall back to `self.instance` for missing keys."
- *How do you return different schemas for read vs write (e.g., accept `role_id` on `POST`, return nested `role` object on `GET`)?*
  "Either define two fields—`role = RoleSerializer(read_only=True)` and `role_id = PrimaryKeyRelatedField(queryset=Role.objects.all(), source="role", write_only=True)`—or use separate `OrderCreateSerializer` and `OrderReadSerializer` chosen inside the view's `get_serializer_class()`. Separate serializers are cleaner when endpoints diverge."
- *Does passing extra kwargs like `serializer.save(owner=request.user)` bypass validation?*
  "Yes, kwargs passed to `save()` are merged directly into `validated_data` right before `create()`/`update()`, skipping validators. That is intentional so server-controlled fields like `owner` or `tenant` cannot be spoofed by client JSON."

### E. Practical and Scenario-Based Questions

1. **Scenario (Security Vulnerability):** A `UserProfileSerializer` uses `fields = "__all__"`. A user sends `PATCH /api/me/` with `{"is_staff": true, "subscription_tier": "enterprise"}` and upgrades themselves! Fix it.
   - **Approach:** Classic mass-assignment bug. Never use `fields = "__all__"`. Explicitly allowlist `fields`, mark internal/privileged fields `read_only=True` (or omit them entirely), and set server-owned attributes only in the view/service layer.
2. **Scenario (Context Error):** You manually instantiate `UserSerializer(user)` inside a plain `APIView`, and `HyperlinkedIdentityField` or `get_avatar_url()` crashes with `KeyError: 'request'`. Why?
   - **Approach:** Only `GenericAPIView` / `ViewSet` auto-populates `context={"request": request}`. In plain `APIView` or Celery/services, pass `context={"request": request}` explicitly.
3. **Scenario (Validation Performance):** Validating a list of 5,000 items with `Serializer(data=items, many=True)` is slow because a `SlugRelatedField` or custom validator runs 1 DB query per item. Fix it.
   - **Approach:** Override `ListSerializer.validate()` (or validate IDs in one batch query `Product.objects.filter(id__in=ids)`) and pass the prefetched lookup dict through `context` or custom `to_internal_value()`.

### Short Recap

- Validation flow: **`is_valid()` → `to_internal_value()` (type + `validators`) → `validate_<field>()` → `Meta.validators` → `validate(attrs)` → `save()` (`create`/`update`)**.
- **`ModelSerializer`** reduces CRUD boilerplate; plain **`Serializer`** suits non-model DTOs.
- **Never use `fields = "__all__"`**—explicitly declare `fields`, `read_only_fields`, and `write_only=True`.
- Writable nested serializers require custom **`create()` / `update()`** (wrap in `transaction.atomic()`).
- Inside `SerializerMethodField`, watch out for N+1s (`len(obj.rel.all())` reuses prefetch cache; `.count()` re-queries!).

---

## 3.8 `APIView`, `GenericAPIView`, and `ViewSets`

### A. Concept and Definition

**Proper Definition:**
DRF provides layered class-based views with increasing abstraction:
- **`APIView`:** The lowest-level DRF view extending Django's `View` with request parsing, authentication, permissions, throttling, renderers, and exception handling.
- **`GenericAPIView`:** Extends `APIView` with standard data-access hooks (`queryset`, `serializer_class`, `get_object()`, `filter_queryset()`, pagination) designed to pair with **Mixins**.
- **`ViewSet` / `ModelViewSet`:** Combines multiple resource actions (`list`, `retrieve`, `create`, `update`, `partial_update`, `destroy`) into a single class mapped to URLs automatically by **Routers**.

**Easy Explanation:**
- **`APIView`** = manual gearbox (total control, you write `get()`, `post()`, pagination, lookup yourself).
- **`GenericAPIView` + Mixins** = semi-automatic (plug in `ListModelMixin`, `CreateModelMixin`, or concrete views like `ListCreateAPIView`).
- **`ModelViewSet` + Router** = full automatic (5 lines of code gives you all standard CRUD routes + filtering + pagination).

#### Comparison Table: `APIView` vs `GenericAPIView` vs `ViewSet` vs `ModelViewSet`

| Dimension | `APIView` | `GenericAPIView` (+ Mixins) | `ViewSet` | `ModelViewSet` |
|---|---|---|---|---|
| HTTP method names | `get()`, `post()`, `put()`, `patch()`, `delete()` | Same (`get()`, `post()`, …) or concrete (`ListCreateAPIView`) | Action names (`list()`, `retrieve()`, `create()`, …) | Action names pre-implemented |
| Auto `queryset` / `serializer_class` / pagination / filters | No (manual) | **Yes** | No (plain `APIView` base) | **Yes** (inherits `GenericAPIView` + all 5 CRUD mixins) |
| URL routing | Manual `path()` | Manual `path()` | `Router` (`DefaultRouter` / `SimpleRouter`) | `Router` |
| `@action` decorator support | No | No | **Yes** | **Yes** |
| Boilerplate | High | Medium | Medium | Very low |
| Best for | Webhooks, health checks, login/logout, AI chat endpoints, non-CRUD actions | Custom subsets (e.g., list + create only), endpoints needing custom behavior with DRF helpers | Non-model resources grouped under one router prefix | Standard CRUD resources over a Django model |

#### DRF's 5 Built-In Mixins & Concrete Generic Views
- **`ListModelMixin`** (`list()` → `GET /items/`)
- **`CreateModelMixin`** (`create()` → `POST /items/`)
- **`RetrieveModelMixin`** (`retrieve()` → `GET /items/{id}/`)
- **`UpdateModelMixin`** (`update()` / `partial_update()` → `PUT`/`PATCH /items/{id}/`)
- **`DestroyModelMixin`** (`destroy()` → `DELETE /items/{id}/`)
- Pre-combined concrete views: `ListAPIView`, `RetrieveAPIView`, `ListCreateAPIView`, `RetrieveUpdateDestroyAPIView`, etc.

#### Routers & `@action`
- **`SimpleRouter`:** Generates standard list & detail routes without an API root view or format suffixes.
- **`DefaultRouter`:** Same as `SimpleRouter`, plus an auto-generated browsable API root view (`/api/`) and optional `.json` suffix routes.
- **`@action(detail=True/False, methods=["post"], url_path="...")`:** Adds custom endpoints directly onto a ViewSet:
  - `detail=False` → `/api/orders/export/` (collection action).
  - `detail=True` → `/api/orders/{pk}/cancel/` (single-object action; `self.get_object()` runs object permissions!).

#### Common Mistakes
- Using `ModelViewSet` when you only want `GET` + `POST` — accidentally exposing `DELETE` and `PUT` to clients! (Fix: inherit `ReadOnlyModelViewSet` or compose only needed mixins with `GenericViewSet`.)
- Putting static filtered queries on `queryset = Order.objects.filter(created_at__gte=timezone.now())` at class definition time — evaluated once at import! Always compute dynamic/per-user queries inside **`get_queryset(self)`**.
- Overriding `list()` / `retrieve()` completely without calling `self.filter_queryset()` / `self.paginate_queryset()`, accidentally disabling pagination and filters.

### B. Practical Example

```python
from rest_framework import mixins, permissions, status, viewsets
from rest_framework.decorators import action
from rest_framework.response import Response
from rest_framework.routers import DefaultRouter
from rest_framework.views import APIView
from orders.models import Order
from orders.serializers import OrderReadSerializer, OrderWriteSerializer

# 1. APIView: ideal for non-CRUD RPC / webhook / AI endpoint
class StripeWebhookView(APIView):
    permission_classes = [permissions.AllowAny]  # Verified via Stripe signature instead

    def post(self, request):
        sig = request.headers.get("Stripe-Signature")
        # verify_stripe_event(request.body, sig) ...
        return Response({"received": True}, status=status.HTTP_200_OK)


# 2. ModelViewSet: full CRUD + dynamic queryset/serializer + custom @action
class OrderViewSet(viewsets.ModelViewSet):
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        # Evaluated per request! Scoped to user + optimized with select_related/prefetch_related
        return (
            Order.objects.filter(customer=self.request.user)
            .select_related("customer")
            .prefetch_related("items__product")
            .order_by("-created_at")
        )

    def get_serializer_class(self):
        if self.action in ("create", "update", "partial_update"):
            return OrderWriteSerializer
        return OrderReadSerializer

    def perform_create(self, serializer):
        serializer.save(customer=self.request.user)

    @action(detail=True, methods=["post"], url_path="cancel")
    def cancel(self, request, pk=None):
        order = self.get_object()  # Runs get_queryset() + check_object_permissions()!
        if order.status != "pending":
            return Response(
                {"detail": "Only pending orders can be cancelled."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        order.status = "cancelled"
        order.save(update_fields=["status"])
        return Response({"status": order.status})


# 3. Custom ViewSet with ONLY List + Retrieve + Create (no DELETE/PUT exposed!)
class AuditLogViewSet(
    mixins.ListModelMixin,
    mixins.RetrieveModelMixin,
    mixins.CreateModelMixin,
    viewsets.GenericViewSet,
):
    pass


# urls.py
router = DefaultRouter()
router.register("orders", OrderViewSet, basename="order")
# Generates:
#   GET/POST        /orders/
#   GET/PUT/PATCH/DELETE /orders/{pk}/
#   POST            /orders/{pk}/cancel/
```

**Line-by-line explanation of key lines:**
- `APIView` for `StripeWebhookView`: No model queryset or CRUD convention applies; explicit `post()` keeps control crisp.
- `get_queryset(self)`: Runs fresh on every request, isolates tenant/user data, and attaches `select_related`/`prefetch_related`.
- `get_serializer_class(self)`: Uses `self.action` (set by the router) to pick lightweight/strict write vs nested read serializers.
- `perform_create(self, serializer)`: Injects `customer=self.request.user` server-side so users cannot forge another customer's ID.
- `self.get_object()` inside `@action(detail=True)`: Handles `404` lookup, `queryset` scoping, **and** `has_object_permission()` checks.
- `basename="order"`: Required when `queryset` is not declared as a class attribute (since `get_queryset()` is used).

### C. Interview Questions and Answers

- **Basic:** *When should you use `APIView` versus `ModelViewSet`?*
  "I use `ModelViewSet` with a router for standard model-backed CRUD APIs because it gives me list, retrieve, create, update, and delete with pagination and filtering in very little code. I use `APIView` for custom, non-CRUD operations—like webhooks, login/logout, analytics summaries, or AI inference endpoints—where CRUD conventions just get in the way. For partial CRUD like read-only or list-plus-create endpoints, I use concrete generic views like `ListCreateAPIView` or `GenericViewSet` with specific mixins."

- **Intermediate:** *What does `ModelViewSet` inherit from, and how does a DRF router map HTTP verbs to ViewSet methods?*
  "`ModelViewSet` inherits from all five CRUD mixins (`Create`, `List`, `Retrieve`, `Update`, `Destroy`) plus `GenericViewSet`, which itself inherits from `ViewSetMixin` and `GenericAPIView`. `ViewSetMixin.as_view()` takes an action map from the router—so `GET` on `/orders/` maps to `list`, `POST` on `/orders/` maps to `create`, `GET` on `/orders/{pk}/` maps to `retrieve`, `PUT` maps to `update`, `PATCH` maps to `partial_update`, and `DELETE` maps to `destroy`."

- **Advanced / Scenario:** *What happens if you accidentally put `queryset = Model.objects.filter(date=timezone.now().date())` as a class attribute instead of overriding `get_queryset()`?*
  "The class attribute is evaluated once when Django imports the module, so `timezone.now().date()` freezes at the deploy date! Even for regular querysets without dates, `GenericAPIView.get_queryset()` calls `.all()` to clone it per request—so non-dynamic querysets work safely—but anything user-specific, tenant-scoped, or time-dependent must go inside `get_queryset()`."

### D. Cross-Questions and Answers

- *What is the difference between `SimpleRouter` and `DefaultRouter`?*
  "`DefaultRouter` adds an auto-generated API root endpoint listing all registered URLs and adds optional format-suffix patterns (like `.json`). In production JSON-only APIs, teams often prefer `SimpleRouter` if they don't want an exposed root index."
- *Can you override permissions only for one `@action` inside a `ViewSet`?*
  "Yes—either pass `permission_classes=[IsAdminUser]` directly into `@action(detail=True, methods=["post"], permission_classes=[...])`, or override `get_permissions(self)` inspecting `self.action`."
- *Why do `get_object()` calls matter in `@action(detail=True)`?*
  "If you query `Order.objects.get(pk=pk)` manually inside an action, you bypass `get_queryset()` tenant scoping and skip DRF's `has_object_permission()` checks—which easily creates an IDOR (Insecure Direct Object Reference) vulnerability."

### E. Practical and Scenario-Based Questions

1. **Scenario (Security Audit):** A security review finds `DELETE /api/users/42/` works even though the team only intended `GET` and `PATCH`. Why?
   - **Approach:** Developer used `ModelViewSet`, which exposes all 6 actions by default. Switch to `mixins.RetrieveModelMixin, mixins.UpdateModelMixin, viewsets.GenericViewSet` (or `RetrieveUpdateAPIView`) or explicitly set `http_method_names = ["get", "patch", "head", "options"]`.
2. **Scenario (Multi-Tenant Isolation):** A ViewSet allows users from Tenant A to view Tenant B's documents by guessing integer IDs. Fix it.
   - **Approach:** Filter `get_queryset()` by `tenant=self.request.user.tenant`, switch public IDs to `UUIDField` where helpful, enforce `has_object_permission()`, and add automated cross-tenant 404 tests.
3. **Scenario (API Design):** You have an `OrderViewSet` and need `POST /api/orders/{id}/refund/` plus `GET /api/orders/daily-stats/`. Where do they belong?
   - **Approach:** `refund` belongs as `@action(detail=True, methods=["post"])` because it acts on a single order; `daily-stats` belongs as `@action(detail=False, methods=["get"], url_path="daily-stats")` (or a dedicated `APIView` if analytics grow complex).

### Short Recap

- **`APIView`** = manual HTTP methods for non-CRUD; **`GenericAPIView` + Mixins** = reusable partial CRUD; **`ModelViewSet` + Router** = full CRUD.
- Never expose unwanted verbs via `ModelViewSet`—compose only needed mixins with **`GenericViewSet`**.
- Use **`get_queryset()`**, **`get_serializer_class()`**, and **`get_permissions()`** for dynamic per-request behavior (avoid static dates/user filters on class attributes).
- Always call **`self.get_object()`** inside `@action(detail=True)` to enforce scoping and object-level permissions (prevent IDOR).

---

## 3.9 Authentication and JWT

### A. Concept and Definition

**Proper Definition:**
- **Authentication** verifies *who* the caller is (identity), producing `request.user` and `request.auth`.
- **Authorization** verifies *what* that authenticated caller is allowed to do (permissions).
- **JWT (JSON Web Token, RFC 7519)** is a compact, URL-safe, digitally signed token format (`header.payload.signature`) that carries identity claims so servers can verify requests **statelessly** without hitting the database on every call.

#### Authentication vs Authorization Table

| Aspect | Authentication (`AuthN`) | Authorization (`AuthZ`) |
|---|---|---|
| Question answered | **"Who are you?"** | **"What are you allowed to access/do?"** |
| Runs when (in DRF) | First (inside `APIView.initial()`) | Second (right after authentication) |
| DRF mechanism | `authentication_classes` | `permission_classes` |
| Failure status code | **`401 Unauthorized`** *(or `403` in SessionAuth without `WWW-Authenticate` header)* | **`403 Forbidden`** |
| Example | Verifying a JWT signature or session cookie | Checking `user.is_staff` or `obj.owner == request.user` |

#### Session Auth vs DRF Token Auth vs JWT

| Dimension | Session Authentication | DRF Token Auth (`authtoken`) | JWT (`simplejwt`) |
|---|---|---|---|
| State stored on server | Yes (DB / Redis session row) | Yes (`authtoken_token` DB table) | **No** (stateless verification via signature) |
| DB lookup per request | Yes (session + user) | Yes (token + user) | Optional (only if you look up `User`; signature check is CPU-only) |
| Revocation / logout | Instant (delete session row) | Instant (delete token row) | Harder! Access token stays valid until expiry (mitigate with short TTL + refresh blacklist) |
| Best for | Server-rendered apps, same-origin SPAs (with `HttpOnly` + CSRF) | Simple internal/service APIs, low complexity | Stateless APIs, mobile apps, SPAs, microservices |
| CSRF risk | **Yes** (cookies sent automatically → requires CSRF token) | No (sent in `Authorization` header) | No if in `Authorization: Bearer` header *(Yes if stored in cookies!)* |
| Scalability across services | Requires shared session store (Redis) | Requires auth DB/RPC check | **Excellent** (services verify public key locally with RS256/ES256!) |

#### JWT Structure: `header.payload.signature`
Every JWT is three **Base64URL-encoded** parts separated by dots (`.`):
1. **Header:** Algorithm & token type — e.g., `{"alg": "HS256", "typ": "JWT"}` (or `RS256` asymmetric for multi-service!).
2. **Payload (Claims):** Data about the user & token metadata — e.g., `{"token_type": "access", "exp": 1735296000, "iat": 1735295100, "jti": "9f2a...", "user_id": 42}`.
   - **CRITICAL:** Payload is **Base64URL-encoded, NOT encrypted!** Anyone with the token can decode and read it. **Never put passwords, PII, API keys, or secrets in a JWT payload.**
3. **Signature:** `HMACSHA256(base64Url(header) + "." + base64Url(payload), SECRET_KEY)` (or RSA private-key signature for `RS256`). Proves the token was issued by your server and **was not tampered with**.

#### Access Token vs Refresh Token Table

| Feature | Access Token | Refresh Token |
|---|---|---|
| Purpose | Sent on every API request to access protected endpoints | Sent **only** to the refresh endpoint to mint a new access token |
| Lifetime (TTL) | **Short** (5–15 minutes) | **Long** (1–7–30 days) |
| Exposure | Higher (attached to every request) | Lower (used rarely; store in `HttpOnly; Secure; SameSite` cookie on web) |
| Revocation | Relies on short TTL | Tracked in blacklist / DB on logout & rotation |
| Risk if stolen | Attacker has brief window | High — mitigated by **rotation + reuse detection + blacklist** |

#### Complete JWT Authentication Flow (`djangorestframework-simplejwt`)

```text
1. LOGIN: POST /api/token/  {email, password}
   ──► Server verifies password hash (PBKDF2/Argon2)
   ──► Returns {access (15m), refresh (7d)}

2. AUTHENTICATED CALL: GET /api/orders/
   Header: Authorization: Bearer <access_token>
   ──► SimpleJWT checks signature (HS256/RS256), token_type == "access", and exp > now
   ──► Sets request.user = User(id=user_id)  (or stateless JWTUser with JWTStatelessUserAuthentication)
   ──► DRF runs permissions → view returns 200 OK

3. EXPIRY: Access token expires after 15 min
   ──► Next API call returns 401 Unauthorized ("token_not_valid")

4. REFRESH + ROTATION: POST /api/token/refresh/  {refresh: <old_refresh>}
   ──► Validates signature, exp, AND checks old jti is NOT blacklisted
   ──► Issues NEW access token + NEW refresh token (ROTATE_REFRESH_TOKENS=True)
   ──► Adds old refresh token jti to blacklist table (BLACKLIST_AFTER_ROTATION=True)
   ──► Client retries GET /api/orders/ with new access token → 200 OK

5. LOGOUT: POST /api/token/logout/  {refresh: <current_refresh>}
   ──► Calls RefreshToken(token).blacklist() so no new access tokens can be minted
```

#### Common Mistakes
- Storing JWTs in `localStorage` on high-security web apps → vulnerable to XSS token theft. Prefer **`HttpOnly; Secure; SameSite=Lax/Strict` cookies** (paired with CSRF protection) for browsers, and OS Keychain/Keystore for mobile.
- Making access tokens live for 30 days → you cannot revoke them if a laptop is stolen or user is fired!
- Putting sensitive data (SSN, email secrets, internal permissions snapshot that goes stale) in JWT claims.
- Using `HS256` with weak `SECRET_KEY` or sharing the signing secret across 10 microservices (prefer `RS256`/`ES256`: auth service holds private key, other services hold public key).
- Forgetting to include `"rest_framework_simplejwt.token_blacklist"` in `INSTALLED_APPS` + running `migrate` when enabling `BLACKLIST_AFTER_ROTATION=True`.

### B. Practical Example

```python
# config/settings/base.py
from datetime import timedelta

INSTALLED_APPS += [
    "rest_framework_simplejwt",
    "rest_framework_simplejwt.token_blacklist",  # Required for rotation/logout blacklist
]

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": (
        "rest_framework_simplejwt.authentication.JWTAuthentication",
    ),
    "DEFAULT_PERMISSION_CLASSES": (
        "rest_framework.permissions.IsAuthenticated",
    ),
}

SIMPLE_JWT = {
    "ACCESS_TOKEN_LIFETIME": timedelta(minutes=15),
    "REFRESH_TOKEN_LIFETIME": timedelta(days=7),
    "ROTATE_REFRESH_TOKENS": True,
    "BLACKLIST_AFTER_ROTATION": True,
    "UPDATE_LAST_LOGIN": True,
    "ALGORITHM": "HS256",  # Use "RS256" with SIGNING_KEY/VERIFYING_KEY for multi-service!
    "AUTH_HEADER_TYPES": ("Bearer",),
}
```

```python
# config/urls.py + apps/users/views.py
from django.urls import path
from rest_framework import permissions, status
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.tokens import RefreshToken
from rest_framework_simplejwt.views import TokenObtainPairView, TokenRefreshView

class LogoutView(APIView):
    permission_classes = [permissions.IsAuthenticated]

    def post(self, request):
        refresh = request.data.get("refresh")
        if not refresh:
            return Response({"detail": "Refresh token required."}, status=status.HTTP_400_BAD_REQUEST)
        try:
            token = RefreshToken(refresh)
            token.blacklist()  # Adds jti to OutstandingToken/BlacklistedToken tables
        except Exception:
            return Response({"detail": "Invalid token."}, status=status.HTTP_400_BAD_REQUEST)
        return Response(status=status.HTTP_204_NO_CONTENT)

urlpatterns = [
    path("api/token/", TokenObtainPairView.as_view(), name="token_obtain_pair"),
    path("api/token/refresh/", TokenRefreshView.as_view(), name="token_refresh"),
    path("api/token/logout/", LogoutView.as_view(), name="token_logout"),
]
```

**Line-by-line explanation of key lines:**
- `ACCESS_TOKEN_LIFETIME = timedelta(minutes=15)`: Limits blast radius if an access token leaks.
- `ROTATE_REFRESH_TOKENS = True` + `BLACKLIST_AFTER_ROTATION = True`: Every refresh mints a fresh refresh token and revokes the old one, catching stolen-token replay attacks.
- `DEFAULT_PERMISSION_CLASSES = ("IsAuthenticated",)`: Fail-closed security—new endpoints require auth unless explicitly marked `AllowAny`.
- `token.blacklist()`: Records the token's `jti` (unique ID) in the DB so it cannot be exchanged for future access tokens.

### C. Interview Questions and Answers

- **Basic:** *What is the structure of a JWT, and is a JWT encrypted?*
  "A JWT has three Base64URL-encoded parts separated by dots: `header.payload.signature`. The header specifies the signing algorithm and token type, the payload contains claims like `user_id`, `exp`, and `jti`, and the signature guarantees integrity so nobody can alter the payload without the secret or private key. By default, a JWT is **signed, not encrypted**—anyone can decode and read the payload, so you must never store sensitive secrets in it."

- **Intermediate:** *How do you handle logout and token revocation with JWT if JWTs are stateless?*
  "Because a valid access token cannot be invalidated purely statelessly, I combine three practices: first, keep access token lifetimes short—around 5 to 15 minutes; second, use refresh tokens with rotation and a blacklist (`rest_framework_simplejwt.token_blacklist`) so logging out or refreshing blacklists the old refresh `jti`; and third, for high-security instant revocation—like a compromised account or password change—check a `token_version` integer on the user (cached in Redis) or a short-lived Redis deny-list of revoked `jti`s."

- **Advanced / Scenario:** *How do you share JWT authentication between a Django monolith and a FastAPI AI microservice without calling Django on every request?*
  "I switch JWT signing from symmetric `HS256` to asymmetric `RS256` (or `ES256`). Only Django holds the private key to issue and refresh tokens, while FastAPI holds only the public key (or fetches it via a JWKS endpoint with caching) to verify signatures locally in microseconds. I also put minimal claims like `sub`, `tenant_id`, and `roles` in the access token so FastAPI can authorize requests cleanly without sharing Django's `SECRET_KEY` or database."
  *(Cross-ref: see FastAPI JWT dependencies in [Phase 4: FastAPI](./phase-4-fastapi.md).)*

### D. Cross-Questions and Answers

- *If someone decodes the payload, changes `"user_id": 42` to `"user_id": 1`, and re-encodes it, what happens?*
  "The server recomputes the signature over `header.payload` using its secret/private key. Because the payload changed, the signature won't match and `JWTAuthentication` immediately rejects the request with `401 Unauthorized`."
- *Why does DRF return `403` instead of `401` sometimes when authentication fails?*
  "HTTP `401` requires a `WWW-Authenticate` header. DRF uses the *first* authentication class's `authenticate_header()` method: `JWTAuthentication` returns `'Bearer'`, so failures return `401`. `SessionAuthentication` returns `None`, so unauthenticated failures return `403 Forbidden`."
- *How do you handle Django Admin and DRF JWT together?*
  "Keep Django Admin using default session cookies (middleware), and set `DEFAULT_AUTHENTICATION_CLASSES` inside `REST_FRAMEWORK` strictly for DRF endpoints—they coexist cleanly."

### E. Practical and Scenario-Based Questions

1. **Scenario (Deactivated Employee):** An employee is fired and `user.is_active = False` is set immediately. Does `simplejwt` block their existing 15-minute access token?
   - **Approach:** With default `JWTAuthentication`, yes—it fetches `User` from DB and rejects inactive users! **However**, if you switched to `JWTStatelessUserAuthentication` (no DB hit), their token would stay valid until expiry unless you maintain a Redis revocation list or short TTL (e.g., 5 min).
2. **Scenario (Refresh Token Storm / Concurrency):** A React app fires 5 parallel API calls when the access token expires. All 5 call `/api/token/refresh/` with the same refresh token; rotation blacklists it after #1, causing #2–#5 to log the user out! Fix it.
   - **Approach:** On the frontend (Axios/Fetch interceptor), deduplicate concurrent refresh calls using a single shared in-flight promise/mutex so only 1 refresh request fires while the other 4 wait for the new access token and retry.
3. **Scenario (Monitoring):** How do you scale `OutstandingToken` / `BlacklistedToken` tables?
   - **Approach:** Schedule a periodic Celery Beat job running `python manage.py flushexpiredtokens` daily so expired refresh rows don't bloat the table and slow down blacklist checks.

### Short Recap

- **Authentication** = who (`401`); **Authorization** = allowed (`403`).
- **JWT = `header.payload.signature`** — **signed, NOT encrypted** (never store secrets in payload).
- **Access token** = short TTL (5–15m); **Refresh token** = longer TTL + **rotation + blacklist**.
- Prefer **`HttpOnly; Secure; SameSite` cookies** (with CSRF) over `localStorage` on web; use **`RS256`/JWKS** across microservices.
- Run **`flushexpiredtokens`** periodically and serialize concurrent token refreshes on the client.

---

## 3.10 Permissions and Throttling

### A. Concept and Definition

**Proper Definition:**
- **Permissions** in DRF determine whether an authenticated or anonymous request is authorized to invoke a view or access/modify a specific object (`permission_classes`).
- **Throttling** enforces rate limits per client/user/endpoint to protect APIs from abuse, brute-force attacks, noisy neighbors, and runaway AI/LLM costs (`throttle_classes`).

**Easy Explanation:**
- **Permissions** are the badge reader on office doors: everyone enters the lobby (view-level `has_permission`), but only *your* badge opens *your* locker (object-level `has_object_permission`).
- **Throttling** is the speed limit on a highway: even authorized drivers get slowed down (`429 Too Many Requests`) if they send too many requests per minute.

#### Built-in Permission Classes
- `AllowAny`: Unrestricted access (use explicitly on login, signup, health checks, webhooks).
- `IsAuthenticated`: Any logged-in user.
- `IsAdminUser`: `user.is_staff == True`.
- `IsAuthenticatedOrReadOnly`: Authenticated users can write; anyone can `GET`/`HEAD`/`OPTIONS`.
- `DjangoModelPermissions` / `DjangoObjectPermissions`: Ties DRF directly to Django's built-in `add`/`change`/`delete` model permissions.
- **Combinators:** DRF supports `|`, `&`, and `~` on permission classes (e.g., `permission_classes = [IsAuthenticated & (IsOwner | IsAdminUser)]`).

#### `has_permission()` vs `has_object_permission()` (Classic Interview Trap!)

| Method | Signature | When Called | Typical Check |
|---|---|---|---|
| **`has_permission`** | `(self, request, view)` | **Every** request in `APIView.initial()` (before the view body runs) | Role checks, subscription tier, safe method checks, authenticated check |
| **`has_object_permission`** | `(self, request, view, obj)` | **Only** when `self.get_object()` (or explicit `self.check_object_permissions(request, obj)`) is called | `obj.owner == request.user`, `obj.tenant_id == request.user.tenant_id` |

**CRITICAL TRAP:** `has_object_permission()` is **NOT** called automatically on:
1. `list()` endpoints (`GET /orders/` — filter rows in `get_queryset()` instead!).
2. `create()` endpoints (`POST /orders/` — no object exists yet; check parent ownership in `has_permission()` or serializer!).
3. Plain `APIView`s (unless you manually call `self.check_object_permissions(request, obj)`!).

#### DRF Throttling Classes & Redis Backing
- **`AnonRateThrottle`:** Limits unauthenticated callers using client IP (`X-Forwarded-For` + `NUM_PROXIES` carefully configured!).
- **`UserRateThrottle`:** Limits authenticated callers by `user.pk` (falls back to IP for anonymous users).
- **`ScopedRateThrottle`:** Applies custom named limits per view/endpoint via `throttle_scope = "ai_chat"` (e.g., stricter limit on expensive LLM endpoints than cheap reads).
- **Custom Throttle (`SimpleRateThrottle` / `BaseThrottle`):** Throttle by API key, `tenant_id`, or token-bucket/sliding-window cost (e.g., LLM tokens consumed).
- **CRITICAL for Production (Redis backing):** DRF's built-in throttles store timestamp histories in Django's default `cache`. If you leave `LocMemCache` (default per-process memory), running 4 Gunicorn workers gives every user **4× the rate limit**, and each container restart resets counters! Configure **`django-redis`** (shared Redis cache) so all workers and replicas enforce one consistent global limit. (Note: DRF's built-in `SimpleRateThrottle` does read-modify-write in cache, which isn't strictly atomic under extreme bursts; for high-concurrency strict limits, use a Redis Lua script / `INCR`+`EXPIRE` or gateway rate limiting in Nginx/Cloudflare/Kong.)

#### Common Mistakes
- Relying on `has_object_permission()` inside `list()` or plain `APIView` without calling `check_object_permissions()`.
- Setting `NUM_PROXIES` wrong behind Nginx/Cloudflare → every user appears to share the load balancer's IP and everyone gets `429` together, **or** attackers spoof `X-Forwarded-For` to bypass IP limits!
- Forgetting `Retry-After` headers or logging 429 spikes (signals brute-force or misbehaving client retries).

### B. Practical Example

```python
# apps/documents/permissions.py
from rest_framework import permissions

class IsOwnerOrReadOnly(permissions.BasePermission):
    message = "Only the document owner can modify or delete this resource."

    def has_permission(self, request, view) -> bool:
        # View-level gate: everyone must be authenticated
        return bool(request.user and request.user.is_authenticated)

    def has_object_permission(self, request, view, obj) -> bool:
        # Allow GET/HEAD/OPTIONS for members of same tenant
        if request.method in permissions.SAFE_METHODS:
            return obj.tenant_id == request.user.tenant_id
        # Write requires ownership
        return obj.owner_id == request.user.id


# config/settings/base.py
CACHES = {
    "default": {
        "BACKEND": "django_redis.cache.RedisCache",
        "LOCATION": "redis://redis:6379/1",
        "OPTIONS": {"CLIENT_CLASS": "django_redis.client.DefaultClient"},
    }
}

REST_FRAMEWORK = {
    "DEFAULT_THROTTLE_CLASSES": [
        "rest_framework.throttling.AnonRateThrottle",
        "rest_framework.throttling.UserRateThrottle",
    ],
    "DEFAULT_THROTTLE_RATES": {
        "anon": "30/minute",
        "user": "120/minute",
        "llm_generate": "10/minute",   # Used by ScopedRateThrottle
    },
    "NUM_PROXIES": 1,  # Trust exactly 1 reverse proxy (e.g. Nginx/ALB)
}


# apps/documents/views.py
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView
from rest_framework.response import Response

class GenerateSummaryView(APIView):
    permission_classes = [permissions.IsAuthenticated]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "llm_generate"

    def post(self, request):
        # Expensive LLM call protected to 10/min per user
        return Response({"summary": "..."})
```

**Line-by-line explanation of key lines:**
- `if request.method in permissions.SAFE_METHODS`: Allows `GET`, `HEAD`, `OPTIONS` within the same tenant while restricting `PUT`/`PATCH`/`DELETE` to the owner.
- `obj.owner_id == request.user.id`: Compares `owner_id` (raw FK column) instead of `obj.owner` to avoid an extra SQL query if `owner` wasn't `select_related()`!
- `ScopedRateThrottle` + `throttle_scope = "llm_generate"`: Applies `10/minute` specifically to the expensive LLM endpoint without throttling normal CRUD endpoints.
- `CACHES["default"]` using `RedisCache`: Shares rate-limit counters across all Gunicorn workers and Kubernetes pods.
- `NUM_PROXIES = 1`: Reads the real client IP safely from the right edge of `X-Forwarded-For` without trusting spoofed left-side headers.

### C. Interview Questions and Answers

- **Basic:** *What is the difference between `has_permission()` and `has_object_permission()` in DRF?*
  "`has_permission()` runs at the view level on every request before the view logic executes—for example, checking whether the user is authenticated or has a staff role. `has_object_permission()` runs only after a specific model instance is fetched via `get_object()` (or explicit `check_object_permissions()`), letting you verify rules like whether `obj.owner_id == request.user.id`."

- **Intermediate:** *How do you protect an expensive AI/export endpoint with stricter rate limits than the rest of your API?*
  "I use DRF's `ScopedRateThrottle`. I define a named rate in `DEFAULT_THROTTLE_RATES`—for example `'llm_generate': '10/minute'`—and set `throttle_classes = [ScopedRateThrottle]` and `throttle_scope = 'llm_generate'` on that view. In production, I back Django's cache with Redis so every worker and replica shares the same throttle counters."

- **Advanced / Scenario:** *Why isn't DRF's default `SimpleRateThrottle` enough under massive distributed traffic, and how would you make rate limiting strict and atomic?*
  "DRF's built-in throttle performs a cache `get()`, filters timestamps in Python, and calls cache `set()`. Under high concurrency across multiple pods, two simultaneous requests can both read the same list and slip past the limit—plus storing full timestamp lists eats Redis memory at high limits. For strict distributed limits, I use an atomic Redis Lua script implementing a sliding-window counter or token bucket (`INCR`/`EXPIRE`), or enforce global limits right at the API gateway/reverse proxy like Kong, Envoy, or Cloudflare so abusive traffic never even enters Python."

### D. Cross-Questions and Answers

- *Why should you compare `obj.owner_id == request.user.id` instead of `obj.owner == request.user`?*
  "Accessing `obj.owner` triggers a lazy SQL `SELECT` on the user table if `owner` wasn't joined with `select_related()`. `owner_id` is already loaded as a column on `obj`, so it executes zero extra queries."
- *If a client spoofs `X-Forwarded-For: 1.2.3.4`, can they bypass `AnonRateThrottle`?*
  "If `NUM_PROXIES` is unset or too high, yes—DRF trusts client-supplied header entries. Setting `NUM_PROXIES` to the exact number of trusted proxies in front of Django makes DRF pick the rightmost proxy-appended IP, blocking spoofing."
- *Does a `429 Too Many Requests` response tell clients how long to wait?*
  "Yes, DRF automatically adds the `Retry-After` header (in seconds) when `throttle.wait()` returns a numeric duration."

### E. Practical and Scenario-Based Questions

1. **Scenario (Production Bug):** You set `UserRateThrottle = "10/minute"`, yet during QA a user hits the endpoint 50 times in a minute with zero `429` errors. Why?
   - **Approach:** Either the app runs with `LocMemCache` across multiple workers/pods (splitting counters), `throttle_classes` was overridden on the view to `[]`, or a global custom cache key prefix/versioning bug prevented persistence. Switch to shared `RedisCache` and check view attributes.
2. **Scenario (Multi-Tenant Noisy Neighbor):** One enterprise tenant sends 5,000 requests/min across 50 users, starving other tenants even though each individual user is under `120/min`. Fix it.
   - **Approach:** Add a custom `TenantRateThrottle(SimpleRateThrottle)` whose `get_cache_key()` keys off `request.user.tenant_id` (plus tiered rates per plan: Free vs Pro vs Enterprise).
3. **Scenario (Security):** On a `GET /api/invoices/` list view, users see other users' invoices even though `IsOwnerOrReadOnly.has_object_permission` returns `False`. Why?
   - **Approach:** DRF does **not** run `has_object_permission()` on `list()` views! Always filter collections in `get_queryset()` (`Invoice.objects.filter(owner=self.request.user)`).

### Short Recap

- **`has_permission()`** runs per request (view-level); **`has_object_permission()`** runs only via `get_object()` / `check_object_permissions()` (never on `list()` or `create()`!).
- Filter list endpoints in **`get_queryset()`**; compare **`obj.owner_id == request.user.id`** to avoid extra queries.
- Use **`ScopedRateThrottle`** for expensive endpoints (AI, exports, login) and always back throttles with **Redis**, never `LocMemCache`.
- Configure **`NUM_PROXIES`** accurately to prevent `X-Forwarded-For` spoofing or load-balancer IP collisions.
- For high-concurrency strict atomic limits, prefer **Redis Lua scripts** or **API gateway** rate limiting.

---

## 3.11 Middleware and Signals

### A. Concept and Definition

**Proper Definition:**
- **Middleware** is a lightweight hook plugin wrapped around Django's entire request–response cycle, capable of inspecting, modifying, or short-circuiting every HTTP request and response globally.
- **Signals** implement the **Observer (publish–subscribe)** pattern inside Django, allowing decoupled senders to notify registered receiver functions when specific lifecycle events occur (like saving or deleting a model).

**Easy Explanation:**
- **Middleware** is like **onion layers** around your views: a request peels inward from layer 1 → 2 → 3 → View, and the response walks back outward from 3 → 2 → 1.
- **Signals** are like an **announcement intercom**: when `Order.save()` happens, Django announces `post_save` and whoever subscribed reacts—useful for framework decoupling, **dangerous** when it hides critical business logic!

#### Middleware Execution Order (The Onion Model)

```text
Incoming Request
  │
  ▼
[ Middleware A — before get_response ]
  │
  ▼
[ Middleware B — before get_response ]
  │
  ▼
[ Middleware C — before get_response ]
  │
  ▼  URL resolution ──► process_view() hooks (A → B → C)
[          VIEW EXECUTION          ]
  │  (if unhandled exception ──► process_exception() runs C → B → A)
  ▲
[ Middleware C — after get_response  ]
  │
  ▲
[ Middleware B — after get_response  ]
  │
  ▲
[ Middleware A — after get_response  ]
  │
  ▼
Outgoing Response
```

- **Request phase:** **Top → Down** (order listed in `settings.MIDDLEWARE`).
- **Response phase:** **Bottom → Up** (reverse order).
- **`process_view(request, view_func, view_args, view_kwargs)`:** Runs just before Django invokes the view (top → down). Returning an `HttpResponse` skips the view.
- **`process_exception(request, exception)`:** Runs only if the view raises an unhandled exception (**bottom → up**).
- **`process_template_response(request, response)`:** Runs only if the response has a `render()` method (e.g., `TemplateResponse`), bottom → up.
- **Order matters!** Example: `SessionMiddleware` MUST come before `AuthenticationMiddleware` because auth reads `request.session`; `SecurityMiddleware` belongs at the very top.

#### Common Built-in Signals

| Signal | Fires When | Key Arguments |
|---|---|---|
| `pre_save` | Right before `model.save()` hits the DB | `sender`, `instance`, `update_fields` |
| `post_save` | Right after `model.save()` completes | `sender`, `instance`, `created` (bool), `update_fields` |
| `pre_delete` | Right before an object is deleted | `sender`, `instance` |
| `post_delete` | Right after an object is deleted | `sender`, `instance` |
| `m2m_changed` | When a `ManyToManyField` relation changes (`pre_add`, `post_add`, `pre_remove`, `post_clear`, …) | `sender`, `instance`, `action`, `pk_set` |
| `request_started` / `request_finished` | When Django begins / finishes handling an HTTP request | `sender` (handler), `environ` (on start) |

#### When to Use vs When NOT to Use Signals (Critical Interview Answer!)
- **Good uses:** Decoupled cross-cutting hooks between apps you don't own (e.g., creating a `UserProfile` on third-party auth signup, invalidating a cache entry, lightweight metrics hooks, `AppConfig.ready()` registration).
- **When NOT to use signals:**
  1. **Hidden side effects & debugging nightmares:** Calling `order.save()` invisibly charges cards, sends emails, and creates invoices in 4 different files—hard to trace and easy to break in tests!
  2. **Bulk ORM bypass!** **`QuerySet.update()`, `bulk_create()`, and `bulk_update()` DO NOT emit `pre_save` or `post_save` signals** (and skip `save()`). If critical logic lives in signals, bulk operations silently corrupt data or miss audit logs!
  3. **Synchronous execution:** Django signals are **NOT async background queues**—they run synchronously inside the same thread and request! If a `post_save` receiver calls a slow external API, it stalls the HTTP response (and may run **before** the enclosing DB transaction commits unless wrapped in `transaction.on_commit()`!).
  4. **Infinite recursion:** Calling `instance.save()` inside its own `post_save` receiver triggers an infinite loop unless guarded (or using `.update()`).
- **Better alternative:** Call explicit functions inside **`services.py`** (`create_order()`, `refund_payment()`), keeping execution flow readable, testable, transaction-safe, and guaranteed to run.

### B. Practical Example

```python
# apps/common/middleware.py — Function/class-based custom middleware (timing + request ID)
import logging
import time
import uuid

logger = logging.getLogger(__name__)

class RequestIDAndTimingMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response  # Next middleware or view (called once at startup)

    def __call__(self, request):
        # --- Request Phase (top -> down) ---
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.request_id = request_id
        start = time.perf_counter()

        response = self.get_response(request)  # Pass down to next layer / view

        # --- Response Phase (bottom -> up) ---
        duration_ms = (time.perf_counter() - start) * 1000
        response["X-Request-ID"] = request_id
        response["X-Process-Time-Ms"] = f"{duration_ms:.2f}"
        logger.info("req=%s %s %s -> %s (%.1fms)",
                    request_id, request.method, request.path, response.status_code, duration_ms)
        return response

    def process_exception(self, request, exception):
        logger.exception("Unhandled error on req=%s path=%s", getattr(request, "request_id", "-"), request.path)
        return None  # Return None so Django / other middleware handles the error response
```

```python
# apps/users/signals.py — Safe signal receiver with dispatch_uid + on_commit
from django.db import transaction
from django.db.models.signals import post_save
from django.dispatch import receiver
from django.contrib.auth import get_user_model
from .tasks import send_welcome_email

User = get_user_model()

@receiver(post_save, sender=User, dispatch_uid="users_on_user_created")
def handle_user_created(sender, instance, created: bool, **kwargs) -> None:
    if not created:
        return
    # Ensure Celery worker sees the committed User row!
    transaction.on_commit(lambda: send_welcome_email.delay(instance.id))
```

**Line-by-line explanation of key lines:**
- `__init__(self, get_response)`: Executed **once** when the server boots (keep it stateless and thread-safe—never store request data on `self`!).
- `time.perf_counter()`: Monotonic high-resolution timer immune to NTP clock jumps.
- `response = self.get_response(request)`: Invokes the inner onion layers and view, returning the `HttpResponse`.
- `dispatch_uid="users_on_user_created"`: Prevents accidental duplicate receiver registration if the module is imported more than once.
- `transaction.on_commit(...)`: Defers enqueueing the Celery task until the enclosing DB transaction actually commits (prevents `DoesNotExist` race in workers).

### C. Interview Questions and Answers

- **Basic:** *How does middleware execution order work in Django?*
  "Middleware runs like an onion wrapping the view. On the way in, Django executes each middleware's request logic top-to-bottom in the exact order listed in `settings.MIDDLEWARE`. After the view runs, Django executes each middleware's response logic bottom-to-top in reverse order. If a middleware returns an `HttpResponse` early, it short-circuits the inner layers and goes straight back up through the outer middleware."

- **Intermediate:** *Are Django signals asynchronous, and what happens to `post_save` signals when you call `QuerySet.update()` or `bulk_create()`?*
  "No—signals run completely synchronously in the same thread as the caller, so slow work inside a receiver directly slows down the HTTP response. Also, `QuerySet.update()`, `bulk_create()`, and `bulk_update()` execute SQL in bulk and bypass `Model.save()`, meaning `pre_save` and `post_save` signals never fire for them. That's a major reason teams avoid putting critical business or audit logic inside signals."

- **Advanced / Scenario:** *In production, would you put "send invoice email and update ledger on order confirmation" inside a `post_save` signal or a service function?*
  "Definitely a service function inside `transaction.atomic()`. Signals obscure control flow, skip bulk operations, make unit tests trigger unexpected side effects, and can fire before a transaction commits if you forget `on_commit()`. In a `confirm_order()` service function, I validate state transitions, update the order and ledger atomically, and register `transaction.on_commit(lambda: send_invoice_email.delay(order.id))`. Everything is explicit, traceable, and safe."

### D. Cross-Questions and Answers

- *What happens if you store `self.user_id = request.user.id` on a middleware instance?*
  "Serious concurrency/data-leak bug! Django creates **one** middleware instance shared across threads in a worker. Storing request state on `self` mixes data between concurrent users—always attach per-request state to `request` (or `contextvars`)."
- *How do you write middleware that supports both sync WSGI and async ASGI?*
  "Decorate a factory with `@sync_and_async_middleware`, or detect `iscoroutinefunction(get_response)` inside `__init__` and mark `async_capable = True` / `sync_capable = True` so Django avoids unnecessary thread-hopping overhead."
- *Can you catch a DRF `ValidationError` inside middleware's `process_exception()`?*
  "No! DRF's `APIView.dispatch()` catches DRF exceptions (`APIException`, `ValidationError`, `PermissionDenied`, `NotFound`) internally via `handle_exception()` and turns them into `4xx` responses. `process_exception()` only sees unhandled Python exceptions escaping the view."

### E. Practical and Scenario-Based Questions

1. **Scenario (Production Bug):** Every user signup sends *two* identical welcome emails after a refactor. Where do you look?
   - **Approach:** Signal receiver registered twice (e.g., imported in both `apps.py` and `models.py` without `dispatch_uid`). Add `dispatch_uid` and import signals only inside `AppConfig.ready()`—or better, call `send_welcome_email` once explicitly inside the signup service.
2. **Scenario (Infinite Loop):** A developer updates `instance.slug` and calls `instance.save()` inside a `post_save` handler; the server crashes with `RecursionError`. Fix it.
   - **Approach:** Move derived field generation (`slug`) into `pre_save` or override `save()` (before calling `super().save()`), or guard `post_save` with `created`/changed-field checks + `.filter(pk=instance.pk).update(slug=...)`.
3. **Scenario (Observability):** How would you attach a correlation `X-Request-ID` to every HTTP response, log line, and downstream Celery task?
   - **Approach:** Middleware generates/propagates `X-Request-ID`, stores it on `request` AND in a `contextvars.ContextVar` (reset in `finally`), injects it into structured JSON logging, returns it in the response header, and passes it into Celery task headers.

### Short Recap

- **Middleware = onion model:** request **top → down**, response **bottom → up**, `process_view` top → down, `process_exception` bottom → up.
- Middleware instances are **shared across requests**—never store per-request state on `self`.
- **Signals are synchronous pub/sub**, NOT background jobs.
- **`update()`, `bulk_create()`, and `bulk_update()` bypass `pre_save`/`post_save`!**
- Prefer explicit **`services.py` functions + `transaction.on_commit()`** over signals for core business logic.

---

## 3.12 Pagination, Filtering, and Searching

### A. Concept and Definition

**Proper Definition:**
- **Pagination** splits large list responses into bounded chunks (pages) to cap DB load, memory, and network payload size.
- **Filtering** restricts a QuerySet to rows matching exact, range, or custom field criteria (`django-filter`).
- **Searching** performs case-insensitive text matching across specified columns (`SearchFilter`).
- **Ordering** lets clients safely sort results using an explicit field allowlist (`OrderingFilter`).

#### Pagination Comparison Table (Frequently Asked!)

| Feature | `PageNumberPagination` | `LimitOffsetPagination` | `CursorPagination` |
|---|---|---|---|
| URL style | `?page=3&page_size=20` | `?limit=20&offset=40` | `?cursor=cD0yMDI2...` |
| SQL generated | `LIMIT 20 OFFSET 40` | `LIMIT 20 OFFSET 40` | `WHERE (created_at, id) < (?, ?) ORDER BY ... LIMIT 20` |
| Jump to arbitrary page (e.g., page 50)? | **Yes** | **Yes** | **No** (Next / Previous only) |
| Total `COUNT(*)` query? | Yes (slow on millions of rows!) | Yes (slow on millions of rows!) | **No** (only fetches `page_size + 1` rows!) |
| Performance on deep pages (row 1,000,000) | **Slow** (`OFFSET` scans & discards 1M rows) | **Slow** (`OFFSET` scans & discards 1M rows) | **Fast — O(log N)** with index! |
| Duplicate / skipped rows during live inserts? | **Yes** (items shift between pages) | **Yes** | **No** (stable keyset pointer!) |
| Best for | Admin tables, dashboards with page numbers | Clients needing flexible window slices | **Infinite-scroll feeds, mobile APIs, huge tables, logs, chat history** |

#### Filtering, Searching, and Ordering Backends
- **`DjangoFilterBackend` (`django-filter`):** Structured filters via `filterset_fields` or a custom `FilterSet` (`?status=paid&min_amount=50&created_after=2026-01-01`). Supports range, lookup expressions (`icontains`, `gte`, `in`), and custom filter methods.
- **`SearchFilter`:** `?search=invoice+acme` searches across `search_fields` using case-insensitive `LIKE`/`ILIKE`:
  - `=field` → exact match (`iexact`)
  - `^field` → starts with (`istartswith`)
  - `@field` → full-text search (PostgreSQL)
  - `$field` → regex search
  - `field` (default) → `icontains`
  - **Scaling note:** Leading-wildcard `ILIKE '%term%'` **cannot use standard B-tree indexes**! On large tables, use PostgreSQL `SearchVector` + `GinIndex` or `pg_trgm` trigram GIN index (or Elasticsearch/OpenSearch).
- **`OrderingFilter`:** `?ordering=-created_at,amount` with explicit **`ordering_fields` allowlist** (never leave unrestricted `ordering_fields = "__all__"`, which lets attackers sort by unindexed columns or join sensitive related fields like `customer__password`!).

#### Common Mistakes
- Returning unpaginated endpoints (`GET /api/events/` returns 500,000 rows → OOM crash!). Always set `DEFAULT_PAGINATION_CLASS` and `PAGE_SIZE` globally.
- Allowing unbounded `max_page_size` (clients pass `?page_size=1000000`). Always cap with `max_page_size = 100`.
- Using `CursorPagination` on a non-unique ordering field without a deterministic tie-breaker (though DRF adds offset tie-breaking internally, indexing `(created_at, id)` keeps it crisp and fast).
- Forgetting `distinct()` in custom `FilterSet` methods that filter across M2M or reverse FK joins (causes duplicate rows!).

### B. Practical Example

```python
# apps/orders/pagination.py
from rest_framework.pagination import CursorPagination, PageNumberPagination

class StandardPagePagination(PageNumberPagination):
    page_size = 20
    page_size_query_param = "page_size"
    max_page_size = 100  # Always cap client-controlled page size!

class OrderCursorPagination(CursorPagination):
    page_size = 25
    ordering = ("-created_at", "-id")  # Deterministic + matches composite index!
    cursor_query_param = "cursor"


# apps/orders/filters.py
import django_filters
from .models import Order

class OrderFilter(django_filters.FilterSet):
    min_amount = django_filters.NumberFilter(field_name="amount", lookup_expr="gte")
    max_amount = django_filters.NumberFilter(field_name="amount", lookup_expr="lte")
    created = django_filters.DateFromToRangeFilter(field_name="created_at")
    status = django_filters.MultipleChoiceFilter(choices=[("pending", "Pending"), ("paid", "Paid")])

    class Meta:
        model = Order
        fields = ["status", "customer_id", "min_amount", "max_amount", "created"]


# apps/orders/views.py
from django_filters.rest_framework import DjangoFilterBackend
from rest_framework import filters, viewsets
from .models import Order
from .serializers import OrderSerializer

class OrderViewSet(viewsets.ReadOnlyModelViewSet):
    serializer_class = OrderSerializer
    pagination_class = OrderCursorPagination
    filter_backends = [DjangoFilterBackend, filters.SearchFilter, filters.OrderingFilter]
    filterset_class = OrderFilter
    search_fields = ["=reference", "^customer__email", "notes"]
    ordering_fields = ["created_at", "amount"]  # Strict allowlist!
    ordering = ["-created_at"]

    def get_queryset(self):
        return Order.objects.select_related("customer").all()
```

**Sample Requests:**
- `GET /api/orders/?status=paid&min_amount=100&created_after=2026-01-01`
- `GET /api/orders/?search=ORD-2026`
- `GET /api/orders/?ordering=-amount&cursor=cD0yMDI2...`

**Line-by-line explanation of key lines:**
- `max_page_size = 100`: Prevents DoS via `?page_size=999999`.
- `ordering = ("-created_at", "-id")`: Guarantees unique ordering across ties and leverages a composite B-tree index `(created_at DESC, id DESC)`.
- `DateFromToRangeFilter`: Automatically exposes `?created_after=...&created_before=...`.
- `search_fields = ["=reference", "^customer__email", "notes"]`: Uses exact match for indexed order reference (`=`) and prefix match (`^`) where B-tree indexes work cleanly.
- `ordering_fields = ["created_at", "amount"]`: Blocks sorting on unindexed or sensitive columns.

### C. Interview Questions and Answers

- **Basic:** *What are the three built-in pagination classes in DRF, and when would you pick each?*
  "`PageNumberPagination` uses `?page=2`, great for admin tables where users jump to specific pages. `LimitOffsetPagination` uses `?limit=20&offset=40`, useful when clients request custom slices. `CursorPagination` uses opaque base64 cursors pointing to a sorted column—best for infinite-scroll feeds and large datasets because it avoids slow `OFFSET` scans, skips expensive `COUNT(*)` queries, and prevents duplicate or missed rows when new data arrives."

- **Intermediate:** *Why does `SearchFilter` become slow on a table with millions of rows, and how do you speed it up?*
  "By default, `SearchFilter` emits `ILIKE '%term%'` with a leading wildcard, which cannot use a normal B-tree index—forcing PostgreSQL into a sequential scan of the whole table. To speed it up, I use prefix (`^`) or exact (`=`) matching where appropriate, add a PostgreSQL `pg_trgm` GIN index for substring search, or switch to PostgreSQL Full-Text Search (`SearchVectorField` + `GinIndex`). For very complex ranking/typos/semantic search, I offload to OpenSearch, Elasticsearch, or hybrid vector search."

- **Advanced / Scenario:** *Why is `SELECT COUNT(*)` inside `PageNumberPagination` a hidden bottleneck on a 50-million-row table, and what are your options?*
  "In PostgreSQL's MVCC architecture, `COUNT(*)` must scan the table or index to check row visibility for every matching row—so even fetching page 1 of 20 items can stall for seconds on filtered queries over 50M rows. My options are: switch to `CursorPagination` (no `COUNT(*)` at all), return an estimated count from `pg_class.reltuples` for unfiltered lists, cache counts briefly in Redis, or show a 'has_next' boolean by fetching `limit + 1` rows."

### D. Cross-Questions and Answers

- *If `OrderViewSet` sets `pagination_class = OrderCursorPagination` AND `filter_backends` includes `OrderingFilter`, what happens if the user passes `?ordering=-amount`?*
  "`CursorPagination` overrides the queryset ordering with its configured `ordering` attribute unless you configure `OrderingFilter` properly—actually if `OrderingFilter` is present, `CursorPagination.get_ordering()` reads `OrderingFilter`'s ordering! Just be careful: if the client sorts by an unindexed or nullable column, cursor performance degrades and ties behave awkwardly."
- *How do you keep a `FilterSet` safe against leaking private data (e.g., filtering by `customer__password_hash`)?*
  "Always declare explicit `fields = [...]` on `FilterSet.Meta` and explicit `ordering_fields = [...]` on views—never use `"__all__"` for untrusted client inputs."
- *What HTTP status code does `PageNumberPagination` return when a client requests `?page=99999`?*
  "`404 Not Found` (`InvalidPage`)."

### E. Practical and Scenario-Based Questions

1. **Scenario (Live Feed Bug):** Users scrolling a social feed see the same post twice at the bottom of page 1 and top of page 2 when new posts are published. Fix it.
   - **Approach:** Classic `OFFSET` drift under live inserts. Switch from `PageNumberPagination` to **`CursorPagination`** ordered by `("-created_at", "-id")` backed by a composite index.
2. **Scenario (DoS Incident):** An API endpoint crashed Gunicorn workers with OOM after a customer script called `GET /api/logs/?page_size=500000`. Fix & guard.
   - **Approach:** Enforce `max_page_size = 100` (and global `DEFAULT_PAGINATION_CLASS` so no endpoint is ever accidentally unpaginated). Add rate limiting and query timeouts (`statement_timeout` in PostgreSQL).
3. **Scenario (Duplicates in Filter):** Filtering products by `?tag=python&tag=ai` returns the same product twice. Why?
   - **Approach:** M2M join produced one row per matching tag. Add `.distinct()` inside the `FilterSet` method (or use `Exists` subqueries).

### Short Recap

- Always set **global pagination** and cap **`max_page_size`** so no endpoint returns unbounded rows.
- **`PageNumber`/`LimitOffset`** allow page jumps but suffer slow `OFFSET`, expensive `COUNT(*)`, and live-insert drift.
- **`CursorPagination`** uses keyset pagination — **O(log N)** deep pages, **no `COUNT(*)`**, no duplicates — ideal for feeds and huge tables.
- **`SearchFilter`'s default `ILIKE '%q%'`** skips B-tree indexes; use `pg_trgm` / FTS `GIN` indexes or OpenSearch at scale.
- Explicitly allowlist **`FilterSet.Meta.fields`** and **`ordering_fields`**.

---

## 3.13 Transactions and `select_related` / `prefetch_related`

### A. Concept and Definition

**Proper Definition:**
- A **database transaction** groups multiple SQL operations into one **ACID** atomic unit—either **all** changes commit together or **all** roll back on error.
- **`select_related()`** performs a SQL **`JOIN`** to fetch single-valued related objects (`ForeignKey`, `OneToOneField`, reverse `OneToOneField`) in **one** query.
- **`prefetch_related()`** runs **separate `WHERE id IN (...)` queries** for multi-valued relationships (reverse `ForeignKey`, `ManyToManyField`, `GenericRelation`) and joins the related objects in Python.

#### Transaction Tools in Django
1. **`transaction.atomic()`:** Used as a context manager (`with transaction.atomic():`) or decorator (`@transaction.atomic`). By default, Django runs in **autocommit** mode (each SQL query commits immediately). Inside `atomic()`, Django opens a SQL transaction (`BEGIN`), commits on clean exit, and issues `ROLLBACK` on any unhandled exception.
2. **Savepoints (nested `atomic()`):** Nesting `with transaction.atomic():` inside an outer `atomic()` creates a SQL `SAVEPOINT`. If the inner block raises and you catch the exception **outside the inner block** (never catch DB errors inside without a savepoint, or Postgres marks the whole outer transaction aborted!), only the inner block rolls back while the outer transaction can still commit!
3. **`select_for_update()`:** Issues `SELECT ... FOR UPDATE` inside `atomic()` to acquire **row-level exclusive locks** (pessimistic locking) so concurrent transactions wait until you commit/rollback. Useful options:
   - `nowait=True`: Raises `DatabaseError` immediately instead of waiting if the row is locked.
   - `skip_locked=True`: Skips already-locked rows—ideal for **DB-backed job queues** with multiple workers!
   - `of=("self",)`: Locks only the main table, not joined nullable tables from `select_related()` (avoids Postgres errors on outer joins!).
4. **`transaction.on_commit(func)` (CRITICAL WITH CELERY!):** Schedules a callback to execute **only after** the outermost transaction successfully commits to the DB. If the transaction rolls back, the callback **never runs**! Without `on_commit()`, calling `send_email.delay(order.id)` or `process_doc.delay(doc.id)` inside `atomic()` can cause a Celery worker to run before `COMMIT` finishes and crash with **`DoesNotExist`**, or send an email for an order that later rolled back!

*(Note: Never make slow external HTTP calls—Stripe, OpenAI, SMTP—while holding open `transaction.atomic()` + row locks! It holds DB connections and locks idle, causing deadlocks and pool exhaustion. Do the external call outside the transaction or via an outbox / Celery `on_commit` task.)*

#### `select_related` vs `prefetch_related` Comparison Table

| Feature | `select_related(*fields)` | `prefetch_related(*lookups)` |
|---|---|---|
| Supported relations | **Single-valued:** `ForeignKey`, `OneToOneField`, reverse `OneToOneField` | **Multi-valued (and single-valued):** reverse `ForeignKey`, `ManyToManyField`, `GenericRelation` |
| SQL strategy | **SQL `JOIN`** (`INNER JOIN` non-null FK; `LEFT OUTER JOIN` nullable FK / reverse OneToOne) | **Separate query per relation** using `WHERE foreign_key_id IN (...)` |
| Number of queries (for 1 relation, N=100 rows) | **1 query** total | **2 queries** total (1 main + 1 prefetch) |
| Join happens where? | Inside the **database** | Inside **Python memory** |
| Custom queryset filtering/ordering? | No (all joined columns) | **Yes, via `Prefetch(lookup, queryset=..., to_attr=...)`** |
| Risk | Huge wide rows if joining too many nullable/big tables | Extra Python memory if prefetching massive child sets; calling `.filter()` later on `obj.items` bypasses cache! |

#### The `Prefetch()` Object
Lets you customize the prefetch query (filter, order, `select_related` nested relations) and optionally attach the result list to a custom attribute with `to_attr="paid_items"`, avoiding accidental extra queries when accessing the relation.

### B. Practical Example

```python
# Part 1: Safe atomic wallet transfer (prevents race conditions, deadlocks & premature Celery tasks!)
from decimal import Decimal
from django.db import IntegrityError, transaction
from billing.models import LedgerEntry, Wallet
from billing.tasks import notify_transfer_completed

def transfer_funds(from_wallet_id: int, to_wallet_id: int, amount: Decimal) -> None:
    if amount <= 0:
        raise ValueError("Amount must be positive")
    if from_wallet_id == to_wallet_id:
        raise ValueError("Cannot transfer to the same wallet")

    # Lock wallets in consistent sorted ID order to PREVENT DEADLOCKS!
    ordered_ids = sorted([from_wallet_id, to_wallet_id])

    with transaction.atomic():
        locked = {
            w.id: w
            for w in Wallet.objects.select_for_update()
            .filter(id__in=ordered_ids)
            .order_by("id")
        }
        sender = locked[from_wallet_id]
        receiver = locked[to_wallet_id]

        if sender.balance < amount:
            raise ValueError("Insufficient funds")

        sender.balance -= amount
        receiver.balance += amount
        sender.save(update_fields=["balance"])
        receiver.save(update_fields=["balance"])

        entry = LedgerEntry.objects.create(
            sender=sender, receiver=receiver, amount=amount
        )

        # Savepoint example: optional non-critical bonus record
        try:
            with transaction.atomic():  # Creates SQL SAVEPOINT
                record_loyalty_points(sender, amount)
        except IntegrityError:
            pass  # Rolls back ONLY the loyalty savepoint; transfer still succeeds!

        # Runs ONLY AFTER outer COMMIT succeeds — never on rollback!
        transaction.on_commit(lambda: notify_transfer_completed.delay(entry.id))
```

```python
# Part 2: Eliminating N+1 with select_related + prefetch_related + Prefetch()
from django.db.models import Prefetch
from orders.models import Order, OrderItem

# BAD (N+1): 1 query for 50 orders + 50 customer queries + 50 items queries = 101+ queries!
# orders = Order.objects.all()[:50]

# GOOD: Constant 2 queries total (regardless of N)!
paid_items_qs = (
    OrderItem.objects.filter(is_refunded=False)
    .select_related("product")          # Joins product inside the prefetch query!
    .order_by("id")
)

orders = (
    Order.objects.select_related("customer")          # 1 SQL JOIN (single-valued FK)
    .prefetch_related(
        Prefetch("items", queryset=paid_items_qs, to_attr="active_items")
    )
    .order_by("-created_at")[:50]
)

for order in orders:
    email = order.customer.email        # 0 extra queries (already JOINed!)
    for item in order.active_items:     # 0 extra queries (Python list via to_attr!)
        _ = item.product.sku            # 0 extra queries (JOINed inside Prefetch!)
```

**Expected SQL generated (2 queries total instead of 151!):**
```sql
-- Query 1: Order + Customer via select_related
SELECT o.*, c.*
FROM orders_order o
INNER JOIN orders_customer c ON o.customer_id = c.id
ORDER BY o.created_at DESC
LIMIT 50;

-- Query 2: Active OrderItems + Product via Prefetch (replaces 50+50 queries!)
SELECT oi.*, p.*
FROM orders_orderitem oi
INNER JOIN catalog_product p ON oi.product_id = p.id
WHERE oi.is_refunded = false
  AND oi.order_id IN (101, 102, 103, ..., 150)
ORDER BY oi.id ASC;
```

### C. Interview Questions and Answers

- **Basic:** *What is the difference between `select_related()` and `prefetch_related()`?*
  "`select_related()` uses a SQL `JOIN` to fetch single-valued relations—`ForeignKey` and `OneToOneField`—in one query. `prefetch_related()` is used for multi-valued relations like reverse `ForeignKey` and `ManyToManyField`; it runs a separate query with `WHERE id IN (...)` and stitches the related objects together in Python. Both solve the N+1 query problem, just using different strategies."

- **Intermediate:** *Why must you use `transaction.on_commit()` when enqueueing a Celery task inside `transaction.atomic()`?*
  "Because Celery workers run in a separate process and can pick up the task within a millisecond—often *before* the web request's database transaction commits. If the task runs first, it queries the DB for the new row and fails with `DoesNotExist`, or sees stale values. Worse, if the transaction later rolls back, the email or side effect already fired for data that doesn't exist! Wrapping `task.delay(obj.id)` in `transaction.on_commit()` guarantees the message is only published after PostgreSQL commits successfully."

- **Advanced / Scenario:** *Two users transfer money to each other at the exact same moment (A→B and B→A). How can `select_for_update()` deadlock, and how do you prevent it?*
  "Transaction 1 locks Wallet A then tries to lock Wallet B; Transaction 2 locks Wallet B then tries to lock Wallet A—classic circular wait deadlock. I prevent it by always locking rows in a **deterministic canonical order**, such as ascending primary key (`order_by('id')` with `id__in=sorted([a, b])`). Then both transactions try to acquire Wallet A first, so one proceeds cleanly while the other waits briefly with zero deadlock. As a safety net, I also keep transactions super short and handle transient `OperationalError` deadlock retries if needed."

### D. Cross-Questions and Answers

- *If you call `order.items.filter(is_refunded=False)` after `prefetch_related("items")`, does it reuse the prefetch cache?*
  "**No!** Calling `.filter()`, `.exclude()`, or `.order_by()` on a prefetched manager builds a brand-new `QuerySet` and hits the database again—silently reintroducing N+1! Only `.all()` (with no extra chaining) reuses the cache, or use `Prefetch(..., to_attr="active_items")` and iterate the Python list."
- *Why does catching `IntegrityError` inside `with transaction.atomic():` without a nested savepoint fail on PostgreSQL?*
  "PostgreSQL marks the entire transaction as aborted (`InFailedSqlTransaction`) on the first SQL error. Every subsequent query in that block fails unless you wrapped the risky statement in its own nested `with transaction.atomic():` savepoint."
- *What is `ATOMIC_REQUESTS = True` in `DATABASES`, and do you recommend it?*
  "It wraps every HTTP view in a transaction automatically. It's convenient for small apps, **but** dangerous at scale: slow views hold DB transactions/connections open during template rendering or third-party HTTP calls. Explicitly scoping short `with transaction.atomic():` blocks around DB writes in `services.py` is much safer."

### E. Practical and Scenario-Based Questions

1. **Scenario (Intermittent Celery Crash):** 2% of newly uploaded documents fail in Celery with `Document.DoesNotExist: matching query does not exist`, yet checking the DB seconds later shows the document exists! Explain and fix.
   - **Approach:** Task was enqueued via `.delay(doc.id)` *inside* `transaction.atomic()` before commit. Wrap with `transaction.on_commit(lambda: ingest_document.delay(doc.id))`.
2. **Scenario (High-Throughput Worker Queue):** You have 10 workers pulling pending rows from a PostgreSQL `jobs` table. How do you ensure no two workers claim the same row without blocking each other?
   - **Approach:** Inside `transaction.atomic()`, query `Job.objects.select_for_update(skip_locked=True).filter(status="pending").order_by("created_at").first()`, mark it `processing`, and commit immediately.
3. **Scenario (Memory & Query Trade-off):** An endpoint calls `select_related("a", "b", "c").prefetch_related("tags", "comments", "attachments")` where each order has 500 comments. Latency is high despite only 4 SQL queries! Why?
   - **Approach:** Fetching `50 × 500 = 25,000` comment objects into Python memory + JSON serialization is slow even with zero N+1! Paginate comments on a separate endpoint or return only `comment_count` via `annotate()`/`Subquery` on the list view.

### Short Recap

- **`select_related()`** = SQL `JOIN` (1 query) for FK / OneToOne; **`prefetch_related()`** = `IN (...)` extra query + Python join for reverse FK / M2M.
- Calling `.filter()` on a prefetched relation **bypasses the cache**—use **`Prefetch(..., to_attr=...)`**.
- Use **`transaction.atomic()`** strictly around DB writes (never wrap external HTTP/LLM calls!).
- Nested `atomic()` creates a **savepoint**; lock rows in **sorted ID order** with **`select_for_update()`** to avoid deadlocks.
- **Always use `transaction.on_commit()`** before publishing Celery tasks or external notifications.

---

## 3.14 Caching, Celery, and Redis

### A. Concept and Definition

**Proper Definition:**
- **Caching** stores frequently read or expensive-to-compute results in fast in-memory storage (typically **Redis**) to reduce database load and latency.
- **Celery** is a distributed asynchronous task queue for Python that offloads slow, blocking, or scheduled work outside the HTTP request–response cycle.
- **Redis** is an in-memory key-value data structure store commonly serving three roles in Django stacks: **cache backend**, **Celery message broker**, and **Channels layer / rate-limit store**.

#### Django Cache Framework (4 Levels)

| Level | How It Works | Best For | Key Caution |
|---|---|---|---|
| **1. Per-site cache** | `UpdateCacheMiddleware` + `FetchFromCacheMiddleware` | Mostly static public sites | Terrible for personalized user APIs unless carefully keyed (`Vary`) |
| **2. Per-view cache** | `@cache_page(60 * 15)` | Public read-heavy endpoints (catalog, landing API) | Careful with user-specific responses (`Vary: Authorization` or avoid) |
| **3. Template fragment cache** | `{% cache 300 sidebar request.user.id %}` | Server-rendered heavy widgets | Only relevant for HTML templates |
| **4. Low-level cache API** | `cache.get()`, `cache.set()`, `cache.get_or_set()`, `cache.delete()` | **DRF APIs, DB aggregates, feature flags, LLM embedding/response caches** | Must handle **invalidation**, **TTL**, and **cache stampede**! |

#### Celery Architecture

```text
Django Web Worker (Producer)
  │  transaction.on_commit(lambda: task.delay(doc_id))
  ▼  Serializes JSON message (task name + args)
Broker (Redis / RabbitMQ)
  │  Durable queue (RabbitMQ stronger durability; Redis simpler/faster)
  ▼  Pulls message
Celery Worker(s) (Consumer processes — prefork / gevent / threads)
  │  Executes Python task → reads/writes DB, calls OpenAI/Stripe/SMTP
  ▼  (Optional) Writes status / return value
Result Backend (Redis / django-db)  ◄── Polled only if caller needs task result

Celery Beat (Scheduler — run EXACTLY 1 instance!)
  └──► Periodically pushes scheduled task messages into the Broker (cron-like)
```

#### `delay()` vs `apply_async()`

| Feature | `task.delay(*args, **kwargs)` | `task.apply_async(args=..., kwargs=..., ...)` |
|---|---|---|
| Simplicity | Shorthand wrapper | Full control |
| Countdown / ETA (schedule in future) | No | **Yes** (`countdown=60`, `eta=...`) |
| Custom queue / routing / priority | No | **Yes** (`queue="gpu_jobs"`, `priority=9`) |
| Expiry / retry policy / link callbacks | No | **Yes** (`expires=300`, `link=...`, `retry_policy=...`) |

#### Production Reliability Essentials for Celery
1. **Pass IDs, NEVER model instances!** Always serialize JSON-safe primitives (`ingest_doc.delay(doc.id)`), never pickle Django objects (stale data + security RCE risks with pickle!).
2. **Idempotent tasks:** Celery guarantees **at-least-once** delivery (if a worker crashes mid-task or `acks_late=True` redelivers, a task can run **twice**!). Design tasks so running them twice produces the exact same safe outcome (unique idempotency keys, check DB state `"already_processed"` before charging/sending!).
3. **Retries & exponential backoff:** Retry only **transient** errors (network timeouts, 429 rate limits, 5xx)—never `ValueError` or invalid payload—using `autoretry_for`, `retry_backoff=True`, `retry_jitter=True`, and `max_retries`.
4. **`acks_late=True` + `task_reject_on_worker_lost=True`:** Acknowledges message *after* task finishes instead of before, preventing lost jobs on container OOM/kill (requires tasks to be **idempotent**!).
5. **Time limits:** Always set `soft_time_limit` (raises `SoftTimeLimitExceeded` for graceful cleanup) and `time_limit` (hard kill) so stuck HTTP/LLM calls don't permanently clog workers.
6. **Celery Beat:** Run **only ONE Beat process** (otherwise every scheduled job fires N times!). Use `django-celery-beat` (`DatabaseScheduler`) when schedules change dynamically.
7. **Separate Redis DBs / instances** for cache (`LRU` eviction policy!) vs broker (**NO eviction!** Losing queued jobs when Redis fills RAM is catastrophic!).

#### Cache Stampede (Thundering Herd) & Fix
When a hot cache key expires, 500 concurrent requests miss cache together and slam PostgreSQL simultaneously.
- **Fixes:** Short random TTL jitter (`ttl + random.randint(0, 60)`), Redis distributed lock (only 1 request recomputes while others wait/serve stale), or **stale-while-revalidate** background refresh.

### B. Practical Example

```python
# apps/common/caching.py — Low-level cache-aside pattern with TTL jitter
import random
from django.core.cache import cache
from orders.models import Order
from django.db.models import Sum

def get_daily_revenue(day_str: str) -> str:
    key = f"stats:daily_revenue:{day_str}"
    cached = cache.get(key)
    if cached is not None:
        return cached

    total = Order.objects.filter(
        status="paid", created_at__date=day_str
    ).aggregate(s=Sum("amount"))["s"] or 0
    value = str(total)
    # Jitter reduces synchronized cache stampede expirations
    cache.set(key, value, timeout=300 + random.randint(0, 45))
    return value
```

```python
# config/celery.py
import os
from celery import Celery

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings.prod")
app = Celery("myplatform")
app.config_from_object("django.conf:settings", namespace="CELERY")
app.autodiscover_tasks()


# apps/documents/tasks.py — Idempotent, retrying, time-bounded Celery task
import httpx
from celery import shared_task
from django.db import transaction
from .models import Document

@shared_task(
    bind=True,
    autoretry_for=(httpx.TimeoutException, httpx.NetworkError),
    retry_backoff=True,          # 1s, 2s, 4s, 8s...
    retry_backoff_max=300,
    retry_jitter=True,           # Prevents retry storms!
    max_retries=5,
    acks_late=True,              # Acknowledge only after task succeeds
    soft_time_limit=120,
    time_limit=150,
)
def embed_document_task(self, document_id: int) -> str:
    # Atomic claim makes concurrent/duplicate deliveries idempotent
    with transaction.atomic():
        doc = Document.objects.select_for_update().get(pk=document_id)
        if doc.status == "indexed":
            return "already_indexed"
        doc.status = "processing"
        doc.save(update_fields=["status"])

    # External AI/embedding call OUTSIDE DB transaction!
    vectors = call_embedding_api(doc.text)
    save_vectors_to_store(doc.id, vectors)

    Document.objects.filter(pk=document_id).update(status="indexed")
    return "indexed"


# Triggering from services.py inside a transaction:
def upload_document(user, text: str) -> Document:
    with transaction.atomic():
        doc = Document.objects.create(owner=user, text=text, status="pending")
        transaction.on_commit(
            lambda: embed_document_task.apply_async(args=[doc.id], queue="ai_ingest")
        )
    return doc
```

**Line-by-line explanation of key lines:**
- `if cached is not None`: Never write `if cached:` because falsy cached values (`0`, `""`, `[]`, `False`) would look like cache misses!
- `timeout=300 + random.randint(0, 45)`: Adds jitter so related keys don't expire simultaneously.
- `autoretry_for=(...)` + `retry_backoff=True` + `retry_jitter=True`: Automatically retries transient network timeouts with randomized exponential backoff.
- `acks_late=True` + status check under `select_for_update()`: Makes task delivery crash-safe **and** idempotent.
- External `call_embedding_api()` **outside** `transaction.atomic()`: Prevents holding a Postgres lock/connection open during a 3-second API call.
- `apply_async(args=[doc.id], queue="ai_ingest")`: Routes heavy AI ingestion to dedicated workers so fast email/notification tasks aren't blocked!

### C. Interview Questions and Answers

- **Basic:** *What are the four roles Redis commonly plays in a Django backend, and how does Celery work?*
  "Redis commonly acts as Django's cache store, DRF's shared throttle backend, Celery's message broker (and optionally result backend), and Django Channels' pub/sub layer. Celery uses a producer–broker–worker pattern: Django pushes a JSON task message containing primitive IDs into the broker, and separate worker processes pull and run it asynchronously—returning the HTTP response right away while heavy work runs in the background."

- **Intermediate:** *What is the difference between `delay()` and `apply_async()`, and why must Celery tasks be idempotent?*
  "`delay()` is a simple shortcut for calling a task with positional/keyword arguments immediately on the default queue. `apply_async()` unlocks production controls like `countdown`/`eta`, custom queues, priority, and expiration. Tasks must be idempotent because Celery provides at-least-once delivery—if a worker crashes or a network blip happens before acknowledgment, the broker redelivers the task. Checking state like `if doc.status == 'indexed': return` or using unique DB constraints ensures duplicate runs never charge a customer twice or corrupt data."

- **Advanced / Scenario:** *What happens if you use the same Redis instance with `allkeys-lru` eviction for BOTH Django cache and the Celery broker?*
  "When Redis hits `maxmemory`, `allkeys-lru` starts evicting keys—and it won't distinguish cache entries from queued Celery task messages, silently **deleting pending background jobs**! In production, I isolate cache and broker onto separate Redis instances (or separate cloud services) with `allkeys-lru` on the cache and `noeviction` + AOF persistence on the broker—or use RabbitMQ as the broker for stricter durability and dead-letter queues."

### D. Cross-Questions and Answers

- *Why should you NEVER pass a Django model instance to `task.delay(user)`?*
  "First, JSON serializers (the safe default) can't serialize model objects. Second, switching to pickle exposes you to arbitrary code execution vulnerabilities if the broker is ever compromised. Third, the serialized object is stale by the time the worker runs—pass `user.id` and fetch fresh state from the DB."
- *How do you keep Celery workers from running out of DB connections or memory over time?*
  "Set `worker_max_tasks_per_child=500` (recycles leaky workers, crucial with PDF/ML libraries), right-size worker concurrency (`--concurrency`), and use PgBouncer or `CONN_MAX_AGE` appropriately."
- *How do you avoid a `slow_ai_task` starving `send_otp_email`?*
  "Route them to separate queues (`emails` vs `ai_ingest`) and run dedicated worker pools per queue—so a backlog of 5,000 PDF embeddings never delays a 200ms login OTP."

### E. Practical and Scenario-Based Questions

1. **Scenario (Duplicate Cron Execution):** Your Celery Beat daily billing report sends *3 duplicate emails* every morning after scaling Kubernetes web/worker pods to 3 replicas. Why?
   - **Approach:** Celery Beat was started inside each pod/container! Beat must run as a **single singleton deployment (`replicas: 1`)** or coordinated with a distributed lock (e.g., RedBeat).
2. **Scenario (Cache Invalidation):** Product prices are cached for 15 minutes, but users complain they still see old prices after an admin updates a product. Fix it.
   - **Approach:** Invalidate explicitly in the price-update service using `transaction.on_commit(lambda: cache.delete(f"product:{p.id}"))` (Wait: `on_commit` prevents a race where deleting inside the transaction lets another reader re-populate stale uncommitted data!). Or embed a version token in cache keys for bulk invalidations.
3. **Scenario (Observability / Monitoring):** How do you monitor Celery in production?
   - **Approach:** Track queue depth/backlog age (Prometheus/Redis length), task latency, failure/retry rates, and dead-letter/failed tasks (Flower, Sentry Celery integration, OpenTelemetry trace propagation). Alert when queue age crosses SLA thresholds.

### Short Recap

- **Cache:** Low-level cache-aside (`cache.get` checking `is not None`) + TTL jitter + `on_commit` invalidation; protect against stampedes.
- **Celery flow:** Producer (`on_commit`!) → **Broker** (`noeviction`!) → **Worker** (queues, retries/backoff, `acks_late`, time limits) → optional Result Backend.
- Always pass **primitive IDs**, make tasks **idempotent**, and isolate **fast queues vs slow AI queues**.
- Use **`apply_async()`** for `countdown`, `eta`, `queue`, and `expires`; run **exactly ONE Celery Beat** process.
- Separate **Redis cache (`allkeys-lru`)** from **Redis broker (`noeviction`)**.

---

## 3.15 Django Channels and WebSockets

### A. Concept and Definition

**Proper Definition:**
- **WebSocket** (RFC 6455) is a persistent, full-duplex, bi-directional communication protocol over a single TCP connection upgraded from HTTP (`ws://` / `wss://`).
- **Django Channels** extends Django from request–response HTTP into **ASGI**-powered asynchronous protocols—handling WebSockets, Server-Sent Events, background consumers, and real-time pub/sub **Channel Layers** (backed by Redis).

**Easy Explanation:**
- **HTTP** is like sending letters back and forth: the client asks, the server answers, the connection closes.
- **WebSocket** is like an open phone call: once connected, *both* client and server can push messages instantly at any moment—perfect for **chat apps, live notifications, collaborative docs, and streaming AI LLM tokens**!

#### HTTP vs WebSockets Comparison Table

| Dimension | HTTP (REST) | WebSockets |
|---|---|---|
| Connection lifecycle | Short-lived request → response (stateless per call) | Persistent TCP connection after `101 Switching Protocols` upgrade |
| Direction | Client-initiated only | **Full-duplex** (client ↔ server anytime) |
| Overhead per message | Full HTTP headers every request | Tiny frame header (2–14 bytes) after handshake |
| Load balancing / scaling | Stateless; trivial round-robin | Sticky connections / **Redis Channel Layer** required to broadcast across instances |
| Best for | Standard CRUD, file uploads, cacheable reads, public APIs | Chat, live dashboards, notifications, multiplayer, **real-time AI token streaming** |

#### WSGI vs ASGI (Cross-Ref: [Phase 4: FastAPI](./phase-4-fastapi.md))
- **WSGI** (Gunicorn/uWSGI): Synchronous, 1 request → 1 callable invocation; **cannot** hold WebSockets or native `async`/`await` concurrency.
- **ASGI** (Uvicorn/Daphne/Hypercorn): Async event-loop interface supporting HTTP, **WebSockets**, long-lived streaming, and lifespan events. One worker can hold **thousands of concurrent idle WebSocket connections** with tiny RAM overhead compared to threads!

#### Core Django Channels Building Blocks
1. **`ProtocolTypeRouter`:** Top-level router inside `asgi.py` dispatching `"http"` traffic to Django's normal ASGI app and `"websocket"` traffic to your Channels routing stack.
2. **`AsyncWebsocketConsumer` (vs sync `WebsocketConsumer`):** Async class handling `connect()`, `disconnect(close_code)`, and `receive(text_data)` without blocking the event loop. *(Any Django ORM call inside `AsyncWebsocketConsumer` **must** be wrapped with `database_sync_to_async` or use Django's async ORM `aget`/`acreate` methods!)*
3. **Channel Layers (`channels_redis`):** Redis-backed pub/sub bus connecting multiple Daphne/Uvicorn worker processes/pods so **User A connected to Pod 1** can send a message to **User B connected to Pod 2** via **groups**!
4. **Groups:** Named broadcast channels (e.g., `chat_room_42`, `user_notifications_7`). `group_add`, `group_send`, `group_discard` push an event dict to every socket subscribed to that group.

#### Auth & Scaling WebSockets in Production
- **Authentication:**
  - Browser session apps can use `AuthMiddlewareStack` (reads session cookie on handshake).
  - **JWT / SPA / Mobile apps:** Browser `WebSocket` API **cannot set custom `Authorization: Bearer` headers**! Safe production options:
    1. Send an **`HttpOnly; Secure; SameSite` cookie** containing the token (validated with Origin check via `AllowedHostsOriginValidator` to block Cross-Site WebSocket Hijacking!).
    2. Better for cross-origin/mobile: fetch a **single-use, short-lived (30s) ticket** over normal HTTPS `POST /api/ws-ticket/` stored in Redis, then connect with `wss://api.example.com/ws/chat/?ticket=<uuid>` (never log long-lived JWTs in URL query strings, because reverse proxies log URLs!).
- **Scaling WebSockets:**
  - **Stateless fan-out via Redis Channel Layer** (multiple Uvicorn/Daphne replicas share groups).
  - **Tune OS & proxy limits:** Nginx `proxy_set_header Upgrade $http_upgrade; proxy_set_header Connection "upgrade"; proxy_read_timeout`, file descriptors (`ulimit -n`), and Redis connection pool capacity.
  - **Heartbeats / ping-pong & auto-reconnect:** Detect dead mobile/proxy connections cleanly and implement exponential-backoff reconnect with `last_event_id` catch-up from DB/Redis Streams so no messages are missed during disconnects.
  - **When SSE (Server-Sent Events) beats WebSockets:** For **one-way AI LLM token streaming** (client sends 1 prompt via `POST`, server streams tokens back), **SSE over HTTP** is simpler, firewall-friendly, auto-reconnects, and uses standard `Authorization` headers—no WebSocket needed unless the client also streams audio/interrupts continuously!

### B. Practical Example

```python
# config/asgi.py
import os
from channels.routing import ProtocolTypeRouter, URLRouter
from channels.security.websocket import AllowedHostsOriginValidator
from django.core.asgi import get_asgi_application
from apps.chat.middleware import TicketAuthMiddleware
from apps.chat.routing import websocket_urlpatterns

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings.prod")
django_asgi_app = get_asgi_application()  # Initialize Django BEFORE importing consumers/models!

application = ProtocolTypeRouter({
    "http": django_asgi_app,
    "websocket": AllowedHostsOriginValidator(
        TicketAuthMiddleware(
            URLRouter(websocket_urlpatterns)
        )
    ),
})


# config/settings/base.py
CHANNEL_LAYERS = {
    "default": {
        "BACKEND": "channels_redis.core.RedisChannelLayer",
        "CONFIG": {"hosts": [("redis", 6379)]},
    },
}


# apps/chat/consumers.py — Room chat + AI streaming consumer
import json
from channels.db import database_sync_to_async
from channels.generic.websocket import AsyncWebsocketConsumer
from apps.chat.models import Room

class ChatConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        user = self.scope["user"]
        self.room_id = self.scope["url_route"]["kwargs"]["room_id"]
        self.group_name = f"chat_{self.room_id}"

        # Reject unauthenticated or unauthorized users BEFORE accept()!
        if not user.is_authenticated or not await self._has_access(user.id, self.room_id):
            await self.close(code=4403)
            return

        await self.channel_layer.group_add(self.group_name, self.channel_name)
        await self.accept()

    async def disconnect(self, close_code):
        if hasattr(self, "group_name"):
            await self.channel_layer.group_discard(self.group_name, self.channel_name)

    async def receive(self, text_data=None, bytes_data=None):
        payload = json.loads(text_data or "{}")
        text = payload.get("message", "").strip()
        if not text:
            return

        # Broadcast to ALL sockets in room across ALL server pods via Redis!
        await self.channel_layer.group_send(
            self.group_name,
            {"type": "chat.message", "user": self.scope["user"].id, "text": text},
        )

    async def chat_message(self, event):
        # Handler name matches event["type"] with "." replaced by "_"
        await self.send(text_data=json.dumps({"user": event["user"], "text": event["text"]}))

    @database_sync_to_async
    def _has_access(self, user_id: int, room_id: str) -> bool:
        return Room.objects.filter(id=room_id, members__id=user_id).exists()
```

**Line-by-line explanation of key lines:**
- `django_asgi_app = get_asgi_application()` **first**: Populates Django's `AppRegistry` before importing routing/consumers/models (avoids `AppRegistryNotReady`).
- `AllowedHostsOriginValidator`: Validates the `Origin` header on handshake to prevent Cross-Site WebSocket Hijacking (CSWSH).
- `await self.close(code=4403)` before `accept()`: Never accept unauthorized connections first—reject immediately during handshake with an app-defined `4xxx` code.
- `group_add` / `group_send` / `group_discard`: Routes messages through Redis so users on different Uvicorn/Daphne instances receive broadcasts seamlessly.
- `"type": "chat.message"` → `async def chat_message(self, event)`: Channels replaces `.` with `_` to invoke the right handler method on every consumer in the group.
- `@database_sync_to_async`: Safely executes synchronous Django ORM queries in a threadpool without blocking the asyncio event loop.

### C. Interview Questions and Answers

- **Basic:** *When would you use Django Channels and WebSockets instead of regular REST HTTP endpoints?*
  "I use REST HTTP for standard request–response operations like CRUD, uploads, and cacheable reads. I use Django Channels and WebSockets when the server needs to push updates in real time over a persistent bi-directional connection—such as chat apps, live collaborative boards, notifications, or interactive voice/AI streaming sessions—running under ASGI instead of WSGI."

- **Intermediate:** *How do Django Channels broadcast a message when your app runs on 5 separate server containers behind a load balancer?*
  "In-memory broadcasting would only reach sockets on the same container. With `channels_redis` configured as the **Channel Layer**, every server container connects to the same Redis pub/sub layer. Consumers subscribe their unique `channel_name` to a shared **group** like `chat_room_42`. When any consumer calls `group_send()`, Redis fans out that event to all containers holding members of that group, and each container pushes it down its local sockets."

- **Advanced / Scenario:** *How do you authenticate WebSocket connections securely with JWT when browser `WebSocket` APIs can't set `Authorization` headers, and what if you just need one-way LLM token streaming?*
  "I avoid putting long-lived JWTs in the query string because reverse proxies and APM tools log URLs in plaintext. Instead, either the browser sends an `HttpOnly; Secure; SameSite` auth cookie paired with `AllowedHostsOriginValidator`, or the client calls an authenticated HTTPS endpoint to mint a single-use 30-second opaque ticket stored in Redis and passes `?ticket=...` during the WebSocket handshake—my custom ASGI middleware deletes the ticket atomically and populates `scope['user']`. Also, for strictly one-way LLM token streaming, I often choose **Server-Sent Events (SSE)** instead of WebSockets because SSE works over standard HTTP with normal `Authorization` headers, reconnects natively, and passes through proxies more easily."

### D. Cross-Questions and Answers

- *What happens if you run a slow synchronous ORM query or `time.sleep(5)` directly inside `AsyncWebsocketConsumer.receive()`?*
  "It blocks the entire asyncio event loop on that worker, freezing **every** WebSocket connection served by that process! Always wrap sync ORM calls with `database_sync_to_async` (or use Django async ORM `aget`/`afilter` carefully) and offload slow CPU/LLM work to async HTTP clients (`httpx.AsyncClient`) or Celery tasks."
- *Why do you need `disconnect()` to call `group_discard()`?*
  "To clean up the closed socket's `channel_name` from the Redis group so Redis doesn't keep routing dead messages and leaking group membership state."
- *How do you push a real-time notification from a synchronous **Celery task** to a connected WebSocket user?*
  "Call `async_to_sync(get_channel_layer().group_send)(f'user_{user_id}', {'type': 'notify', 'payload': ...})`. Celery publishes to Redis, and Channels delivers it live to the user's open socket!"

### E. Practical and Scenario-Based Questions

1. **Scenario (Production Outage):** After deploying behind Nginx, WebSockets immediately disconnect with `400`/`502` or drop after 60 seconds of silence. Why?
   - **Approach:** Nginx needs `proxy_http_version 1.1;`, `proxy_set_header Upgrade $http_upgrade;`, and `proxy_set_header Connection "upgrade";` for the handshake. For 60s idle drops, raise `proxy_read_timeout` and send periodic application-level ping/pong heartbeats every 25–30s.
2. **Scenario (Data Loss on Reconnect):** A mobile user loses Wi-Fi for 10 seconds during chat/AI streaming and misses 15 tokens/messages. How do you design for recovery?
   - **Approach:** Channels groups are ephemeral fire-and-forget pub/sub—they don't replay missed messages! Persist messages in PostgreSQL (or Redis Streams with IDs), send a monotonic message ID with each frame, and on reconnect have the client request `GET /messages?after_id=...` (or send `last_id`) to replay missed items.
3. **Scenario (Scaling Limit):** At 50,000 concurrent connections, single Redis Channel Layer CPU spikes during large broadcast rooms. Options?
   - **Approach:** Shard/cluster Redis, offload high-fanout realtime pub/sub to dedicated Go/Elixir/managed brokers (Centrifugo, Pusher, Ably, AWS API Gateway WebSockets), or keep rooms small and throttle typing/presence events.

### Short Recap

- **WebSockets** = persistent full-duplex TCP connection; requires **ASGI** (`Uvicorn`/`Daphne`), NOT WSGI.
- **`ProtocolTypeRouter`** routes `"http"` and `"websocket"`; **`AllowedHostsOriginValidator`** blocks CSWSH.
- **Channel Layers (Redis) + Groups** enable cross-pod broadcasting (and push from Celery via `async_to_sync`).
- Never block the event loop in `AsyncWebsocketConsumer` — wrap sync ORM calls with **`database_sync_to_async`**.
- Authenticate with **`HttpOnly` cookies or short-lived single-use Redis tickets** (not long-lived JWTs in URLs); consider **SSE** for one-way AI token streaming!

---

## Phase 3 Quick Reference Summary

### SQL ↔ Django ORM Master Cheat Sheet

| SQL Pattern | Django ORM Equivalent | Key Interview Note |
|---|---|---|
| `SELECT * FROM t` | `M.objects.all()` | Lazy until evaluated; cached on full iteration |
| `SELECT a, b FROM t` | `M.objects.values("a", "b")` / `.only("a", "b")` | `only()` N+1s if you touch deferred fields |
| `WHERE a = 1 AND b > 2` | `M.objects.filter(a=1, b__gt=2)` | Keyword args combine with `AND` |
| `WHERE a = 1 OR b = 2` | `M.objects.filter(Q(a=1) \| Q(b=2))` | Bitwise `\|`, `&`, `~` — never Python `or`/`and`/`not` |
| `WHERE NOT (a = 1)` | `M.objects.exclude(a=1)` / `filter(~Q(a=1))` | Subtle differences on multi-value reverse joins |
| `INSERT INTO ...` | `M.objects.create(...)` | Fires `save()` + `pre_save`/`post_save` signals |
| `INSERT INTO ... VALUES (...), (...)` | `M.objects.bulk_create(objs, batch_size=500)` | Fast; **skips `save()` & signals** |
| `UPDATE t SET x = x - 1 WHERE id=1 AND x>=1` | `M.objects.filter(pk=1, x__gte=1).update(x=F("x") - 1)` | Atomic DB-side update; **skips `save()`, `auto_now`, signals** |
| `UPDATE ... CASE WHEN ...` | `M.objects.bulk_update(objs, ["x"], batch_size=500)` | Fast multi-row different values; skips `save()` & signals |
| `DELETE FROM t WHERE ...` | `M.objects.filter(...).delete()` | Uses Django collector; returns `(count, dict)` |
| `ORDER BY a DESC, b ASC` | `M.objects.order_by("-a", "b")` | Clear default `Meta.ordering` with `.order_by()` when grouping |
| `LIMIT 10 OFFSET 20` | `M.objects.order_by("id")[20:30]` | Slow at deep offsets; prefer keyset/`CursorPagination` |
| `GROUP BY s HAVING COUNT(*) > 5` | `M.objects.values("s").annotate(c=Count("id")).filter(c__gt=5)` | `.filter()` before = `WHERE`; after `annotate()` = `HAVING` |
| `COUNT(*)` / `EXISTS` | `qs.count()` / `qs.exists()` | Prefer `exists()` over `bool(qs)`! |
| `SELECT ... JOIN` (single-valued FK/O2O) | `M.objects.select_related("fk")` | **1 SQL query** |
| `WHERE fk_id IN (...)` (M2M / reverse FK) | `M.objects.prefetch_related("rel")` / `Prefetch(...)` | **1 extra query per relation**; `.filter()` later breaks cache! |
| Scalar correlated subquery | `Subquery(sub.values("col")[:1])` + `OuterRef("pk")` | Always slice `[:1]` |
| Boolean correlated subquery | `Exists(sub)` + `OuterRef("pk")` | Faster than `Count > 0` |
| `SELECT ... FOR UPDATE` | `M.objects.select_for_update()` (inside `atomic()`) | Lock in sorted ID order; `skip_locked=True` for DB queues |

### Key Django / DRF Lifecycles at a Glance

- **HTTP Request–Response:** `Nginx → WSGI/ASGI → Middleware (top→down) → URLConf → process_view → View [DRF Auth → Permissions → Throttling] → ORM/DB → Template/Serializer → Middleware (bottom→up) → Client`
- **DRF Serializer Validation:** `is_valid() → to_internal_value() (type + field validators) → validate_<field>() → Meta.validators → validate(attrs) → save() (create / update)` *(does NOT call `model.full_clean()`!)*
- **JWT Flow:** `Login → Access (5–15m) + Refresh (7d) → Bearer header check (signature + exp) → 401 on expiry → /refresh (rotate + blacklist old jti) → /logout (blacklist refresh)`
- **Safe Transaction + Async Task:** `with transaction.atomic(): db_writes(); transaction.on_commit(lambda: task.delay(obj.id))` *(never run HTTP/LLM calls inside `atomic()`!)*
- **WebSocket / Channels:** `Nginx (Upgrade headers) → ASGI (Uvicorn/Daphne) → ProtocolTypeRouter → AllowedHostsOriginValidator → Auth Middleware → AsyncWebsocketConsumer ↔ Redis Channel Layer Groups`

---

## Phase 3 Mixed Interview Test (10 Questions)

Try answering each aloud before reading the model answer.

1. **[Basic] What is the difference between `MVT` and `MVC`?**
   - **Model Answer:** In MVT, the Model handles data/ORM, the Template (or DRF Serializer) handles presentation, and the View handles request/business logic. Django itself plays the Controller role via `URLConf`, middleware, and request dispatching.

2. **[Basic] Why is `if qs.exists():` better than `if qs:`?**
   - **Model Answer:** `bool(qs)` evaluates the entire QuerySet and loads every matching row into `_result_cache` in memory. `qs.exists()` emits `SELECT 1 ... LIMIT 1` and returns a boolean immediately without instantiating model objects.

3. **[Intermediate] Given `Order(customer, status, amount)`, write the ORM query for customers whose paid orders total over `1000`, ordered highest first.**
   - **Model Answer:**
     ```python
     Order.objects.filter(status="paid")
         .values("customer_id")
         .annotate(total=Sum("amount"))
         .filter(total__gt=1000)
         .order_by("-total")
     ```
     Putting `.filter(status="paid")` before `.values().annotate()` creates `WHERE`; `.filter(total__gt=1000)` after `.annotate()` creates `HAVING`.

4. **[Intermediate] Why did a `post_save` signal NOT run when 10,000 rows were updated, and what else was skipped?**
   - **Model Answer:** They used `QuerySet.update()` (or `bulk_create()`/`bulk_update()`), which executes bulk SQL directly and bypasses `Model.save()`, `pre_save`/`post_save` signals, and `auto_now=True` timestamp updates.

5. **[Intermediate] Where does DRF call `has_object_permission()`, and what security bug happens if you forget that?**
   - **Model Answer:** It is called only when `self.get_object()` (or explicit `self.check_object_permissions(request, obj)`) runs—never automatically on `list()`, `create()`, or plain `APIView`s. If you don't scope `get_queryset()` by user/tenant, users can list or access other users' records (IDOR).

6. **[Code / Bug Hunt] Spot the TWO bugs in this snippet:**
   ```python
   with transaction.atomic():
       order = Order.objects.create(user=user, total=100)
       send_receipt_email.delay(order.id)
       try:
           charge_stripe_card(order)  # slow HTTP call
       except IntegrityError:
           log_error()
   ```
   - **Model Answer:** (1) `send_receipt_email.delay(order.id)` runs *before* `COMMIT`, so the worker can hit `DoesNotExist` or email for a rolled-back order—move it into `transaction.on_commit(...)`. (2) Calling slow external HTTP (`charge_stripe_card`) inside `transaction.atomic()` holds DB connections/locks idle; keep transactions DB-only and move external calls outside (or use an outbox/Celery task). *(Bonus: catching `IntegrityError` inside `atomic()` without a nested savepoint leaves PostgreSQL's outer transaction aborted!)*

7. **[Scenario] An API returning 50 orders with customer email and product SKUs fires 151 SQL queries. Fix it to 2 queries.**
   - **Model Answer:** Use `Order.objects.select_related("customer").prefetch_related(Prefetch("items", queryset=OrderItem.objects.select_related("product")))` and ensure the serializer reads `obj.items.all()` (never `.filter()` or `.count()` per row). Lock it down with `assertNumQueries(2)` in tests.

8. **[Scenario] How do you prevent negative inventory during a concurrent flash sale in Django?**
   - **Model Answer:** Use an atomic conditional `F()` update: `rows = Product.objects.filter(pk=pid, stock__gte=qty).update(stock=F("stock") - qty)` (checking `rows == 1`), plus a DB-level `CheckConstraint(condition=Q(stock__gte=0), name="stock_non_negative")` as a final guardrail.

9. **[Scenario] Your company wants stateless JWT auth across Django + FastAPI microservices, instant logout for stolen refresh tokens, and no `localStorage` XSS risk. Design it.**
   - **Model Answer:** Sign JWTs with asymmetric `RS256` (Django holds private key; FastAPI verifies via public key/JWKS locally). Use short-lived access tokens (5–15 min) and rotating, blacklisted refresh tokens (`ROTATE_REFRESH_TOKENS=True`, `BLACKLIST_AFTER_ROTATION=True`, daily `flushexpiredtokens`). Deliver tokens via `HttpOnly; Secure; SameSite` cookies (with CSRF protection) on web apps, and optionally keep a short-TTL Redis deny-list/`token_version` for immediate access-token revocation.

10. **[Scenario] Users stream tokens from an LLM in your Django app. Should you pick WSGI, Django Channels WebSockets, or SSE?**
    - **Model Answer:** Never sync WSGI (blocks one worker per stream). Run under **ASGI**. If the interaction is strictly one-way (client sends prompt via `POST`, server streams tokens back), **SSE over HTTP** is simpler, firewall-friendly, supports standard `Authorization` headers, and reconnects easily. Pick **Django Channels WebSockets** (with Redis Channel Layer + short-lived ticket auth) when you need true full-duplex bidirectional messaging (live chat, audio streaming, mid-stream client interrupts, presence).

---

*Continue to: [Phase 4: FastAPI](./phase-4-fastapi.md) · [Phase 5: Databases & Backend Engineering](./phase-5-database-backend.md) · [Comparisons & Formulas](./comparisons-and-formulas.md)*
