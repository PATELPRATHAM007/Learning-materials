# Phase 5: Database and Backend Engineering — Interview Prep Guide

> **Who this guide is for:** Backend and Python engineers preparing for technical interviews covering SQL, PostgreSQL, Redis, REST APIs, HTTP, Docker, Git, deployment, and testing.
>
> **How to use it:** Read each **Proper Definition** first, then the **Easy Explanation** so you can explain the concept in your own words. Study the code and expected output, then practice answering sections **C**, **D**, and **E** out loud.

## Table of Contents

- [5.1 SQL Joins and Subqueries](#51-sql-joins-and-subqueries)
- [5.2 Indexes and Query Optimization](#52-indexes-and-query-optimization)
- [5.3 Primary and Foreign Keys](#53-primary-and-foreign-keys)
- [5.4 Normalization and Denormalization](#54-normalization-and-denormalization)
- [5.5 ACID Properties](#55-acid-properties)
- [5.6 Transactions and Isolation Levels](#56-transactions-and-isolation-levels)
- [5.7 PostgreSQL Deep Dive](#57-postgresql-deep-dive)
- [5.8 Redis and Caching Patterns](#58-redis-and-caching-patterns)
- [5.9 REST API Principles](#59-rest-api-principles)
- [5.10 HTTP Methods and Status Codes](#510-http-methods-and-status-codes)
- [5.11 Docker, Git, and Deployment Basics](#511-docker-git-and-deployment-basics)
- [5.12 Unit Testing and Integration Testing](#512-unit-testing-and-integration-testing)
- [Phase 5 Quick Reference Summary](#phase-5-quick-reference-summary)
- [Phase 5 Mixed Interview Test](#phase-5-mixed-interview-test)

---

## 5.1 SQL Joins and Subqueries

### A. Concept and Definition

**Proper Definition:**
A **SQL JOIN** is a relational operator that combines rows from two or more tables based on a related column condition (typically matching a foreign key to a primary key). A **subquery** is a query nested inside another SQL statement (`SELECT`, `FROM`, `WHERE`, or `HAVING`). A **Common Table Expression (CTE)** (`WITH`) is a named temporary result set scoped to a single SQL statement. A **window function** performs a calculation across a set of rows related to the current row (`OVER (...)`) without collapsing the rows into a single summary row like `GROUP BY` does.

**Easy Explanation:**
In relational databases, we split data into clean tables (for example, `customers` and `orders`) so we do not duplicate information. A `JOIN` puts those pieces back together when you ask a question like "show me every order and who placed it." A subquery lets you ask a question inside another question, such as "show me customers who have placed at least one order."

#### Why We Use Them
- Combine normalized tables cleanly without duplicating customer/product data in every row.
- Express complex filtering, ranking, deduplication, and multi-step reporting logic directly inside the database (which avoids pulling millions of rows into Python memory).

#### How Joins Work Internally (Execution Strategies)
When PostgreSQL executes a join, the query planner usually picks one of three physical algorithms:
1. **Nested Loop Join:** For each row in the outer table, look up matching rows in the inner table (often using an index). Fast when the outer input is small and the inner join key is indexed.
2. **Hash Join:** Build an in-memory hash table from the smaller table on the join key, then scan the larger table and probe the hash table. Very fast for large unsorted equality joins (`=`). If the hash table exceeds `work_mem`, it spills temporary batches to disk.
3. **Merge Join:** Both inputs are sorted on the join key (via index scan or explicit `Sort`), then scanned together in parallel with two pointers. Great for large pre-sorted datasets and non-memory-heavy merges.

#### Types of SQL Joins

| Join Type | What Rows It Returns | Unmatched Left Rows | Unmatched Right Rows | Typical Use Case |
| --- | --- | --- | --- | --- |
| `INNER JOIN` | Only rows matching in both tables | Dropped | Dropped | List orders with valid customers |
| `LEFT JOIN` (`LEFT OUTER JOIN`) | All left rows + matching right rows (`NULL` if no match) | Kept (`NULL` right) | Dropped | List all customers, even those with zero orders |
| `RIGHT JOIN` (`RIGHT OUTER JOIN`) | All right rows + matching left rows (`NULL` if no match) | Dropped | Kept (`NULL` left) | Rarely used; usually rewritten as `LEFT JOIN` by swapping tables |
| `FULL OUTER JOIN` | All rows from both tables (`NULL` where no match) | Kept (`NULL` right) | Kept (`NULL` left) | Reconciling two data sources (e.g., bank ledger vs. app payments) |
| `CROSS JOIN` | Cartesian product (every left row paired with every right row) | Paired with all | Paired with all | Generating size × color product grids or date × store matrices |
| `SELF JOIN` | A table joined to itself using aliases | Depends (`INNER`/`LEFT`) | Depends (`INNER`/`LEFT`) | Employee → manager hierarchy, finding duplicate emails |

#### `INNER JOIN` vs `LEFT JOIN` Comparison Table

| Dimension | `INNER JOIN` | `LEFT JOIN` |
| --- | --- | --- |
| Output row count | `0` to `L × R` (never exceeds match count) | At least `L` (number of left rows), up to `L × R` |
| Unmatched left row | Excluded | Included with `NULL`s for right-table columns |
| Filter in `WHERE` on right table | Same semantics as `ON` | **Turns `LEFT JOIN` into `INNER JOIN`** unless you check `IS NULL`! |
| Filter in `ON` on right table | Filters joined pairs | Keeps all left rows; only matched right rows must pass the condition |
| Finding missing records ("anti-join") | Cannot do directly | `LEFT JOIN ... WHERE right.id IS NULL` |
| Planner optimization | More join-reordering freedom | Stricter ordering because outer nulls must be preserved |

#### Non-Correlated vs Correlated Subqueries
- **Non-correlated subquery:** Independent of the outer query. The database executes it once, computes the result, and feeds it to the outer query.
- **Correlated subquery:** References a column from the outer query (e.g., `WHERE o.customer_id = c.id`). Conceptually runs once per outer row, though modern planners (like PostgreSQL) often rewrite/de-correlate it into a Hash Semi Join or Anti Join when possible.

#### `EXISTS` vs `IN` (and the `NOT IN` + `NULL` Trap!)
- **`IN (subquery)`:** Checks whether a value equals any value returned by the subquery. Works well for small, static lists or non-null subquery results.
- **`EXISTS (SELECT 1 FROM ... WHERE ...)`:** Checks whether at least one matching row exists and stops scanning immediately on the first match (**short-circuit semi-join**). Usually clearer and safer for existence checks against large tables.
- **The `NOT IN` + `NULL` Trap (classic interview question!):**
  SQL uses **three-valued logic** (`TRUE`, `FALSE`, `UNKNOWN`).
  If the subquery returns `(1, 2, NULL)`, then `5 NOT IN (1, 2, NULL)` evaluates to:
  `5 != 1 AND 5 != 2 AND 5 != NULL` → `TRUE AND TRUE AND UNKNOWN` → **`UNKNOWN`**, which `WHERE` filters out!
  So **one single `NULL` in the subquery makes `NOT IN` return ZERO rows silently.**
  Always prefer **`NOT EXISTS`** (or `LEFT JOIN ... WHERE right.id IS NULL`, or explicitly filter `WHERE col IS NOT NULL`).

#### CTEs (`WITH`) and Window Functions Briefly
- **CTE (`WITH cte_name AS (...)`):** Improves readability by breaking complex queries into named top-to-bottom steps. In PostgreSQL 12+, non-recursive CTEs referenced once are **inlined** by default (like a subquery) unless marked `AS MATERIALIZED` or `AS NOT MATERIALIZED`. Recursive CTEs (`WITH RECURSIVE`) traverse trees/graphs (org charts, nested categories).
- **Window Functions (`OVER (PARTITION BY ... ORDER BY ...)`):** Keep every row while computing rankings or running totals within each partition:
  - `ROW_NUMBER()`: Always unique sequential numbers (`1, 2, 3, 4`), breaks ties arbitrarily unless `ORDER BY` is deterministic.
  - `RANK()`: Ties share the same rank, leaves gaps (`1, 2, 2, 4`).
  - `DENSE_RANK()`: Ties share the same rank, no gaps (`1, 2, 2, 3`).

#### When to Use, Advantages, Disadvantages, and Common Mistakes
- **Advantages:** Declarative, push computation close to data, optimizer chooses physical plan automatically.
- **Disadvantages:** Unindexed joins or careless `CROSS JOIN`s explode row counts (fan-out) and spike memory/disk I/O.
- **Common Mistakes:**
  1. Putting a right-table filter inside `WHERE` after a `LEFT JOIN`, silently turning it into an `INNER JOIN`.
  2. Joining two one-to-many tables together (e.g., `orders` → `order_items` and `orders` → `payments`) and calling `SUM(amount)`, causing **double counting** (join fan-out).
  3. Using `NOT IN` on a nullable column.
  4. Expecting `ROW_NUMBER()` tie-breaking to be consistent without including a unique column (like `id`) in `ORDER BY`.
  5. Using `SELECT *` in production joins, wasting network bandwidth and preventing Index Only Scans.

---

### B. Practical Example

#### Sample Tables and Data (PostgreSQL)

```sql
-- Sample schema & data
CREATE TABLE employees (
    id         INT PRIMARY KEY,
    name       TEXT NOT NULL,
    manager_id INT REFERENCES employees(id)
);

CREATE TABLE customers (
    id   INT PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE orders (
    id          INT PRIMARY KEY,
    customer_id INT REFERENCES customers(id),
    amount      NUMERIC(10, 2) NOT NULL
);

CREATE TABLE sizes (size_label TEXT);
CREATE TABLE colors (color_name TEXT);

INSERT INTO employees VALUES
    (1, 'Asha', NULL),
    (2, 'Ben',  1),
    (3, 'Cara', 1);

INSERT INTO customers VALUES
    (1, 'Alice'),
    (2, 'Bob'),
    (3, 'Chloe');

-- Note: order 103 has NULL customer_id (e.g., guest checkout / unlinked record)
INSERT INTO orders VALUES
    (101, 1,    50.00),
    (102, 1,   120.00),
    (103, NULL, 75.00),
    (104, 2,   120.00);

INSERT INTO sizes VALUES ('S'), ('M');
INSERT INTO colors VALUES ('Red'), ('Blue');
```

#### All 6 Joins Demonstrated

```sql
-- 1. INNER JOIN: only matched customer <-> order rows
SELECT c.name, o.id AS order_id, o.amount
FROM customers c
INNER JOIN orders o ON o.customer_id = c.id
ORDER BY o.id;

-- 2. LEFT JOIN: all customers (Chloe stays with NULL order columns)
SELECT c.name, o.id AS order_id, o.amount
FROM customers c
LEFT JOIN orders o ON o.customer_id = c.id
ORDER BY c.id, o.id;

-- 3. RIGHT JOIN: all orders (guest order 103 stays with NULL customer name)
SELECT c.name, o.id AS order_id, o.amount
FROM customers c
RIGHT JOIN orders o ON o.customer_id = c.id
ORDER BY o.id;

-- 4. FULL OUTER JOIN: all customers AND all orders
SELECT c.name, o.id AS order_id, o.amount
FROM customers c
FULL OUTER JOIN orders o ON o.customer_id = c.id
ORDER BY c.id NULLS LAST, o.id;

-- 5. CROSS JOIN: every size x every color (2 x 2 = 4 rows)
SELECT s.size_label, col.color_name
FROM sizes s
CROSS JOIN colors col
ORDER BY s.size_label, col.color_name;

-- 6. SELF JOIN: employee paired with their manager
SELECT e.name AS employee, m.name AS manager
FROM employees e
LEFT JOIN employees m ON e.manager_id = m.id
ORDER BY e.id;
```

**Expected Output for All 6 Joins:**

1. `INNER JOIN` (3 rows — Chloe and order 103 excluded):
```text
name  | order_id | amount
------+----------+--------
Alice |      101 |  50.00
Alice |      102 | 120.00
Bob   |      104 | 120.00
```

2. `LEFT JOIN` (4 rows — Chloe kept with `NULL`, order 103 excluded):
```text
name  | order_id | amount
------+----------+--------
Alice |      101 |  50.00
Alice |      102 | 120.00
Bob   |      104 | 120.00
Chloe |     NULL |   NULL
```

3. `RIGHT JOIN` (4 rows — order 103 kept with `NULL`, Chloe excluded):
```text
name  | order_id | amount
------+----------+--------
Alice |      101 |  50.00
Alice |      102 | 120.00
NULL  |      103 |  75.00
Bob   |      104 | 120.00
```

4. `FULL OUTER JOIN` (5 rows — both Chloe and order 103 kept):
```text
name  | order_id | amount
------+----------+--------
Alice |      101 |  50.00
Alice |      102 | 120.00
Bob   |      104 | 120.00
Chloe |     NULL |   NULL
NULL  |      103 |  75.00
```

5. `CROSS JOIN` (4 rows):
```text
size_label | color_name
-----------+-----------
M          | Blue
M          | Red
S          | Blue
S          | Red
```

6. `SELF JOIN` (3 rows — `LEFT JOIN` keeps CEO Asha with `NULL` manager):
```text
employee | manager
---------+--------
Asha     | NULL
Ben      | Asha
Cara     | Asha
```

#### Subqueries, `NOT IN` + `NULL` Trap, CTE, and Window Functions

```sql
-- TRAP: returns 0 rows because orders.customer_id contains a NULL (order 103)!
SELECT c.name
FROM customers c
WHERE c.id NOT IN (SELECT o.customer_id FROM orders o);

-- SAFE: NOT EXISTS correctly finds Chloe (customers with zero orders)
SELECT c.name
FROM customers c
WHERE NOT EXISTS (
    SELECT 1
    FROM orders o
    WHERE o.customer_id = c.id
);

-- Non-correlated subquery: orders strictly above the global average
SELECT id, amount
FROM orders
WHERE amount > (SELECT AVG(amount) FROM orders);

-- Correlated subquery: orders above THAT customer's own average
SELECT o.id, o.customer_id, o.amount
FROM orders o
WHERE o.amount > (
    SELECT AVG(o2.amount)
    FROM orders o2
    WHERE o2.customer_id = o.customer_id
);

-- CTE + Window functions comparing ROW_NUMBER, RANK, DENSE_RANK
WITH valid_orders AS (
    SELECT id, customer_id, amount
    FROM orders
    WHERE customer_id IS NOT NULL
)
SELECT
    id,
    amount,
    ROW_NUMBER() OVER (ORDER BY amount DESC, id ASC) AS row_num,
    RANK()       OVER (ORDER BY amount DESC)         AS rnk,
    DENSE_RANK() OVER (ORDER BY amount DESC)         AS dense_rnk
FROM valid_orders
ORDER BY amount DESC, id ASC;
```

**Line-by-Line Explanation:**
- `WHERE c.id NOT IN (SELECT o.customer_id FROM orders o)`: Evaluates `3 != 1 AND 3 != 1 AND 3 != NULL AND 3 != 2`, which reduces to `UNKNOWN`, returning zero rows.
- `WHERE NOT EXISTS (SELECT 1 ...)`: Tests row presence for each `c.id`; `NULL = 3` is `UNKNOWN` (not a match), so `NOT EXISTS` returns `TRUE` for Chloe.
- `WITH valid_orders AS (...)`: Filters out guest orders first for clarity.
- `ROW_NUMBER()`, `RANK()`, `DENSE_RANK()`: All three order orders by `amount DESC` (`120, 120, 50`) without collapsing rows. Adding `id ASC` in `ROW_NUMBER()` guarantees deterministic tie-breaking.

**Expected Output:**
```text
-- NOT IN query:       (0 rows)
-- NOT EXISTS query:   Chloe
-- Global AVG = 91.25: rows 102 (120.00), 104 (120.00)
-- Correlated query:   row 102 (120.00 > Alice's avg 85.00)

-- CTE + Window Functions:
id  | amount | row_num | rnk | dense_rnk
----+--------+---------+-----+----------
102 | 120.00 |       1 |   1 |         1
104 | 120.00 |       2 |   1 |         1
101 |  50.00 |       3 |   3 |         2
```

Notice the difference on row `101`: `ROW_NUMBER` gives `3`, `RANK` skips `2` and gives `3`, and `DENSE_RANK` gives `2` with no gap.

---

### C. Interview Questions and Answers

**Basic — Q1: What is the difference between `INNER JOIN` and `LEFT JOIN`?**
> "An `INNER JOIN` returns only the rows that have a matching key in both tables. A `LEFT JOIN` returns every row from the left table and attaches matching rows from the right table; if there is no match, the right-table columns come back as `NULL`. I use `INNER JOIN` when I only want complete pairs, like orders with valid customers, and `LEFT JOIN` when missing matches matter, like listing every customer including those with zero orders."

**Intermediate — Q2: Why should I be careful with `NOT IN` when using a subquery?**
> "Because of SQL's three-valued logic. If the subquery returns even one `NULL`, the expression `x NOT IN (1, 2, NULL)` evaluates to `x != 1 AND x != 2 AND x != NULL`, which becomes `UNKNOWN`. Since `WHERE` only keeps `TRUE` rows, the query silently returns zero rows. In production I almost always write `NOT EXISTS` or a `LEFT JOIN ... WHERE right.id IS NULL`, or explicitly add `IS NOT NULL` inside the subquery."

**Intermediate — Q3: What is the difference between `RANK()`, `DENSE_RANK()`, and `ROW_NUMBER()`?**
> "All three assign numbers within a window without collapsing rows like `GROUP BY`. `ROW_NUMBER()` always produces unique numbers `1, 2, 3, 4`, even for ties. `RANK()` gives ties the same number and leaves gaps, so `1, 2, 2, 4`. `DENSE_RANK()` gives ties the same number with no gaps, so `1, 2, 2, 3`. I use `ROW_NUMBER()` to grab strictly one latest row per user, and `DENSE_RANK()` for questions like 'find the second-highest distinct salary.'"

**Advanced / Scenario — Q4: Suppose a `LEFT JOIN` keeps returning fewer rows than expected. What is the first bug you look for?**
> "I immediately check the `WHERE` clause for any condition on the right table. For example, `LEFT JOIN orders o ON o.customer_id = c.id WHERE o.status = 'paid'` drops every customer with zero orders because their `o.status` is `NULL`, and `NULL = 'paid'` is `UNKNOWN`. Moving `o.status = 'paid'` into the `ON` clause filters only the joined orders while keeping all customers in the result."

---

### D. Cross-Questions and Answers

- **If the interviewer asks further: "Is `EXISTS (SELECT 1 ...)` faster than `EXISTS (SELECT * ...)`?"**
  > "In modern engines like PostgreSQL, SQL Server, and MySQL 8+, the planner ignores the select list inside `EXISTS`, so `SELECT 1` and `SELECT *` produce the same execution plan. I still write `SELECT 1` by convention because it signals to human readers that only row existence matters."

- **If the interviewer asks further: "When would you use a CTE versus a subquery or temporary table?"**
  > "I use CTEs for readability when breaking a multi-step query into named stages, or whenever I need recursion (`WITH RECURSIVE`). In PostgreSQL 12+, single-use non-recursive CTEs are inlined so they perform like subqueries. If a complex intermediate result is reused multiple times across expensive queries or needs its own index, I materialize it into a `TEMP TABLE` with `ANALYZE`."

- **If the interviewer asks further: "How do you avoid double counting when joining `orders` to both `order_items` and `order_payments`?"**
  > "That's a classic fan-out bug. If an order has 3 items and 2 partial payments, joining all three tables produces `3 × 2 = 6` rows, multiplying both totals. I pre-aggregate each child table in its own CTE grouped by `order_id` first, then join those 1-to-1 summaries back to `orders`."

- **If the interviewer asks further: "Does `UNION` or `UNION ALL` perform better?"**
  > "`UNION ALL` is faster because it simply appends the result sets. `UNION` removes duplicates, which requires an extra sort or hash aggregate step. Unless I explicitly need deduplication, I always use `UNION ALL`."

---

### E. Practical and Scenario-Based Questions

1. **Scenario — Fetching the latest status per ticket (Top-1 per group):**
   Use `ROW_NUMBER() OVER (PARTITION BY ticket_id ORDER BY created_at DESC, id DESC)` in a CTE and filter `WHERE rn = 1`. In PostgreSQL specifically, `SELECT DISTINCT ON (ticket_id) ... ORDER BY ticket_id, created_at DESC, id DESC` is even shorter and often faster with a matching index `(ticket_id, created_at DESC, id DESC)`.
2. **Scenario — N+1 Query Problem in Python/ORM:**
   Looping over 1,000 orders and accessing `order.customer.name` triggers 1 + 1,000 queries. Fix it using eager loading (`selectinload` / `joinedload` in SQLAlchemy, `select_related` / `prefetch_related` in Django) or a single explicit `JOIN`.
3. **Scenario — Debugging slow correlated subquery:**
   Run `EXPLAIN (ANALYZE, BUFFERS)`. If you see `SubPlan` executed thousands of times (`loops=50000`), rewrite it as a `JOIN`, `EXISTS`, or window function so PostgreSQL can pick a Hash Semi Join instead.
4. **Scenario — Deduplicating rows safely before adding a `UNIQUE` constraint:**
   Use a CTE with `ROW_NUMBER() OVER (PARTITION BY email ORDER BY updated_at DESC, id DESC) AS rn` and delete rows where `rn > 1` inside a transaction (backing up affected IDs first).
5. **Scenario — Testing join correctness:**
   Always include edge-case fixtures: an entity with 0 child rows, an entity with 2+ child rows, a child row with `NULL` FK, and tied timestamps/amounts.

---

### Short Recap

- `INNER` = matches only; `LEFT` = all left + matched right; `RIGHT` = all right + matched left; `FULL OUTER` = all from both; `CROSS` = Cartesian product; `SELF` = table to itself.
- Right-table filters in `WHERE` silently convert `LEFT JOIN` to `INNER JOIN`.
- Never use `NOT IN` on nullable columns — use `NOT EXISTS` to avoid the three-valued logic trap.
- `ROW_NUMBER()` = unique; `RANK()` = ties with gaps; `DENSE_RANK()` = ties without gaps.
- Pre-aggregate 1-to-many branches before joining to avoid double-counting fan-out.

---

## 5.2 Indexes and Query Optimization

### A. Concept and Definition

**Proper Definition:**
A database **index** is an auxiliary, persistent data structure maintained alongside a table that maps column values (or expressions) to physical row locations (`ctid` tuple pointers in PostgreSQL), allowing the database to locate matching rows without scanning the entire table (**sequential scan**). **Query optimization** is the process of reducing query latency and resource consumption (CPU, disk I/O, memory, locks) using proper indexing, query rewrites, schema design, and execution-plan inspection (`EXPLAIN ANALYZE`).

**Easy Explanation:**
A table without an index is like an unindexed 1,000-page textbook: to find "MVCC," you read every page from start to finish. An index is the book's back-of-the-book alphabetical index: it points you straight to page 412 in a few hops. The catch is that every time you add or change a chapter (insert/update/delete), you also have to update the index.

#### Why We Use Indexes (and the Cost)
- **Speed up reads:** Turns `O(N)` full-table scans into `O(log N)` B-tree lookups or `O(1)` hash lookups.
- **Enforce uniqueness:** PostgreSQL implements `PRIMARY KEY` and `UNIQUE` constraints using unique B-tree indexes.
- **Speed up sorting and joins:** Ordered indexes eliminate expensive `Sort` steps for `ORDER BY`, `DISTINCT`, and Merge Joins.
- **Write and storage cost (why you shouldn't index every column):**
  1. Every `INSERT` inserts an entry into every index on that table.
  2. Every `DELETE` leaves dead entries for `VACUUM` to clean up.
  3. Every `UPDATE` that modifies an indexed column (or creates a non-HOT tuple) must update the index — defeating PostgreSQL's **HOT (Heap-Only Tuple)** optimization.
  4. Indexes consume disk space and compete for RAM in `shared_buffers`, hurting cache hit ratios for genuinely useful pages.

#### Index Types in PostgreSQL

| Index Type | Best For | Supported Operators / Examples | Key Trade-off |
| --- | --- | --- | --- |
| **B-tree** (default) | General equality, ranges, sorting, uniqueness | `=`, `<`, `<=`, `>`, `>=`, `BETWEEN`, `IS NULL`, prefix `LIKE 'abc%'` | Cannot index leading wildcards `LIKE '%abc'`; larger than BRIN |
| **Hash** | Pure equality on large values | `=` only | Smaller than B-tree for long strings, WAL-logged since PG 10, but no range/sort/unique support |
| **GIN** (Generalized Inverted Index) | Multi-valued columns (`JSONB`, arrays, full-text `tsvector`, `pg_trgm`) | `@>`, `?`, `?&`, `?|`, `@@`, `LIKE '%mid%'` (with `pg_trgm`) | Very fast reads; slower writes and larger size (uses pending list to batch writes) |
| **GiST** (Generalized Search Tree) | Geometric/spatial (`PostGIS`), ranges (`tstzrange`), nearest-neighbor | `&&`, `<->`, `@>`, exclusion constraints (`EXCLUDE USING gist`) | Slightly slower exact lookups than GIN, faster updates and lossy check capability |
| **BRIN** (Block Range Index) | Huge append-only tables physically ordered by column (e.g., `created_at` on logs) | Range queries on correlated data | Tiny (often KB vs GB for B-tree); skips whole block ranges, useless if column values are randomly scattered |
| **Partial Index** | Queries that always filter a small hot subset (`WHERE status = 'pending'`) | Any type with a `WHERE` predicate | Much smaller and faster to update; planner only uses it if the query's `WHERE` implies the predicate |
| **Covering Index (`INCLUDE`)** | Enabling **Index Only Scans** without adding extra columns to sort key | B-tree/GiST + `INCLUDE (col1, col2)` | Avoids heap fetches when visibility map says page is all-visible; adds index storage |
| **Expression / Functional Index** | Queries wrapping a column in a function (`LOWER(email)`) | `CREATE INDEX ... ON users (LOWER(email))` | Query must use the *exact same expression* to match the index |

#### Composite Indexes and the Leftmost-Prefix Rule
A composite (multi-column) B-tree index on `(a, b, c)` sorts rows first by `a`, then within equal `a` by `b`, then within equal `(a, b)` by `c` — like a phonebook sorted by `(last_name, first_name)`.
- Queries filtering on `(a)`, `(a, b)`, or `(a, b, c)` can use the index efficiently.
- Queries filtering only on `(b)` or `(c)` generally **cannot** use a standard B-tree index walk (exception: PostgreSQL 18 introduced skip scan in limited cases, though you should not rely on it instead of proper column order).
- **Golden Rule for Column Order — Equality Before Range:**
  Put **equality columns (`=`, `IN`) first**, and **range/inequality columns (`>`, `<`, `BETWEEN`) last** (or sort columns).
  Example: `WHERE tenant_id = 42 AND status = 'open' AND created_at >= '2026-01-01'`
  - Good: `(tenant_id, status, created_at)` — narrows directly to the exact tenant and status slice, then range-scans `created_at`.
  - Bad: `(created_at, tenant_id, status)` — once the range starts on `created_at`, PostgreSQL has to scan all tenants and statuses inside that date window.

#### Reading `EXPLAIN` vs `EXPLAIN ANALYZE`
- **`EXPLAIN`:** Shows the planner's **estimated** execution plan without running the query. Safe on slow/destructive queries.
- **`EXPLAIN (ANALYZE, BUFFERS)`:** **Actually executes** the query (wrap `INSERT`/`UPDATE`/`DELETE` in `BEGIN; ... ROLLBACK;`!) and compares estimates against real execution times, real row counts, loops, and buffer cache hits vs disk reads.

Key plan nodes and metrics:
- **`Seq Scan`:** Reads every page of the table. Often **optimal** for small tables or queries fetching a large fraction (e.g., >10–20%) of rows.
- **`Index Scan`:** Walks the index tree, then fetches matching tuples from the table heap one by one. Fast for low selectivity (small result set).
- **`Index Only Scan`:** Answers the query completely from the index without touching the heap (requires all requested columns in the index key or `INCLUDE` + visibility map bit set, otherwise shows `Heap Fetches: N`).
- **`Bitmap Index Scan` + `Bitmap Heap Scan`:** Builds a bitmap of matching heap pages from one or more indexes, sorts page numbers so disk reads are sequential instead of random, and checks recheck conditions. Great for medium selectivity or combining two single-column indexes.
- **`Nested Loop` / `Hash Join` / `Merge Join`:** The three join algorithms covered in 5.1.
- **`cost=startup..total`:** Arbitrary planner cost units (`startup` = time to first row, `total` = time to all rows).
- **`rows` (estimated) vs `rows` (actual):** A huge gap (e.g., est `10`, actual `50000`) means stale statistics (`ANALYZE`) or skewed correlated columns — this is the #1 cause of bad plans.
- **`actual time=startup..total` (ms):** Per-loop wall-clock milliseconds; multiply by `loops` for total time!
- **`Buffers: shared hit=X read=Y`:** `hit` = served from PostgreSQL RAM (`shared_buffers`); `read` = fetched from OS cache or disk (much slower).

#### Common Mistakes
1. Wrapping an indexed column in a function (`WHERE DATE(created_at) = '2026-01-01'`) — breaks standard B-tree usage. Rewrite as a sargable range (`created_at >= '2026-01-01' AND created_at < '2026-01-02'`).
2. Leading wildcard `LIKE '%gmail.com'` with a B-tree index (use `pg_trgm` GIN index instead).
3. Implicit type mismatch (comparing a `TEXT` column to an integer parameter, forcing casts).
4. Creating a plain `CREATE INDEX` on a huge busy production table — it locks writes! Always use **`CREATE INDEX CONCURRENTLY`** in PostgreSQL production.
5. Over-indexing write-heavy tables or keeping unused duplicate indexes (e.g., having both `(a)` and `(a, b)` when `(a, b)` already serves lookups on `a`).

---

### B. Practical Example

```sql
CREATE TABLE orders (
    id          BIGSERIAL PRIMARY KEY,
    tenant_id   BIGINT NOT NULL,
    status      TEXT NOT NULL,
    total_cents INT NOT NULL,
    metadata    JSONB DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 1. Composite B-tree index: equality columns (tenant_id, status) BEFORE range (created_at)
CREATE INDEX CONCURRENTLY idx_orders_tenant_status_created
    ON orders (tenant_id, status, created_at DESC);

-- 2. Partial index: only track active/pending orders (tiny & fast to maintain)
CREATE INDEX CONCURRENTLY idx_orders_pending
    ON orders (created_at)
    WHERE status = 'pending';

-- 3. Covering index: enables Index Only Scan for dashboard totals
CREATE INDEX CONCURRENTLY idx_orders_tenant_cover
    ON orders (tenant_id, created_at DESC)
    INCLUDE (status, total_cents);

-- 4. Expression index: case-insensitive email lookup (on a users table)
-- CREATE INDEX CONCURRENTLY idx_users_lower_email ON users (LOWER(email));

-- 5. GIN index for fast JSONB containment queries (@>)
CREATE INDEX CONCURRENTLY idx_orders_metadata_gin
    ON orders USING GIN (metadata);

-- 6. BRIN index for append-only time-series log tables
-- CREATE INDEX idx_audit_logs_created_brin ON audit_logs USING BRIN (created_at);

-- Inspect real plan + I/O buffer usage
EXPLAIN (ANALYZE, BUFFERS)
SELECT status, total_cents
FROM orders
WHERE tenant_id = 42
  AND created_at >= now() - interval '7 days'
ORDER BY created_at DESC
LIMIT 20;
```

**Line-by-Line Explanation:**
- `CREATE INDEX CONCURRENTLY`: Builds the index without blocking concurrent `INSERT`/`UPDATE`/`DELETE` statements (cannot run inside a transaction block).
- `idx_orders_tenant_status_created`: Follows equality-before-range (`tenant_id`, `status`, then `created_at DESC`).
- `WHERE status = 'pending'`: Indexes only a small slice (e.g., 1% of rows instead of 50 million completed rows).
- `INCLUDE (status, total_cents)`: Stores non-key payload columns at the B-tree leaf level so PostgreSQL avoids visiting the table heap.
- `USING GIN (metadata)`: Enables fast `metadata @> '{"coupon": "SAVE10"}'` containment checks.
- `EXPLAIN (ANALYZE, BUFFERS)`: Runs the query and prints real timings, row counts, and buffer hits/reads.

**Expected Output (Illustrative `EXPLAIN (ANALYZE, BUFFERS)` Plan):**
```text
Limit  (cost=0.43..12.85 rows=20 width=12) (actual time=0.042..0.068 rows=20 loops=1)
  Buffers: shared hit=5
  ->  Index Only Scan using idx_orders_tenant_cover on orders
        (cost=0.43..145.20 rows=234 width=12) (actual time=0.040..0.064 rows=20 loops=1)
        Index Cond: ((tenant_id = 42) AND (created_at >= (now() - '7 days'::interval)))
        Heap Fetches: 0
        Buffers: shared hit=5
Planning Time: 0.182 ms
Execution Time: 0.095 ms
```

Reading the output:
- **`Index Only Scan`** used our covering index directly, and **`Heap Fetches: 0`** confirms zero table-page visits because the table was recently vacuumed.
- **`shared hit=5`** means only 5 RAM pages (40 KB) were read — zero slow disk reads.
- Execution took **0.095 ms**.

---

### C. Interview Questions and Answers

**Basic — Q1: How does a database index speed up reads, and why don't we just index every column?**
> "An index—usually a B-tree—stores sorted key values with pointers to table rows, so lookups take logarithmic time instead of scanning the entire table. We don't index every column because every write has to pay a tax: inserts add entries to every index, updates on indexed columns create extra index entries and hurt PostgreSQL's HOT optimization, and deletes leave dead entries for vacuuming. Too many indexes also eat disk space and crowd useful data out of RAM."

**Intermediate — Q2: Explain the leftmost-prefix rule for a composite index on `(a, b, c)`.**
> "A B-tree index on `(a, b, c)` is sorted by `a` first, then `b` within equal `a`, then `c` within equal `(a, b)`. So queries filtering on `(a)`, `(a, b)`, or `(a, b, c)` can jump straight to the right range. Queries filtering only on `(b)` or `(c)` generally can't do a direct tree lookup. That's also why I put equality columns first and range columns last."

**Intermediate — Q3: What is the difference between `EXPLAIN` and `EXPLAIN ANALYZE`?**
> "`EXPLAIN` only asks the query planner to estimate the plan without executing it, so costs and rows are guesses based on table statistics. `EXPLAIN ANALYZE` actually executes the query and reports real wall-clock times, real row counts, loop counts, and with `BUFFERS`, RAM hits versus disk reads. I use `EXPLAIN ANALYZE` on reads or wrap writes in `BEGIN ... ROLLBACK` so I don't mutate production data."

**Advanced / Scenario — Q4: Why might PostgreSQL ignore an index I created and choose a `Seq Scan` instead?**
> "Several common reasons: first, the table is small enough that reading a few pages sequentially beats jumping between index and heap. Second, the query isn't selective — if it fetches 25% of rows, random index lookups are slower than a sequential scan. Third, the query isn't sargable — for example wrapping the column in `LOWER(col)` or `DATE(col)` without a matching expression index. Fourth, stale statistics (`ANALYZE` hasn't run) or a data-type mismatch between parameter and column. I always verify with `EXPLAIN (ANALYZE, BUFFERS)` rather than guessing."

---

### D. Cross-Questions and Answers

- **If the interviewer asks further: "When would you choose BRIN over B-tree?"**
  > "For very large append-only tables—like billions of event logs or IoT readings—where the column values correlate strongly with physical insert order on disk, such as `created_at`. A BRIN index only stores the min/max value per block range, so it can be 1,000× smaller than a B-tree and nearly free to maintain, while still skipping irrelevant chunks of disk."

- **If the interviewer asks further: "How does a covering index (`INCLUDE`) help, and why does `Heap Fetches` sometimes show a non-zero number?"**
  > "`INCLUDE` puts extra payload columns inside the leaf nodes so queries can finish via an Index Only Scan without visiting the main table heap. However, PostgreSQL stores MVCC visibility information on the heap row, not in the index. It uses a Visibility Map to track which heap pages are all-visible. If `VACUUM` hasn't updated that map for recently modified pages, PostgreSQL still has to visit those heap pages to verify visibility, which increments `Heap Fetches`."

- **If the interviewer asks further: "What happens if you run plain `CREATE INDEX` on a 100-million-row production table?"**
  > "It acquires a `SHARE` lock, which allows reads (`SELECT`) but blocks all writes (`INSERT`, `UPDATE`, `DELETE`) until index creation finishes—potentially causing an outage. I use `CREATE INDEX CONCURRENTLY`, which builds the index in multiple passes without blocking writes. The caveat is it can't run inside a transaction block and if it fails partway, it leaves an `INVALID` index you must drop and retry."

- **If the interviewer asks further: "How do you spot unused indexes in PostgreSQL?"**
  > "I query `pg_stat_user_indexes` for indexes with `idx_scan = 0` (excluding unique/primary-key constraint indexes) over a representative traffic window like 30 days, and verify the table isn't a rare monthly reporting table before dropping them with `DROP INDEX CONCURRENTLY`."

---

### E. Practical and Scenario-Based Questions

1. **Scenario — API endpoint `GET /orders?status=open` suddenly slowed from 20 ms to 4 s after table grew to 50M rows:**
   Check `EXPLAIN (ANALYZE, BUFFERS)`. If `status='open'` is only 0.5% of rows (most are `closed`), create a **partial index** `ON orders (created_at DESC) WHERE status = 'open'`. Also check if pagination uses large `OFFSET 100000` (switch to keyset/cursor pagination).
2. **Scenario — Fixing a query filtering `LOWER(email) = LOWER($1)`:**
   Either create an expression index on `(LOWER(email))` or switch the column type to `CITEXT` / store normalized lowercase emails with a `CHECK (email = LOWER(email))` constraint.
3. **Scenario — Search box supporting substring matches `LIKE '%laptop%'`:**
   B-tree won't help. Enable `pg_trgm` extension and create a GIN trigram index: `CREATE INDEX CONCURRENTLY idx_products_name_trgm ON products USING GIN (name gin_trgm_ops);`. For linguistic word search, use `tsvector` + GIN full-text search.
4. **Scenario — Planner estimate says `rows=1` while actual says `rows=85000`:**
   Run `ANALYZE orders;`, increase `ALTER TABLE orders ALTER COLUMN col SET STATISTICS 500;`, or create extended statistics (`CREATE STATISTICS`) when two columns are strongly correlated (e.g., `country` and `currency`).
5. **Scenario — Monitoring query regressions:**
   Enable `pg_stat_statements` to track top queries by total execution time, mean latency, and buffer reads/misses, and set `log_min_duration_statement` (e.g., `200ms`) to capture slow queries with parameters.

---

### Short Recap

- **B-tree** = default (`=`, ranges, sort); **Hash** = `=` only; **GIN** = JSONB/arrays/full-text/trigrams; **GiST** = geo/ranges; **BRIN** = huge append-only ordered tables.
- **Partial** = small hot subset; **Covering (`INCLUDE`)** = Index Only Scan; **Expression** = matches `LOWER(col)` etc.
- Composite index order rule: **equality columns first, range columns last** (leftmost prefix).
- Always inspect slow queries with `EXPLAIN (ANALYZE, BUFFERS)` and check estimated vs actual rows.
- In production PostgreSQL, always build/drop indexes with `CONCURRENTLY`.

---

## 5.3 Primary and Foreign Keys

### A. Concept and Definition

**Proper Definition:**
A **Primary Key (PK)** is a column (or combination of columns) that uniquely identifies every row in a table and enforces both `UNIQUE` and `NOT NULL`. A **Foreign Key (FK)** is a constraint that links one or more columns in a child table to a `PRIMARY KEY` or `UNIQUE` key in a parent table, enforcing **referential integrity** so child rows cannot point to non-existent parent rows. **Constraints** (`UNIQUE`, `CHECK`, `NOT NULL`) are declarative rules enforced by the database engine on every write to guarantee valid data regardless of which application or script writes to the table.

**Easy Explanation:**
A primary key is a person's government ID number — no two people share it, and nobody is allowed to be missing one. A foreign key is a passport stamp referencing a real country code — you cannot attach an order to `customer_id = 9999` if customer 9999 does not exist. Constraints are guardrails built straight into the database so buggy app code cannot silently save garbage data.

#### Natural Key vs Surrogate Key
- **Natural key:** A real-world column that is already unique (e.g., `email`, `isbn`, `country_code`).
  - *Pros:* Meaningful, no extra ID column, sometimes saves a join.
  - *Cons:* Real-world values change (people change emails), are often wide strings (bloating every FK and index), and sometimes turn out not to be unique (e.g., reused phone numbers).
- **Surrogate key:** An artificial, immutable ID generated by the database/app (e.g., `BIGINT` identity or `UUID`).
  - *Pros:* Never changes, compact, uniform across tables, avoids leaking business values.
  - *Cons:* Requires an extra `UNIQUE` constraint on the business key (like `email`).
  - *Rule of thumb:* Use surrogate keys for almost all entity tables; small stable lookup tables (like ISO country codes `'US'`, `'IN'`) can safely use natural keys.

#### Choosing a Surrogate PK: `BIGSERIAL` / `IDENTITY` vs `UUIDv4` vs `UUIDv7`

| PK Type | Size | Ordering | Distributed Generation | Security (Enumeration) | Index Locality & Write Perf |
| --- | --- | --- | --- | --- | --- |
| `BIGSERIAL` / `BIGINT GENERATED ALWAYS AS IDENTITY` | 8 bytes | Monotonic ascending | Needs DB round-trip or sequence range | Predictable IDs (`/orders/101`, `/102`) — easy to guess volume/IDs | **Best**: appends cleanly to rightmost B-tree leaf page |
| `UUIDv4` (random) | 16 bytes | Random | Yes (app/client safe, zero coordination) | Unpredictable (unguessable) | **Worst at huge scale**: random inserts scatter across B-tree pages → page splits, write amplification, lower cache hit ratio |
| `UUIDv7` (time-ordered, RFC 9562; built into PG 18 `uuidv7()`) | 16 bytes | Unix ms timestamp prefix + random tail | Yes (app/client safe) | Much harder to guess exact IDs (timestamp leaks creation time) | **Great**: mostly sequential B-tree inserts + distributed safety |

*(Note: In PostgreSQL, prefer SQL-standard `BIGINT GENERATED ALWAYS AS IDENTITY` over legacy `BIGSERIAL` because it avoids accidental manual ID inserts and behaves cleanly with table ownership/permissions.)*

#### Foreign Key Referential Actions (`ON DELETE` / `ON UPDATE`)
- **`CASCADE`:** Deleting/updating the parent automatically deletes/updates matching child rows (e.g., deleting an `order` deletes its `order_items`). Dangerous on major entities like `users` where accidental deletes can wipe millions of audit/payment rows!
- **`SET NULL`:** Sets the child FK column to `NULL` when the parent is deleted (e.g., deleting a `category` leaves `product.category_id = NULL`). Requires the FK column to be nullable.
- **`RESTRICT`:** Immediately rejects deleting the parent if any child rows exist (cannot be deferred).
- **`NO ACTION` (PostgreSQL default):** Similar to `RESTRICT`, rejects deletion if child rows exist — **except** the check can be **deferred** until the end of the transaction (`DEFERRABLE INITIALLY DEFERRED`), allowing you to swap/reparent rows inside one transaction.

#### Other Core Constraints
- **`UNIQUE`:** Prevents duplicate values (allows multiple `NULL`s in standard SQL / PostgreSQL because `NULL != NULL`; in PostgreSQL 15+ you can specify `UNIQUE NULLS NOT DISTINCT` to treat `NULL`s as equal!).
- **`CHECK`:** Enforces a boolean expression per row (e.g., `CHECK (price_cents >= 0)`, `CHECK (end_at > start_at)`). Note: passes if expression evaluates to `TRUE` **or `UNKNOWN`** (when a column is `NULL`!), so pair with `NOT NULL`.
- **`NOT NULL`:** Forbids `NULL` values.

#### Why Indexing Foreign Key Columns Matters in PostgreSQL (Huge Interview Point!)
Unlike MySQL InnoDB, **PostgreSQL does NOT automatically create an index on a foreign key column!** (It only auto-creates indexes on `PRIMARY KEY` and `UNIQUE` constraints.)
Without an index on the child FK column (e.g., `orders.customer_id`):
1. **Slow joins:** `customers JOIN orders ON orders.customer_id = customers.id` must seq-scan `orders`.
2. **Slow parent `DELETE` / `UPDATE` (and lock timeouts!):** Deleting one row from `customers` triggers an internal referential-integrity check on `orders` to verify no child rows reference it (or to cascade/set null). Without an index on `orders.customer_id`, PostgreSQL performs a **full sequential scan of `orders` for every single deleted parent row** while holding row locks! Under production load, deleting 100 customers can stall the entire database.

#### Common Mistakes
1. Using `INT` (32-bit, max ~2.1 billion) instead of `BIGINT` for fast-growing tables like `events`, `orders`, or `audit_logs` — running out of IDs causes an outage.
2. Forgetting to index foreign key columns in PostgreSQL.
3. Putting `ON DELETE CASCADE` on financial/audit tables instead of soft-deletes or `RESTRICT`.
4. Validating uniqueness only in Python (`if not user_exists: insert()`) without a DB `UNIQUE` constraint — creates a **race condition** under concurrent requests!
5. Using `UUIDv4` as the clustered/primary key on billion-row write-heavy tables when `BIGINT` or `UUIDv7` would cut index bloat and disk I/O sharply.

---

### B. Practical Example

```sql
CREATE TABLE customers (
    -- Standard SQL identity column (preferred over BIGSERIAL)
    id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    -- Natural unique business key, normalized via CHECK
    email      TEXT NOT NULL UNIQUE,
    full_name  TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chk_customers_email_lower CHECK (email = LOWER(email))
);

CREATE TABLE orders (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id BIGINT NOT NULL
                REFERENCES customers(id) ON DELETE RESTRICT,
    status      TEXT NOT NULL DEFAULT 'pending',
    total_cents INT NOT NULL CHECK (total_cents >= 0),
    discount_id BIGINT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chk_orders_status
        CHECK (status IN ('pending', 'paid', 'shipped', 'cancelled'))
);

-- PostgreSQL does NOT auto-index FK columns — create it explicitly!
CREATE INDEX idx_orders_customer_id ON orders (customer_id);

CREATE TABLE order_items (
    id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    order_id   BIGINT NOT NULL
               REFERENCES orders(id) ON DELETE CASCADE,
    sku        TEXT NOT NULL,
    quantity   INT NOT NULL CHECK (quantity > 0),
    unit_cents INT NOT NULL CHECK (unit_cents >= 0),
    UNIQUE (order_id, sku)   -- Composite UNIQUE prevents duplicate SKU lines per order
);

CREATE INDEX idx_order_items_order_id ON order_items (order_id);

-- Test integrity guardrails
INSERT INTO customers (email, full_name) VALUES ('alice@example.com', 'Alice');
INSERT INTO orders (customer_id, status, total_cents) VALUES (1, 'paid', 5000);
INSERT INTO order_items (order_id, sku, quantity, unit_cents) VALUES (1, 'BOOK-01', 2, 2500);

-- Attempt 1: Deleting Alice fails due to ON DELETE RESTRICT
DELETE FROM customers WHERE id = 1;

-- Attempt 2: Invalid negative price fails due to CHECK constraint
INSERT INTO orders (customer_id, total_cents) VALUES (1, -100);

-- Attempt 3: Deleting order 1 cascades and deletes its order_items automatically
DELETE FROM orders WHERE id = 1;
```

**Line-by-Line Explanation:**
- `GENERATED ALWAYS AS IDENTITY PRIMARY KEY`: Auto-generates unique 64-bit monotonic integers and prevents accidental manual overrides.
- `email TEXT NOT NULL UNIQUE` + `CHECK (email = LOWER(email))`: Stops duplicate emails even under concurrent signups and rejects mixed-case bypasses like `'Alice@example.com'`.
- `REFERENCES customers(id) ON DELETE RESTRICT`: Protects historical orders from accidental customer deletion.
- `CREATE INDEX idx_orders_customer_id`: Prevents full-table scans on `orders` during joins and customer deletions.
- `REFERENCES orders(id) ON DELETE CASCADE`: Automatically removes line items when a draft order is deleted.
- `UNIQUE (order_id, sku)`: Composite unique constraint enforcing at most one line item per SKU per order.

**Expected Output:**
```text
INSERT 0 1   (customer 1 created)
INSERT 0 1   (order 1 created)
INSERT 0 1   (order_item 1 created)

ERROR: update or delete on table "customers" violates foreign key constraint
       "orders_customer_id_fkey" on table "orders"
DETAIL: Key (id)=(1) is still referenced from table "orders".

ERROR: new row for relation "orders" violates check constraint "orders_total_cents_check"
DETAIL: Failing row contains (2, 1, pending, -100, ...).

DELETE 1     (order 1 deleted; its child row in order_items is automatically deleted too)
```

---

### C. Interview Questions and Answers

**Basic — Q1: What is the difference between a Primary Key and a Foreign Key?**
> "A Primary Key uniquely identifies each row in its own table and cannot be `NULL`. A Foreign Key sits in a child table and points to a Primary Key or `UNIQUE` key in a parent table to enforce referential integrity—so you can't store an orphan order pointing to a customer that doesn't exist. Internally, PostgreSQL creates a unique B-tree index for a PK automatically, but it does **not** automatically index a FK."

**Intermediate — Q2: Should I use `BIGINT` identity or `UUID` for primary keys?**
> "For a single-database system where internal IDs aren't exposed directly in URLs, I prefer `BIGINT GENERATED ALWAYS AS IDENTITY` because it's only 8 bytes, fast to join, and inserts sequentially into the B-tree. If I need to generate IDs across distributed services/clients without DB round-trips or avoid exposing sequential IDs externally, I use `UUIDv7`—it gives me 128-bit uniqueness and global generation while staying time-ordered so the B-tree index doesn't suffer random `UUIDv4` page splits. Alternatively, some teams keep `BIGINT` internally for joins/PKs and expose a separate `public_id UUID` column in APIs."

**Intermediate — Q3: What is the difference between `RESTRICT` and `NO ACTION` on a foreign key in PostgreSQL?**
> "Both prevent deleting a parent row while matching child rows still exist. The subtle difference is timing: `RESTRICT` always checks immediately and cannot be deferred. `NO ACTION` is the default and can be marked `DEFERRABLE INITIALLY DEFERRED`, meaning PostgreSQL waits until `COMMIT`—which lets you temporarily break and re-link references within the same transaction."

**Advanced / Scenario — Q4: Why can forgetting an index on a foreign key column cause a production outage during a delete job?**
> "In PostgreSQL, foreign keys don't get an automatic index. So if a GDPR cleanup job deletes 5,000 rows from `users`, PostgreSQL checks every child table referencing `users(id)`—like a 50-million-row `events` table—to make sure no orphans remain or to cascade/set null. Without an index on `events.user_id`, PostgreSQL does a full sequential scan of `events` for each deleted user, saturating disk I/O and holding locks that pile up concurrent web requests. Adding a B-tree index on every FK column (except tiny tables) eliminates that."

---

### D. Cross-Questions and Answers

- **If the interviewer asks further: "Can a `UNIQUE` column contain multiple `NULL` values?"**
  > "Yes, by default in SQL and PostgreSQL, because `NULL` means 'unknown' and two unknowns are not considered equal. Starting in PostgreSQL 15, you can write `UNIQUE NULLS NOT DISTINCT` when you want at most one `NULL` row—for instance, enforcing only one global default config row where `tenant_id IS NULL`."

- **If the interviewer asks further: "If I already validate uniqueness and positive amounts in FastAPI/Pydantic, why duplicate those rules as DB constraints?"**
  > "Application checks can't prevent race conditions across concurrent workers—two signup requests can both check `email` doesn't exist and both insert. App checks also get bypassed by background scripts, migrations, other microservices, or manual SQL fixes. Database constraints are the last, atomic line of defense."

- **If the interviewer asks further: "How do you add a `NOT NULL` or `CHECK` constraint to a huge live PostgreSQL table without locking traffic?"**
  > "Use the two-step safe pattern: `ALTER TABLE orders ADD CONSTRAINT chk_total CHECK (total_cents >= 0) NOT VALID;`—this takes only a brief metadata lock and enforces the rule on *new* writes immediately. Then run `ALTER TABLE orders VALIDATE CONSTRAINT chk_total;`, which scans existing rows using a `SHARE UPDATE EXCLUSIVE` lock that does **not** block reads or writes. Since PostgreSQL 12, a validated `CHECK (col IS NOT NULL)` lets you add `NOT NULL` instantly with zero full-table lock."

---

### E. Practical and Scenario-Based Questions

1. **Scenario — Multi-tenant app security + IDs:**
   Use `BIGINT` internal PK for fast joins + foreign keys, expose `UUID` `public_id` in REST URLs so competitors cannot scrape `/api/invoices/1042` to count your customers, and still enforce authorization (`WHERE id = $1 AND tenant_id = $2`).
2. **Scenario — Finding all unindexed foreign keys in PostgreSQL:**
   Query `pg_constraint` (`contype = 'f'`) left-joined against `pg_index` checking for matching leading index columns (`conkey` prefix). Run this automatically in CI migrations!
3. **Scenario — Composite primary key vs surrogate PK on a join table:**
   On a pure many-to-many join table like `post_tags (post_id, tag_id)`, a composite PK `PRIMARY KEY (post_id, tag_id)` is ideal — it guarantees uniqueness and saves an extra ID column and index. Remember to add a reverse index on `(tag_id)` (or `(tag_id, post_id)`) for reverse lookups!
4. **Scenario — Handling a `UniqueViolation` cleanly in Python:**
   Never run `SELECT` then `INSERT`. Just `INSERT`, catch `psycopg.errors.UniqueViolation` / SQLAlchemy `IntegrityError`, rollback the savepoint/tx, and return HTTP `409 Conflict` (or use `INSERT ... ON CONFLICT DO NOTHING / DO UPDATE`).
5. **Scenario — Replacing `INT` PK approaching 2.1B limit with zero downtime:**
   Add a new `BIGINT` column, dual-write via trigger/app, backfill in batches, swap constraints/indexes, and rename columns in a brief metadata swap.

---

### Short Recap

- **PK** = `UNIQUE` + `NOT NULL` (auto-indexed). **FK** = enforces referential integrity (**NOT** auto-indexed in PostgreSQL!).
- Prefer `BIGINT GENERATED ALWAYS AS IDENTITY` internally; use `UUIDv7` when you need distributed generation without `UUIDv4` B-tree write fragmentation.
- `CASCADE` deletes children; `SET NULL` nulls FK; `RESTRICT` fails immediately; `NO ACTION` (default) allows deferred check inside transactions.
- Always enforce `UNIQUE`, `CHECK`, and `NOT NULL` in the DB to prevent race conditions.
- Always add `NOT VALID` + `VALIDATE CONSTRAINT` for live huge tables.

---

## 5.4 Normalization and Denormalization

### A. Concept and Definition

**Proper Definition:**
**Database normalization** is a systematic design process of organizing relational tables and columns to minimize data redundancy and eliminate **modification anomalies** (insertion, update, and deletion anomalies) by decomposing tables according to **functional dependencies** (1NF, 2NF, 3NF, BCNF). **Denormalization** is the intentional, controlled re-introduction of redundant data (such as precomputed totals or duplicated snapshot columns) into a normalized schema to speed up read-heavy queries at the cost of extra write complexity and storage.

**Easy Explanation:**
Normalization follows the rule "store every fact in exactly one place." If a customer changes their city, you update one row — not 500 past orders. Denormalization is the deliberate shortcut you take *later*, only when measurements prove that joining tables on every request is too slow (or when you intentionally want to freeze a historical snapshot like `price_at_purchase`).

#### Why Normalization Exists — The Three Data Anomalies
When everything is stuffed into one giant spreadsheet-like table (`order_id, customer_name, customer_email, product_name, product_price, qty`):
1. **Insertion anomaly:** You cannot add a new product (`USB-C Cable, $15`) to the catalog until someone buys it in an order (because `order_id` is required!).
2. **Update anomaly:** Customer Alice changes her email, so you update row 101 and forget row 102 — now the database contradicts itself!
3. **Deletion anomaly:** Customer Bob placed only one order containing the only copy of `"Mechanical Keyboard"`. Deleting Bob's order also wipes out the entire fact that the product exists and its price!

#### The Normal Forms (Step by Step)

| Normal Form | Formal Rule | Simple Test |
| --- | --- | --- |
| **1NF** (First) | Every column holds a single **atomic** value; no repeating groups (`item1, item2`) or comma-separated lists (`'book,pen'`); every row is uniquely identifiable. | "Is each cell one single value, and is there a primary key?" |
| **2NF** (Second) | Must be in **1NF**, AND no **partial dependency** — every non-key attribute must depend on the **entire** composite primary key, not just part of it. | *(Automatically satisfied if PK is a single column!)* |
| **3NF** (Third) | Must be in **2NF**, AND no **transitive dependency** — non-key attributes must depend *only* on the PK, not on another non-key column (`A → B → C`). | "Every non-key column depends on the key, the whole key, and nothing but the key." |
| **BCNF** (Boyce-Codd) | Strictly stronger than 3NF: for **every** non-trivial functional dependency `X → Y`, `X` must be a **superkey** (handles rare overlapping composite candidate keys). | "Does any non-superkey determine another column?" |

*(Note on `price_at_purchase` / `shipping_address` in e-commerce: storing `unit_price_at_purchase` on `order_items` is **NOT** a normalization bug — it is a distinct historical business fact! If product price rises from \$20 to \$25 tomorrow, past invoices must still show \$20.)*

#### Normalization vs Denormalization Comparison Table

| Dimension | Normalization (3NF / BCNF) | Denormalization |
| --- | --- | --- |
| Primary goal | Data integrity, minimal redundancy, zero anomalies | Fast read performance, fewer joins, precomputed aggregates |
| Best workload | **OLTP** (transactional apps: banking, orders, SaaS CRUD) | **OLAP** / analytics, dashboards, search feeds, read-heavy APIs |
| Storage usage | Minimal (each fact stored once) | Higher (duplicated columns, summary tables, materialized views) |
| Write speed & safety | Fast & simple (update 1 row); low risk of stale data | Slower & error-prone (must sync copies via transaction/trigger/queue) |
| Read speed | Requires `JOIN`s across tables | Very fast (single-table reads or pre-aggregated scans) |
| Risk of inconsistency | Very low | High if synchronization logic misses an edge case |

#### When to Use & Common Mistakes
- **Default rule:** Start normalized (**3NF**). Denormalize *only after* profiling proves joins/aggregations are the real bottleneck — and prefer **indexes** and **caching** (Redis) or **PostgreSQL Materialized Views** before mutating your source-of-truth schema.
- **Common Mistakes:**
  1. Storing comma-separated IDs like `'12,45,78'` in a single column (violates 1NF — impossible to index, join, or put FKs on).
  2. Prematurely denormalizing everything in v1 because "joins are slow" (modern Postgres handles indexed joins in sub-milliseconds!).
  3. Over-normalizing tiny immutable attributes (like splitting `street`, `city`, `zip_code` into 5 lookup tables when nobody queries them independently).
  4. Forgetting to document whether a duplicated column is a **frozen snapshot** (should *not* update when source changes, e.g., `order_items.unit_price`) vs a **cached copy** (must stay in sync, e.g., `posts.comment_count`).

---

### B. Practical Example

#### BEFORE: Unnormalized E-Commerce Table (Anomalies!)

```text
-- Table: raw_orders (PK: none clean — repeating groups & mixed entities)
order_id | customer_name | customer_email    | products              | prices     | category
---------+---------------+-------------------+-----------------------+------------+------------
101      | Alice         | alice@mail.com    | Laptop, Mouse         | 1000, 25   | Tech, Tech
102      | Alice         | alice@oldmail.com | Mouse                 | 25         | Tech
103      | Bob           | bob@mail.com      | Standing Desk         | 450        | Furniture
```

Look at all the problems in `raw_orders`:
- **Violates 1NF:** `products` and `prices` hold comma-separated lists.
- **Insertion anomaly:** Cannot add a new product `"Monitor"` with price `$300` without inventing a fake order.
- **Update anomaly:** Alice has **two conflicting emails** (`alice@mail.com` vs `alice@oldmail.com`).
- **Deletion anomaly:** Deleting order `103` erases `"Standing Desk"` and its price `$450` forever.

#### Progression Through 1NF → 2NF → 3NF

1. **After 1NF** (one value per cell; composite PK `(order_id, product_id)`):
   `order_lines_1nf(order_id, product_id, customer_id, customer_email, product_name, category_name, qty, current_price)`
   - *Still has **2NF partial dependencies**:* `customer_email` depends only on `order_id` (not `product_id`); `product_name` and `current_price` depend only on `product_id` (not `order_id`).
2. **After 2NF** (split out `orders` and `products`):
   - `orders_2nf(order_id PK, customer_id, customer_email)`
   - `products_2nf(product_id PK, product_name, category_name, category_tax_rate, current_price)`
   - `order_items(order_id, product_id, qty, unit_price_at_purchase, PK(order_id, product_id))`
   - *Still has **3NF transitive dependencies**:*
     In `orders_2nf`: `order_id → customer_id → customer_email`.
     In `products_2nf`: `product_id → category_name → category_tax_rate`.
3. **After 3NF** (clean, normalized SQL schema — zero anomalies!):

```sql
CREATE TABLE customers (
    id    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name  TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE
);

CREATE TABLE categories (
    id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE,
    tax_rate NUMERIC(5, 4) NOT NULL CHECK (tax_rate >= 0)
);

CREATE TABLE products (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    category_id   BIGINT NOT NULL REFERENCES categories(id),
    name          TEXT NOT NULL,
    current_price NUMERIC(10, 2) NOT NULL CHECK (current_price >= 0)
);

CREATE TABLE orders (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id BIGINT NOT NULL REFERENCES customers(id),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE order_items (
    order_id               BIGINT NOT NULL REFERENCES orders(id) ON DELETE CASCADE,
    product_id             BIGINT NOT NULL REFERENCES products(id),
    qty                    INT NOT NULL CHECK (qty > 0),
    -- Historical snapshot (NOT redundant denormalization — legally must stay frozen!)
    unit_price_at_purchase NUMERIC(10, 2) NOT NULL CHECK (unit_price_at_purchase >= 0),
    PRIMARY KEY (order_id, product_id)
);

-- Controlled Denormalization for slow dashboard query:
-- Materialized view pre-aggregating daily revenue per category
CREATE MATERIALIZED VIEW mv_daily_category_sales AS
SELECT
    DATE(o.created_at) AS sale_date,
    c.name             AS category_name,
    SUM(oi.qty * oi.unit_price_at_purchase) AS revenue
FROM orders o
JOIN order_items oi ON oi.order_id = o.id
JOIN products p     ON p.id = oi.product_id
JOIN categories c   ON c.id = p.category_id
GROUP BY DATE(o.created_at), c.name;

-- Unique index enables non-blocking REFRESH MATERIALIZED VIEW CONCURRENTLY
CREATE UNIQUE INDEX idx_mv_daily_cat_unique
    ON mv_daily_category_sales (sale_date, category_name);
```

**Line-by-Line Explanation:**
- Each real-world entity (`customers`, `categories`, `products`, `orders`, `order_items`) lives in its own table so every fact is stored once.
- `unit_price_at_purchase` is kept in `order_items` intentionally so future price edits in `products` never rewrite old invoices.
- `mv_daily_category_sales` gives us **controlled denormalization**: writes remain 100% normalized and anomaly-free, while the analytics dashboard reads a tiny pre-aggregated table refreshed periodically with `REFRESH MATERIALIZED VIEW CONCURRENTLY mv_daily_category_sales;`.

**Expected Output (After inserting Alice/Bob/Tech/Furniture and querying the normalized tables + view):**
```text
sale_date  | category_name | revenue
-----------+---------------+---------
2026-12-27 | Furniture     |  450.00
2026-12-27 | Tech          | 1050.00
```
- Updating Alice's email now touches **1 single row** in `customers`.
- Deleting order `103` leaves `"Standing Desk"` safely in `products`.
- Adding `"Monitor"` works immediately without needing any fake order.

---

### C. Interview Questions and Answers

**Basic — Q1: What are 1NF, 2NF, and 3NF in plain English?**
> "1NF means every cell stores a single atomic value—no comma-separated lists or repeating columns—and rows are uniquely identified. 2NF builds on 1NF and removes partial dependencies, meaning every non-key column depends on the *whole* primary key, which matters when you have a composite PK. 3NF builds on 2NF and removes transitive dependencies, meaning a non-key column can't depend on another non-key column—like storing `customer_email` on the `orders` table when it actually depends on `customer_id`. People summarize 3NF as: 'the key, the whole key, and nothing but the key.'"

**Intermediate — Q2: What is BCNF, and how does it differ from 3NF?**
> "BCNF—Boyce-Codd Normal Form—is a slightly stricter version of 3NF. It says that for every functional dependency `X → Y`, `X` must be a superkey. Most real-world 3NF schemas are already in BCNF; the gap only appears when a table has multiple overlapping composite candidate keys—for instance, a tutoring table where each tutor teaches only one subject, so `tutor → subject`, yet `tutor` alone isn't the PK `(student, subject)`."

**Intermediate — Q3: Is storing `order_total` or `unit_price_at_purchase` on an order a violation of normalization?**
> "`unit_price_at_purchase` is **not** a violation—it's a distinct historical fact, because product prices change over time and past receipts shouldn't change retroactively. `order_total`, on the other hand, *is* derived from `SUM(qty * unit_price_at_purchase)` on `order_items`, so storing it on `orders` is denormalization. That's totally valid when you maintain it inside the same transaction or freeze it once the order transitions to `paid`."

**Advanced / Scenario — Q4: When would you deliberately denormalize a schema in production?**
> "Only after normalization and proper indexing aren't enough—for example, when a read-heavy dashboard or social feed does expensive multi-table `COUNT`/`SUM` aggregations on millions of rows on every page load. Even then, I prefer safer forms first: a Redis cache, a PostgreSQL materialized view, or a dedicated summary/read table updated asynchronously. If I duplicate a column in an OLTP table (like `post.like_count`), I keep the normalized source-of-truth rows and update the counter atomically in the same transaction or via an idempotent job with periodic reconciliation."

---

### D. Cross-Questions and Answers

- **If the interviewer asks further: "How do you prevent a denormalized counter like `unread_notifications_count` from drifting out of sync?"**
  > "Update it inside the same DB transaction as inserting/marking the notification (or via atomic `UPDATE ... SET count = count + 1`), AND run a periodic background reconciliation job that recomputes the true `COUNT(*)` from the source table and fixes any drift while logging an alert."

- **If the interviewer asks further: "What about JSONB in PostgreSQL — doesn't that violate 1NF?"**
  > "Strictly speaking, yes if you cram core relational entities like order items or customer addresses into JSONB instead of tables. I use JSONB strictly for truly dynamic, sparse, schema-less attributes—like webhook payloads or custom tenant preferences—that I don't need foreign keys or complex relational joins on."

- **If the interviewer asks further: "What is the Star Schema in data warehouses?"**
  > "In analytics (OLAP), teams intentionally denormalize into a Star Schema: a central **fact table** (e.g., `fact_sales` with metrics and FK keys) surrounded by wide, flattened **dimension tables** (`dim_customer`, `dim_product`, `dim_date`). That minimizes joins during massive analytical scans."

---

### E. Practical and Scenario-Based Questions

1. **Scenario — Legacy table has `tags TEXT` storing `'python,sql,docker'`:**
   Refactor to 1NF/3NF: create `tags(id, name UNIQUE)` and join table `article_tags(article_id, tag_id, PRIMARY KEY(article_id, tag_id))`. Backfill using PostgreSQL `string_to_array` + `UNNEST`.
2. **Scenario — Dashboard query takes 8 seconds aggregating 100M `order_items`:**
   Introduce a daily roll-up table (`daily_sales_summary`) or `MATERIALIZED VIEW` refreshed concurrently every 5 minutes (keeping exact real-time numbers only for today's partial slice merged with `UNION ALL`).
3. **Scenario — Debugging stale customer names shown on invoices:**
   Check whether the bug is an unwanted cached copy (forgot to join `customers`) vs an intentional legal snapshot (customer renamed their company, old invoice *must* keep the name billed at invoice time).
4. **Scenario — Designing a multi-address checkout flow:**
   Keep `customer_addresses` normalized for saved addresses, AND copy the chosen address fields (or `address_snapshot JSONB`) onto `orders` at checkout so editing a saved address later doesn't redirect an already-shipped order's record!
5. **Scenario — Testing denormalized materialized views:**
   Assert in integration tests that after inserting/deleting orders and calling `REFRESH MATERIALIZED VIEW`, view totals exactly match the live normalized `JOIN` query.

---

### Short Recap

- Normalization eliminates **insertion, update, and deletion anomalies** by storing each fact once.
- **1NF** = atomic cells; **2NF** = no partial PK dependency; **3NF** = no transitive non-key dependency; **BCNF** = every determinant is a superkey.
- Always design OLTP schemas in **3NF** first; keep historical snapshots (like `unit_price_at_purchase`) separate from redundant caches.
- Denormalize **only with measured proof** (prefer indexes, Redis cache, and materialized views first) and always plan reconciliation for drift.

---

## 5.5 ACID Properties

### A. Concept and Definition

**Proper Definition:**
**ACID** is the set of four reliability guarantees that relational database transactions provide to keep data accurate even under concurrent users, application crashes, and sudden power loss:
- **Atomicity:** A transaction executes as an indivisible "all-or-nothing" unit — either every statement commits, or none of them take effect (rollback).
- **Consistency:** Every committed transaction moves the database from one valid state to another valid state, respecting all schema constraints (`PK`, `FK`, `UNIQUE`, `CHECK`, `NOT NULL`, triggers) and business invariants.
- **Isolation:** Concurrent transactions execute without interfering with each other's intermediate state, behaving according to the configured isolation level.
- **Durability:** Once a transaction receives a `COMMIT` confirmation, its changes survive crashes, restarts, and power failures.

**Easy Explanation:**
Think of transferring \$100 from Alice to Bob: subtract \$100 from Alice and add \$100 to Bob. **Atomicity** means you never subtract from Alice without adding to Bob. **Consistency** means Alice's balance can't go negative and total money stays conserved. **Isolation** means a second person checking balances mid-transfer doesn't see \$100 vanish into thin air. **Durability** means if the server loses power 1 millisecond after returning "Transfer successful," the transfer is still there when the database restarts.

#### Why We Need ACID (Two Concrete Examples)
1. **Banking transfer (Alice → Bob, \$100):**
   - Debit Alice: `UPDATE accounts SET balance = balance - 100 WHERE id = 1;`
   - Credit Bob: `UPDATE accounts SET balance = balance + 100 WHERE id = 2;`
   - Insert ledger entry: `INSERT INTO ledger ...;`
   - If step 2 fails (e.g., Bob's account is frozen or DB crashes), **Atomicity** rolls back step 1 so \$100 never disappears. **Consistency** (`CHECK (balance >= 0)`) rejects overdrafts. **Isolation** ensures a concurrent statement sum still sees Alice + Bob = unchanged. **Durability** ensures the completed transfer is safely on disk.
2. **E-commerce order + inventory:**
   - Insert row into `orders`
   - Insert rows into `order_items`
   - Decrement stock: `UPDATE inventory SET qty = qty - 2 WHERE sku = 'LAPTOP' AND qty >= 2;`
   - Create payment/outbox record
   - If stock runs out (0 rows updated), the app rolls back the whole transaction so no ghost order exists without reserved inventory!

#### How Databases Enforce ACID Internally (Interview Level)
- **Atomicity (Rollback):**
  - PostgreSQL uses **MVCC (Multi-Version Concurrency Control)** — instead of overwriting rows in place, `UPDATE`/`DELETE` create new row versions tagged with the transaction ID (`xmin`/`xmax`). If a transaction aborts/rolls back, its transaction ID is marked `ABORTED` in the commit log (`pg_xact`), so all its new versions instantly become invisible to everyone (making `ROLLBACK` very fast in Postgres!). Other engines like MySQL InnoDB use **Undo Logs** to restore previous values.
- **Consistency:** Enforced via schema constraints (`NOT NULL`, `UNIQUE`, `CHECK`, `FK`) + triggers + application-level invariants inside the transaction.
- **Isolation:** Enforced via **MVCC snapshots**, **row/table locks**, and (for `SERIALIZABLE` in PostgreSQL) **SSI (Serializable Snapshot Isolation)** predicate tracking.
- **Durability (WAL — Write-Ahead Logging):**
  - Random writes to huge data files on disk are slow. Instead, **before** PostgreSQL reports `COMMIT` success to the client, it appends the change record sequentially to the **Write-Ahead Log (WAL)** and calls **`fsync()`** to flush it to durable storage.
  - The actual table/index heap pages stay in RAM (`shared_buffers`) and are flushed lazily in the background by the **checkpointer** / **bgwriter**.
  - If power dies immediately after `COMMIT`, PostgreSQL restarts, reads the WAL from the last checkpoint forward (**crash recovery / REDO**), and replays all committed changes that hadn't reached data files yet.

*(Bonus note on `Consistency` in ACID vs CAP theorem: ACID Consistency means **database invariants/constraints** are valid; CAP Consistency means **every replica node sees the same latest data** at the same time — completely different concepts!)*

#### Advantages, Disadvantages, and Common Mistakes
- **Advantages:** Eliminates entire classes of partial-write bugs, lost money, orphan rows, and crash corruption.
- **Disadvantages:** Strict durability (`fsync` per commit) and strict isolation add latency and reduce max single-node write throughput compared to fire-and-forget writes.
- **Common Mistakes:**
  1. Making an external HTTP call (like Stripe charge or sending an email) *inside* an open DB transaction — you hold DB locks during slow network I/O, and the DB **cannot roll back** an HTTP call or email! (Solution: **Transactional Outbox Pattern**.)
  2. Confusing "database transaction succeeded" with `autocommit = True` (every statement committing separately — breaks atomicity across two `UPDATE`s!).
  3. Assuming `ACID` means "zero concurrency bugs" — even with `READ COMMITTED`, a naive read-then-write balance check can still suffer lost updates!

---

### B. Practical Example

#### SQL — E-Commerce Order Placement + Banking Transfer

```sql
-- Example 1: Atomic banking transfer with row locking to avoid races
BEGIN;

-- Always lock accounts in deterministic ID order to prevent deadlocks!
SELECT id, balance
FROM accounts
WHERE id IN (1, 2)
ORDER BY id
FOR UPDATE;

-- Debit Alice (fails CHECK (balance >= 0) if insufficient funds)
UPDATE accounts
SET balance = balance - 100.00
WHERE id = 1;

-- Credit Bob
UPDATE accounts
SET balance = balance + 100.00
WHERE id = 2;

-- Append immutable audit ledger record
INSERT INTO ledger_entries (from_account, to_account, amount)
VALUES (1, 2, 100.00);

COMMIT;
```

#### Python (`psycopg` v3) — Atomic E-Commerce Order + Inventory Deduction

```python
import psycopg

def place_order(conn_str: str, customer_id: int, sku: str, qty: int, unit_cents: int) -> int:
    """Places an order and deducts stock atomically in one transaction."""
    with psycopg.connect(conn_str) as conn:
        # Entering `with conn.transaction():` emits BEGIN;
        # Normal exit emits COMMIT; any exception emits ROLLBACK!
        with conn.transaction():
            with conn.cursor() as cur:
                # 1. Atomically reserve stock only if enough exists
                cur.execute(
                    """
                    UPDATE inventory
                    SET stock_qty = stock_qty - %s
                    WHERE sku = %s AND stock_qty >= %s
                    RETURNING stock_qty
                    """,
                    (qty, sku, qty),
                )
                row = cur.fetchone()
                if row is None:
                    raise ValueError(f"Insufficient stock for {sku}")

                # 2. Create order header
                cur.execute(
                    """
                    INSERT INTO orders (customer_id, status, total_cents)
                    VALUES (%s, 'pending', %s)
                    RETURNING id
                    """,
                    (customer_id, qty * unit_cents),
                )
                order_id = cur.fetchone()[0]

                # 3. Create order line item
                cur.execute(
                    """
                    INSERT INTO order_items (order_id, sku, qty, unit_cents)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (order_id, sku, qty, unit_cents),
                )

                # 4. Outbox event so a background worker safely emails/charges AFTER commit
                cur.execute(
                    """
                    INSERT INTO outbox_events (topic, payload)
                    VALUES ('order.created', jsonb_build_object('order_id', %s))
                    """,
                    (order_id,),
                )
                return order_id
```

**Line-by-Line Explanation:**
- `ORDER BY id FOR UPDATE`: Locks both accounts in a consistent order so two opposite transfers (1→2 and 2→1) never deadlock.
- `with conn.transaction():`: Automatically runs `BEGIN`, commits on clean exit, and executes `ROLLBACK` on any raised exception.
- `UPDATE inventory SET stock_qty = stock_qty - %s WHERE sku = %s AND stock_qty >= %s`: Does the check and decrement **atomically in one SQL statement**, avoiding read-modify-write overselling.
- `INSERT INTO outbox_events`: Stores side-effect events in the *same* ACID transaction rather than calling Kafka/Stripe/SMTP while holding DB locks.

**Expected Output:**
- *Success case (stock was 5, qty = 2):* `stock_qty` becomes `3`, order `101`, order item, and outbox event all commit together. Returns `101`.
- *Failure case (stock was 1, qty = 2):* `UPDATE` affects 0 rows → raises `ValueError("Insufficient stock for LAPTOP")` → transaction rolls back → zero rows written to `orders`, `order_items`, or `outbox_events`.

---

### C. Interview Questions and Answers

**Basic — Q1: What does ACID stand for? Give a quick real-world example.**
> "ACID stands for Atomicity, Consistency, Isolation, and Durability. Taking a bank transfer of \$100 from Alice to Bob: **Atomicity** ensures both the debit and credit succeed together or both roll back. **Consistency** ensures constraints like non-negative balances still hold before and after. **Isolation** prevents another user from seeing Alice debited before Bob is credited. **Durability** guarantees that once the DB confirms `COMMIT`, the transfer survives even if the server crashes a millisecond later."

**Intermediate — Q2: How does PostgreSQL guarantee Durability without writing every random table page to disk on every commit?**
> "It uses **Write-Ahead Logging (WAL)**. Before PostgreSQL returns `COMMIT` to the client, it appends the change record sequentially to the WAL file and calls `fsync()` to flush it to disk. Sequential appends are dramatically faster than random heap-page writes. Actual table pages stay in RAM (`shared_buffers`) and are flushed periodically during checkpoints. If the server crashes, PostgreSQL replays the WAL from the last checkpoint to recover every committed transaction."

**Intermediate — Q3: Why shouldn't you call an external payment API (like Stripe) inside a database transaction?**
> "Two reasons. First, external HTTP calls are slow and unpredictable—holding a database transaction open ties up a pooled connection and holds row locks for seconds, which can exhaust the connection pool and block other users. Second, the database can't roll back an external side effect: if Stripe charges the card and the DB commit then fails, the customer paid with no order! Instead, save the order as `pending_payment` with an idempotency key, commit, call Stripe outside the transaction, then update the order status—or use the transactional outbox pattern."

**Advanced / Scenario — Q4: What is the difference between Consistency in ACID and Consistency in the CAP theorem?**
> "ACID Consistency is about **application and schema invariants** inside a database—foreign keys, unique keys, `CHECK` constraints, and business rules like balanced double-entry ledgers. CAP Consistency (more precisely, linearizability) is about **distributed replicas**: every client reading from any node sees the same most recent write."

---

### D. Cross-Questions and Answers

- **If the interviewer asks further: "What happens if `synchronous_commit = off` in PostgreSQL?"**
  > "PostgreSQL returns `COMMIT` immediately without waiting for the WAL `fsync()`. You gain write throughput and lower latency, at the risk of losing a small window (typically tens/hundreds of milliseconds) of recent committed transactions on a sudden OS/power crash — though the database itself stays structurally intact. It's okay for non-critical telemetry/click logs, never for payments or orders."

- **If the interviewer asks further: "If I insert a row inside a transaction and it hits a `CHECK` error, why does PostgreSQL say `current transaction is aborted, commands ignored until end of transaction block`?"**
  > "Because PostgreSQL treats a statement error inside an explicit transaction block as invalidating the transaction until you either `ROLLBACK` completely or roll back to a `SAVEPOINT` created before that statement."

- **If the interviewer asks further: "How does a `SAVEPOINT` relate to Atomicity?"**
  > "A `SAVEPOINT` lets you do partial rollback inside a larger transaction—for example, if inserting an optional audit detail fails, you `ROLLBACK TO SAVEPOINT sp1` and continue committing the main work without aborting the entire transaction."

---

### E. Practical and Scenario-Based Questions

1. **Scenario — Designing reliable order-event publishing (Dual-Write Problem):**
   Writing to Postgres *and* publishing to Kafka/Redis in the same endpoint breaks atomicity (DB succeeds, broker crashes → lost event). Use the **Transactional Outbox Pattern**: insert the event row into an `outbox` table in the same Postgres transaction; a separate relay worker polls (or uses Debezium CDC) and publishes with at-least-once delivery + idempotent consumers.
2. **Scenario — Deadlocks during concurrent transfers:**
   Transaction A updates account 1 then 2; Transaction B updates 2 then 1 → deadlock! Fix by always acquiring locks in sorted primary key order (`ORDER BY id`). PostgreSQL detects deadlocks automatically after `deadlock_timeout` (default 1s) and aborts one victim transaction; your app should retry serialization/deadlock errors (`40P01`, `40001`).
3. **Scenario — Debugging `"idle in transaction"` connections piling up in `pg_stat_activity`:**
   An app opened a transaction, threw an exception without rolling back, or waited on slow Python/HTTP code. Set `idle_in_transaction_session_timeout = '30s'` in PostgreSQL to protect tables from long-held locks and blocked `VACUUM`.
4. **Scenario — Monitoring WAL & Durability:**
   Monitor WAL disk growth, checkpoint frequency (`pg_stat_bgwriter`), replication lag, and `fsync` I/O latency.
5. **Scenario — Testing Atomicity:**
   Write an integration test that injects a failure (mock or violated constraint) right after step 1 of a multi-table workflow and asserts **0 rows** were persisted in *all* tables.

---

### Short Recap

- **A**tomicity = all-or-nothing (MVCC abort flags / undo logs). **C**onsistency = constraints & invariants valid. **I**solation = safe concurrency. **D**urability = survives crashes (**WAL + `fsync`**).
- Never make slow external HTTP calls inside DB transactions — use the **Transactional Outbox Pattern**.
- Always lock multiple rows in deterministic sorted order (`ORDER BY id`) to avoid deadlocks.
- Check and decrement inventory atomically in one `UPDATE ... WHERE stock_qty >= $1` statement.

---

## 5.6 Transactions and Isolation Levels

### A. Concept and Definition

**Proper Definition:**
A **transaction** is a logical sequence of one or more SQL operations executed as a single unit of work (`BEGIN` → statements → `COMMIT` or `ROLLBACK`). An **isolation level** defines the degree to which the changes made by one concurrent transaction are visible to other concurrent transactions, trading off **concurrency/throughput** against **read/write anomalies**.

**Easy Explanation:**
Imagine 200 users reading and editing the same spreadsheet at the exact same second. Strict isolation locks things down so everyone sees a clean, consistent history (but sometimes has to wait or retry). Looser isolation lets everyone run super fast, but introduces weird timing glitches like seeing uncommitted edits or totals changing mid-query.

#### The 4 Concurrency Anomalies (with Concrete Timelines!)

1. **Dirty Read** — Reading uncommitted data that another transaction later rolls back.
   - `T1`: `UPDATE accounts SET balance = 500 WHERE id = 1;` *(was 100, NOT committed yet)*
   - `T2`: `SELECT balance FROM accounts WHERE id = 1;` → reads **`500`**!
   - `T1`: `ROLLBACK;` *(balance reverts to 100)*
   - *Bug:* `T2` made decisions using \$500 that **never existed**.

2. **Non-Repeatable Read (Fuzzy Read)** — Reading the *same row* twice inside one transaction and getting **different values** because another transaction committed an `UPDATE` or `DELETE` in between.
   - `T1`: `SELECT balance FROM accounts WHERE id = 1;` → reads **`100`**
   - `T2`: `UPDATE accounts SET balance = 50 WHERE id = 1; COMMIT;`
   - `T1`: `SELECT balance FROM accounts WHERE id = 1;` → reads **`50`**! *(same query, different result inside `T1`!)*

3. **Phantom Read** — Re-running the *same range/filter query* inside one transaction and seeing **new or missing rows** because another transaction committed an `INSERT` or `DELETE` in between.
   - `T1`: `SELECT COUNT(*) FROM orders WHERE status = 'pending';` → returns **`10`**
   - `T2`: `INSERT INTO orders (status) VALUES ('pending'); COMMIT;`
   - `T1`: `SELECT COUNT(*) FROM orders WHERE status = 'pending';` → returns **`11`**! *(a "phantom" row appeared!)*

4. **Lost Update** — Two transactions read the same row, compute a new value independently, and write it back; the second commit silently overwrites the first.
   - Initial: `inventory.qty = 10`
   - `T1`: reads `10` (wants to buy 3 → computes `7`)
   - `T2`: reads `10` (wants to buy 4 → computes `6`)
   - `T1`: `UPDATE inventory SET qty = 7; COMMIT;`
   - `T2`: `UPDATE inventory SET qty = 6; COMMIT;` *(overwrote `T1`'s subtraction! Should be `3`, NOT `6`!)*

*(Bonus advanced anomaly — **Write Skew**: Under Snapshot Isolation / `REPEATABLE READ`, two transactions read overlapping rows and update **different** rows, breaking a cross-row rule. Example: rule says "at least 1 doctor must be on call"; Alice and Bob are both on call; T1 checks count=2 and sets Alice=off; T2 checks count=2 and sets Bob=off; both commit → **0 doctors on call!** Only `SERIALIZABLE` or explicit locking prevents Write Skew!)*

#### SQL Standard Isolation Level Matrix vs PostgreSQL Reality

| Isolation Level | Dirty Read | Non-Repeatable Read | Phantom Read | Serialization Anomaly / Write Skew |
| --- | --- | --- | --- | --- |
| **Read Uncommitted** | Allowed *(PG: **NOT** possible)* | Allowed *(PG: possible)* | Allowed *(PG: possible)* | Allowed |
| **Read Committed** *(PG default)* | **Prevented** | Allowed | Allowed | Allowed |
| **Repeatable Read** *(PG: Snapshot Isolation)* | **Prevented** | **Prevented** | Allowed in SQL std *(PG: **Prevented**!)* | Allowed *(PG throws `40001` on concurrent same-row update, NOT on write skew!)* |
| **Serializable** *(PG: SSI)* | **Prevented** | **Prevented** | **Prevented** | **Prevented** *(may abort with `40001` — must retry!)* |

> **Critical PostgreSQL Interview Nuance (memorize this!):**
> 1. In PostgreSQL, **`READ UNCOMMITTED` behaves identically to `READ COMMITTED`** — PostgreSQL's MVCC architecture never allows dirty reads.
> 2. In PostgreSQL, **`REPEATABLE READ` uses Snapshot Isolation**: each transaction gets a frozen snapshot taken at the start of its **first query** (not at `BEGIN`). As a bonus beyond the SQL standard, **PostgreSQL prevents Phantom Reads even at `REPEATABLE READ`!** However, if two `REPEATABLE READ` transactions update the **same row**, the second one fails with `ERROR: could not serialize access due to concurrent update` (SQLSTATE `40001`), and **Write Skew** is still possible.
> 3. **`SERIALIZABLE`** in PostgreSQL uses **SSI (Serializable Snapshot Isolation)** — it does *not* force transactions to wait on heavy table locks like old two-phase locking! Instead, it tracks read/write dependency cycles (SIREAD locks) and aborts one transaction with SQLSTATE **`40001`** (`serialization_failure`) if a cycle forms. **Your application MUST implement a retry loop when using `REPEATABLE READ` or `SERIALIZABLE`!**

#### Pessimistic Locking vs Optimistic Locking

| Dimension | Pessimistic Locking (`SELECT ... FOR UPDATE`) | Optimistic Locking (`version` column) |
| --- | --- | --- |
| Core mindset | "Conflicts are likely — **lock first**, edit safely." | "Conflicts are rare — **edit freely, verify at write**." |
| Mechanism | Acquires row-level lock (`FOR UPDATE`, `FOR NO KEY UPDATE`, `SKIP LOCKED`) until `COMMIT`/`ROLLBACK` | Reads row with `version=3`; runs `UPDATE ... SET ..., version=4 WHERE id=$1 AND version=3` |
| On conflict | Second transaction **blocks and waits** (risk of lock waits / deadlocks) | `UPDATE` affects **0 rows** → app reloads & retries or returns `409 Conflict` |
| Best for | High contention: hot inventory SKU, bank wallet balance, job queue workers (`FOR UPDATE SKIP LOCKED`) | Low contention / multi-step UI edits: user editing a ticket/profile opened 2 minutes ago |
| Cross-HTTP request safe? | **NO** (never hold DB locks while user stares at a form!) | **YES** (pass `version` or HTTP `ETag`/`If-Match` to client!) |

#### Common Mistakes
1. Assuming `READ COMMITTED` prevents lost updates on read-then-write Python code (`bal = get(); bal -= 10; save(bal)`).
2. Enabling `SERIALIZABLE` or `REPEATABLE READ` **without adding retry logic** for SQLSTATE `40001` errors — causes random HTTP 500s under load!
3. Using `SELECT ... FOR UPDATE` on a broad query without an index or `LIMIT`, locking thousands of rows unnecessarily.
4. Forgetting `NOWAIT` or `SKIP LOCKED` when building worker queues (causing workers to pile up waiting on the same job row).

---

### B. Practical Example

#### 1. Pessimistic Locking (High-Contention Job Queue & Wallet Update)

```sql
-- Safe Wallet Withdrawal (Pessimistic Lock)
BEGIN;
SELECT balance
FROM wallets
WHERE user_id = 42
FOR UPDATE;  -- Blocks any other writer touching user 42 until COMMIT/ROLLBACK

-- App checks balance >= 50.00, then:
UPDATE wallets
SET balance = balance - 50.00
WHERE user_id = 42 AND balance >= 50.00;
COMMIT;

-- Worker Queue Pattern (Multiple workers pick distinct jobs without blocking!)
BEGIN;
WITH next_job AS (
    SELECT id
    FROM jobs
    WHERE status = 'queued'
    ORDER BY created_at
    FOR UPDATE SKIP LOCKED
    LIMIT 1
)
UPDATE jobs
SET status = 'processing', locked_at = now()
FROM next_job
WHERE jobs.id = next_job.id
RETURNING jobs.id, jobs.payload;
COMMIT;
```

#### 2. Optimistic Locking (Low-Contention Editing in Python)

```python
import psycopg

class ConflictError(Exception):
    pass

def update_document(conn: psycopg.Connection, doc_id: int, new_body: str, expected_version: int) -> int:
    """Updates a document only if no one else modified it since it was loaded."""
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE documents
                SET body = %s,
                    version = version + 1,
                    updated_at = now()
                WHERE id = %s AND version = %s
                RETURNING version
                """,
                (new_body, doc_id, expected_version),
            )
            row = cur.fetchone()
            if row is None:
                # 0 rows updated => either missing or stale version!
                raise ConflictError(
                    f"Document {doc_id} was modified by another user (expected v{expected_version})."
                )
            return row[0]

# Setting isolation level explicitly + retry helper for SERIALIZABLE (40001)
def run_serializable_with_retry(conn_str: str, fn, max_retries: int = 3):
    for attempt in range(1, max_retries + 1):
        try:
            with psycopg.connect(conn_str) as conn:
                with conn.transaction():
                    conn.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
                    return fn(conn)
        except (psycopg.errors.SerializationFailure, psycopg.errors.DeadlockDetected):
            if attempt == max_retries:
                raise
```

**Line-by-Line Explanation:**
- `FOR UPDATE SKIP LOCKED`: Locks the first available queued job and lets concurrent workers *skip* locked rows instead of waiting — instant lock-free multi-worker queue in Postgres!
- `WHERE id = %s AND version = %s`: PostgreSQL checks the version atomically at row update time; if another user already bumped `version` from `3` to `4`, 0 rows match and we raise `ConflictError` (which the API maps to HTTP **`409 Conflict`** or **`412 Precondition Failed`**).
- `except (SerializationFailure, DeadlockDetected):`: Catches SQLSTATE `40001` and `40P01` and retries cleanly.

**Expected Output:**
- Two users load Document `7` at `version = 3`.
  - User A saves → returns `version = 4` (HTTP `200 OK`).
  - User B saves with `expected_version = 3` → 0 rows updated → raises `ConflictError` → API returns HTTP `409 Conflict` asking User B to refresh and merge changes.
- Two background workers execute the `SKIP LOCKED` query simultaneously → Worker 1 grabs Job `101`, Worker 2 immediately grabs Job `102` with zero blocking.

---

### C. Interview Questions and Answers

**Basic — Q1: What is the default isolation level in PostgreSQL, and what anomalies can still happen under it?**
> "PostgreSQL's default is **Read Committed**. It prevents dirty reads, so each statement only sees committed data as of the start of that statement. However, non-repeatable reads, phantom reads, and lost updates can still happen—because two `SELECT`s inside the same transaction can see different committed snapshots if another transaction commits in between."

**Intermediate — Q2: Explain the difference between PostgreSQL's `REPEATABLE READ` and `SERIALIZABLE` isolation levels.**
> "In PostgreSQL, `REPEATABLE READ` gives the whole transaction a single frozen snapshot taken at its first query. Beyond the SQL standard, that actually prevents dirty reads, non-repeatable reads, **and** phantom reads. However, it still allows **write skew**—two transactions reading the same rows and modifying *different* rows to violate a shared rule, like leaving zero doctors on call. `SERIALIZABLE` uses Serializable Snapshot Isolation (SSI) to detect those read-write dependency cycles and abort one transaction with SQLSTATE `40001` so the outcome matches running transactions one by one."

**Intermediate — Q3: When would you pick optimistic locking over pessimistic locking?**
> "I use **optimistic locking** (a `version` column checked in `WHERE`) when conflicts are rare or when a change spans human think-time—like a user opening a form, editing for two minutes, and clicking Save, because you can't hold a DB row lock across HTTP requests. I use **pessimistic locking** (`SELECT ... FOR UPDATE`) when contention is high and failing/retrying wastes work—like decrementing a flash-sale SKU, transferring money, or pulling jobs with `FOR UPDATE SKIP LOCKED`."

**Advanced / Scenario — Q4: Two users click "Buy" on the very last item in stock at the exact same millisecond under `READ COMMITTED`. Why does naive code oversell, and how do you fix it?**
> "If the app runs `SELECT stock FROM items WHERE id = 5` (both get `1`), checks `if stock > 0:` in Python, and then runs `UPDATE items SET stock = stock - 1`, both succeed and stock becomes `-1`—classic **lost update** / check-then-act race. I fix it in one of three ways: (1) best and simplest: a single atomic conditional update `UPDATE items SET stock = stock - 1 WHERE id = 5 AND stock >= 1` plus a DB `CHECK (stock >= 0)`; (2) pessimistic `SELECT ... FOR UPDATE`; or (3) optimistic locking with a `version` column."

---

### D. Cross-Questions and Answers

- **If the interviewer asks further: "Does `READ UNCOMMITTED` give faster reads in PostgreSQL?"**
  > "No! PostgreSQL silently upgrades `READ UNCOMMITTED` to `READ COMMITTED`. Because MVCC readers never block writers and writers never block readers anyway, dirty reads aren't needed for speed."

- **If the interviewer asks further: "What is the difference between `SELECT ... FOR UPDATE` and `SELECT ... FOR SHARE`?"**
  > "`FOR UPDATE` takes an exclusive row lock that blocks other `FOR UPDATE`, `UPDATE`, and `DELETE` on that row (plain `SELECT` still runs unblocked!). `FOR SHARE` allows multiple readers to hold shared locks simultaneously while preventing anyone from modifying or deleting the row until all readers finish. There is also `FOR NO KEY UPDATE` (weaker than `FOR UPDATE`), which allows concurrent foreign-key inserts referencing that row."

- **If the interviewer asks further: "MySQL InnoDB uses Next-Key Locks for `REPEATABLE READ` — how is PostgreSQL different?"**
  > "MySQL InnoDB's `REPEATABLE READ` uses gap/next-key locks on index ranges to prevent phantoms, while PostgreSQL relies purely on MVCC snapshot visibility (and SSI for `SERIALIZABLE`) without gap locks. Note also a famous quirk: in InnoDB `REPEATABLE READ`, plain reads use the snapshot, *locking* reads read latest committed data; in PostgreSQL `REPEATABLE READ`, updating a row already modified by another committed transaction raises a serialization error (`40001`)."

---

### E. Practical and Scenario-Based Questions

1. **Scenario — Generating a monthly financial reconciliation report while live transactions continue:**
   Run the multi-query report inside a single `BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY;` block so every `SELECT` (revenue, refunds, payouts) reads the exact same consistent frozen snapshot!
2. **Scenario — Preventing double-booking of a conference room (date range overlap):**
   Even `READ COMMITTED` + checking overlap before `INSERT` has a phantom race condition. Use PostgreSQL's **Exclusion Constraint** with GiST: `EXCLUDE USING gist (room_id WITH =, during WITH &&)` (`btree_gist` extension). Zero race conditions!
3. **Scenario — Why long-running `REPEATABLE READ` transactions hurt Postgres:**
   They pin the snapshot horizon, preventing `VACUUM` from cleaning up *any* row version modified after that snapshot started → rapid **table bloat**! Keep transactions short and offload heavy reporting to a read replica.
4. **Scenario — Debugging lock contention:**
   Query `pg_stat_activity` joined with `pg_blocking_pids(pid)` to instantly find which session is blocking others and what query it is running.
5. **Scenario — Testing concurrency races in `pytest`:**
   Use `concurrent.futures.ThreadPoolExecutor` (or `asyncio.gather`) with 10 simultaneous DB connections hitting the last item (`stock=1`) and assert: exactly 1 succeeds, 9 fail gracefully, and final `stock == 0`.

---

### Short Recap

- **4 anomalies:** Dirty read (uncommitted), Non-repeatable read (same row changed), Phantom read (new/deleted rows in range), Lost update (blind overwrite).
- PostgreSQL default = **Read Committed**. `READ UNCOMMITTED` behaves like `READ COMMITTED`. `REPEATABLE READ` prevents phantoms via MVCC snapshot (can still have write skew). `SERIALIZABLE` uses SSI (prevents everything, **must retry `40001`**).
- **Optimistic locking** (`version` column) = low contention / across HTTP calls. **Pessimistic locking** (`FOR UPDATE` / `SKIP LOCKED`) = high contention / queues.
- Always prefer atomic conditional SQL updates (`WHERE stock >= $1`) + DB constraints over read-then-write in Python.

---

## 5.7 PostgreSQL Deep Dive

### A. Concept and Definition

**Proper Definition:**
**PostgreSQL** is an open-source, ACID-compliant **object-relational database management system (ORDBMS)** known for strict standards compliance, extensibility (`pgvector`, `PostGIS`, `pg_trgm`), rich native data types (`JSONB`, arrays, ranges, UUID), and **MVCC** (Multi-Version Concurrency Control). It serves as the default general-purpose relational database for modern Python/backend engineering.

**Easy Explanation:**
PostgreSQL is like the Swiss Army knife of databases: you get rock-solid SQL transactions and joins, plus built-in binary JSON documents, full-text search, geospatial maps, and even AI vector embeddings — so you often don't need to maintain four separate databases in production.

#### Essential PostgreSQL Data Types

| Data Type | Storage / Purpose | Interview Tip / Common Mistake |
| --- | --- | --- |
| `UUID` | 16-byte universally unique ID (native binary, NOT 36-byte string) | Stores compactly; pair with `UUIDv7` for sequential B-tree inserts |
| `TIMESTAMPTZ` (`timestamptz`) | 8-byte UTC instant (`timestamp with time zone`) | **Always use `TIMESTAMPTZ`**, never plain `TIMESTAMP`! PG stores UTC internally and converts on display using session timezone |
| `NUMERIC(p, s)` vs `DOUBLE PRECISION` / `FLOAT` | Exact base-10 decimal vs binary IEEE-754 floating point | **Never use `FLOAT` for money!** `0.1 + 0.2 = 0.30000000000000004`. Always use `NUMERIC(12, 2)` or integer `BIGINT` cents |
| `TEXT` vs `VARCHAR(n)` | Variable-length string | In PostgreSQL, `TEXT` and `VARCHAR(n)` have **identical performance and storage**. Prefer `TEXT` + `CHECK (length(col) <= 255)` so changing limits never needs table rewrites |
| `ARRAY` (e.g., `TEXT[]`, `INT[]`) | Ordered list of homogeneous values | Great for small tag lists; supports GIN index & `@>`/`&&`. Still prefer join table if you need FKs or frequent per-element updates |
| `ENUM` | Custom fixed set of ordered labels | Fast & compact (4 bytes), **but hard to remove/rename values later** in migrations! Often safer to use `TEXT` + `CHECK (status IN (...))` or a lookup table |
| `VECTOR(dim)` (via **`pgvector`**) | High-dimensional float vectors for AI/RAG similarity search | Supports cosine `<=>`, L2 `<->`, inner product `<#>` with HNSW or IVFFlat indexes — lets you store embeddings right next to relational metadata! |

#### `JSON` vs `JSONB` (Guaranteed Interview Question!)

| Dimension | `JSON` | `JSONB` |
| --- | --- | --- |
| Storage format | Exact raw text copy | Parsed binary decomposed format |
| Write speed | Slightly faster (no parsing/re-encoding) | Slightly slower (parses on write) |
| Read & query speed | Slower (re-parses text every time!) | **Much faster** (direct binary key lookups) |
| Preserves whitespace, key order, duplicate keys? | **Yes** | **No** (drops whitespace, reorders keys, keeps last duplicate key) |
| GIN Indexing (`@>`, `?`, `?&`, `?|`) | **No** (expression index only) | **Yes — native GIN support!** |
| Default choice? | Only for raw immutable audit/webhook text archival | **Almost always use `JSONB`** |

**Key `JSONB` Operators:**
- `->`: returns JSON object/array field (`payload -> 'user'`)
- `->>`: returns field as **`TEXT`** (`payload ->> 'email'`)
- `@>`: containment ("left JSON contains right JSON") — **uses GIN index!** (`payload @> '{"plan": "pro"}'`)
- `?`: key exists (`payload ? 'coupon'`) — **uses GIN index!** (`?&` = all keys exist, `?| ` = any key exists)
- Note: standard `GIN (col)` (`jsonb_ops`) supports `@>`, `?`, `?&`, `?|`. **`GIN (col jsonb_path_ops)`** is smaller & faster but supports **only `@>`** (and `@?`/`@@`).

#### Constraints, MVCC, and `VACUUM` Basics
- **How MVCC Works:** When you `UPDATE` a row in PostgreSQL, it does **not** overwrite the old bytes in place. Instead, it marks the old tuple's `xmax` (expired) and writes a brand-new tuple with `xmin` (created by current tx ID).
  - **Huge win:** **Readers never block writers, and writers never block readers!**
  - **Side effect:** Old row versions (**dead tuples**) remain on disk until cleaned up — creating **table and index bloat** if left unchecked.
- **What `VACUUM` Does:**
  1. Reclaims dead tuples and marks their space reusable for *new* rows (plain `VACUUM` does **not** shrink the OS file size; `VACUUM FULL` rewrites and locks the entire table — avoid in live prod, use `pg_repack` if needed!).
  2. Updates the **Visibility Map** (crucial for fast `Index Only Scan`s!).
  3. Refreshes planner stats (when run as `VACUUM ANALYZE`).
  4. **Prevents Transaction ID (XID) Wraparound** (PostgreSQL uses 32-bit XIDs; `autovacuum` freezes old tuples so ~2B transactions never wrap around and freeze the DB into read-only emergency mode!).
- **`autovacuum`:** Runs automatically in the background; tune it more aggressively per-table on high-churn queues/update-heavy tables!

#### Connection Pooling (PgBouncer)
PostgreSQL uses a **process-per-connection** model (each client connection forks a backend OS process taking ~5–10 MB RAM + context-switching overhead). Opening 2,000 direct connections from Gunicorn/FastAPI/serverless Lambdas will crush PostgreSQL CPU and RAM.
- **PgBouncer** sits between your app and PostgreSQL as a lightweight proxy keeping a small pool of real DB connections (e.g., 20–50) shared across thousands of client connections.
- **Pooling modes:**
  - *Session pooling:* Connection held until client disconnects (supports all PG features).
  - *Transaction pooling (most common in prod):* Connection returned to pool right after `COMMIT`/`ROLLBACK` — massive concurrency! Caveat: avoid session-level state (`SET`, temp tables, `LISTEN/NOTIFY`, and watch out for **prepared statements** — older PgBouncer needed them disabled, PgBouncer 1.21+ supports protocol-level prepared statements).
  - *Statement pooling:* Returned after every statement (breaks multi-statement transactions — rarely used).

#### SQL vs NoSQL Comparison Table

| Dimension | SQL / Relational (e.g., PostgreSQL) | NoSQL (e.g., MongoDB, DynamoDB, Redis, Cassandra) |
| --- | --- | --- |
| Data model | Structured tables, rows, columns, FKs | Document, Key-Value, Wide-Column, or Graph |
| Schema | Strict schema enforced by DB (`schema-on-write`) | Flexible / schema-less (`schema-on-read`) |
| Transactions / ACID | Full multi-row/multi-table ACID by default | Varies (Redis single-op atomic; Mongo/Dynamo limited or higher-cost multi-doc ACID) |
| Joins & ad-hoc queries | First-class, optimizer-driven | Limited or avoided (denormalize / embed instead) |
| Scaling pattern | Strong vertical + read replicas + partitioning/Citus | Often built for horizontal sharding out of the box |
| Best fit | Orders, payments, SaaS, CRM, complex relationships | Massive key-value caches, unstructured catalogs, write-heavy telemetry/time-series, global low-ms KV |

#### Common Mistakes
1. Using `TIMESTAMP` instead of `TIMESTAMPTZ` (timezone bugs during DST switches!).
2. Using `FLOAT` / `REAL` for financial prices or tax calculations.
3. Disabling `autovacuum` (leads to severe bloat and XID wraparound outage!).
4. Running 100 serverless functions directly against Postgres without **PgBouncer** / RDS Proxy.
5. Choosing `JSON` instead of `JSONB` when querying or indexing keys.

---

### B. Practical Example

```sql
-- Enable pgvector extension for AI embeddings
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE products (
    id          UUID PRIMARY KEY DEFAULT uuidv7(),   -- PG 18 built-in (or app-generated UUIDv7)
    name        TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'active'
                CHECK (status IN ('draft', 'active', 'archived')),
    price       NUMERIC(10, 2) NOT NULL CHECK (price >= 0),
    tags        TEXT[] NOT NULL DEFAULT '{}',
    attributes  JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding   VECTOR(3),                           -- e.g., 1536 for OpenAI in prod
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- GIN index on JSONB for @> containment and ? key-existence queries
CREATE INDEX idx_products_attrs_gin ON products USING GIN (attributes);

-- GIN index on TEXT[] array for fast tag matching
CREATE INDEX idx_products_tags_gin  ON products USING GIN (tags);

INSERT INTO products (name, price, tags, attributes, embedding) VALUES
    ('Running Shoe', 129.99, ARRAY['footwear', 'sport'],
     '{"brand": "Acme", "size": 10, "waterproof": true}'::jsonb, '[0.1, 0.8, 0.2]'),
    ('Leather Boot', 199.50, ARRAY['footwear', 'winter'],
     '{"brand": "Nord", "size": 10, "waterproof": true}'::jsonb, '[0.2, 0.7, 0.4]');

-- 1. JSONB containment (@>) + key check (?) — uses GIN index!
SELECT name, attributes ->> 'brand' AS brand, price
FROM products
WHERE attributes @> '{"waterproof": true}'::jsonb
  AND attributes ? 'size';

-- 2. Array overlap query (uses GIN index)
SELECT name FROM products WHERE tags && ARRAY['sport', 'running'];

-- 3. Semantic nearest-neighbor search using pgvector cosine distance (<=>)
SELECT name, 1 - (embedding <=> '[0.12, 0.79, 0.22]'::vector) AS cosine_sim
FROM products
ORDER BY embedding <=> '[0.12, 0.79, 0.22]'::vector
LIMIT 1;

-- 4. Inspect MVCC dead tuples & autovacuum health
SELECT relname, n_live_tup, n_dead_tup, last_autovacuum
FROM pg_stat_user_tables
WHERE relname = 'products';
```

**Line-by-Line Explanation:**
- `NUMERIC(10, 2)`: Exact decimal arithmetic (`129.99` stays exact — no binary float drift).
- `TIMESTAMPTZ`: Stores UTC unambiguously regardless of server/client timezone.
- `USING GIN (attributes)`: Indexes keys and values inside `JSONB` so `@>` and `?` avoid full-table scans.
- `attributes ->> 'brand'`: Extracts `"brand"` as plain `TEXT` instead of quoted JSON string `"\"Acme\""`.
- `embedding <=> '[...]'::vector`: Cosine distance operator from `pgvector` (smaller = closer; `1 - distance` = cosine similarity).
- `pg_stat_user_tables`: Shows dead-tuple buildup so you can spot tables where `autovacuum` is falling behind.

**Expected Output:**
```text
-- Query 1 (JSONB @> and ?):
name         | brand | price
-------------+-------+--------
Running Shoe | Acme  | 129.99
Leather Boot | Nord  | 199.50

-- Query 2 (Array overlap):
Running Shoe

-- Query 3 (pgvector top-1 cosine match):
name         | cosine_sim
-------------+-----------
Running Shoe | 0.9994...

-- Query 4 (MVCC health):
relname  | n_live_tup | n_dead_tup | last_autovacuum
---------+------------+------------+----------------
products |          2 |          0 | NULL
```

---

### C. Interview Questions and Answers

**Basic — Q1: What is the difference between `JSON` and `JSONB` in PostgreSQL?**
> "`JSON` stores the exact raw text string, so it keeps formatting, key order, and duplicate keys, and writes slightly faster—but PostgreSQL has to re-parse it on every query and can't put a GIN index directly on it. `JSONB` parses and stores it in a decomposed binary format: writes are slightly slower, but reads are much faster and it natively supports GIN indexes for operators like `@>` and `?`. In practice, I default to `JSONB` unless I need to archive verbatim raw payloads."

**Intermediate — Q2: How do MVCC and `VACUUM` work together in PostgreSQL?**
> "PostgreSQL uses Multi-Version Concurrency Control: updating a row doesn't overwrite it in place—it writes a new row version and marks the old one expired with transaction IDs (`xmin`/`xmax`). That lets readers run without blocking writers and writers without blocking readers. The trade-off is that expired row versions ('dead tuples') pile up as bloat. `VACUUM` (run automatically by `autovacuum`) marks dead tuple space reusable, updates the Visibility Map for Index Only Scans, and freezes old transaction IDs to prevent XID wraparound."

**Intermediate — Q3: Why do we put PgBouncer in front of PostgreSQL in production?**
> "PostgreSQL spawns one OS process per client connection, so hundreds or thousands of direct connections waste RAM and thrash CPU context switching. PgBouncer multiplexes thousands of short-lived app or serverless connections onto a small pool of reusable PostgreSQL backend connections—usually in **transaction pooling** mode so connections return to the pool right after `COMMIT`."

**Advanced / Scenario — Q4: A team is debating Postgres + `pgvector` vs adding a dedicated MongoDB + Pinecone stack for a new AI SaaS app. How do you advise them?**
> "I'd start with PostgreSQL alone unless scale proves we need specialized engines. With `JSONB`, Postgres covers flexible metadata; with `pgvector` (using HNSW indexes), it handles millions of embeddings with ACID-consistent joins and permission filtering (`WHERE tenant_id = $1`) in the exact same query—no dual-write sync bugs between two databases. Once we exceed tens of millions of vectors or need extreme multi-region horizontal write sharding, we can break out a dedicated store backed by real benchmarks."

---

### D. Cross-Questions and Answers

- **If the interviewer asks further: "Does normal `VACUUM` shrink a bloated 100 GB table back down to 20 GB on disk?"**
  > "No! Standard `VACUUM` only frees space *inside* the table file for future inserts/updates (except trimming completely empty trailing pages). To actually reclaim OS disk space, `VACUUM FULL` rewrites the table—but it takes an `ACCESS EXCLUSIVE` lock blocking all reads and writes! In production, teams use **`pg_repack`** to rebuild the table online without blocking traffic."

- **If the interviewer asks further: "What is the difference between `gin_ops` (`jsonb_ops`) and `jsonb_path_ops` for `JSONB` GIN indexes?"**
  > "Default `jsonb_ops` indexes every key and value separately, supporting `@>`, `?`, `?&`, and `?|`, which makes it larger. `jsonb_path_ops` stores hashes of full key-value paths, making it much smaller and faster to update, **but** it only supports containment `@>` (and JSONPath queries), not key-existence `?`."

- **If the interviewer asks further: "What's wrong with PostgreSQL `ENUM` for an `order_status` column?"**
  > "Adding a value works fine, but removing or renaming values is painful and requires careful migration work, and `ENUM` values can't easily carry extra metadata (like `is_terminal`). For evolving workflows, `TEXT` with a `CHECK` constraint or a small foreign-key lookup table is much easier to evolve."

---

### E. Practical and Scenario-Based Questions

1. **Scenario — High-churn table suddenly gets slower over a week despite indexes:**
   Check `n_dead_tup` in `pg_stat_user_tables` and table vs index size (`pg_total_relation_size`). Lower table-specific `autovacuum_vacuum_scale_factor` (e.g., from `0.2` default to `0.01` on a 100M-row table, because waiting for 20% = 20M dead tuples is way too late!).
2. **Scenario — PgBouncer transaction pooling error: `prepared statement "..." already exists`:**
   With older PgBouncer (<1.21) or SQLAlchemy/asyncpg defaults, disable client-side prepared statement caching (`statement_cache_size=0` / `prepare_threshold=None`) or upgrade to PgBouncer 1.21+ with `max_prepared_statements` configured.
3. **Scenario — `pgvector` HNSW vs IVFFlat:**
   **HNSW** (default choice) gives higher recall and faster queries with no training step (at higher RAM + build time). **IVFFlat** builds faster and uses less memory but requires training data first and has slightly lower recall.
4. **Scenario — Archiving old rows without bloating tables:**
   Partition time-series/events tables by month (`PARTITION BY RANGE (created_at)`) so dropping a 2-year-old partition is an instant `DROP TABLE partition_2024_01;` metadata operation instead of a massive `DELETE` generating dead tuples!
5. **Scenario — Monitoring PostgreSQL essentials:**
   Track active/waiting connections, cache hit ratio (`pg_statio_user_tables` target >99% for hot OLTP), dead tuples/autovacuum age, replication lag, slow queries (`pg_stat_statements`), and oldest XID age (`age(datfrozenxid)`).

---

### Short Recap

- Always use **`TIMESTAMPTZ`**, **`NUMERIC`** (never `FLOAT` for money), **`TEXT`**, **`UUIDv7`/`BIGINT`**, and **`pgvector`** for co-located embeddings.
- Prefer **`JSONB`** over `JSON` for binary reads + GIN indexes (`@>`, `?`).
- **MVCC** gives non-blocking reads/writes; **`VACUUM`/`autovacuum`** cleans dead tuples, updates Visibility Map, and prevents XID wraparound.
- Put **PgBouncer** (transaction mode) in front of Postgres to pool connections cleanly.
- Start with Postgres before splitting into polyglot NoSQL unless measured scale demands it.

---

## 5.8 Redis and Caching Patterns

### A. Concept and Definition

**Proper Definition:**
**Redis** (Remote Dictionary Server) is an open-source, **in-memory** key-value data structure store used as a distributed cache, session store, rate limiter, leaderboard engine, message broker, and distributed lock manager. It executes commands primarily on a **single main event-loop thread** (eliminating internal lock contention on data structures and making individual commands atomic), with optional disk persistence (`RDB` snapshots and `AOF` append-only log).

**Easy Explanation:**
PostgreSQL stores data carefully on disk so it lasts forever; Redis keeps hot data directly in RAM so lookups take **sub-millisecond** time (~0.1–0.5 ms vs 5–50 ms for complex DB queries). It isn't just a dumb `dict[str, str]` — Redis gives you rich server-side data structures like hashes, queues, sorted leaderboards, and event streams.

#### All 6 Core Redis Data Structures (+ 2 Bonus!)

| Data Structure | What It Stores | Key Commands | Real-World Use Cases |
| --- | --- | --- | --- |
| **1. Strings** | Binary-safe byte sequences (text, JSON, ints, serialized bytes up to 512 MB) | `GET`, `SET k v EX 60 NX`, `INCR`, `DECR`, `MGET`, `MSET` | Page/API response caching, rate-limit counters, distributed locks (`SET ... NX EX`), feature flags |
| **2. Hashes** | Field → value maps inside one key (compact like a JSON object) | `HSET`, `HGET`, `HMGET`, `HGETALL`, `HINCRBY`, `HDEL` | User sessions, shopping carts, object caching where you update one field without re-serializing the whole blob |
| **3. Lists** | Doubly linked lists (ordered by insertion) | `LPUSH`, `RPUSH`, `LPOP`, `RPOP`, `LRANGE`, `BLPOP`, `LTRIM` | Simple FIFO task queues, "last 50 notifications" capped activity feeds |
| **4. Sets** | Unordered collections of **unique** strings | `SADD`, `SREM`, `SISMEMBER`, `SCARD`, `SINTER`, `SUNION` | Unique online users, tags, blocked IPs, mutual friends (`SINTER`) |
| **5. Sorted Sets (`ZSET`)** | Unique members paired with floating-point **scores** (kept sorted via skip list + hash table!) | `ZADD`, `ZRANGE`, `ZREVRANGE`, `ZRANK`, `ZINCRBY`, `ZREMRANGEBYSCORE` | Real-time **leaderboards**, delayed job queues (score = Unix timestamp), **sliding-window rate limiters** |
| **6. Streams** | Append-only immutable event log with IDs + **consumer groups** | `XADD`, `XREAD`, `XGROUP CREATE`, `XREADGROUP`, `XACK` | Lightweight event streaming, reliable work queues with ack & retry (Kafka-lite!) |
| *(Bonus: **HyperLogLog**)* | Probabilistic unique counter (uses max **12 KB** RAM, ~0.81% error!) | `PFADD`, `PFCOUNT`, `PFMERGE` | Counting unique daily visitors across 100M hits without storing user IDs |
| *(Bonus: **Bitmaps**)* | Bit operations on Strings | `SETBIT`, `GETBIT`, `BITCOUNT`, `BITOP` | Daily active user retention flags (1 bit per user per day!) |

#### PostgreSQL vs Redis Comparison Table

| Dimension | PostgreSQL | Redis |
| --- | --- | --- |
| Primary storage | Disk (NVMe/SSD) with RAM buffer cache | **RAM** (optional RDB/AOF persistence) |
| Typical latency | ~1–50 ms (depends on joins/disk) | **~0.1–1 ms** (sub-millisecond) |
| Data model | Relational tables, joins, complex SQL | Data structures (Strings, Hashes, Lists, Sets, ZSET, Streams) |
| Capacity limit | Terabytes (disk-bound, cheap) | Gigabytes (RAM-bound, expensive) |
| Durability & ACID | Primary **source of truth**, full multi-table ACID | Ephemeral cache/hot state; atomic single commands; possible slight loss with async AOF (`everysec`) |
| Query flexibility | Rich ad-hoc `WHERE`, `JOIN`, `GROUP BY`, FTS | Lookups by known key/pattern only (never run `KEYS *` in prod — use `SCAN`!) |
| Best role | System of record (orders, users, ledger) | Cache, sessions, rate limiting, leaderboards, pub/sub, locks |

#### The 5 Caching Patterns

1. **Cache-Aside (Lazy Loading) — *Most Common*:**
   - *Read:* App checks Redis → **Hit**: return data. **Miss**: query Postgres → store in Redis with TTL → return data.
   - *Write:* App writes to Postgres → **deletes** (invalidates) the Redis key (safer than updating cache directly to avoid stale races).
   - *Pros:* Only caches data actually requested; Redis outage gracefully degrades to DB.
   - *Cons:* Cache miss incurs 3 steps (slow first read); risk of brief staleness.
2. **Read-Through:**
   - App talks *only* to the cache layer/library. On a miss, the **cache itself** loads from DB, populates itself, and returns the value. Cleaner app code; same miss penalty as Cache-Aside.
3. **Write-Through:**
   - App writes to cache; cache **synchronously** writes to both cache and DB before returning success.
   - *Pros:* Cache is always fresh (great for read-heavy hot keys).
   - *Cons:* Higher write latency (two synchronous hops); caches cold data that may never be read.
4. **Write-Behind (Write-Back):**
   - App writes to cache and returns success **immediately**; cache flushes batched writes to the DB asynchronously later.
   - *Pros:* Blazing write throughput (great for view counters, IoT metrics).
   - *Cons:* **Data loss risk** if cache crashes before flushing! Never use for payments/orders.
5. **Write-Around:**
   - Writes go **directly to the DB**, bypassing the cache entirely. Reads use Cache-Aside.
   - *Pros:* Prevents write-heavy cold data (like logs) from polluting/evicting hot cache entries.
   - *Cons:* Newly written data causes a cache miss on its first read.

#### TTL, Eviction Policies, and Cache Invalidation
- **TTL (`EX` / `PX`):** Time-to-live expiration. Always set a TTL on cached items unless you explicitly manage lifecycle!
- **Eviction Policies (`maxmemory-policy`):**
  - `allkeys-lru`: Evicts least-recently-used keys across **all** keys (best for pure caches!).
  - `volatile-lru`: Evicts LRU keys **only among keys that have a TTL set** (good when mixing permanent keys like locks/config with temporary cache keys).
  - `allkeys-lfu` / `volatile-lfu`: Least-frequently-used (better when a hot key shouldn't be evicted by a one-off batch scan).
  - `noeviction`: Returns OOM error on writes (use for Redis acting as a primary queue/lock store where silent eviction would corrupt state!).
- **Cache Invalidation** *(one of computer science's "two hard things")*:
  - Prefer **delete-on-write** over overwrite-on-write (prevents concurrent write race leaving stale data in Redis).
  - Include version prefixes (`user:v2:42`) for zero-downtime schema changes when deploying new models.

#### The 3 Classic Cache Failure Modes (High-Frequency Interview Questions!)

1. **Cache Stampede (Thundering Herd):**
   - *What:* A super-hot key (e.g., homepage config or flash-sale item) expires at 12:00:00. Suddenly 5,000 concurrent requests miss Redis at once and ALL slam PostgreSQL with the exact same heavy query, knocking the DB down!
   - *Fixes:*
     - **Distributed lock / singleflight (mutex):** Only 1 request fetches from DB and repopulates Redis; others wait briefly or serve stale value.
     - **Jittered TTL:** `ttl = base_ttl + random.randint(0, 60)` so keys don't all expire on the exact same second.
     - **Probabilistic early expiration (XFetch) / background refresh:** Recompute hot keys *before* they actually expire.
     - **Serve-stale-while-revalidate:** Return slightly stale cached copy while one background worker refreshes it.
2. **Cache Penetration:**
   - *What:* Attackers or bugs repeatedly request keys that **do not exist in Redis OR Postgres** (e.g., `GET /users/nonexistent-99999`). Every request misses Redis and hits Postgres every single time!
   - *Fixes:*
     - **Negative (null) caching:** Cache a sentinel value (`"__NULL__"`) with a short TTL (e.g., 30–60s).
     - **Bloom Filter** in front of Redis: quickly rejects keys guaranteed not to exist in the DB in `O(1)` memory.
     - **Input validation** (reject malformed UUIDs/negative IDs at API gateway before hitting Redis/DB).
3. **Cache Avalanche:**
   - *What:* A **huge batch of keys expire simultaneously** (e.g., midnight bulk load all with `TTL=3600s`) OR the entire Redis cluster restarts/crashes — sending 100% of traffic straight to PostgreSQL.
   - *Fixes:*
     - **Random TTL jitter** on every `SET`.
     - **Redis Sentinel / Cluster** high availability + warm-up.
     - **Circuit breaker + rate limiting** + local in-process fallback cache to protect PostgreSQL.

#### Common Mistakes
1. Running **`KEYS *`** in production — blocks Redis's single thread for seconds, freezing all clients! Always use incremental **`SCAN`**.
2. Not setting TTLs on cache keys until Redis hits `maxmemory` and starts failing writes.
3. Caching mutable objects with `allkeys-lru` inside the **same Redis instance** as distributed locks or critical job queues (use separate Redis DB/instance with `noeviction` for queues/locks!).
4. Releasing a distributed lock with plain `DEL lock_key` instead of a **Lua script checking the owner token** — if Client A stalls past TTL, Client B acquires the lock, and Client A accidentally deletes Client B's lock!

---

### B. Practical Example

#### Redis Commands Cheat Sheet (All 6 Structures)

```bash
# 1. STRING (cache + atomic lock)
SET user:42:name "Alice" EX 300
SET lock:order:99 "req-abc-123" NX PX 5000   # Acquire lock ONLY if not exists, 5s TTL

# 2. HASH (user profile/cart object — update 1 field without rewriting all)
HSET session:xyz user_id 42 role "admin"
HINCRBY cart:42 sku:BOOK1 1
HGETALL session:xyz

# 3. LIST (FIFO queue / recent 50 items)
LPUSH jobs:email '{"to":"a@b.com"}'
RPOP jobs:email

# 4. SET (unique tags / online users)
SADD online:users 42 57 42
SCARD online:users                           # -> 2 (deduplicated!)

# 5. SORTED SET / ZSET (real-time leaderboard)
ZADD leaderboard 1200 "alice" 1500 "bob" 1350 "carol"
ZREVRANGE leaderboard 0 2 WITHSCORES         # -> bob 1500, carol 1350, alice 1200

# 6. STREAM (durable event log + consumer group)
XADD events:orders * order_id 101 status paid
XGROUP CREATE events:orders billing $ MKSTREAM
XREADGROUP GROUP billing worker1 COUNT 1 STREAMS events:orders >
```

#### Python (`redis-py`) — Cache-Aside + Jittered TTL + Null Caching + Stampede Lock

```python
import json
import random
import time
import uuid
import redis

r = redis.Redis(host="localhost", port=6379, decode_responses=True)
NULL_SENTINEL = "__NULL__"

# Lua script: safely release lock ONLY if we still own the random token!
RELEASE_LOCK_LUA = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
else
    return 0
end
"""

def get_product_cached(product_id: int, fetch_from_db) -> dict | None:
    key = f"product:v1:{product_id}"
    lock_key = f"lock:{key}"

    # 1. Check cache first (fast path)
    cached = r.get(key)
    if cached is not None:
        return None if cached == NULL_SENTINEL else json.loads(cached)

    # 2. Cache miss: acquire short distributed lock to prevent stampede
    token = str(uuid.uuid4())
    acquired = r.set(lock_key, token, nx=True, px=3000)

    if not acquired:
        # Another worker is already rebuilding this key — wait briefly & retry cache
        time.sleep(0.05)
        cached = r.get(key)
        if cached is not None:
            return None if cached == NULL_SENTINEL else json.loads(cached)
        # Fallback to DB if still absent (or retry loop in prod)
        return fetch_from_db(product_id)

    try:
        # 3. Double-check cache after acquiring lock (classic mutex pattern)
        cached = r.get(key)
        if cached is not None:
            return None if cached == NULL_SENTINEL else json.loads(cached)

        data = fetch_from_db(product_id)
        if data is None:
            # Negative caching prevents cache penetration (short TTL)
            r.set(key, NULL_SENTINEL, ex=30 + random.randint(0, 15))
            return None

        # Jittered TTL prevents synchronized cache avalanche
        ttl = 300 + random.randint(0, 60)
        r.set(key, json.dumps(data), ex=ttl)
        return data
    finally:
        # Atomic compare-and-delete via Lua script
        r.eval(RELEASE_LOCK_LUA, 1, lock_key, token)


def update_product(product_id: int, new_data: dict, save_to_db) -> None:
    # Write-to-DB FIRST, then INVALIDATE (delete) cache key
    save_to_db(product_id, new_data)
    r.delete(f"product:v1:{product_id}")
```

**Line-by-Line Explanation:**
- `r.set(lock_key, token, nx=True, px=3000)`: Atomically creates lock only if absent with a 3-second safety expiry so a crashed worker never deadlocks the key forever.
- Double-check after acquiring lock: Prevents the second waiter from hitting Postgres right after the first worker finished filling the cache.
- `NULL_SENTINEL` with 30–45s TTL: Protects DB against repeated queries for non-existent IDs (penetration).
- `ttl = 300 + random.randint(0, 60)`: Adds jitter so thousands of keys seeded together expire smoothly over 60 seconds (avoids avalanche).
- `RELEASE_LOCK_LUA`: Ensures only the lock owner deletes the lock atomically.
- `update_product`: Updates Postgres first, then calls `r.delete(key)` rather than `r.set(...)` so concurrent writes don't race and leave old data cached.

**Expected Output:**
- *Request 1 (cold cache, `product_id=10`):* Miss → acquires lock → queries DB once → caches with jittered TTL (e.g., 337s) → returns product dict.
- *Requests 2–1,000 (simultaneous):* Requests hitting during rebuild wait 50 ms and read warm Redis directly; DB saw **1 query instead of 1,000**!
- *Request for `product_id=999999` (missing):* DB queried once → caches `"__NULL__"` for 38s → repeated bot attacks return `None` from Redis without touching Postgres.

---

### C. Interview Questions and Answers

**Basic — Q1: What are the main Redis data structures and give one real use case for each?**
> "Redis has six core structures: **Strings** for simple caching, counters, and locks; **Hashes** for object-like records like user sessions or carts where you update single fields; **Lists** for simple FIFO queues or recent-activity caps; **Sets** for unique items like online user IDs or mutual friends; **Sorted Sets (`ZSET`)** for score-ordered leaderboards and sliding-window rate limiters; and **Streams** for durable, Kafka-like event logs with consumer groups and acknowledgments. Bonus: HyperLogLog estimates unique counts in just 12 KB."

**Intermediate — Q2: Explain Cache-Aside vs Write-Through vs Write-Behind.**
> "In **Cache-Aside**, the app checks Redis first; on a miss it reads Postgres and populates Redis, and on writes it updates Postgres and deletes the Redis key. In **Write-Through**, writes go synchronously to both Redis and Postgres before returning success—always fresh, but slower writes. In **Write-Behind**, writes hit Redis immediately and flush asynchronously to Postgres in batches—super fast writes, great for counters, but risky for critical data because a Redis crash can lose unflushed writes."

**Intermediate — Q3: What is a Cache Stampede (thundering herd) and how do you fix it?**
> "A cache stampede happens when a very popular key expires and thousands of concurrent requests all miss Redis at the same instant and hit PostgreSQL with the same expensive query. I prevent it using a short distributed lock (singleflight) so only one request rebuilds the cache while others wait briefly or get a stale value, plus **jittered TTLs** to avoid synchronized expirations, and probabilistic early refresh for ultra-hot keys."

**Advanced / Scenario — Q4: Why should you `DELETE` a cache key on write instead of overwriting it in Redis?**
> "Say Request A reads old value `v1` and Request B writes new value `v2` to Postgres, then updates Redis to `v2`. If Request A was slow and now writes `v1` to Redis *after* B finished, Redis stays stuck serving stale `v1` until TTL expires! Deleting the key on update makes the next read cleanly lazy-load `v2` from Postgres—vastly reducing stale-cache windows. For even stronger consistency during high concurrency, combine with short TTLs or Change Data Capture (CDC) invalidation."

---

### D. Cross-Questions and Answers

- **If the interviewer asks further: "How does Redis stay so fast if it's mostly single-threaded?"**
  > "Because everything is in RAM and the hot path avoids CPU lock contention and thread context-switching overhead, using non-blocking I/O multiplexing (`epoll`/`kqueue`). Note that modern Redis (6+) *can* offload network socket read/write parsing to I/O threads and slow deletions (`UNLINK`) to background threads, while command execution itself remains atomic on the main thread."

- **If the interviewer asks further: "What happens if Redis crashes — RDB vs AOF?"**
  > "**RDB** takes periodic point-in-time snapshots (compact, fast restarts, but loses changes since the last snapshot). **AOF (Append-Only File)** logs every write command (with `appendfsync everysec`, you lose at most ~1 second of writes). Many production setups enable both for fast restart + minimal data loss."

- **If the interviewer asks further: "Why is `KEYS *` dangerous, and what do you use instead?"**
  > "`KEYS *` scans the entire keyspace in one blocking call on the single main thread. With millions of keys, Redis freezes completely and health checks fail across your whole fleet. Use **`SCAN`** with a cursor, which iterates in small non-blocking batches."

---

### E. Practical and Scenario-Based Questions

1. **Scenario — Implementing a sliding-window rate limiter in Redis (100 req/min per user):**
   Use a **Sorted Set (`ZSET`)** keyed by `rl:{user_id}`: run a small Lua script (atomic!) that does `ZREMRANGEBYSCORE` (drop entries older than 60s), `ZCARD` (check count < 100), `ZADD` (timestamp + unique nonce), and `EXPIRE 60`.
2. **Scenario — Separating cache Redis from queue/lock Redis:**
   Never mix `allkeys-lru` cache keys with Celery/RQ queues or locks in one instance — a traffic spike will evict live background jobs and locks! Run a separate Redis instance with `noeviction` + AOF for queues/state.
3. **Scenario — Cache Penetration attack during a DDoS:**
   Cache `"__NULL__"` for 30s, put a Bloom filter in memory/RedisBloom, and reject invalid ID formats at FastAPI/API Gateway before hitting either Redis or Postgres.
4. **Scenario — Avoiding hot-key bottleneck in Redis Cluster:**
   If one key gets 200k RPS, replicate it locally in each app worker's small in-memory LRU cache (L1 cache, e.g., 5-second TTL) backed by Redis (L2 cache).
5. **Scenario — Monitoring Redis:**
   Watch `used_memory` vs `maxmemory`, `evicted_keys`, `keyspace_hits / (hits + misses)` (cache hit ratio), command latency (`SLOWLOG GET 10`), `connected_clients`, and replication lag.

---

### Short Recap

- **6 Redis structures:** Strings (cache/locks), Hashes (objects/sessions), Lists (queues/caps), Sets (unique), Sorted Sets (leaderboards/rate limits), Streams (consumer-group logs).
- **5 caching patterns:** Cache-Aside (default), Read-Through, Write-Through, Write-Behind (fast, loss risk), Write-Around.
- **3 failure modes:** **Stampede** (hot key expires → lock/singleflight + jitter), **Penetration** (missing IDs → null cache + Bloom filter), **Avalanche** (mass expiry/outage → jitter + HA + circuit breaker).
- Never use `KEYS *` in prod (use `SCAN`); release locks atomically via Lua script; use `allkeys-lru` for pure cache and `noeviction` for queues/locks.

---

## 5.9 REST API Principles

### A. Concept and Definition

**Proper Definition:**
**REST** (Representational State Transfer) is an architectural style for designing networked APIs introduced by Roy Fielding, built around exposing **resources** (nouns identified by URIs) and manipulating representations of those resources (usually JSON) through standard stateless **HTTP** methods and status codes.

**Easy Explanation:**
Think of a REST API like a well-organized restaurant menu where every noun is a clear URL (`/orders`, `/orders/42/items`), every verb is an HTTP method (`GET`, `POST`, `PATCH`, `DELETE`), and every server reply tells the client the outcome clearly using standard status codes — without the server having to remember your previous conversation step.

#### The 6 REST Architectural Constraints
1. **Stateless:** Every request must carry **all** information needed to understand and authorize it (e.g., JWT/Bearer token, pagination cursor). The server stores **no** client session state in memory — making horizontal scaling behind a load balancer effortless!
2. **Uniform Interface:** Consistent conventions across all endpoints: resource-based URIs, standard HTTP methods, self-descriptive messages (`Content-Type: application/json`), and optionally HATEOAS links.
3. **Client–Server Separation:** The client (web/mobile app) owns UI/state; the server owns data storage/business rules. Both evolve independently.
4. **Cacheable:** Responses must explicitly declare whether clients/CDNs/proxies can cache them (`Cache-Control`, `ETag`, `Last-Modified`).
5. **Layered System:** Clients can't tell whether they're talking directly to the app server or through proxies, API gateways, CDNs, or load balancers.
6. **Code on Demand *(optional)*:** Servers may send executable code (e.g., JavaScript) to extend client behavior temporarily (rarely emphasized in JSON APIs).

*(**HATEOAS** — Hypermedia As The Engine Of Application State — means responses include `_links` describing allowed next actions, e.g., `{"cancel": {"href": "/orders/42/cancel", "method": "POST"}}`. Great conceptually, though most pragmatic APIs skip full HATEOAS in favor of clear OpenAPI docs.)*

#### Resource Naming Best Practices
- Use **plural nouns**, lowercase, kebab-case: `/api/v1/order-items`, `/api/v1/customers/{id}/orders`.
- Avoid verbs in URLs: use `POST /orders` (NOT `/createOrder`), `DELETE /orders/42` (NOT `/deleteOrder?id=42`).
- Use sub-resource actions cleanly when a pure CRUD noun feels forced: `POST /orders/42/cancel` or `POST /payments/99/refund`.
- Never return raw database error traces or leak sequential internal IDs if enumeration is a risk.

#### Idempotency (Huge Backend Interview Topic!)
- **Definition:** An operation is **idempotent** if executing it **once or N identical times** leaves the server in the **exact same state** (ignoring response metadata like timestamps or 404 on repeated delete).
- **HTTP built-in idempotency:**
  - **Idempotent:** `GET`, `HEAD`, `OPTIONS`, `PUT`, `DELETE`
  - **NOT idempotent by default:** `POST` (sending twice creates 2 orders or charges a card twice!) and `PATCH` *(usually non-idempotent if doing relative ops like `{"$inc": 1}`, though idempotent if setting an exact value like `{"status": "paid"}`!)*.
- **`Idempotency-Key` Header for Payments / Mutations:**
  Clients generate a unique UUID per logical action (`Idempotency-Key: 9b1deb4d-...`) and send it with `POST /payments`.
  - Server checks a DB table/Redis key unique on `(user_id, idempotency_key)`:
    - First time → locks key, creates charge, stores response body + status code, returns it.
    - Network timeout retry with same key → returns the **stored original response** without charging the card a second time!
    - Same key with **different payload** → rejects with `422 Unprocessable Entity` / `409 Conflict`.

#### Pagination: Offset vs Cursor (Keyset) Pagination

| Dimension | Offset Pagination (`?limit=20&offset=40`) | Cursor / Keyset Pagination (`?limit=20&after=<cursor>`) |
| --- | --- | --- |
| How it works | `LIMIT 20 OFFSET 40` | `WHERE (created_at, id) < ($ts, $id) ORDER BY created_at DESC, id DESC LIMIT 20` |
| Deep page speed | **Slow (`O(offset + limit)`)** — DB scans & discards skipped rows! | **Fast (`O(limit)`)** — jumps straight via composite index! |
| Duplicate / skipped items on live inserts | **Yes!** New row shifts offsets → user sees same item twice | **No** (stable window across concurrent inserts) |
| Jump directly to "Page 42"? | **Yes** | **No** (next/prev only) |
| Best fit | Small admin tables (<10k rows) needing page numbers | Infinite scroll, feeds, APIs, large tables (millions of rows) |

*(Note: Always base64-encode an opaque cursor containing `(created_at, id)` so ties on `created_at` never skip rows!)*

#### API Versioning, Filtering, Sorting, and Rate Limiting
- **Versioning strategies:**
  - **URI path (`/v1/orders`)** — most common, visible, easy to route/cache (Stripe/OpenAI style).
  - **Header (`Accept: application/vnd.myapi.v2+json` or `API-Version: 2026-01-01`)** — keeps URIs clean (GitHub/Stripe dated versions).
  - **Query param (`/orders?version=2`)** — easy to test, harder to cache cleanly on some CDNs.
  - *Tip:* Prefer **additive non-breaking changes** (new optional fields) over bumping versions constantly.
- **Filtering & Sorting:** Query params with strict **allow-lists** (never interpolate user strings into SQL `ORDER BY`!): `GET /orders?status=paid&min_total=100&sort=-created_at`.
- **Rate Limiting:** Protect APIs against abuse/bugs using algorithms like **Token Bucket** or **Sliding Window** in Redis. Return **`429 Too Many Requests`** plus `Retry-After` and `X-RateLimit-*` headers.

#### Common Mistakes
1. Using `GET` for state-changing actions (like `GET /users/42/delete`) — browser prefetchers and search crawlers will trigger deletes!
2. Using `OFFSET 100000` on huge tables instead of cursor pagination.
3. Missing `Idempotency-Key` on payment/order-creation `POST` endpoints.
4. Allowing arbitrary column names in `?sort=` without an allow-list (causes SQL injection!).
5. Breaking existing clients by renaming/removing JSON fields or changing types without a version bump or deprecation window.

---

### B. Practical Example

```python
import base64
import json
from datetime import datetime
from typing import Optional
from fastapi import FastAPI, Header, HTTPException, Query, Response, status
from pydantic import BaseModel, Field

app = FastAPI()

# Simulated in-memory stores (in production: PostgreSQL + UNIQUE constraint!)
IDEMPOTENCY_STORE: dict[tuple[str, str], tuple[str, dict]] = {}
ORDERS = [
    {"id": 103, "status": "paid", "created_at": "2026-12-27T10:00:00Z", "total_cents": 5000},
    {"id": 102, "status": "paid", "created_at": "2026-12-27T09:00:00Z", "total_cents": 2500},
    {"id": 101, "status": "open", "created_at": "2026-12-27T08:00:00Z", "total_cents": 9000},
]

class CreatePaymentIn(BaseModel):
    order_id: int
    amount_cents: int = Field(gt=0)

def encode_cursor(created_at: str, item_id: int) -> str:
    raw = json.dumps({"ts": created_at, "id": item_id}).encode()
    return base64.urlsafe_b64encode(raw).decode()

def decode_cursor(cursor: str) -> tuple[str, int]:
    try:
        data = json.loads(base64.urlsafe_b64decode(cursor.encode()).decode())
        return data["ts"], int(data["id"])
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid pagination cursor")

# 1. Cursor/Keyset pagination + allow-listed filtering & sorting
@app.get("/api/v1/orders")
def list_orders(
    order_status: Optional[str] = Query(default=None, alias="status"),
    limit: int = Query(default=2, ge=1, le=100),
    after: Optional[str] = None,
):
    rows = ORDERS
    if order_status:
        rows = [o for o in rows if o["status"] == order_status]
    if after:
        ts, last_id = decode_cursor(after)
        # Matches SQL: WHERE (created_at, id) < (:ts, :last_id)
        rows = [o for o in rows if (o["created_at"], o["id"]) < (ts, last_id)]

    page = rows[:limit]
    next_cursor = (
        encode_cursor(page[-1]["created_at"], page[-1]["id"])
        if len(rows) > limit else None
    )
    return {"items": page, "next_cursor": next_cursor}

# 2. Idempotent POST /payments using Idempotency-Key header
@app.post("/api/v1/payments", status_code=status.HTTP_201_CREATED)
def create_payment(
    payload: CreatePaymentIn,
    response: Response,
    idempotency_key: str = Header(..., alias="Idempotency-Key"),
    x_user_id: str = Header(..., alias="X-User-Id"),
):
    cache_key = (x_user_id, idempotency_key)
    payload_hash = payload.model_dump_json()

    if cache_key in IDEMPOTENCY_STORE:
        stored_hash, stored_body = IDEMPOTENCY_STORE[cache_key]
        if stored_hash != payload_hash:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Idempotency-Key reused with different request body",
            )
        response.status_code = status.HTTP_200_OK
        response.headers["Idempotent-Replay"] = "true"
        return stored_body

    # Charge gateway + persist atomically in production
    result = {"payment_id": "pay_991", "order_id": payload.order_id, "status": "succeeded"}
    IDEMPOTENCY_STORE[cache_key] = (payload_hash, result)
    response.headers["Location"] = "/api/v1/payments/pay_991"
    return result
```

**Line-by-Line Explanation:**
- `encode_cursor` / `decode_cursor`: Encodes `(created_at, id)` cleanly into an opaque URL-safe string so duplicate timestamps never skip or repeat records.
- `if len(rows) > limit`: Tells the client reliably whether more items exist (in SQL, query `LIMIT limit + 1` to avoid an expensive `COUNT(*)`!).
- `idempotency_key: str = Header(...)`: Scoped per user `(x_user_id, idempotency_key)` so two different users accidentally picking the same key never collide!
- `if stored_hash != payload_hash`: Protects against client bugs reusing an old key for a brand-new amount.
- `Location` header on `201 Created`: Follows REST uniform-interface semantics.

**Expected Output:**
```text
GET /api/v1/orders?limit=2
-> 200 OK
{
  "items": [
    {"id": 103, "status": "paid", "created_at": "2026-12-27T10:00:00Z", "total_cents": 5000},
    {"id": 102, "status": "paid", "created_at": "2026-12-27T09:00:00Z", "total_cents": 2500}
  ],
  "next_cursor": "eyJ0cyI6ICIyMDI2LTEyLTI3VDA5OjAwOjAwWiIsICJpZCI6IDEwMn0="
}

POST /api/v1/payments  (Idempotency-Key: k1, {"order_id": 101, "amount_cents": 9000})
-> 201 Created  {"payment_id": "pay_991", "order_id": 101, "status": "succeeded"}

POST /api/v1/payments  (Retry SAME Idempotency-Key: k1, same body)
-> 200 OK       Idempotent-Replay: true  {"payment_id": "pay_991", ...} (NO double charge!)

POST /api/v1/payments  (SAME Idempotency-Key: k1, different amount_cents: 100)
-> 422 Unprocessable Entity
```

---

### C. Interview Questions and Answers

**Basic — Q1: What makes an API "RESTful"? What are the core constraints?**
> "REST designs APIs around resource nouns identified by URIs, manipulated via standard HTTP verbs and status codes. The six constraints are: **Stateless** (every request carries its own auth/context), **Uniform Interface**, **Client–Server separation**, **Cacheable** responses, **Layered System** (proxies/gateways invisible to clients), and optional **Code on Demand**. Statelessness is the biggest operational win because any app instance can serve any request behind a load balancer."

**Intermediate — Q2: How do you prevent a user from being double-charged if their mobile app retries `POST /payments` after a network timeout?**
> "I require an **`Idempotency-Key`** header (a UUID generated once per checkout attempt on the client). On the backend, I store `(user_id, idempotency_key)` with a `UNIQUE` constraint and request payload hash in Postgres (or Redis + Postgres). On the first request, I process the payment and persist the response. On a retry with the same key and same body, I return the saved response immediately without charging again. If the same key arrives with a *different* body, I reject it with `422`."

**Intermediate — Q3: Why is cursor pagination better than offset pagination for large datasets?**
> "Offset pagination runs `LIMIT 20 OFFSET 50000`, which forces PostgreSQL to scan and throw away 50,000 rows on every deep page—getting linearly slower. Plus, if new rows are inserted while a user scrolls, rows shift and the user sees duplicates. Cursor (keyset) pagination uses `WHERE (created_at, id) < ($ts, $id) LIMIT 20` backed by a composite index, so page 1 and page 10,000 both run in constant fast time without drifting."

**Advanced / Scenario — Q4: Two concurrent retry requests arrive with the exact same `Idempotency-Key` 5 ms apart before the first finishes charging Stripe. How do you prevent both from running?**
> "I handle concurrency with a DB row claim first: insert `(user_id, key, status='in_progress', payload_hash)` using `INSERT ... ON CONFLICT DO NOTHING` inside a transaction before calling Stripe. The winning request proceeds and updates the row to `completed` with the response. The duplicate concurrent request sees the conflict and row state `in_progress`, so it immediately returns `409 Conflict` (telling the client to retry shortly) instead of calling Stripe a second time. Also pass that same `Idempotency-Key` downstream to Stripe as defense in depth!"

---

### D. Cross-Questions and Answers

- **If the interviewer asks further: "When would you choose GraphQL or gRPC instead of REST?"**
  > "I use **REST** as the default for public APIs, CRUD services, and easy HTTP caching. I'd pick **GraphQL** when diverse web/mobile clients suffer heavily from over-fetching/under-fetching across deeply nested graphs and need client-driven queries. I'd pick **gRPC** (Protobuf over HTTP/2) for low-latency internal service-to-service communication with strict typed contracts and bidirectional streaming."

- **If the interviewer asks further: "How should you handle breaking API changes without angering existing customers?"**
  > "Prefer backward-compatible additive changes first (add new fields, never mutate/remove existing ones). If a breaking change is unavoidable, introduce a new version (`/v2/` or dated header), announce a deprecation timeline with `Deprecation` and `Sunset` HTTP headers, track remaining `/v1/` usage by customer, and only sunset after traffic migrates."

- **If the interviewer asks further: "Should pagination responses include `total_count`?"**
  > "Avoid exact `SELECT COUNT(*)` on every request for huge filtered tables—PostgreSQL has to scan every matching row (or index) just to compute that number! Either omit `total_count` (fetch `limit + 1` to return `has_more` / `next_cursor`), or cache an approximate estimate when UIs need it."

---

### E. Practical and Scenario-Based Questions

1. **Scenario — Designing webhook retry safety:**
   Sign webhooks with HMAC-SHA256 + timestamp header (prevents spoofing/replay), include a unique `event_id` so consumers deduplicate retries, and require consumers to respond `2xx` quickly (do heavy work asynchronously via queue).
2. **Scenario — Slow `/search?q=...` endpoint abused by bots:**
   Add per-IP and per-API-key sliding-window rate limiting in Redis (returning `429` + `Retry-After`), enforce max `limit=100`, validate query length, and add response caching (`Cache-Control` / Redis) for popular queries.
3. **Scenario — Long-running export job (`POST /reports/export` takes 90 seconds):**
   Never block the HTTP request! Validate input, enqueue background job, immediately return **`202 Accepted`** with `Location: /api/v1/jobs/555`, and let the client poll (or subscribe via SSE/WebSocket) until `status: "completed"` with a pre-signed download URL.
4. **Scenario — Strict response caching with `ETag`:**
   Compute a hash (`ETag: "abc123"`) of the resource representation; clients send `If-None-Match: "abc123"`. If unchanged, return **`304 Not Modified`** with an empty body (saves bandwidth and JSON parsing!).
5. **Scenario — Preventing mass assignment vulnerabilities in FastAPI/REST:**
   Never bind raw request JSON directly onto an ORM model! Use explicit Pydantic input schemas (so users can't sneak `"role": "admin"` into `PATCH /users/me`).

---

### Short Recap

- **6 REST constraints:** Stateless, Uniform Interface, Client–Server, Cacheable, Layered System, Code on Demand (optional).
- **Idempotency:** `GET/HEAD/OPTIONS/PUT/DELETE` are idempotent; `POST` (and relative `PATCH`) are **not** — protect payments with **`Idempotency-Key`**.
- Prefer **cursor (keyset) pagination** `(created_at, id)` over `OFFSET` on large live tables.
- Use plural nouns, strict allow-lists for filtering/sorting, URI/header versioning, and Redis rate limiting (`429` + `Retry-After`).

---

## 5.10 HTTP Methods and Status Codes

### A. Concept and Definition

**Proper Definition:**
An **HTTP method** (verb) declares the intended semantic action a client wants to perform on a target URI resource, characterized by two formal properties: **Safe** (does not alter server state / read-only) and **Idempotent** (repeating the identical request produces the same server state). An **HTTP status code** is a 3-digit integer grouped into five classes (`1xx` informational, `2xx` success, `3xx` redirection, `4xx` client error, `5xx` server error) that tells the client, browser, proxy, or load balancer exactly what happened.

**Easy Explanation:**
HTTP methods tell the server *what* you want to do (read, create, replace, tweak, delete). Status codes tell you *whose fault it was and what to do next*: `2xx` = all good, `3xx` = look somewhere else, `4xx` = fix your request (don't blindly retry!), `5xx` = our server broke (safe to retry idempotent calls with backoff).

#### Complete HTTP Methods Table (Safe & Idempotent!)

| Method | Purpose | Request Body? | Safe? (Read-only) | Idempotent? | Cacheable? | Typical Success Code |
| --- | --- | --- | --- | --- | --- | --- |
| **`GET`** | Retrieve a resource or list | No (avoid) | **Yes** | **Yes** | **Yes** | `200 OK` |
| **`HEAD`** | Same as `GET`, **headers only** (no body — check size, `ETag`, existence) | No | **Yes** | **Yes** | **Yes** | `200 OK` |
| **`OPTIONS`** | Discover supported methods & CORS preflight permissions | No | **Yes** | **Yes** | No | `204 No Content` / `200` |
| **`POST`** | Create a new resource or trigger a non-CRUD action (payment/job) | Yes | No | **No** *(use `Idempotency-Key`!)* | Rare | `201 Created` / `200` / `202` |
| **`PUT`** | **Full replacement** of resource at known URI (or create if URI is client-chosen) | Yes | No | **Yes** | No | `200 OK` / `204` / `201` |
| **`PATCH`** | **Partial update** of specific fields only | Yes | No | *Depends* (set=`Yes`, increment=`No`) | No | `200 OK` / `204` |
| **`DELETE`** | Remove a resource | Usually no | No | **Yes** *(state is "deleted" either way; 2nd call may return `404` or `204`)* | No | `204 No Content` / `200` |

#### `PUT` vs `PATCH` Quick Rule
- **`PUT /users/42`** replaces the **entire** user representation — omitted optional fields get reset/nulled to defaults! Calling it twice yields the exact same resource.
- **`PATCH /users/42`** updates **only the supplied fields** (e.g., `{"email": "new@x.com"}` leaves `name` untouched). Note: be explicit about `null` vs omitted field (`model_dump(exclude_unset=True)` in Pydantic!).

#### Complete HTTP Status Codes Table

| Code | Name | Category | When to Return It (Exact Rule) |
| --- | --- | --- | --- |
| **`200`** | OK | `2xx` Success | Successful `GET`, `PUT`, `PATCH`, or synchronous `POST` returning a body |
| **`201`** | Created | `2xx` Success | New resource created (e.g., `POST /orders`); include **`Location`** header |
| **`202`** | Accepted | `2xx` Success | Request accepted for **async background processing** (job not done yet) |
| **`204`** | No Content | `2xx` Success | Success with **empty response body** (common for `DELETE`, `OPTIONS`, or silent `PUT`) |
| **`301`** | Moved Permanently | `3xx` Redirect | URL permanently changed (browsers/SEO cache it heavily! May turn `POST`→`GET`; use `308` to preserve method) |
| **`302`** | Found (Temp Redirect) | `3xx` Redirect | Temporary redirect (e.g., OAuth/login flow; use `307` if method must stay `POST`) |
| **`304`** | Not Modified | `3xx` Redirect | Conditional `GET` (`If-None-Match` / `ETag` matched) — reuse cached copy, empty body |
| **`400`** | Bad Request | `4xx` Client | **Malformed request syntax**: invalid JSON, missing required header, invalid cursor format, undecodable payload |
| **`401`** | Unauthorized | `4xx` Client | **Unauthenticated** — missing, expired, or invalid credentials/token ("Who are you?") — include `WWW-Authenticate` |
| **`403`** | Forbidden | `4xx` Client | **Authenticated, NOT authorized** — valid token, but lacks role/permission ("I know you, you can't do this!") |
| **`404`** | Not Found | `4xx` Client | Resource URI does not exist (also intentionally returned instead of `403` to avoid leaking private resource existence!) |
| **`405`** | Method Not Allowed | `4xx` Client | URI exists, HTTP method unsupported (e.g., `DELETE /healthz`); include `Allow` header |
| **`409`** | Conflict | `4xx` Client | Request is valid, **but conflicts with current server state**: duplicate email, stale optimistic-lock `version`, order already shipped |
| **`415`** | Unsupported Media Type | `4xx` Client | Wrong/unsupported `Content-Type` (e.g., sending `text/plain` or XML to a JSON-only endpoint) |
| **`422`** | Unprocessable Entity | `4xx` Client | **Well-formed JSON syntax, failed semantic/schema validation** (e.g., `age: -5`, invalid email format — FastAPI/Pydantic default!) |
| **`429`** | Too Many Requests | `4xx` Client | Rate limit exceeded; **always include `Retry-After`** header (seconds or HTTP date) |
| **`500`** | Internal Server Error | `5xx` Server | Unexpected unhandled backend bug/exception (never leak stack trace to client!) |
| **`502`** | Bad Gateway | `5xx` Server | Upstream server behind proxy/Nginx/ALB returned an **invalid/corrupt response** or crashed mid-stream |
| **`503`** | Service Unavailable | `5xx` Server | Server temporarily **overloaded or in maintenance / failing readiness check** (include `Retry-After` if known) |
| **`504`** | Gateway Timeout | `5xx` Server | Proxy/Nginx/ALB **timed out waiting** for a slow upstream backend service to respond |

#### Classic Pair Comparisons (Interview Favorites!)
- **`401` vs `403`:** `401` = **Authentication** failed (not logged in / expired JWT → prompt login). `403` = **Authorization** failed (logged in as `viewer`, tried `DELETE /admin/users` → show Access Denied).
- **`400` vs `422`:** `400` = broken syntax / unreadable request (`{bad json`). `422` = valid JSON syntax, but fails domain/field rules (`{"email": "not-an-email", "qty": -3}`). *(Note: some teams return `400` for validation too; be consistent and explain the distinction clearly!)*
- **`502` vs `503` vs `504`:**
  - `502` = proxy talked to upstream, upstream returned garbage/dropped connection (e.g., Gunicorn worker OOM-killed!).
  - `503` = service intentionally shedding load / booting / DB down in `/readyz`.
  - `504` = upstream was *still working*, just too slow (e.g., slow unindexed SQL query took >60s proxy timeout!).

#### Common Mistakes
1. Returning **`200 OK`** with `{"error": "user not found"}` in the JSON body — breaks HTTP clients, monitoring, alerting, and retry middleware!
2. Using `401` when a logged-in user lacks permission (should be `403`!).
3. Returning `500` when a client submits duplicate email (`409`) or bad field (`422`).
4. Blindly retrying `4xx` errors (or retrying `POST` without `Idempotency-Key` on `504`!).
5. Missing `Retry-After` header on `429` and `503`.

---

### B. Practical Example

```python
from fastapi import FastAPI, HTTPException, Response, status
from pydantic import BaseModel, Field

app = FastAPI()

USERS = {1: {"id": 1, "name": "Alice", "email": "alice@example.com", "role": "user", "version": 1}}

class UserReplaceIn(BaseModel):  # For PUT (full replacement)
    name: str
    email: str
    version: int

class UserPatchIn(BaseModel):    # For PATCH (partial update)
    name: str | None = None
    email: str | None = None
    version: int

# GET -> 200 OK (with ETag support for 304 Not Modified)
@app.get("/users/{user_id}")
def get_user(user_id: int, response: Response):
    user = USERS.get(user_id)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    response.headers["ETag"] = f'"{user["id"]}-v{user["version"]}"'
    return user

# PUT -> Full replacement + Optimistic lock check (409 Conflict)
@app.put("/users/{user_id}")
def replace_user(user_id: int, body: UserReplaceIn):
    existing = USERS.get(user_id)
    if not existing:
        raise HTTPException(status_code=404, detail="User not found")
    if existing["version"] != body.version:
        raise HTTPException(status_code=409, detail="Stale version; reload and retry")
    USERS[user_id] = {
        "id": user_id,
        "name": body.name,
        "email": body.email,
        "role": existing["role"],
        "version": existing["version"] + 1,
    }
    return USERS[user_id]

# PATCH -> Partial update using exclude_unset=True!
@app.patch("/users/{user_id}")
def patch_user(user_id: int, body: UserPatchIn):
    existing = USERS.get(user_id)
    if not existing:
        raise HTTPException(status_code=404, detail="User not found")
    if existing["version"] != body.version:
        raise HTTPException(status_code=409, detail="Stale version; reload and retry")
    updates = body.model_dump(exclude_unset=True, exclude={"version"})
    existing.update(updates)
    existing["version"] += 1
    return existing

# DELETE -> 204 No Content
@app.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(user_id: int):
    if user_id not in USERS:
        raise HTTPException(status_code=404, detail="User not found")
    del USERS[user_id]
    return Response(status_code=status.HTTP_204_NO_CONTENT)
```

**Line-by-Line Explanation:**
- `ETag`: Version tag allowing clients to re-check with `If-None-Match` and receive `304 Not Modified`.
- `PUT` (`UserReplaceIn`): Requires all editable fields (`name`, `email`).
- `PATCH` (`exclude_unset=True`): Only applies fields the client **actually sent** in JSON — so omitting `email` never overwrites it with `None`.
- `409 Conflict`: Returned cleanly when `version` doesn't match (stale write).
- `204 No Content`: `DELETE` succeeds with an empty response body.
- Sending `{"name": 123}` triggers FastAPI's Pydantic validation and returns **`422 Unprocessable Entity`** automatically; sending broken JSON `{bad` returns **`400` / malformed JSON error**.

**Expected Output:**
```text
GET   /users/1                                      -> 200 OK (ETag: "1-v1")
PATCH /users/1 {"name": "Alice B.", "version": 1}   -> 200 OK (email preserved, version -> 2)
PATCH /users/1 {"name": "Stale",    "version": 1}   -> 409 Conflict
GET   /users/999                                    -> 404 Not Found
DELETE /users/1                                     -> 204 No Content (empty body)
```

---

### C. Interview Questions and Answers

**Basic — Q1: What is the difference between `401 Unauthorized` and `403 Forbidden`?**
> "Despite the confusing name 'Unauthorized,' **`401` means unauthenticated**—the server doesn't know who you are because credentials/token are missing, invalid, or expired. **`403 Forbidden` means authenticated but not authorized**—the server knows who you are, but your account lacks permission for that action. For example, a logged-in regular user hitting `/admin/billing` gets `403`, whereas someone without a Bearer token gets `401`."

**Intermediate — Q2: Explain `PUT` vs `PATCH` and which one is idempotent.**
> "`PUT` replaces the entire resource at a target URL, so omitted optional fields reset to defaults—and repeating the same `PUT` always yields the exact same state, making it **idempotent**. `PATCH` applies a partial update to only the fields provided. A `PATCH` that sets an absolute value like `{\"status\": \"active\"}` happens to be idempotent, while a relative operation like `{\"increment_views\": 1}` is **not** idempotent."

**Intermediate — Q3: What is the difference between `502 Bad Gateway`, `503 Service Unavailable`, and `504 Gateway Timeout`?**
> "`502` means a proxy or load balancer couldn't get a valid HTTP response from the backend—often because the Python worker crashed or got OOM-killed mid-request. `503` means the service is alive enough to answer (or the load balancer knows it has no healthy pods) and is temporarily unavailable due to maintenance or overload. `504` means the backend accepted the request and kept working, but exceeded the proxy's timeout—classic symptom of a slow DB query or stalled downstream call."

**Advanced / Scenario — Q4: When would you return `404 Not Found` instead of `403 Forbidden` for an unauthorized resource?**
> "When returning `403` would leak sensitive information (object enumeration). For example, if User A tries `GET /invoices/999` where invoice 999 belongs to User B, returning `403` confirms that invoice 999 exists. Returning `404 Not Found` hides whether it exists at all — which is standard security practice for multi-tenant private resources."

---

### D. Cross-Questions and Answers

- **If the interviewer asks further: "What causes CORS errors and which HTTP method runs during a preflight?"**
  > "Browsers enforce the Same-Origin Policy when frontend JS calls a different scheme/domain/port. For non-simple requests (e.g., `PUT`/`DELETE`, `Content-Type: application/json`, or `Authorization` headers), the browser sends an automatic **`OPTIONS`** preflight request first. If the server doesn't reply with the right `Access-Control-Allow-Origin`, `Allow-Methods`, and `Allow-Headers` headers, the browser blocks the real request. Note: `curl` and server-to-server calls ignore CORS."

- **If the interviewer asks further: "Is `DELETE` really idempotent if the first call returns `204` and the second call returns `404`?"**
  > "Yes! HTTP defines idempotency by **resulting server state**, not identical status codes. After 1 delete or 5 deletes, the resource does not exist on the server—the state is identical."

- **If the interviewer asks further: "Why use `307`/`308` instead of `302`/`301`?"**
  > "Historically, browsers could downgrade a `POST` request to a `GET` when following `301` or `302`. `307 Temporary Redirect` and `308 Permanent Redirect` strictly preserve the original HTTP method and body."

---

### E. Practical and Scenario-Based Questions

1. **Scenario — Debugging a sudden spike of `502 Bad Gateway` behind Nginx/ALB:**
   Check container exit codes (`OOMKilled` / exit `137`), Gunicorn/Uvicorn worker crash logs, and keep-alive timeout mismatch (make app server `keep_alive` **longer** than ALB/Nginx idle timeout, e.g., ALB 60s → Uvicorn 65s, to stop race-condition dropped sockets!).
2. **Scenario — Alerting on status codes properly:**
   Alert loudly on `5xx` rate (e.g., >1% over 5 min) — that's your fault. Track `4xx` separately (spikes in `401` after deploy = auth bug; spikes in `429` = scraper or client retry loop!).
3. **Scenario — `429` + Exponential Backoff + Jitter:**
   API clients hitting `429`/`503` must honor `Retry-After` if present, otherwise retry with exponential backoff (`1s, 2s, 4s`) **plus random jitter** so 10,000 clients don't retry in sync!
4. **Scenario — Returning `201` with `Location` vs `200`:**
   After creating `/orders/42`, return `201 Created` + header `Location: /api/v1/orders/42` + JSON representation so clients avoid an extra follow-up `GET`.
5. **Scenario — Distinguishing `400` vs `422` consistently in FastAPI:**
   FastAPI returns `422` automatically for Pydantic validation errors. Add a clean custom exception handler so all errors share one predictable JSON envelope: `{"error": {"code": "...", "message": "...", "request_id": "..."}}`.

---

### Short Recap

- **Safe & Idempotent:** `GET`, `HEAD`, `OPTIONS`. **Idempotent (not safe):** `PUT`, `DELETE`. **Non-idempotent:** `POST` (and relative `PATCH`).
- **`PUT`** = full replace; **`PATCH`** = partial update (`exclude_unset=True`).
- Key pairs: **`401`** (who are you?) vs **`403`** (not allowed); **`400`** (bad syntax) vs **`422`** (failed validation); **`409`** (state conflict); **`429`** (rate limit + `Retry-After`).
- `5xx` pairs: **`502`** (bad/crashed upstream), **`503`** (unavailable/overloaded), **`504`** (upstream timeout).

---

## 5.11 Docker, Git, and Deployment Basics

### A. Concept and Definition

**Proper Definition:**
- **Docker** is a containerization platform that packages an application together with its runtime, system libraries, and dependencies into a portable, immutable **image**, executed as an isolated **container** sharing the host OS kernel (via Linux namespaces and cgroups — much lighter than a virtual machine).
- **Git** is a distributed version-control system that tracks file changes as an immutable directed acyclic graph (DAG) of content-addressed **commits**, enabling parallel branching, code review, safe rollbacks, and full history auditing.
- **Deployment / Production Operations** is the discipline of shipping, configuring, observing, scaling, and safely rolling back backend services in live environments (12-factor config, secrets, structured logs, metrics, health probes, graceful shutdown, zero-downtime rollouts).

**Easy Explanation:**
Docker solves "it works on my machine" by shipping the whole kitchen along with the recipe. Git is a time machine and collaboration ledger for your code. Deployment basics are everything that stops your app from breaking silently once real users depend on it at 3 AM.

#### 1. Docker Core Concepts
- **Image vs Container:** An **image** is a read-only blueprint/template (like a Python `class`). A **container** is a running instance of that image with a thin writable top layer (like an object instance).
- **Layers & Build Caching:** Each `Dockerfile` instruction (`FROM`, `RUN`, `COPY`) creates a cached read-only layer. If a layer changes, **every layer after it rebuilds**! Always copy dependency manifests (`pyproject.toml` / `requirements.txt`) and install dependencies **before** copying `src/`, so editing one `.py` file reuses the cached dependency layer!
- **Multi-stage Builds:** Use a heavy `builder` stage (with compilers like `gcc` to build wheels/virtualenvs) and copy **only** the compiled `.venv` + app code into a tiny `python:3.12-slim` runtime stage. Cuts image size dramatically (e.g., 1.1 GB → 180 MB) and reduces attack surface!
- **`.dockerignore`:** Excludes `.git`, `__pycache__`, `.venv`, `.env`, `tests/`, and `node_modules` from build context — speeds builds and **prevents leaking secrets (`.env`) into image layers!**
- **Non-root User:** Never run containers as `root` in prod; create a dedicated unprivileged user (`USER appuser`) so a container escape or RCE has minimal blast radius.
- **Volumes:**
  - **Named volumes** (e.g., `pg_data:/var/lib/postgresql/data`): Managed by Docker; ideal for **persistent production/local DB data** surviving container deletion.
  - **Bind mounts** (e.g., `./src:/app/src`): Maps a host directory directly into the container; ideal for **local hot-reload development**.
- **Networks:**
  - **Bridge network (default custom network in Compose):** Gives containers isolated DNS service discovery by service name (your app connects to `postgres://db:5432` — **not** `localhost:5432`!).
  - **Host network:** Container shares the host's network stack directly (removes isolation, skips port mapping; Linux only).
- **Healthchecks:** `HEALTHCHECK` in Dockerfile / `healthcheck:` in Compose lets orchestrators wait until Postgres/Redis/app are *actually ready* (`service_healthy`), not merely "process started."

#### 2. Git Core Concepts
- **Three Areas:**
  1. **Working tree** (files on disk you edit)
  2. **Staging area / Index** (`git add` — snapshot queued for next commit)
  3. **Local repository** (`.git/` commit history via `git commit`) + **Remote** (`origin` via `git push`/`pull`).
- **Branching Strategies:**
  - **Trunk-based development** *(modern CI/CD favorite)*: Short-lived feature branches merged daily into `main` behind feature flags.
  - **GitHub Flow:** Simple `main` (always deployable) + PR branches.
  - **GitFlow:** Heavyweight (`main`, `develop`, `release/*`, `hotfix/*`) — useful only for versioned boxed software.
- **`merge` vs `rebase`:**
  - **`git merge`:** Joins branches with a **merge commit**, preserving exact historical topology. Safe on shared branches; history can look noisy.
  - **`git rebase`:** Replays your branch commits onto the tip of the target branch, producing a **clean linear history** (rewrites commit SHAs!).
  - **Golden Rule of Rebase:** **NEVER rebase commits that have already been pushed and shared with teammates** (like `main`)! Rewriting shared history forces everyone to reconcile diverged SHAs (`--force-with-lease` only on your *own* PR branch!).
- **`reset` vs `revert`:**
  - **`git reset`** moves `HEAD`/branch pointer backward (rewrites history — local only!):
    - `--soft HEAD~1`: Undo commit, keep changes **staged**.
    - `--mixed HEAD~1` *(default)*: Undo commit, keep changes in **working tree** (unstaged).
    - `--hard HEAD~1`: Undo commit AND **permanently wipe** working tree changes (recoverable briefly via `reflog` only if previously committed!).
  - **`git revert <sha>`:** Creates a **brand-new commit** that applies the inverse diff. **Safe for shared branches like `main`!**
- **Conflict Resolution Step-by-Step:**
  1. Run `git status` to list conflicted files.
  2. Open each file and resolve `<<<<<<< HEAD` (yours), `=======`, `>>>>>>> branch` (theirs) markers — remove the markers completely!
  3. Run tests to verify combined logic still passes.
  4. `git add <file>` to mark resolved.
  5. Finish with `git commit` (for merge) or `git rebase --continue` (for rebase) — or bail out safely with `git merge --abort` / `git rebase --abort`.
- **Rescuing Mistakes:**
  - **`git stash` / `git stash pop`:** Temporarily shelve uncommitted work to switch branches.
  - **`git cherry-pick <sha>`:** Copy one specific commit (e.g., hotfix) onto another branch.
  - **`git reflog`:** Local safety log of every recent `HEAD` movement (~30–90 days) — saves "lost" commits after a bad `reset --hard` or botched rebase!

#### 3. Deployment Basics & Production Readiness
- **12-Factor App Config:** Store config/credentials that vary per environment (dev/staging/prod) in **environment variables**, never hard-coded in source code. Same container image promotes unchanged from staging → prod!
- **Secrets Management:** **NEVER commit `.env` files or API keys to Git** (add `.env` to `.gitignore` and `.dockerignore`; use secret scanners like `gitleaks`). Inject secrets at runtime via **AWS Secrets Manager, GCP Secret Manager, HashiCorp Vault, or Kubernetes Secrets (encrypted/external)**.
- **Structured JSON Logging:** Log one JSON line per event (timestamp, `level`, `service`, `event`, **`request_id` / `trace_id` / `correlation_id`**, `user_id`, `duration_ms`) to `stdout`/`stderr` so log aggregators (Loki, Datadog, CloudWatch, ELK) can filter instantly. Never log passwords, tokens, or raw PII!
- **Monitoring, Metrics & Alerting:**
  - **Tools:** **Prometheus** (metrics scraping) + **Grafana** (dashboards/alerts), **Sentry** (error tracking + stack traces), **OpenTelemetry** (vendor-neutral distributed traces/metrics/logs).
  - **RED Method** (for services/APIs): **R**ate (RPS), **E**rrors (% `5xx`), **D**uration (p50/p95/p99 latency).
  - **USE Method** (for infrastructure: CPU/RAM/Disk/DB): **U**tilization, **S**aturation (queue depth), **E**rrors.
- **Health Probes:**
  - **`/healthz` (Liveness):** "Is the Python process alive and not deadlocked?" (Fast, **do NOT ping DB here**, otherwise a brief DB blip causes Kubernetes to kill-loop every healthy app pod!)
  - **`/readyz` (Readiness):** "Can this pod serve traffic right now?" (Checks Postgres `SELECT 1` + Redis `PING` with short timeouts — removes pod from load balancer without killing it!).
- **Graceful Shutdown (`SIGTERM`):** When Kubernetes/Docker stops a container, it sends `SIGTERM` and waits (e.g., 30s) before force-killing with `SIGKILL`. On `SIGTERM`: stop accepting new connections (fail `/readyz`), finish in-flight HTTP requests, flush logs/metrics, close DB/Redis pools cleanly!
- **Deployment Strategies:**
  - **Rolling Update:** Replace old pods gradually with new pods (low infra cost; brief mixed versions → requires backward-compatible DB migrations!).
  - **Blue–Green:** Run identical `Blue` (old) and `Green` (new) environments; test Green, flip load balancer traffic instantly. Instant rollback (flip back to Blue), 2× temp cost.
  - **Canary Release:** Route 1% → 5% → 25% → 100% of real traffic to the new version while watching error rates/latency; auto-rollback if metrics degrade.
- **Zero-Downtime DB Migrations (Expand–Contract Pattern):**
  Never run destructive `ALTER TABLE DROP COLUMN old_name` while old code still queries it!
  1. **Expand:** Add new nullable column.
  2. **Deploy v1.1:** Dual-write old + new; backfill old rows in batches.
  3. **Deploy v1.2:** Switch reads to new column.
  4. **Contract:** Drop old column in a later deploy.
- **Production Readiness Checklist:** Non-root container, pinned deps, secrets out of Git, timeouts & retries on all outbound HTTP/DB calls, connection pooling, `/healthz` + `/readyz`, graceful `SIGTERM`, structured logs + `request_id`, RED alerts, backups tested with actual restore drills, expand–contract migrations, rollback plan!

---

### B. Practical Example

#### 1. Production Multi-Stage `Dockerfile` + `.dockerignore` (FastAPI)

```dockerfile
# .dockerignore (separate file):
# .git
# .env
# .venv
# __pycache__
# tests/
# *.md

# ---- Stage 1: Builder (compiles deps cleanly) ----
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy ONLY dependency manifest first to maximize Docker layer caching!
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# ---- Stage 2: Minimal Runtime Image ----
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

# Create unprivileged non-root user
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# Copy only the prebuilt venv and application source
COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser src/ ./src/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1

# Exec form (JSON array) so Uvicorn receives SIGTERM directly as PID 1!
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### 2. `docker-compose.yml` (FastAPI + PostgreSQL + Redis)

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      DATABASE_URL: postgresql://app:secret@db:5432/orders_db
      REDIS_URL: redis://cache:6379/0
      LOG_LEVEL: INFO
    depends_on:
      db:
        condition: service_healthy
      cache:
        condition: service_healthy
    networks:
      - backend

  db:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: app
      POSTGRES_PASSWORD: secret
      POSTGRES_DB: orders_db
    volumes:
      - pg_data:/var/lib/postgresql/data   # Named volume persists data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U app -d orders_db"]
      interval: 5s
      timeout: 3s
      retries: 5
    networks:
      - backend

  cache:
    image: redis:7-alpine
    command: ["redis-server", "--maxmemory", "256mb", "--maxmemory-policy", "allkeys-lru"]
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 5s
      timeout: 3s
      retries: 5
    networks:
      - backend

volumes:
  pg_data:

networks:
  backend:
    driver: bridge
```

#### 3. Essential Git Commands Cheat Sheet

```bash
# Daily workflow
git status
git switch -c feat/cursor-pagination    # Create & switch branch
git add -p                               # Stage hunks interactively
git commit -m "feat: add cursor pagination to /orders"
git push -u origin feat/cursor-pagination

# Sync safely on your OWN feature branch (linear history)
git fetch origin
git rebase origin/main
git push --force-with-lease              # Safer than --force (won't overwrite teammate pushes)

# Undo safely on shared main (creates inverse commit)
git revert <bad_commit_sha>

# Undo local unpushed commit (keep changes staged)
git reset --soft HEAD~1

# Shelve uncommitted work / apply one commit / rescue lost HEAD
git stash push -m "wip: auth middleware"
git stash pop
git cherry-pick <hotfix_sha>
git reflog                               # Recover commits after accidental reset --hard
```

**Line-by-Line Explanation (`Dockerfile` & Compose):**
- Copying `requirements.txt` *before* `src/`: Code-only edits skip `pip install` entirely (build drops from ~45s to ~2s).
- `COPY --from=builder /opt/venv /opt/venv`: Leaves build caches/compilers behind in stage 1.
- `USER appuser`: Runs as non-root.
- `CMD ["uvicorn", ...]` (exec form, NOT shell form `CMD uvicorn ...`): Ensures Uvicorn is PID 1 so Docker's `SIGTERM` reaches it directly for graceful shutdown!
- `depends_on: condition: service_healthy`: Prevents FastAPI from crashing on startup while Postgres is still initializing.
- `postgresql://app:secret@db:5432/orders_db`: Uses Compose's DNS hostname `db` on the isolated `backend` bridge network.

**Expected Output (`docker compose up --build -d && docker compose ps`):**
```text
NAME              STATUS                    PORTS
app-db-1          Up 12 seconds (healthy)   5432/tcp
app-cache-1       Up 12 seconds (healthy)   6379/tcp
app-api-1         Up 6 seconds (healthy)    0.0.0.0:8000->8000/tcp
```

---

### C. Interview Questions and Answers

**Basic — Q1: What is the difference between a Docker image and a Docker container?**
> "An image is a read-only, immutable template containing the OS userland, Python runtime, packages, and app code. A container is a running instance of that image with an isolated process tree, filesystem layer, and network namespace. Think of an image like a class and a container like an object—you can start ten identical containers from one image."

**Intermediate — Q2: When do you use `git merge` vs `git rebase`?**
> "I use **`git rebase`** to update my own unshared feature branch with the latest `main` so my PR stays clean and linear without noise merge commits—and I push with `--force-with-lease`. I use **`git merge`** when integrating completed PRs into shared branches (or squash-merge) and follow the golden rule: **never rebase a shared branch like `main`**, because rewriting published commit hashes breaks every teammate's history."

**Intermediate — Q3: What is the difference between `git reset` and `git revert`, and what do `--soft`, `--mixed`, `--hard` do?**
> "`git reset` moves the branch pointer backward and rewrites history, so it's only for local unpushed commits. `--soft` keeps your changes staged, `--mixed` (the default) keeps them unstaged in the working tree, and `--hard` discards them completely. `git revert` is safe for shared branches like `main` because it keeps history intact and adds a *new* commit that undoes the earlier commit."

**Advanced / Scenario — Q4: Why should `/healthz` (liveness) NOT check PostgreSQL, while `/readyz` (readiness) SHOULD?**
> "If PostgreSQL has a 10-second network blip and your liveness probe (`/healthz`) fails, Kubernetes assumes your Python container is deadlocked and restarts every single pod—turning a brief blip into a thundering-herd restart outage! Instead, `/healthz` only checks that the app event loop/process is alive. `/readyz` checks Postgres and Redis; if they fail, the load balancer temporarily stops routing new requests to that pod without killing it, and resumes automatically once DB recovers."

---

### D. Cross-Questions and Answers

- **If the interviewer asks further: "Why does `CMD uvicorn ...` (shell form) break graceful shutdown?"**
  > "Shell form spawns `/bin/sh -c "uvicorn ..."` as PID 1. When Docker sends `SIGTERM` to PID 1, `/bin/sh` doesn't reliably forward it to Uvicorn, so the container hangs for 10–30 seconds and gets brutally `SIGKILL`ed—dropping in-flight requests! Always use JSON exec form: `CMD ["uvicorn", ...]`."

- **If the interviewer asks further: "How do you recover a commit you accidentally erased with `git reset --hard HEAD~2`?"**
  > "I run `git reflog` to find the previous commit hash before the reset, then restore it with `git reset --hard <old_sha>` or branch off it with `git switch -c recovery <old_sha>`."

- **If the interviewer asks further: "You accidentally committed an API key in `.env` and pushed it. Is deleting it in the next commit enough?"**
  > "No! It stays forever in Git history and anyone who cloned or fetched can read it. **Step 1 (immediately):** revoke and rotate the secret! **Step 2:** scrub it from history with `git filter-repo` (or BFG) and force-push. **Step 3:** add `.env` to `.gitignore`/`.dockerignore` and enable secret scanning in CI/pre-commit."

---

### E. Practical and Scenario-Based Questions

1. **Scenario — Docker build takes 6 minutes on every 1-line code edit:**
   Someone put `COPY . .` *before* `RUN pip install -r requirements.txt`! Move `COPY requirements.txt .` + `RUN pip install` above `COPY src/ ./src/`.
2. **Scenario — Deploying a breaking DB column rename with zero downtime:**
   Use **expand–contract**: add new column → dual-write + backfill → switch reads → remove old column in a follow-up deploy.
3. **Scenario — Debugging a failed request reported by one user:**
   Pass an `X-Request-ID` header (or generate a UUID at the API gateway) into structured JSON logs and downstream service headers; query Loki/Datadog/CloudWatch by that exact `request_id` to trace every step in seconds.
4. **Scenario — Blue–Green vs Canary choice:**
   Use **Canary** (1% → 10% → 100%) on high-traffic consumer apps to limit blast radius of subtle bugs. Use **Blue–Green** when you want an instant all-at-once cutover and instant rollback for low-risk schema-compatible releases.
5. **Scenario — Container OOMKilled (Exit Code `137`):**
   Means container hit its cgroup memory limit (often loading a huge CSV/JSON/dataframe into RAM or too many Gunicorn workers × per-worker RAM). Stream/paginate large payloads, tune worker count (`(2*CPU)+1` formula doesn't fit memory-heavy Python ML workers!), and alert at 80% memory usage.

---

### Short Recap

- **Docker:** Image (template) vs container (instance); order `COPY requirements.txt` before `COPY src/`; use multi-stage builds, `.dockerignore`, non-root `USER`, exec-form `CMD`, named volumes for DBs, and `healthcheck`.
- **Git:** `rebase` = clean linear local branch (never on shared branches!); `merge` = preserves topology; `revert` = safe undo on `main`; `reset` (`--soft`/`--mixed`/`--hard`) = local undo; `reflog` = rescue net.
- **Deployment:** 12-factor env config + secret manager (never commit `.env`), structured JSON logs with `request_id`, RED/USE metrics (Prometheus/Grafana/Sentry/OTel), `/healthz` vs `/readyz`, `SIGTERM` graceful shutdown, expand–contract migrations, blue–green/canary rollouts.

---

## 5.12 Unit Testing and Integration Testing

### A. Concept and Definition

**Proper Definition:**
- A **Unit Test** verifies the smallest isolated piece of code (a single function, method, or class) in milliseconds with zero real I/O (no network, disk, or live database), replacing external collaborators with doubles/mocks when needed.
- An **Integration Test** verifies that multiple real components work together properly across real boundaries — for example, a FastAPI route calling a real PostgreSQL database, Redis cache, or message queue (often spun up cleanly in Docker/Testcontainers).
- An **End-to-End (E2E) Test** exercises the complete deployed system from a user's perspective (e.g., browser or HTTP client → API → DB → workers → emails).
- **AAA (Arrange–Act–Assert)** is the standard 3-step structure of a readable test: set up inputs/state (**Arrange**), call the behavior under test (**Act**), and verify the output/side effects (**Assert**).

**Easy Explanation:**
Unit tests are like testing a car's brake pedal on a workbench (fast, catches logic bugs immediately). Integration tests are like mounting the brakes onto the real wheel and pressing the pedal (catches wiring bugs, SQL syntax errors, and DB constraint bugs that mocks hide!). E2E tests are taking the finished car onto a test track (high confidence, slower, more brittle).

#### The Testing Pyramid & Comparison Table

```text
          /\
         /  \        E2E Tests (Few — slow, expensive, real user flows)
        /----\
       /      \      Integration Tests (Some — real DB/Redis/API contracts)
      /--------\
     /          \    Unit Tests (Many — ultra-fast, isolated business logic)
    /------------\
```

| Dimension | Unit Tests | Integration Tests | End-to-End (E2E) Tests |
| --- | --- | --- | --- |
| Scope | Single function / class | 2+ real components (API + Postgres + Redis) | Whole system / UI → backend → DB |
| Dependencies | Pure inputs / mocks for external I/O | **Real DB/Redis** (Testcontainers / Compose); mock *3rd-party* APIs (Stripe/SMTP) | Real staging stack |
| Speed | Milliseconds (<5 ms each) | Tens/hundreds of ms each | Seconds to minutes each |
| Determinism / Flakiness | Very stable | Mostly stable (must isolate DB state!) | More flaky (timing/network/UI) |
| Bugs it catches | Off-by-one, pricing math, edge cases, parsing | Bad SQL, missing FK/index, wrong serialization, migration errors, race conditions | Auth redirects, broken deploy config, full checkout flow |
| Share of test suite | ~60–75% | ~20–30% | ~5–10% |

*(Pragmatic modern backend tip: some teams use a **"Testing Trophy"** for CRUD-heavy APIs — leaning slightly heavier on fast real-Postgres integration tests because mocking out SQLAlchemy/SQL hides the exact bugs most backends actually suffer from!)*

#### Core `pytest` Building Blocks
- **Fixtures (`@pytest.fixture`):** Reusable setup/teardown code with explicit scopes (`function` default, `class`, `module`, `session`). Use `yield` to run cleanup after the test finishes even if the test fails!
- **`@pytest.mark.parametrize`:** Runs the same test function across a table of inputs and expected outputs without copy-pasting test code.
- **Mocking (`unittest.mock.patch` / `MagicMock` / `monkeypatch` / FastAPI `app.dependency_overrides`):**
  - **What TO mock:** Slow, non-deterministic, or side-effectful **external systems you don't own** (Stripe payment API, Twilio SMS, SendGrid email, OpenAI API, system clock `datetime.now()`).
  - **What NOT to mock:** Your own business logic, Pydantic models, SQL queries/ORM internals (mocking SQLAlchemy means your test passes even when your SQL has a typo!), or value objects.
- **Database Test Isolation Strategies:**
  1. **Transaction rollback per test *(fastest)*:** Start a DB transaction in fixture, yield a session inside a `SAVEPOINT`, and **`ROLLBACK`** in teardown — database returns spotless in <1 ms!
  2. **Truncate tables between tests:** Useful when testing code that spawns multiple real DB connections/threads (like concurrency race tests!).
  3. **Testcontainers / Ephemeral Docker Postgres:** Runs migrations against the **exact same PostgreSQL major version** as production (never substitute SQLite for Postgres tests — SQLite lacks `JSONB`, `ARRAY`, `TIMESTAMPTZ`, `FOR UPDATE SKIP LOCKED`, and proper constraints!).

#### Test Coverage: Line vs Branch Coverage (and Why 100% ≠ Bug-Free!)
- **Line coverage:** % of executable lines executed at least once during tests.
- **Branch coverage:** % of conditional decision paths (`True` **and** `False` sides of every `if`/`elif`/`and`/`or`) executed. Strictly stronger than line coverage!
  - Example: `if user.is_vip: discount = 20` — testing only a VIP user gives **100% line coverage** but only **50% branch coverage** (you never tested the non-VIP branch!).
- **Why 100% Coverage ≠ Bug-Free:**
  1. Code can execute with **weak or missing assertions** (zero guarantee output is actually right!).
  2. Coverage can't detect **missing code/requirements** (e.g., forgot to check negative prices or authorization!).
  3. **Concurrency races, scale/latency bugs, bad SQL plans, and prod config errors** don't show up in line coverage.
  - *Healthy target:* ~80%+ focused on critical domain logic, payments, auth, and edge cases — not chasing vanity 100% on boilerplate getters!

#### Common Mistakes
1. Testing SQL/PostgreSQL apps using **in-memory SQLite** (hides real Postgres bugs!).
2. Over-mocking internal helpers so tests break on every harmless refactor while missing real bugs.
3. Shared mutable database state across tests (test B passes alone, fails when run after test A!).
4. Patching the wrong import path with `unittest.mock.patch` (always patch **where the object is looked up/imported**, NOT where it was originally defined!).
5. Flaky tests using `time.sleep()` or real `datetime.now()` instead of freezing time or polling with timeout.

---

### B. Practical Example

```python
# src/orders.py
from decimal import Decimal

def calculate_total(subtotal: Decimal, discount_pct: Decimal, is_tax_exempt: bool) -> Decimal:
    """Pure business logic — ideal for fast unit tests."""
    if subtotal < 0:
        raise ValueError("subtotal cannot be negative")
    if not (0 <= discount_pct <= 100):
        raise ValueError("discount_pct must be between 0 and 100")

    discounted = subtotal * (Decimal("1") - discount_pct / Decimal("100"))
    tax = Decimal("0") if is_tax_exempt else discounted * Decimal("0.10")
    return (discounted + tax).quantize(Decimal("0.01"))


class PaymentClient:
    def charge(self, amount: Decimal, idempotency_key: str) -> str:
        raise NotImplementedError("Calls Stripe in production")


def checkout(order_id: int, total: Decimal, repo, payment_client: PaymentClient, idem_key: str) -> dict:
    charge_id = payment_client.charge(total, idem_key)
    repo.mark_paid(order_id, charge_id)
    return {"order_id": order_id, "charge_id": charge_id, "status": "paid"}
```

```python
# tests/test_orders.py
from decimal import Decimal
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from src.orders import calculate_total, checkout
from src.main import app, get_db  # FastAPI app & DB dependency

# ---- 1. UNIT TEST with @pytest.mark.parametrize + AAA ----
@pytest.mark.parametrize(
    "subtotal, discount_pct, tax_exempt, expected",
    [
        (Decimal("100.00"), Decimal("0"),   False, Decimal("110.00")),
        (Decimal("100.00"), Decimal("20"),  False, Decimal("88.00")),
        (Decimal("100.00"), Decimal("20"),  True,  Decimal("80.00")),
        (Decimal("0.00"),   Decimal("50"),  False, Decimal("0.00")),
    ],
)
def test_calculate_total_valid_cases(subtotal, discount_pct, tax_exempt, expected):
    # Arrange: inputs come from parametrize
    # Act
    result = calculate_total(subtotal, discount_pct, tax_exempt)
    # Assert
    assert result == expected


def test_calculate_total_rejects_negative_subtotal():
    with pytest.raises(ValueError, match="negative"):
        calculate_total(Decimal("-1.00"), Decimal("0"), False)


# ---- 2. UNIT TEST mocking ONLY external payment gateway ----
def test_checkout_charges_gateway_and_marks_paid():
    # Arrange
    fake_repo = MagicMock()
    fake_gateway = MagicMock()
    fake_gateway.charge.return_value = "ch_test_123"

    # Act
    result = checkout(42, Decimal("88.00"), fake_repo, fake_gateway, "idem-key-1")

    # Assert
    fake_gateway.charge.assert_called_once_with(Decimal("88.00"), "idem-key-1")
    fake_repo.mark_paid.assert_called_once_with(42, "ch_test_123")
    assert result == {"order_id": 42, "charge_id": "ch_test_123", "status": "paid"}


# ---- 3. INTEGRATION TEST: Real Postgres tx rollback + FastAPI dependency override ----
@pytest.fixture
def db_session(pg_engine):
    """Wraps each test in an outer transaction that ALWAYS rolls back."""
    connection = pg_engine.connect()
    tx = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        tx.rollback()      # Instant clean slate for next test!
        connection.close()


@pytest.fixture
def api_client(db_session):
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()  # Always clean up overrides!


def test_create_duplicate_email_returns_409(api_client):
    # Arrange
    payload = {"email": "alice@example.com", "full_name": "Alice"}
    first = api_client.post("/api/v1/customers", json=payload)
    assert first.status_code == 201

    # Act: duplicate insert hits REAL PostgreSQL UNIQUE constraint!
    second = api_client.post("/api/v1/customers", json=payload)

    # Assert
    assert second.status_code == 409
```

**Line-by-Line Explanation:**
- `@pytest.mark.parametrize`: Runs 4 independent test cases (normal, discounted, tax-exempt, zero boundary) cleanly with one function.
- `pytest.raises(ValueError, match="negative")`: Verifies both exception type and helpful error message.
- `MagicMock()` for `payment_client`: Avoids hitting real Stripe servers while asserting exact charge arguments and idempotency key.
- `join_transaction_mode="create_savepoint"` + `tx.rollback()`: Even if app code calls `session.commit()`, it only commits the inner savepoint; the outer test transaction **always rolls back**, giving spotless DB isolation at blazing speed.
- `app.dependency_overrides[get_db]`: FastAPI's clean built-in DI hook — swaps the real request DB session for the test-isolated session without monkey-patching global state, and clears it in teardown.

**Expected Output (`pytest --cov=src --cov-branch -v`):**
```text
tests/test_orders.py::test_calculate_total_valid_cases[100.00-0-False-110.00]  PASSED
tests/test_orders.py::test_calculate_total_valid_cases[100.00-20-False-88.00]  PASSED
tests/test_orders.py::test_calculate_total_valid_cases[100.00-20-True-80.00]   PASSED
tests/test_orders.py::test_calculate_total_valid_cases[0.00-50-False-0.00]     PASSED
tests/test_orders.py::test_calculate_total_rejects_negative_subtotal           PASSED
tests/test_orders.py::test_checkout_charges_gateway_and_marks_paid             PASSED
tests/test_orders.py::test_create_duplicate_email_returns_409                  PASSED

7 passed in 0.42s
```

---

### C. Interview Questions and Answers

**Basic — Q1: What is the difference between unit testing and integration testing?**
> "A unit test checks one small piece of logic—like a pricing or validation function—in complete isolation with no network or database, so it runs in milliseconds. An integration test verifies that real components work together across boundaries—for example, a FastAPI endpoint talking to a real PostgreSQL instance—catching SQL typos, missing constraints, serialization mismatches, and transaction issues that mocks would miss."

**Intermediate — Q2: What should you mock versus NOT mock?**
> "I mock slow, flaky, paid, or side-effectful external boundaries I don't own—like Stripe, email providers, external REST APIs, or the system clock. I avoid mocking my own business logic or my database query layer; for database-backed code I prefer fast integration tests against real PostgreSQL (via Testcontainers or Docker Compose) so constraints, types, and queries are truly exercised."

**Intermediate — Q3: How do you keep database integration tests fast and isolated?**
> "I run migrations once per test session against a real Postgres container. For single-connection tests, I wrap each test in an outer transaction with `SAVEPOINT` mode and roll it back in fixture teardown—leaving the database spotless in under a millisecond. For concurrency tests that open multiple DB connections, I truncate tables between tests instead."

**Advanced / Scenario — Q4: Your team hits 100% test coverage — does that mean your code is bug-free? Explain line vs branch coverage.**
> "Definitely not. **Line coverage** only counts whether a line ran at least once, while **branch coverage** checks whether both `True` and `False` outcomes of every condition ran. Even 100% branch coverage doesn't guarantee correctness if assertions are weak, if requirements/edge cases were never written, or if bugs only appear under concurrency, production scale, or real PostgreSQL behavior. I treat coverage as a diagnostic tool to find untested risky paths—not a vanity target."

---

### D. Cross-Questions and Answers

- **If the interviewer asks further: "Where do you patch with `unittest.mock.patch`?"**
  > "Always patch **where the symbol is used/imported**, not where it is defined. If `src/service.py` does `from src.email import send_email`, patching `src.email.send_email` won't affect `src/service.py`'s already-bound reference—you must patch `src.service.send_email`. Even better, use dependency injection (passing `email_client` in) so you rarely need string-based `patch` at all."

- **If the interviewer asks further: "Why not use SQLite in-memory for PostgreSQL integration tests?"**
  > "Because SQLite behaves very differently from Postgres: it lacks `JSONB`, `ARRAY`, `pgvector`, strict types, `FOR UPDATE SKIP LOCKED`, partial index behavior, and true concurrent MVCC locking. Bugs slip right through CI and explode in production."

- **If the interviewer asks further: "What is a flaky test and how do you fix it?"**
  > "A flaky test passes and fails unpredictably without code changes—usually caused by shared mutable DB state, real wall-clock timestamps, unordered SQL results (missing `ORDER BY`), `time.sleep()`, or random data. I fix them by isolating fixtures, freezing time, using explicit `ORDER BY` / deterministic seeds, and polling with timeouts instead of sleeping."

---

### E. Practical and Scenario-Based Questions

1. **Scenario — Preventing regressions on a production bug:**
   First write a failing test that reproduces the exact bug (e.g., negative refund or duplicate webhook delivery), verify it fails, apply the minimal fix, and watch it pass.
2. **Scenario — Testing external webhook HTTP calls cleanly:**
   Use `respx` (for `httpx`) or `responses` (for `requests`) to stub HTTP payloads, timeouts, `429`, and `500` responses so retry/backoff logic is verified deterministically.
3. **Scenario — Running CI tests cleanly in GitHub Actions:**
   Run unit tests first (fail fast in seconds!), then start `postgres:16` and `redis:7` service containers for integration tests, apply Alembic migrations, run `pytest --cov=src --cov-branch`, and gate merges on passing checks.
4. **Scenario — Testing idempotency & race conditions:**
   Spawn 10 concurrent threads against the real test DB (using truncate isolation, not savepoint rollback!) calling `POST /orders` with the same `Idempotency-Key` or buying the last 1 item in stock, and assert exactly 1 charge / stock == 0.
5. **Scenario — Keeping test suite readable at 2,000+ tests:**
   Follow AAA (`Arrange–Act–Assert`), use factory helpers (`make_order(status="paid")`) instead of brittle giant shared fixtures, and name tests by behavior (`test_refund_rejects_cancelled_order`).

---

### Short Recap

- **Unit** = fast, isolated logic (many); **Integration** = real Postgres/Redis contracts (some); **E2E** = full user journeys (few).
- Follow **AAA** (Arrange–Act–Assert), `@pytest.fixture` with `yield`, `@pytest.mark.parametrize`, and FastAPI `dependency_overrides`.
- Mock **external systems you don't own** (Stripe/email/clock); do **NOT** mock your own SQL/Postgres layer (never substitute SQLite for Postgres!).
- Isolate DB tests with **transaction rollback + savepoint** (or truncate for multi-connection concurrency tests).
- **Branch coverage > Line coverage**, and 100% coverage ≠ bug-free.

---

## Phase 5 Quick Reference Summary

### 1. SQL Joins & Subqueries Cheat Sheet
- `INNER` = matches only | `LEFT` = all left | `RIGHT` = all right | `FULL OUTER` = all both | `CROSS` = Cartesian | `SELF` = same table.
- **`LEFT JOIN` trap:** right-table condition in `WHERE` turns it into `INNER JOIN` (move to `ON`).
- **`NOT IN` + `NULL` trap:** returns **0 rows** if subquery contains any `NULL` → always use **`NOT EXISTS`**.
- Windows: `ROW_NUMBER` (`1,2,3,4`), `RANK` (`1,2,2,4`), `DENSE_RANK` (`1,2,2,3`).

### 2. Indexes & PostgreSQL Cheat Sheet
- **B-tree** (default, equality before range!), **Hash** (`=` only), **GIN** (`JSONB` `@>`/`?`, arrays, full-text, `pg_trgm`), **GiST** (geo/ranges/exclusion), **BRIN** (huge append-only ordered tables), **Partial** (`WHERE status='open'`), **Covering** (`INCLUDE`), **Expression** (`LOWER(email)`).
- Always build prod indexes with **`CREATE INDEX CONCURRENTLY`**; inspect with **`EXPLAIN (ANALYZE, BUFFERS)`**.
- **PostgreSQL does NOT auto-index Foreign Key columns** — index them manually!
- Always use **`TIMESTAMPTZ`**, **`NUMERIC`** (money), **`TEXT`**, **`JSONB`**, **`BIGINT` identity / `UUIDv7`**, **PgBouncer** (transaction mode).

### 3. Isolation Levels & Concurrency Anomalies Matrix

| Level | Dirty Read | Non-Repeatable Read | Phantom Read | Write Skew |
| --- | --- | --- | --- | --- |
| Read Uncommitted | Yes *(PG: No)* | Yes | Yes | Yes |
| Read Committed *(PG default)* | No | Yes | Yes | Yes |
| Repeatable Read *(PG Snapshot)* | No | No | Yes *(PG: **No**)* | Yes *(PG throws `40001` on same-row update)* |
| Serializable *(PG SSI)* | No | No | No | No *(app **must retry `40001`**)* |

- **Locking:** Pessimistic (`SELECT ... FOR UPDATE`, `SKIP LOCKED`) for high contention/queues | Optimistic (`version` column) for low contention/UI edits | Atomic SQL (`WHERE stock >= $1`) first!

### 4. Redis Cheat Sheet
- **6 Structures:** Strings (`SET/GET/INCR`), Hashes (`HSET/HGETALL`), Lists (`LPUSH/RPOP`), Sets (`SADD/SINTER`), Sorted Sets (`ZADD/ZREVRANGE`), Streams (`XADD/XREADGROUP/XACK`).
- **Patterns:** Cache-Aside (default, delete on write!), Read-Through, Write-Through, Write-Behind (loss risk), Write-Around.
- **3 Failures:** Stampede (singleflight lock + jitter) | Penetration (null cache + Bloom filter) | Avalanche (jitter + HA + circuit breaker).
- Never run `KEYS *` (use `SCAN`); release locks via atomic Lua script.

### 5. HTTP Methods & Key Status Codes Cheat Sheet

| Method | Safe | Idempotent | Key Codes | Meaning |
| --- | :---: | :---: | --- | --- |
| `GET`, `HEAD`, `OPTIONS` | Yes | Yes | `200` / `201` / `202` / `204` | OK / Created (`Location`) / Async accepted / Empty body |
| `PUT` | No | Yes | `301` / `302` / `304` | Perm redirect / Temp redirect / Not Modified (`ETag`) |
| `DELETE` | No | Yes | `400` vs `422` | Malformed syntax vs Valid JSON failed schema/rules |
| `POST` | No | **No** *(use `Idempotency-Key`)* | `401` vs `403` | Unauthenticated vs Authenticated but forbidden |
| `PATCH` | No | Depends | `404` / `405` / `409` / `415` / `429` | Missing / Wrong verb / Conflict / Bad Content-Type / Rate limited (`Retry-After`) |
| — | — | — | `500` / `502` / `503` / `504` | Server bug / Bad upstream / Unavailable / Gateway timeout |

### 6. Essential Docker, Git & Testing Commands

```bash
# Docker
docker compose up --build -d
docker compose ps
docker compose logs -f api
docker exec -it <db_container> psql -U app -d orders_db

# Git
git switch -c feat/my-change
git rebase origin/main          # Own branch only! NEVER shared main
git push --force-with-lease     # Safe force push after own rebase
git revert <sha>                # Safe undo on shared main
git reset --soft HEAD~1         # Local undo, keep staged
git reflog                      # Rescue lost HEAD

# Pytest
pytest --cov=src --cov-branch -v
pytest -k "duplicate" -x        # Stop on first failure
```

---

## Phase 5 Mixed Interview Test (10 Questions + Model Answers)

Try answering all 10 out loud before reading the model answers!

**Q1 (SQL):** Why does `SELECT id FROM customers WHERE id NOT IN (SELECT customer_id FROM orders)` suddenly return zero rows when one guest order has `customer_id = NULL`?
> **Model Answer:** SQL uses three-valued logic (`TRUE`, `FALSE`, `UNKNOWN`). `x NOT IN (1, NULL)` evaluates to `x != 1 AND x != NULL`, which becomes `UNKNOWN`, so `WHERE` filters out every row. Replace it with `NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.id)`.

**Q2 (Indexing):** A query runs `WHERE tenant_id = 5 AND created_at >= '2026-01-01' AND status = 'open'`. What column order should your composite B-tree index use, and why?
> **Model Answer:** `(tenant_id, status, created_at)`. Follow the **equality-before-range** rule: PostgreSQL narrows directly to one tenant and one status slice, then performs a contiguous range scan on `created_at`. Putting `created_at` first forces scanning all tenants and statuses inside the date range.

**Q3 (PostgreSQL Keys):** Why can deleting 1,000 rows from `users` unexpectedly lock up a PostgreSQL production database?
> **Model Answer:** PostgreSQL does **not** automatically index foreign key columns. On every deleted `users` row, Postgres checks every referencing child table (like `events` or `orders`) for orphans/cascades — doing a full sequential scan per deleted row without an FK index, hammering I/O and holding locks.

**Q4 (Transactions):** What is the difference between a Phantom Read and Write Skew, and how does PostgreSQL handle both?
> **Model Answer:** A **phantom read** happens when re-running a range query sees newly inserted/deleted rows; PostgreSQL's `REPEATABLE READ` (Snapshot Isolation) actually prevents phantom reads. **Write skew** happens when two concurrent transactions read overlapping rows and update *different* rows to violate a shared invariant (e.g., 0 doctors on call). Only **`SERIALIZABLE`** (SSI in PostgreSQL, retrying SQLSTATE `40001`) or explicit locking prevents write skew.

**Q5 (ACID & Architecture):** Why shouldn't you call the Stripe API inside an open PostgreSQL transaction, and what pattern solves the dual-write problem?
> **Model Answer:** Holding a DB transaction open during slow network I/O ties up connections and locks, and Postgres cannot roll back a Stripe charge if `COMMIT` fails afterward. Save the order + idempotency key (or event row) in Postgres first, commit, and process Stripe/messaging outside via the **Transactional Outbox Pattern** with idempotent retries.

**Q6 (Redis):** A hot product key expires at peak traffic and 4,000 concurrent requests hammer PostgreSQL. What is this called and give two fixes?
> **Model Answer:** **Cache Stampede (thundering herd)**. Fixes: (1) distributed singleflight lock (`SET key token NX PX`) so only one request queries Postgres and refills Redis while others wait/serve stale, (2) **jittered TTLs** (`base + random`) so keys don't expire together, and (3) probabilistic early expiration / background refresh.

**Q7 (REST & Idempotency):** How do you make `POST /api/v1/payments` safe to retry when a mobile client times out?
> **Model Answer:** Require a client-generated **`Idempotency-Key`** UUID header, enforce a `UNIQUE (user_id, idempotency_key)` record in Postgres, insert `in_progress` via `ON CONFLICT DO NOTHING` before charging (returning `409` to concurrent duplicates), save the response body, and return the cached original response on retries (rejecting mismatched payload hashes with `422`).

**Q8 (HTTP Status Codes):** Give the exact status code for each: (a) expired JWT, (b) logged-in user deleting someone else's org, (c) malformed JSON `{bad`, (d) valid JSON with `age: -5`, (e) rate limit exceeded, (f) backend DB query timed out past Nginx.
> **Model Answer:** (a) **`401 Unauthorized`**, (b) **`403 Forbidden`** (or `404` to hide resource existence), (c) **`400 Bad Request`**, (d) **`422 Unprocessable Entity`**, (e) **`429 Too Many Requests`** + `Retry-After`, (f) **`504 Gateway Timeout`**.

**Q9 (Docker & Deployment):** Why should `/healthz` NOT query PostgreSQL, and why should you use exec-form `CMD ["uvicorn", ...]` in a Dockerfile?
> **Model Answer:** Querying Postgres inside `/healthz` (liveness) causes Kubernetes to kill-loop healthy app pods during a brief DB blip (put DB checks in `/readyz` readiness instead). Exec-form `CMD` makes Uvicorn PID 1 directly so Docker's `SIGTERM` triggers graceful shutdown rather than being swallowed by `/bin/sh` until `SIGKILL`.

**Q10 (Git & Testing):** (a) You pushed a buggy commit to `main` — `reset` or `revert`? (b) Why shouldn't you run PostgreSQL integration tests against SQLite, and how do you isolate Postgres tests cleanly?
> **Model Answer:** (a) **`git revert <sha>`** — adds a new inverse commit without rewriting shared history (`reset` breaks teammates' branches). (b) SQLite lacks Postgres-specific types/locking/constraints (`JSONB`, `ARRAY`, `TIMESTAMPTZ`, `SKIP LOCKED`, partial indexes). Run real Postgres in Docker/Testcontainers and isolate tests via outer transaction + `SAVEPOINT` rollback (or truncate for multi-connection concurrency tests).
