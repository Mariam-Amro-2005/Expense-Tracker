# Tareeq Field Services — AI Expense Tracker Implementation Plan

## 1. Requirements Analysis (from `Requirements.md`)

### 1.1 Business Context & Users
- **Company**: Tareeq Field Services (field technicians travelling across Egypt to repair equipment).
- **Primary Users**:
  1. **Field Technicians**: Send unstructured expense updates on the go via text, receipt photos, or both.
  2. **Finance Team (Hala Mansour)**: Needs clean, verified expense records at month-end without manual spreadsheet entry, missing receipts, or guessed amounts.

### 1.2 Functional Requirements & Edge Cases
| Requirement | Details & Edge Cases to Handle |
|---|---|
| **Multimodal Chat Input** | Technicians can send text only, receipt image(s) only (no text), or text + image(s) combined. |
| **Multilingual & Informal Text** | Must understand Egyptian Arabic (`"دفعت 120 بنزين"`), Modern Standard Arabic, English, and Franco-Arabic, with EGP as default Egyptian currency unless another currency is stated. |
| **Multi-Expense Messages** | A single message may contain multiple expenses (e.g., fuel + parking + lunch). Each must be extracted and stored as its own normalized expense record. |
| **Structured Output** | Model responses must conform to strict, validated schemas (Pydantic) for categories, amounts, currencies, descriptions, and confidence/review metadata. |
| **Strict Anti-Guessing Rule (HITL)** | *"If the app isn’t sure about an amount, it should ask and never guess."* Ambiguous, illegible, missing, or conflicting amounts must **never** be auto-approved; they must be flagged for human review and clarified with the technician. |
| **Zero Silent Failures** | *"If something goes wrong, tell the technician clearly."* Transient API failures must be retried safely; persistent failures must be logged in the database and surfaced clearly in the chat UI without crashing. |
| **Data Viewing & Dashboard** | Finance needs a dedicated page/tab to view all saved expenses, review flagged items, inspect original receipts, and track failures. |
| **Submission & Explainability** | Delivered in **Streamlit**, modular Python codebase, `.env.example` (API key excluded), and a clear `README.md`. Every part of the agent flow must be cleanly explainable. |

---

## 2. Design Decisions & Debate Points

Below is an evaluation of every open design choice from your notes, including recommendations and trade-offs.

### 2.1 UI Framework: Streamlit vs. React + Vite / Shadcn
- **Conflict Identified**: Your notes mention both *"Final app must be served via Streamlit - a must"* and *"UI layer can be done using any technology (example React + Vite, Shadcn, etc.)"*.
- **Recommendation**: **Use Streamlit exclusively for the UI**, because `Requirements.md` explicitly states: *"Build the app that Hala is asking for, using Streamlit."*
- **How to Keep Future Flexibility**: Keep all business logic, agents, schemas, and database access completely decoupled from Streamlit (`src/agents/`, `src/db/`, `src/services/`). That way, Streamlit acts as a thin presentation layer (`app.py` + `src/ui/`), and you could swap in FastAPI + React later without rewriting core logic.

### 2.2 LangChain / LangGraph vs. Direct `google-genai` SDK
- **Direct Answer**: **Skip LangChain**, and **skip LangGraph unless you specifically want to practice/demo graph state machines.** Use the official **`google-genai` SDK + Pydantic + `tenacity`** directly.
- **Why Skip LangChain**:
  - `google-genai` natively supports structured JSON outputs bound directly to Pydantic models, multimodal parts (text + image bytes in one call), and system instructions.
  - Adding LangChain introduces wrapper overhead, version churn, extra dependencies, and obfuscates native API error codes—making retry/failure handling and code explainability harder during evaluation.
- **What About LangGraph?**:
  - *Pros*: Explicit state transitions, built-in retry/checkpoint concepts, nice visual diagram if you want to showcase a formal agent graph.
  - *Cons*: For a 3-step pipeline (Triage -> Extract -> Judge) with DB-backed Human-in-the-Loop, LangGraph adds boilerplate (`TypedDict` state reducers, conditional edge wiring) that can be written more transparently in ~100 lines of clean Python.
  - **Verdict**: Plain Python orchestrator + `google-genai` + Pydantic is leaner, easier to debug, and easier to explain line-by-line. (If you *do* want LangGraph strictly for learning/portfolio value, keep the node functions identical and wrap them in a small `StateGraph`.)

### 2.3 Single Multimodal Agent vs. Multi-Agent Architecture
Let's compare the three candidate topologies:

| Architecture | Pros | Cons | Verdict |
|---|---|---|---|
| **Option A: Single Multimodal Agent** | Lowest latency (1 LLM call), lowest token cost, fewest failure points. | Harder to audit/verify outputs independently; prompt does routing + extraction + validation all at once. | Too minimal if you want specialized agent roles. |
| **Option B: 3-Agent Pipeline (Orchestrator + Unified Multimodal Executor + LLM-as-a-Judge)** | Clean separation of concerns; **preserves cross-modal context** when a user sends text + receipt photo together; Judge acts as a dedicated safety check against guessed amounts. | 2–3 LLM calls per expense message (slightly higher latency, mitigated by using fast Flash models for Orchestrator/Judge). | **Recommended.** Best balance of agent specialization, accuracy, and reliability. |
| **Option C: 4-Agent Pipeline (Orchestrator + Text Executor + Image Executor + Judge)** | Strictly separates text and image specialists. | **Breaks on mixed inputs** (e.g., `"parking + this receipt"` or `"split this bill in half"` + photo); requires an extra merge step and risks duplicate or disconnected extractions. | Not recommended unless text and image are never combined. |

**Recommended Multi-Agent Design (Option B)**:
1. **Orchestrator Agent** (Intent & Context Router): Classifies the incoming turn (`new_expense`, `clarification_reply`, `non_expense_query`), resolves/detects the technician identity, checks if the user is replying to an open `review_item`, and routes to the right path (skipping extraction/judge for simple greetings or non-expense questions).
2. **Multimodal Extractor Agent (Executor)**: Receives raw text + attached image(s) + active employee context together. Extracts `0..N` candidate expense items using strict Pydantic structured output, recording exact evidence and flagging any uncertainty rather than guessing.
3. **LLM-as-a-Judge Agent (Auditor)**: Independently inspects the raw input (text + image) alongside the Extractor's output to verify:
   - Was any amount guessed or extrapolated from unclear/blurry input?
   - Were any items in a multi-expense message missed?
   - Does the category/currency/description accurately reflect the source?
   - Deterministic Python guardrails then enforce hard rules (e.g., `amount is None` or `amount <= 0` or `confidence < threshold` always triggers Human-in-the-Loop, regardless of Judge score).

### 2.4 Database Choice: SQLite & 4 vs. 5 Tables
- **SQLite Verdict**: **Strong Yes.** Portable single file, zero infrastructure, native Python `sqlite3` support, enforces foreign keys (`PRAGMA foreign_keys = ON`), and easy to share/inspect.
- **4 Tables vs. 5 Tables (Important Debate Point)**:
  - Your proposal: `employees`, `expenses`, `review_items`, `failures`.
  - **Gap to consider**: Suppose a technician sends a photo + message, and the Gemini API times out after retries. If you only have `failures`, where is the preserved receipt image path and raw text linked so finance can still recover it? And what if one message contains 3 expenses—2 clear and 1 ambiguous?
  - **Recommendation**: Add a lightweight **`submissions`** (or `chat_messages`) table as the immutable audit log of every incoming user turn (storing `employee_id`, `raw_text`, `image_path`, `created_at`), **or** store `raw_text` + `image_path` directly on `review_items` and `failures`. Adding `submissions` is cleaner for **3NF** because `expenses`, `review_items`, and `failures` all reference `submission_id` instead of duplicating `raw_text` and `image_path` across tables!
- **Handling Missing Employee Names**:
  - Technicians rarely write their name inside `"دفعت 120 بنزين"`.
  - **Solution**: Provide a **Technician selector / quick-create box in the Streamlit sidebar** (setting the active `employee_id` for the chat session) *and* allow the Orchestrator to detect/switch employee if explicitly stated in chat (e.g., `"أنا أحمد، دفعت..."`). If neither is set, prompt the user or assign to a selectable `"Unassigned"` placeholder until clarified.

### 2.5 Error Handling & Retry Strategy
- **Strong Yes — required by `Requirements.md`**.
- Classify errors cleanly into three buckets:
  1. **Transient Errors** (HTTP `429` rate limit, `503` unavailable, timeouts, connection resets): Retry automatically (e.g., up to 3 attempts with exponential backoff + jitter via `tenacity`).
  2. **Recoverable Schema / Parsing Errors** (malformed JSON or Pydantic validation failure): Bounded single retry with validation error feedback, then fail safely if still invalid.
  3. **Permanent / Fatal Errors** (invalid API key, quota exhausted, unreadable/corrupt image file, DB write error): Do **not** retry blindly; log full context to `failures` table and show a clear, non-technical error message to the technician in chat so they know their receipt was **not** lost silently.

---

## 3. End-to-End Multi-Agent Flow

```mermaid
flowchart TD
    U["Technician Input (Text / Receipt Image / Both)"] --> S["Persist Raw Submission + Save Receipt File Locally"]
    S --> O["Agent 1: Orchestrator (Triage & Context)"]

    O -->|"Non-expense / Help"| R1["Friendly Reply (No DB Expense)"]
    O -->|"Reply to Open Review Item"| HITL_RES["Resolve Pending Review Item -> Move/Confirm Expense"]
    O -->|"New Expense Submission"| E["Agent 2: Multimodal Extractor"]

    E -->|"API / Validation Failure after Retries"| FAIL["Log to 'failures' Table + Show Clear Error in Chat"]
    E -->|"Extracted 0..N Candidate Items"| J["Agent 3: LLM-as-a-Judge + Deterministic Guardrails"]

    J -->|"Approved (High Confidence, Clear Amount)"| DB_EXP["Save to 'expenses' Table (Confirmed)"]
    J -->|"Uncertain / Missing Amount / Conflict"| DB_REV["Save to 'review_items' Table + Ask Technician in Chat"]

    DB_EXP --> REPLY["Structured Summary Reply in Chat"]
    DB_REV --> REPLY
    HITL_RES --> REPLY
```

---

## 4. Structured Output Contracts (Pydantic Schemas)

All LLM outputs will use strict Pydantic schemas passed via `google-genai` structured output configuration (no free-form parsing).

1. **`OrchestratorDecision`**
   - `intent`: `"new_expense"` | `"clarification_reply"` | `"non_expense_chat"`
   - `detected_employee_name`: optional string (if user explicitly introduces themselves)
   - `target_review_item_id`: optional integer (if user is answering an open review question)
   - `assistant_message`: optional string (used directly when `intent == "non_expense_chat"`)
   - `reasoning`: short internal note for auditability

2. **`ExtractedExpenseItem`**
   - `amount`: optional positive float (**must remain `null` if unclear, cropped, blurry, or missing — never guessed**)
   - `currency`: string (default `"EGP"`, `"UNKNOWN"` if ambiguous foreign currency)
   - `category`: `"fuel"` | `"parking"` | `"spare_parts"` | `"meals"` | `"other"`
   - `description`: concise normalized description (English or bilingual)
   - `expense_date`: optional ISO date string (`YYYY-MM-DD`) if explicitly stated on receipt/message
   - `date_is_inferred`: boolean
   - `needs_review`: boolean
   - `ambiguity_reason`: optional string (e.g., `"Receipt total is blurred"`, `"No amount mentioned for parking"`)
   - `clarifying_question`: optional string addressed to the technician
   - `source_evidence`: exact snippet from text or visual region note from receipt
   - `confidence`: float (`0.0` to `1.0`)

3. **`ExtractionResult`**
   - `items`: list of `ExtractedExpenseItem`
   - `unparsed_notes`: optional string

4. **`JudgeAssessment`** (per extracted item or whole submission)
   - `verdict`: `"approve"` | `"flag_for_review"` | `"re_extract"`
   - `missed_items_detected`: boolean
   - `guessed_amount_risk`: boolean
   - `adjusted_confidence`: float (`0.0` to `1.0`)
   - `review_reason`: optional string
   - `clarifying_question`: optional string
   - `feedback_for_extractor`: optional string (used if `re_extract` is triggered once)

### Deterministic Guardrails (Post-Judge Python Rules)
Even if the Judge returns `"approve"`, deterministic Python validation forces `flag_for_review` whenever:
- `amount is None` or `amount <= 0`
- `currency == "UNKNOWN"`
- `confidence < CONFIDENCE_THRESHOLD` (e.g., `0.80`)
- `guessed_amount_risk is True`
- `employee_id` is unassigned and cannot be resolved

---

## 5. Human-in-the-Loop (HITL) Design

When an expense item is flagged, it is saved in `review_items` with `status = "pending"`, and **not** counted in approved `expenses` payouts yet.

### Two Seamless Resolution Paths
1. **In-Chat Clarification (Fastest for Technicians)**:
   - The bot replies clearly, listing what was saved automatically vs. what needs confirmation (e.g., *"Saved: 120 EGP Fuel. Need confirmation: Your parking receipt total is blurry — was it 30 EGP or 50 EGP?"*).
   - When the technician replies in the next message (e.g., `"It was 30 EGP"`), the Orchestrator matches it to the open `review_items` record for that session, validates the resolved amount, promotes/creates the confirmed row in `expenses`, and marks the `review_item` as `resolved`.
2. **Dashboard Review Queue (For Hala / Finance Team)**:
   - In the Review Queue tab, finance staff see the original message, receipt image preview, AI's proposed values, and the exact ambiguity reason.
   - Staff can edit `amount`, `currency`, `category`, or `description`, then click **Approve & Save to Expenses** or **Dismiss / Reject**.

---

## 6. Database Schema (SQLite, 2NF / 3NF Compliant)

```mermaid
erDiagram
    EMPLOYEES ||--o{ SUBMISSIONS : sends
    EMPLOYEES ||--o{ EXPENSES : incurs
    EMPLOYEES ||--o{ REVIEW_ITEMS : triggers
    SUBMISSIONS ||--o{ EXPENSES : produces
    SUBMISSIONS ||--o{ REVIEW_ITEMS : flags
    SUBMISSIONS ||--o{ FAILURES : logs
    REVIEW_ITEMS |o--o| EXPENSES : resolves_into

    EMPLOYEES {
        int id PK
        text name
        text role
        text created_at
    }
    SUBMISSIONS {
        int id PK
        int employee_id FK
        text raw_text
        text receipt_path
        text receipt_hash
        text created_at
    }
    EXPENSES {
        int id PK
        int employee_id FK
        int submission_id FK
        real amount
        text currency
        text category
        text description
        text expense_date
        text receipt_path
        real confidence
        text created_at
        text updated_at
    }
    REVIEW_ITEMS {
        int id PK
        int employee_id FK
        int submission_id FK
        int resolved_expense_id FK
        real proposed_amount
        text proposed_currency
        text proposed_category
        text proposed_description
        text reason
        text clarifying_question
        text status
        text resolution_note
        text created_at
        text resolved_at
    }
    FAILURES {
        int id PK
        int submission_id FK
        int employee_id FK
        text stage
        text error_type
        text error_message
        int retry_count
        int resolved
        text created_at
    }
```

### Normalization Check (2NF & 3NF)
- **1NF**: Atomic column values; multiple expenses in one message create separate rows in `expenses` (no repeating columns).
- **2NF**: Single-column surrogate primary keys (`id`) on every table; all non-key attributes depend on the full primary key.
- **3NF**: Employee details live only in `employees` (referenced via `employee_id`); raw message & receipt metadata live in `submissions` (referenced via `submission_id`); no transitive dependencies across tables.
- **Note on strict 4-table preference**: If you strictly want *exactly* 4 tables (`employees`, `expenses`, `review_items`, `failures`) without `submissions`, we can omit `submissions` and store `raw_text` + `receipt_path` on `review_items` and `failures` (plus `receipt_path` on `expenses`). Including `submissions` is recommended because it preserves every receipt even before AI processing begins and keeps multi-expense messages linked cleanly to one source message.

---

## 7. Streamlit UI Architecture

1. **Sidebar (Global Context)**:
   - **Active Technician** dropdown + quick `"Add New Technician"` input (ensures every chat message has an `employee_id` without forcing the technician to retype their name every time).
   - Quick counters: *Expenses Today*, *Pending Reviews*, *Logged Failures*.
   - Environment/API configuration status indicator (warns cleanly if `GEMINI_API_KEY` is missing).

2. **Tab / Page 1 — Technician Chat**:
   - Standard conversational layout (`st.chat_message` + `st.chat_input(..., accept_file="multiple")` or paired image uploader + text box).
   - Displays uploaded receipt thumbnail inside the user chat bubble.
   - Assistant response uses clean structured feedback:
     - **Confirmed Expenses** (green card/table: Category, Amount, Currency, Description).
     - **Needs Clarification** (amber warning box with the exact question).
     - **Failure Notice** (red error banner explaining what failed, that the submission was logged safely, and offering a **Retry** button).

3. **Tab / Page 2 — Expenses Dashboard & Database Viewer**:
   - **KPI Metrics**: Total Approved Spend (EGP), Total Receipts/Entries, Pending Review Count, Failure Count.
   - **Visualizations**: Spend by Category (bar/donut), Spend by Technician, Daily Expense Trend.
   - **Filterable Expenses Table**: Filter by Employee, Category, Date Range, Search Description; click/select row to preview the attached receipt image; **Export CSV** button for Hala's month-end workflow.
   - **Database Explorer Sub-view**: Read-only inspection of `employees`, `submissions`, `expenses`, `review_items`, and `failures` tables.

4. **Tab / Page 3 — Human Review Queue & Failure Log**:
   - **Pending Reviews**: Shows original message text, receipt image side-by-side with AI-proposed fields, ambiguity reason, and editable form to **Confirm & Save** or **Reject**.
   - **Failure Log**: Lists all captured failures (`stage`, `error_type`, `error_message`, `retry_count`, timestamp) with ability to inspect raw submission and mark resolved or re-run.

---

## 8. Modular Project Structure & Configuration

### Proposed Directory Layout
- `app.py` — Streamlit entry point & navigation wiring
- `src/`
  - `config.py` — Settings loader (`dotenv`, model names, retry limits, paths, thresholds)
  - `schemas/`
    - `agent_schemas.py` — Pydantic models (`OrchestratorDecision`, `ExtractedExpenseItem`, `ExtractionResult`, `JudgeAssessment`)
    - `db_schemas.py` — Typed domain DTOs for DB reads/writes
  - `db/`
    - `connection.py` — SQLite connection manager (`PRAGMA foreign_keys = ON`) & schema initialization
    - `repositories.py` — Clean CRUD functions per entity (`EmployeeRepo`, `SubmissionRepo`, `ExpenseRepo`, `ReviewRepo`, `FailureRepo`)
  - `agents/`
    - `llm_client.py` — Thin wrapper over `google-genai` with retry/backoff, structured output enforcement, and multimodal part building
    - `orchestrator.py` — Triage & context routing agent
    - `extractor.py` — Multimodal expense extraction agent
    - `judge.py` — LLM-as-a-Judge verification agent + deterministic guardrails
  - `services/`
    - `expense_pipeline.py` — Coordinates persistence -> agents -> DB saves -> failure logging
    - `storage_service.py` — Saves uploaded receipt images safely to `data/receipts/` with hash & size/type validation
  - `ui/`
    - `sidebar.py` — Technician selector & status indicators
    - `chat_page.py` — Chat interface & HITL inline interaction
    - `dashboard_page.py` — Analytics, database tables, CSV export
    - `review_page.py` — HITL review queue & failure audit log
- `tests/` — Unit & mocked integration tests
- `data/` — Runtime SQLite `.db` file and `receipts/` folder (gitignored or seeded cleanly)
- `.env.example` — Documented template without secrets
- `requirements.txt` — Pinned dependencies (`streamlit`, `google-genai`, `pydantic`, `python-dotenv`, `tenacity`, `pillow`, `pandas`, `pytest`)
- `README.md` — Setup, architecture explanation, and run instructions

### `.env.example` Variables
- `GEMINI_API_KEY=` (required, left blank in `.env.example`)
- `GEMINI_ORCHESTRATOR_MODEL=gemini-2.5-flash`
- `GEMINI_EXTRACTOR_MODEL=gemini-2.5-flash`
- `GEMINI_JUDGE_MODEL=gemini-2.5-flash`
- `SQLITE_DB_PATH=data/expenses.db`
- `RECEIPT_UPLOAD_DIR=data/receipts`
- `MAX_LLM_RETRIES=3`
- `CONFIDENCE_THRESHOLD=0.80`

---

## 9. Verification & Testing Plan

1. **Unit Tests (No API Key Needed)**:
   - Pydantic schema validation (rejects negative amounts, validates categories, enforces nullable amount on uncertainty).
   - SQLite schema & 2NF/3NF foreign-key integrity tests (`expenses`, `review_items`, `failures`, `employees`, `submissions`).
   - Retry & failure handling with mocked `google-genai` exceptions (`429`, `503`, malformed JSON -> logs to `failures` and returns structured error state without crashing).
   - Deterministic guardrail tests (verifies Judge `"approve"` is overridden if `amount is None` or `confidence < 0.80`).
2. **Functional Test Scenarios (From `Requirements.md`)**:
   - **Arabic single expense**: `"دفعت 120 بنزين"` -> `120.0 EGP`, `fuel`, confirmed.
   - **Receipt image only (no text)**: Clear receipt photo -> extracts amount, category, description, saves image path.
   - **Multi-expense message**: `"دفعت 150 بنزين و 20 ركنة و 65 غدا"` -> creates **3** separate rows in `expenses`.
   - **Mixed text + image**: Text notes `"parking 25"` + attached fuel receipt -> extracts both accurately.
   - **Ambiguous/blurry amount**: `"تقريبا دفعت حاجة للركنة"` or cropped receipt -> creates `review_items` entry, asks user in chat, does **not** guess or insert into `expenses`.
   - **HITL resolution**: User replies `"35 جنيه"` in chat -> resolves `review_item` and creates confirmed `expense`.
   - **Simulated API failure**: Invalid key or forced timeout -> logs to `failures` table and shows clear error message in chat without losing the uploaded receipt.

---

## 10. Implementation Roadmap (Once Plan Is Approved)

1. **Phase 1 — Foundation**: Project structure, `.env.example`, `.gitignore`, `config.py`, `requirements.txt`.
2. **Phase 2 — Database & Storage**: SQLite schema, connection/migration helper, CRUD repositories, receipt file storage service, DB unit tests.
3. **Phase 3 — Schemas & `google-genai` Client**: Pydantic contracts, multimodal `llm_client.py` with `tenacity` retries and error classification.
4. **Phase 4 — Multi-Agent Pipeline**: Orchestrator, Multimodal Extractor, LLM-as-a-Judge + deterministic guardrails, `expense_pipeline.py`, mocked pipeline tests.
5. **Phase 5 — Streamlit UI**: Sidebar technician switcher, Chat page, Dashboard & DB Viewer (with CSV export), Review Queue & Failure Log.
6. **Phase 6 — End-to-End Verification & Documentation**: Manual testing across Arabic/image/multi-expense/failure scenarios, polish `README.md` with clear flow explanation.

---

## 11. Open Decisions to Confirm Before Coding

1. **UI**: Confirm we are sticking strictly to **Streamlit** (per `Requirements.md`) rather than React + Vite.
2. **Frameworks**: Confirm **direct `google-genai` + Pydantic + `tenacity`** (without LangChain/LangGraph).
3. **Agent Topology**: Confirm **Option B (Orchestrator + Unified Multimodal Extractor + LLM-as-a-Judge)** over splitting Text and Image into two separate executors.
4. **Database Tables**: Confirm **5 tables** (adding `submissions` alongside `employees`, `expenses`, `review_items`, `failures`) vs. strictly **4 tables**.
5. **Employee Identification**: Confirm using a **sidebar Technician selector + chat auto-detection** so short messages like `"دفعت 120 بنزين"` always link to an employee.
