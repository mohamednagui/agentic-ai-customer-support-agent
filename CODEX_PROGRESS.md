# Agentic AI Customer Support Agent — Development Progress

## Current phase

Phase 5 — Advanced Memory & RAG (complete, Steps 1–8)

## Completed upgrades

- Fixed tracking guardrails so requests without an order ID first look up the authenticated customer's orders.
- ReAct records explicit `success: false` tool results and raised tool exceptions as failures with consistent observation fields.
- ReAct returns a consistent result shape across completion, callback errors, invalid decisions/tools, tool failures, repeated calls, and iteration limits.
- Added `tool_result.py` with the shared `{success, data, message, error}` contract; adapted both tool executors and the Streamlit order-selection consumer.
- Deferred Gemini and Groq client construction until a provider is used, so orchestration imports and tests do not require credentials.
- ReAct stops after successful order tracking/status retrieval and blocks repeating the same successful tool for the same order context.
- Centralized plan-step matching and tool-result recording in `execution_service.py`; unsuccessful results and exceptions mark steps failed.
- Synced ReAct observations into plan state, paused sensitive steps for confirmation, and marked leftover pending steps skipped after a successful terminal response. Customer follow-up steps remain pending.
- Added a deterministic customer-request lifecycle test covering plan creation, safe initial plan execution, confirmation gating, SQLite persistence, confirmation, and final plan completion.
- Added `test_memory_service.py` with 10 isolated tests for customer isolation, history behavior, nested state persistence, deletion, repeated initialization, and legacy migration preservation.
- Added `test_rag_service.py` with deterministic fake encoder/index coverage; no real embedding model is loaded.
- Fixed oversized paragraph splitting so each emitted chunk respects `MAX_CHUNK_SIZE`, with heading context retained for normal configured limits and source text preserved exactly.
- Gated RAG retrieval using the existing classification category and policy-question check; order status, tracking, and customer-order lookup requests skip retrieval, while refund/cancellation policy and relevant FAQ questions retain it.
- Added a deterministic Recall@K/MRR evaluator with seven queries mapped to the actual FAQ sections; fake-embedding tests measured Recall@5 = 1.00 and MRR = 1.00 for the section-mapped fixture.
- Fixed FAQ heading parsing so standalone `====` divider lines no longer merge numbered section headings into oversized mixed chunks; the actual FAQ now produces one chunk per numbered section.
- Routed qualifying FAQ/policy questions through the knowledge response path even when retrieval is empty or fails, producing the existing explicit insufficient-FAQ abstention instead of falling through to general planning/response behavior.
- Added bounded conversation context from the active persisted conversation: up to 8 prior user/assistant messages and 2,400 formatted characters, excluding the current turn, non-chat roles, tool metadata, and detected credential values.
- Passed the bounded context to classification, planning, decision/ReAct, and final response inputs while preserving structured order-memory resolution and the existing confirmation flow.
- The Streamlit adapter now reads only the latest 9 history rows through the customer-and-conversation-scoped SQLite query, then removes the current persisted user turn before agent processing.
- Split explicit schema/legacy migration initialization from ordinary CRUD with a thread-safe, per-database-path initialization guard; explicit initialization remains available for startup and migration checks.
- Added defensive JSON shape validation for persisted memory, pending actions, and message details; malformed or wrongly shaped state now falls back safely, and invalid pending actions are rejected before confirmation or execution.
- Made assistant-message plus conversation-state persistence atomic. SQLite connections now reliably close after commit or rollback, including exceptional paths; rollback testing exposed that the prior connection context did not close handles.
- Validated restored execution-state structure before reuse and normalized malformed Streamlit customer memory to safe defaults while preserving valid confirmation state and ownership checks.
- Added deterministic end-to-end offline integration coverage spanning persisted multi-turn order status/tracking, bounded history, fake-embedding FAQ retrieval, no-context abstention, retrieval failure, cancellation confirmation/resumption, and customer/conversation isolation.
- Completed the final cross-component review. The integration scenarios confirmed the existing memory updates, RAG gate, ReAct tool flow, and confirmation persistence are consistent; no additional production fix was justified.
- Restored the bounded-context settings and `conversation_history` interface in `main.py` after the saved version no longer matched `app.py`; also restored request-gated RAG and persisted pending-action validation required by the existing offline regression tests.

## Current task

Phase 5 Steps 1 through 8 are complete. Memory CRUD avoids repeated schema/migration work during normal operations, persisted JSON is validated before reuse, and assistant output plus state updates commit atomically. The SQLite connection helper closes connections after commit or rollback. Deterministic integration tests cover persistence, bounded context, order ID follow-ups, RAG grounding, and confirmation resumption. No schema changed and no additional production inconsistency was reproduced during the final review. Normal tool calls still run through ReAct; `execution_service.py` retains its separate plan-execution responsibilities.

## Files changed during these upgrades

- `guardrails.py` — tracking selection requires an order ID.
- `react_service.py` — consistent result/observation contracts, callback and tool error handling, and repeated-call stopping.
- `tool_result.py` — shared tool result normalization.
- `main.py` — lazy provider clients, normalized tool responses, order result unwrapping, ReAct-to-plan state synchronization, category/policy-gated RAG retrieval, and bounded conversational context formatting/injection.
- `execution_service.py` — centralized plan-state transitions, normalized plan tool responses, sequential/resumed execution, and validation for restored plan state.
- `app.py` — one-time database initialization, restored-memory normalization, atomic assistant response/state persistence, and bounded active-conversation history loading.
- `memory_service.py` — one-time lazy initialization for normal CRUD, defensive JSON decoding, atomic assistant/state persistence, and guaranteed connection cleanup.
- `test_memory_service.py` — isolated SQLite coverage for persistence, initialization/concurrency, malformed state, isolation, migration, and transaction rollback.
- `test_order_tracking.py` — deterministic coverage for tool and plan behavior, bounded context, confirmation lifecycle, and persisted-state validation.
- `test_phase5_integration.py` — deterministic cross-component tests using temporary SQLite, fake embeddings/index behavior, and mocked provider/tool boundaries.
- `rag_service.py` — splits oversized paragraphs into bounded chunks and recognizes section headings surrounded by divider lines.
- `rag_evaluation.py` — reusable offline Recall@K and MRR evaluator plus the seven-query FAQ evaluation dataset.
- `test_rag_service.py` — deterministic RAG coverage for loading, chunking, ranking, threshold/top-K, evaluation metrics, grounding/no-answer behavior, caching/reload, retrieval fallback, FAQ/policy routing, and preserved order-tool behavior.
- `CODEX_PROGRESS.md` — project progress and remaining work.

## Tests executed and results

- `python -B -m unittest -v test_memory_service` — 17 tests passed.
- `python -B -m unittest -v test_order_tracking` — 49 tests passed.
- Memory and order tracking suites — 66 tests passed combined by count (17 memory + 49 order tracking).
- `python -B -m unittest -v test_rag_service` — 30 tests passed, including retrieval evaluation, grounding, and request relevance coverage.
- `python -B -m unittest -v test_rag_service test_memory_service test_order_tracking` — 96 tests passed.
- `python -B -m unittest -v test_phase5_integration` — 6 end-to-end offline integration tests passed.
- `python -B -m unittest -v test_memory_service test_rag_service test_order_tracking test_phase5_integration` — 102 tests passed.
- Follow-up compatibility verification after restoring the `main.py`/`app.py` interface — 102 offline tests passed; direct import of `CONVERSATION_CONTEXT_MAX_MESSAGES` succeeded.
- Deterministic actual-FAQ fixture: 7 queries; Recall@5 = 1.00; MRR = 1.00. Fake embeddings encode expected section identity, so these scores verify evaluation plumbing and section indexing, not production semantic-model quality.
- Final RAG evaluation rerun: 7 queries; Recall@5 = 1.00; MRR = 1.00. This uses the existing deterministic fake embedding model and fake index; it does not establish real semantic retrieval quality.
- AST syntax check passed for modified `rag_service.py` and `test_rag_service.py`.
- AST syntax check also passed for `test_memory_service.py` and `test_order_tracking.py`.
- `python -B test_reliability.py` — both local retry/error checks passed after bounded conversation context changes; no provider calls were made.
- AST syntax check passed for `main.py`, `execution_service.py`, `test_order_tracking.py`, `react_service.py`, `tool_result.py`, `app.py`, `guardrails.py`, and `memory_service.py`.
- AST syntax check passed for `main.py`, `app.py`, `memory_service.py`, `execution_service.py`, `test_order_tracking.py`, `test_memory_service.py`, and `test_rag_service.py` after Step 7 changes.
- Final AST syntax check passed for 13 files: the core memory, RAG, execution, guardrail, app, and main modules plus all relevant offline test files.
- `python -B test_reliability.py` — both local reliability checks passed.
- Final `git diff --check` passed; Git reported only existing LF-to-CRLF working-copy notices.
- `git diff --check` passed after Step 7 changes; Git reported only existing LF-to-CRLF working-copy notices.
- `git diff --check` passed after retrieval gating changes.
- `git diff --check` passed for the tracked edited files checked.
- The lifecycle test uses deterministic plan/decision/tool fakes and a temporary SQLite database; no Gemini/Groq requests or real order actions are made.
- `pytest` is not installed; tests use Python's built-in `unittest` runner without new dependencies.

## Known bugs and risks

- Tracking orchestration tests stub data functions; data-service ownership and lookup behavior are tested separately.
- The full Streamlit UI event loop is not driven end to end; persistence is verified through the same `memory_service` save/load APIs used by the UI.
- The memory suite uses a temporary SQLite file in every test; production database path and schema remain unchanged.
- RAG tests replace the encoder and index with deterministic fakes; no model downloads or external APIs were used.
- If `MAX_CHUNK_SIZE` is smaller than the section heading plus its separator, the fallback preserves the complete section text in bounded chunks but cannot repeat the full heading in each chunk. The configured production limit is much larger than current FAQ headings.
- The existing policy-question helper remains a lightweight phrase/topic heuristic after category classification; FAQ topics outside its current supported terms may still skip retrieval.
- Retrieval metrics are not yet measured with the production SentenceTransformer model; deterministic fake embeddings validate metric behavior and section-to-chunk plumbing only.
- For non-empty retrieved context, grounding still relies on the FAQ response prompt's instruction to abstain when context does not answer the question; deterministic code cannot guarantee an LLM will always obey it.
- Conversation context uses a fixed recent-message window and content-only redaction rules; it does not rank older turns semantically, and credential redaction is best effort.
- The initialization fast path is process-local. Separate worker processes each perform one guarded initialization; SQLite `BEGIN IMMEDIATE` serializes schema and migration work across processes.
- Strict persisted execution-state validation rejects unknown shapes/statuses; if the state schema evolves, its validator and fixtures must be updated together.
- Plan creation still depends on Gemini outside tests. ReAct remains the actual normal-path tool executor; the plan executor is not unified with it.
- The Streamlit event loop itself is not launched in automated integration tests. Tests exercise `main.process_customer_message` and the same scoped SQLite read/write APIs and state-update rules used by the UI, with all provider and tool boundaries mocked.
- The final evaluation has no deterministic offline measure of production semantic retrieval quality; real SentenceTransformer retrieval quality remains unmeasured.
- The worktree had local modifications and untracked files before this work. They were preserved; review ownership before any commit.

## Remaining roadmap tasks

- Phase 6 and later: continue with security, observability, production readiness, and a separate production-model retrieval evaluation when an approved offline evaluation environment is available.

## Next recommended task

Phase 5 is complete. The next roadmap phase is Phase 6 — Security and Guardrails. Production embedding retrieval quality remains unmeasured; do not infer it from the fake-embedding scores or tune retrieval thresholds from this fixture.
