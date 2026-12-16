# Graph Extraction and Recovery Implementation Plan

**Goal:** Make graph extraction robust, report partial failures separately from vector indexing, restore committed graph cache after restart, and backfill the affected knowledge base without re-uploading documents.

**Architecture:** Validate each LLM response and isolate malformed chunks; transactionally persist graph data before refreshing a knowledge-base-scoped cache from PostgreSQL. Track graph status independently on each file and expose it to the UI. A bounded, resumable repair uses persisted text/chunks and existing extraction policy, never clears vector indices.

**Tech Stack:** FastAPI, PostgreSQL, Milvus, Vue, pytest.

1. Add tests for malformed response shapes, valid-result preservation, rollback/cache consistency, tenant isolation, and status transitions.
2. Normalize graph extraction results and propagate partial failures; ensure cache loads committed data at startup and after build/ingestion.
3. Add graph status migration and user-visible status; ensure old records remain unknown until explicitly repaired.
4. Deploy safely, test a real document, and backfill the affected knowledge base in bounded batches with real progress and verification.
