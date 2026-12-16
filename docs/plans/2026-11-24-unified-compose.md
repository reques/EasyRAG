# Unified Compose Deployment Implementation Plan

**Goal:** Start EasyRAG, the Python sandbox, and Langfuse using one Compose file and a single command.

**Architecture:** Merge the existing Langfuse services into the root Compose file with distinct environment-variable names, private networks, and the existing named data volumes. Retain a one-time non-destructive configuration migration for existing credentials, and use explicit `-f docker-compose.yml` to prevent an unrelated local override from being automatically merged.

**Tech Stack:** Docker Compose, Python, Langfuse, FastAPI.

1. Merge services and networks while preserving existing volume names and backend telemetry settings.
2. Migrate existing credentials without displaying or rotating them; document initialization for new installs.
3. Check Compose configuration, data-volume mapping, credentials, sandbox startup and automated tests.
4. Start the unified stack and verify application, sandbox and Langfuse where dependencies permit.
