# Docker sandbox startup Implementation Plan

**Goal:** Start the Python execution sandbox with the regular Docker Compose stack without manually provisioning a runner token.

**Architecture:** A one-shot service builds the Python worker image and initializes a persistent randomly generated token in a dedicated Docker volume. Backend and runner read the token through read-only mounts, preserving an explicitly configured token as the higher-priority option. The runner remains on its internal control network; existing MCP sandbox profiles remain opt-in.

**Tech Stack:** Docker Compose, Python, FastAPI.

1. Implement persistent, exclusive token initialization and token-file fallback for backend and runner; preserve existing explicit-token configurations.
2. Wire the initializer and runner into normal Compose startup, with Python image readiness and Langfuse overlay compatibility.
3. Document defaults, opt-outs, recovery and scoped MCP behavior.
4. Test token persistence, missing-token failure, explicit-token precedence, Compose configuration, and real execution when Docker is available.
