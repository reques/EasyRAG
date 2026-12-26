"""Exercise the memory endpoint without a database or real user data."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from backend.server.routers import memory_router as memory


def test_manual_fact_validation():
    for text in ("  ", "a" * 501):
        with pytest.raises(ValidationError):
            memory.UserFactCreate(fact=text, source_conversation_id=uuid4())


@pytest.mark.parametrize("owned", [True, False])
def test_manual_fact_requires_owned_conversation(monkeypatch, owned):
    source = uuid4()
    user = SimpleNamespace(id=uuid4())
    payload = memory.UserFactCreate(fact="  使用简体中文  ", source_conversation_id=source)
    session = AsyncMock()
    session.scalar.return_value = source if owned else None

    @asynccontextmanager
    async def get_session():
        yield session

    add_fact = AsyncMock()
    monkeypatch.setattr(memory, "get_session", get_session)
    monkeypatch.setattr(memory, "add_user_fact", add_fact)
    if owned:
        asyncio.run(memory.create_fact(payload, user))
        add_fact.assert_awaited_once_with(session, user.id, "使用简体中文", source_conversation_id=source)
        session.commit.assert_awaited_once()
    else:
        with pytest.raises(HTTPException) as error:
            asyncio.run(memory.create_fact(payload, user))
        assert error.value.status_code == 404
        add_fact.assert_not_awaited()
        session.commit.assert_not_awaited()
    query = session.scalar.await_args.args[0].compile()
    assert {source, user.id} == set(query.params.values())
