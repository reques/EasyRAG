import io
import zipfile

import httpx
import pytest
from fastapi import FastAPI, Depends
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.rag.parsers.ocr_services import official, paddle
from backend.server.routers import settings_router
from backend.server.utils.auth_middleware import get_current_user
from backend.services import auth_service, ocr_settings
from backend.storage.postgres import manager
from backend.storage.postgres.models_settings import ApiKey, Setting
from backend.storage.postgres.models_user import User, Department


@pytest.mark.asyncio
async def test_permissions_and_encrypted_overrides(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(manager, "_async_session_factory", factory)
    monkeypatch.setattr(ocr_settings.get_settings(), "MINERU_API_KEY", "env-demo-token")
    async with engine.begin() as conn:
        for model in (Department, User, Setting, ApiKey):
            await conn.run_sync(model.__table__.create)
    async with factory() as session:
        alice = User(username="alice", hashed_password="test", role="admin")
        bob = User(username="bob", hashed_password="test")
        session.add_all([alice, bob])
        await session.commit()

    def bearer(user):
        return {"Authorization": "Bearer " + auth_service.create_access_token(user.id, user.username)}

    app = FastAPI()
    app.include_router(settings_router.router)

    @app.get("/resource")
    def resource(user=Depends(get_current_user)):
        return user.username

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as c:
        c.headers.update(bearer(bob))
        for endpoint in ["ocr", "environment", "organization"]:
            assert (await c.get("/settings/" + endpoint)).status_code == 403
        assert (await c.patch("/settings/ocr", json={"OCR_ENGINE": "official"})).status_code == 403
        assert (await c.put("/settings/me", json={"display_name":"B", "role":"admin"})).json()["admin"] is False
        key = (await c.post("/settings/keys", json={"name":"testing"})).json()["key"]
        keys = await c.get("/settings/keys")
        assert key not in keys.text
        path = "/settings/keys/" + keys.json()[0]["id"]
        token = {"Authorization":"Bearer " + key}
        assert (await c.get("/resource", headers=token)).json() == "bob"
        assert (await c.get("/settings/me", headers=token)).status_code == 403
        await c.delete(path, headers=bearer(alice))
        assert (await c.get("/resource", headers=token)).status_code == 200
        await c.delete(path)
        assert (await c.get("/resource", headers=token)).status_code == 401
        c.headers.update(bearer(alice))
        assert (await c.patch("/settings/ocr", json={"MINERU_API_URI":"file:///invalid"})).status_code == 400
        result = await c.patch("/settings/ocr", json={"MINERU_API_KEY":"test-token", "OCR_ENGINE":"official"})
        assert result.status_code == 200
        assert "test-token" not in result.text and "env-demo-token" not in result.text
        assert (await ocr_settings.resolve())["MINERU_API_KEY"] == "test-token"
        async with factory() as session:
            assert (await session.get(Setting, "MINERU_API_KEY")).value != "test-token"
        await c.patch("/settings/ocr", json={"MINERU_API_KEY":""})
        assert (await ocr_settings.resolve())["MINERU_API_KEY"] == "env-demo-token"
        assert (await c.get("/settings/engine")).json()["engine"] == "official"
        assert "env-demo-token" not in (await c.get("/settings/environment")).text
        team = (await c.post("/settings/departments",json={"name":"Test"})).json()["id"]
        data = {"active":False, "role":"user", "department_id":team}
        assert (await c.put("/settings/users/" + str(alice.id),json=data)).status_code == 403
        assert (await c.put("/settings/users/" + str(bob.id),json=data)).json()["department_id"] == team
        assert (await c.get("/resource",headers=bearer(bob))).status_code == 401
    await engine.dispose()


@pytest.mark.asyncio
async def test_remote_ocr_contracts_and_token_boundaries():
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("full.md", "OCR test")

    def handle(req):
        if req.url.host == "mineru.net":
            assert req.headers["authorization"] == "Bearer test"
            if req.method == "POST":
                return httpx.Response(200,json={"data":{"batch_id":"b","file_urls":["https://storage.test/file"]}})
            assert req.url.path == "/api/v4/extract-results/batch/b"
            return httpx.Response(200,json={"data":{"extract_result":[{"state":"done","full_zip_url":"https://storage.test/result"}]}})
        assert "authorization" not in req.headers
        if req.url.path == "/layout-parsing":
            return httpx.Response(200,json={"result":{"layoutParsingResults":[{"markdown":{"text":"PP test"}}]}})
        if req.method == "PUT":
            assert req.content == b"raw"
            return httpx.Response(200)
        return httpx.Response(200,content=archive.getvalue())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        assert await official(client,b"raw","paper.pdf","test") == "OCR test"
        assert await paddle(client,b"raw","image.png","http://paddlex") == "PP test"
