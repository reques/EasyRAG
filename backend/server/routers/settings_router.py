"""Personal settings and administrator-only system configuration."""
import asyncio
import hashlib
import secrets
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select, delete
from sqlalchemy.exc import IntegrityError

from app.core.config import get_settings
from backend.server.utils.auth_middleware import get_current_user, get_admin_user
from backend.services import auth_service, ocr_settings
from backend.storage.postgres.manager import get_session
from backend.storage.postgres.models_settings import ApiKey
from backend.storage.postgres.models_user import User, Department


def interactive(user=Depends(get_current_user)):
    if getattr(user, "via_api_key", False):
        raise HTTPException(403, "设置中心需要登录会话")
    return user


router = APIRouter(prefix="/settings", tags=["settings"], dependencies=[Depends(interactive)])


class Profile(BaseModel):
    display_name: str = Field(max_length=128)
    email: str = Field(default="", max_length=256)
    current_password: str = ""
    password: str = ""


class KeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)


def profile(user):
    return dict(id=user.id, username=user.username, display_name=user.display_name, email=user.email,
                role=user.role, department_id=user.department_id, active=user.is_active,
                admin=user.is_superuser or user.role == "admin", protected=user.is_superuser)


@router.get("/me")
async def me(user=Depends(interactive)):
    return profile(user)


@router.put("/me")
async def edit_profile(body: Profile, actor=Depends(interactive)):
    async with get_session() as session:
        user = await session.get(User, actor.id)
        user.display_name = body.display_name.strip() or user.username
        user.email = body.email.strip() or None
        if user.email and ("@" not in user.email or " " in user.email):
            raise HTTPException(400, "邮箱格式不正确")
        if body.password:
            if len(body.password) < 8 or len(body.password.encode()) > 72 or len(body.current_password.encode()) > 72:
                raise HTTPException(400, "密码应至少 8 个字符，最多 72 字节")
            if not await asyncio.to_thread(auth_service.verify_password, body.current_password, user.hashed_password):
                raise HTTPException(400, "当前密码错误")
            user.hashed_password = await asyncio.to_thread(auth_service.hash_password, body.password)
        await commit(session)
        return profile(user)


async def commit(session):
    try:
        await session.commit()
    except IntegrityError:
        raise HTTPException(409, "名称或邮箱已被使用，请检查后再试") from None


@router.get("/keys")
async def keys(user=Depends(interactive)):
    async with get_session() as session:
        rows = await session.scalars(select(ApiKey).where(ApiKey.owner_id == user.id).order_by(ApiKey.created_at.desc()))
        return [dict(id=r.id, name=r.name, prefix=r.prefix, created_at=r.created_at) for r in rows]


@router.post("/keys")
async def create_key(body: KeyRequest, user=Depends(interactive)):
    if not body.name.strip():
        raise HTTPException(400, "请填写密钥名称")
    raw = "er_" + secrets.token_urlsafe(36)
    async with get_session() as session:
        session.add(ApiKey(owner_id=user.id, name=body.name.strip(), prefix=raw[:11],
                           digest=hashlib.sha256(raw.encode()).hexdigest()))
        await session.commit()
    return {"key": raw}


@router.delete("/keys/{key_id}")
async def revoke(key_id: UUID, user=Depends(interactive)):
    async with get_session() as session:
        await session.execute(delete(ApiKey).where(ApiKey.owner_id == user.id, ApiKey.id == key_id))
        await session.commit()
    return {"ok": True}


@router.get("/engine")
async def engine():
    async with get_session() as session:
        values = await ocr_settings.overrides(session)
    return {"engine": values.get("OCR_ENGINE", get_settings().OCR_ENGINE)}


@router.get("/ocr")
async def ocr(admin=Depends(get_admin_user)):
    async with get_session() as session:
        return ocr_settings.public_config(await ocr_settings.overrides(session))


@router.patch("/ocr")
async def configure(changes: dict[str, str], admin=Depends(get_admin_user)):
    try:
        if any(len(value) > 2048 for value in changes.values()):
            raise ValueError("配置内容过长")
        return await ocr_settings.update(changes)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@router.get("/environment")
async def environment(admin=Depends(get_admin_user)):
    cfg = get_settings()
    # Explicit allowlist. Never serialize the settings object or process environment.
    result = {name: getattr(cfg, name) for name in (
        "CHUNK_SIZE", "CHUNK_OVERLAP", "RETRIEVER_TOP_K", "MINERU_ENABLED", "MINERU_BACKEND",
        "MINERU_FALLBACK_TO_LOCAL", "MINERU_REQUEST_TIMEOUT", "JWT_ACCESS_TOKEN_EXPIRE_MINUTES")}
    for name in (*ocr_settings.NAMES, "MINERU_API_URL"):
        result[name] = "已配置" if getattr(cfg, name) else "未配置"
    return result


class Member(BaseModel):
    role: Literal["admin", "user", "viewer"]
    active: bool
    department_id: UUID | None = None


@router.get("/organization")
async def organization(admin=Depends(get_admin_user)):
    async with get_session() as session:
        departments = await session.scalars(select(Department).order_by(Department.name))
        users = await session.scalars(select(User).order_by(User.username))
        return {"users": [profile(u) for u in users], "departments": [
            dict(id=d.id, name=d.name, description=d.description, active=d.is_active) for d in departments]}


@router.put("/users/{uid}")
async def member(uid: UUID, body: Member, admin=Depends(get_admin_user)):
    async with get_session() as session:
        target = await session.get(User, uid)
        if not target:
            raise HTTPException(404, "用户不存在")
        if (uid == admin.id or target.is_superuser) and (
                body.role != target.role or body.active != target.is_active):
            raise HTTPException(403, "不能修改本人或超级管理员权限")
        if body.department_id and body.department_id != target.department_id:
            department = await session.get(Department, body.department_id)
            if not department or not department.is_active:
                raise HTTPException(400, "该部门当前不可用")
        target.department_id, target.role, target.is_active = body.department_id, body.role, body.active
        await commit(session)
        return profile(target)


class Team(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(default="", max_length=512)
    active: bool = True


@router.post("/departments")
@router.put("/departments/{department_id}")
async def department(body: Team, department_id: UUID | None = None, admin=Depends(get_admin_user)):
    if not body.name.strip():
        raise HTTPException(400, "请输入部门名称")
    async with get_session() as session:
        team = await session.get(Department, department_id) if department_id else Department()
        if not team:
            raise HTTPException(404, "部门不存在")
        team.name, team.description, team.is_active = body.name.strip(), body.description, body.active
        session.add(team)
        await commit(session)
        return {"id": team.id}
