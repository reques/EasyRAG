"""Resolve global OCR preferences per job. Never expose provider secrets to clients."""
from urllib.parse import urlsplit

from sqlalchemy import select, delete
from sqlalchemy.dialects.postgresql import insert

from app.core.config import get_settings
from backend.services.model_config_service import encrypt_api_key, decrypt_api_key
from backend.storage.postgres.manager import get_session
from backend.storage.postgres.models_settings import Setting

ENGINES = ("rapidocr", "mineru", "official", "paddlex")
NAMES = ("OCR_ENGINE", "MINERU_API_URI", "MINERU_API_KEY", "PADDLEX_URI")


def defaults():
    cfg = get_settings()
    return {k: getattr(cfg, k).strip() for k in NAMES} | {
        "MINERU_API_URI": cfg.MINERU_API_URI.strip() or cfg.MINERU_API_URL.strip()
    }


def validate(name, value):
    if name not in NAMES:
        raise ValueError("未知配置")
    if not value:
        return
    if name == "OCR_ENGINE":
        if value not in ENGINES:
            raise ValueError("不支持该 OCR 引擎")
    elif name.endswith("_URI"):
        try:
            url = urlsplit(value)
            if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                    or url.query or url.fragment or url.port == 0 or any(ch.isspace() for ch in value)):
                raise ValueError()
        except ValueError:
            raise ValueError("请填写不含凭据或查询参数的 HTTP(S) 服务地址") from None
    elif not value.isascii() or not value.isprintable() or " " in value:
        raise ValueError("密钥格式不正确")


async def overrides(session):
    return dict((await session.execute(select(Setting.name, Setting.value).where(Setting.name.in_(NAMES)))).all())


async def resolve():
    async with get_session() as session:
        values = await overrides(session)
    if "MINERU_API_KEY" in values:
        values["MINERU_API_KEY"] = decrypt_api_key(values["MINERU_API_KEY"])
    return defaults() | values


def public_config(values):
    base = defaults()
    return {name: {
        "value": "" if name == "MINERU_API_KEY" else values.get(name, base[name]),
        "source": "database" if name in values else "environment" if base[name] else "unset",
        "configured": bool(values.get(name, base[name])),
    } for name in NAMES}


async def configured_router():
    from app.rag.parsers.router import ParserRouter
    from app.rag.parsers.ocr_services import HostedMinerU, OCRParser
    config = await resolve()
    return ParserRouter(mineru_parser=HostedMinerU(config["MINERU_API_URI"]),
                        ocr_parser=None if config["OCR_ENGINE"] == "mineru" else OCRParser(config))


async def image_text(data_url):
    import mimetypes
    from app.ocr.engine import _decode_data_url_bytes
    raw, mime = _decode_data_url_bytes(data_url)
    router = await configured_router()
    doc = await router.parse(raw, "chat" + (mimetypes.guess_extension(mime) or ".png"), content_type=mime)
    return doc.markdown


async def update(changes):
    async with get_session() as session:
        for name, raw in changes.items():
            value = raw.strip()
            validate(name, value)
            if not value:
                await session.execute(delete(Setting).where(Setting.name == name))
            else:
                if name == "MINERU_API_KEY":
                    value = encrypt_api_key(value)
                await session.execute(insert(Setting).values(name=name, value=value)
                                      .on_conflict_do_update(index_elements=[Setting.name], set_={"value": value}))
        values = await overrides(session)
        if changes.get("OCR_ENGINE"):
            config = defaults() | values
            required = {"paddlex": "PADDLEX_URI", "official": "MINERU_API_KEY", "mineru": "MINERU_API_URI"}
            if config["OCR_ENGINE"] in required and not config[required[config["OCR_ENGINE"]]]:
                raise ValueError("请先配置该引擎的服务地址或密钥")
            if config["OCR_ENGINE"] == "mineru" and not get_settings().MINERU_ENABLED:
                raise ValueError("服务端未启用 MinerU")
        await session.commit()
        return public_config(values)
