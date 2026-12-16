"""OCR adapters. Engine selection is explicit; local jobs never upload to the cloud."""
import asyncio
import base64
import hashlib
import io
import zipfile
from dataclasses import replace
from pathlib import PurePath
from urllib.parse import urlsplit, quote

import httpx

from app.rag.parsers.base import DocumentParser, DocumentParserError, EmptyDocumentError
from app.rag.parsers.local_parser import LocalParser
from app.rag.parsers.mineru_client import MinerUClient
from app.rag.parsers.mineru_parser import MinerUParser
from app.rag.parsers.models import ParsedDocument, ParserProvenance, ParsedBlock, ParsedBlockType, ParsedContentFormat


class HostedMinerU(MinerUParser):
    def __init__(self, url):
        super().__init__()
        self.url = url

    async def parse(self, raw, filename, *, content_type=None):
        async with MinerUClient(base_url=self.url) as client:
            return await MinerUParser(client=client).parse(raw, filename, content_type=content_type)


def unpack_markdown(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for item in archive.infolist():
            if PurePath(item.filename).name == "full.md" and item.file_size <= 32 * 1024**2:
                return archive.read(item).decode("utf-8")
    raise DocumentParserError("MinerU 未返回有效的 Markdown 文件")


def https_url(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username:
        raise DocumentParserError("MinerU 返回了无效的文件地址")
    return url


async def official(client, raw, filename, token):
    if not token:
        raise DocumentParserError("尚未配置 MinerU Official API Key")
    root = "https://mineru.net/api/v4"
    headers = {"Authorization": "Bearer " + token}
    response = await client.post(root + "/file-urls/batch", headers=headers,
                                 json={"files": [{"name": filename}], "model_version": "vlm"})
    data = response.raise_for_status().json()["data"]
    upload = await client.put(https_url(data["file_urls"][0]), content=raw)
    upload.raise_for_status()
    path = root + "/extract-results/batch/" + quote(data["batch_id"], safe="")
    for _ in range(150):
        response = await client.get(path, headers=headers)
        results = response.raise_for_status().json()["data"]["extract_result"]
        if results and results[0]["state"] == "failed":
            raise DocumentParserError("MinerU Official 解析失败")
        if results and results[0]["state"] == "done":
            async with client.stream("GET", https_url(results[0]["full_zip_url"])) as download:
                download.raise_for_status()
                buf = bytearray()
                async for chunk in download.aiter_bytes():
                    if len(buf) + len(chunk) > 128 * 1024**2:
                        raise DocumentParserError("MinerU 的返回文件过大")
                    buf.extend(chunk)
            return await asyncio.to_thread(unpack_markdown, buf)
        await asyncio.sleep(2)
    raise DocumentParserError("MinerU Official 解析超时")


async def paddle(client, raw, filename, url):
    if not url:
        raise DocumentParserError("尚未配置 PaddleX 服务地址")
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/layout-parsing"):
        endpoint += "/layout-parsing"
    pdf = filename.lower().endswith(".pdf")
    response = await client.post(endpoint, json={
        "file": base64.b64encode(raw).decode("ascii"), "fileType": 0 if pdf else 1, "visualize": False})
    pages = response.raise_for_status().json()["result"]["layoutParsingResults"]
    if pdf:
        from pypdf import PdfReader
        if len(pages) < len(PdfReader(io.BytesIO(raw)).pages):
            raise DocumentParserError("PP-StructureV3 仅返回部分页面，请检查 PaddleX 页数限制")
    return "\n\n".join(page["markdown"]["text"] for page in pages)


class OCRParser(DocumentParser):
    supported_extensions = frozenset({".pdf", ".jpg", ".png", ".jpeg", ".bmp", ".webp"})

    def __init__(self, config):
        self.parser_name = config["OCR_ENGINE"]
        self.config = config

    async def parse(self, raw, filename, *, content_type=None):
        self.validate_input(raw, filename)
        provenance = ParserProvenance(parser_name=self.parser_name)
        if self.parser_name == "rapidocr":
            doc = await LocalParser().parse(raw, filename, content_type=content_type)
            return replace(doc, provenance=provenance)
        try:
            async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
                if self.parser_name == "official":
                    text = await official(client, raw, filename, self.config["MINERU_API_KEY"])
                elif self.parser_name == "paddlex":
                    text = await paddle(client, raw, filename, self.config["PADDLEX_URI"])
                else:
                    raise DocumentParserError("未知 OCR 引擎")
        except DocumentParserError:
            raise
        except Exception:
            # Never propagate signed links, access tokens or remote error bodies.
            raise DocumentParserError("OCR 服务请求失败，请检查地址、密钥或服务状态") from None
        if not text.strip():
            raise EmptyDocumentError("OCR 未识别到文字")
        return ParsedDocument(source_name=filename, source_sha256=hashlib.sha256(raw).hexdigest(),
                              source_mime_type=content_type, markdown=text, provenance=provenance,
                              blocks=(ParsedBlock(block_id="ocr-0", type=ParsedBlockType.TEXT,
                                                  text=text, content_format=ParsedContentFormat.MARKDOWN),))
