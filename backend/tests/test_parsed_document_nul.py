from types import SimpleNamespace

import pytest

from app.rag.chunker import chunk_parsed_document
from app.rag.parsers.models import ParsedBlock, ParsedBlockType, ParsedDocument, ParserProvenance
from app.rag.parsers.router import ParserRouter


@pytest.mark.asyncio
@pytest.mark.parametrize('preference', ['mineru', 'local'])
async def test_parser_router_removes_nul_before_text_storage_and_structured_chunking(preference):
    document = ParsedDocument(
        source_name='paper.pdf', markdown='正文\x00内容',
        provenance=ParserProvenance(parser_name=preference, parser_version='1\x00.0'),
        warnings=('warning\x00text',),
        blocks=(ParsedBlock(block_id='1', type=ParsedBlockType.TABLE,
                            text='表\x00格', section_path=('标\x00题',),
                            captions=('图\x00题',), footnotes=('脚\x00注',)),),
    )

    class Parser:
        supported_extensions = frozenset({'.pdf'})
        parser_name = preference

        def supports(self, filename):
            return filename.endswith('.pdf')

        async def parse(self, *args, **kwargs):
            return document

    parser = Parser()
    router = ParserRouter(settings=SimpleNamespace(MINERU_ENABLED=True),
                          local_parser=parser, mineru_parser=parser)
    result = await router.parse(b'%PDF', 'paper.pdf', preferred_parser=preference)
    assert result.text == '正文内容'
    assert result.provenance.parser_version == '1.0'
    assert result.warnings[0] == 'warningtext'
    assert result.blocks[0].section_path == ('标题',)
    assert result.blocks[0].captions == ('图题',)
    assert result.blocks[0].footnotes == ('脚注',)
    chunks = chunk_parsed_document(result, strategy='structured')
    assert chunks
    assert all('\x00' not in text and '\x00' not in str(metadata) for text, metadata in chunks)
    assert document.text == '正文\x00内容'


@pytest.mark.asyncio
async def test_parser_router_fallback_also_cleans_text():
    from app.rag.parsers.base import TransientDocumentParserError

    class Mineru:
        parser_name = 'mineru'
        supported_extensions = frozenset({'.pdf'})
        def supports(self, filename): return True
        async def parse(self, *args, **kwargs): raise TransientDocumentParserError('unavailable')

    class Local:
        parser_name = 'local'
        supported_extensions = frozenset({'.pdf'})
        def supports(self, filename): return True
        async def parse(self, *args, **kwargs):
            return ParsedDocument(source_name='paper.pdf', markdown='a\x00b',
                                  provenance=ParserProvenance(parser_name='local'))

    router = ParserRouter(settings=SimpleNamespace(MINERU_ENABLED=True, MINERU_FALLBACK_TO_LOCAL=True),
                          local_parser=Local(), mineru_parser=Mineru())
    result = await router.parse(b'%PDF', 'paper.pdf')
    assert result.text == 'ab'
    assert result.metadata['parser_fallback_from'] == 'mineru'
