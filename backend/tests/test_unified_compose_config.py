import pytest

from scripts import local_langfuse


def test_unified_preparation_preserves_credentials_and_existing_app_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(local_langfuse, 'ROOT', tmp_path)
    monkeypatch.setattr(local_langfuse, 'ENV', tmp_path / 'langfuse.env')
    (tmp_path / '.env').write_text('POSTGRES_PASSWORD=app-secret\nEASYRAG_OBSERVABILITY_CONTENT_MODE=redacted\n', encoding='utf-8')
    local_langfuse.prepare_unified()
    original = (tmp_path / '.env').read_text(encoding='utf-8')
    local_langfuse.prepare_unified()
    after = (tmp_path / '.env').read_text(encoding='utf-8')
    values = local_langfuse.read_env(tmp_path / '.env')
    legacy = local_langfuse.read_env(tmp_path / 'langfuse.env')
    assert original == after
    assert values['POSTGRES_PASSWORD'] == 'app-secret'
    assert values['LF_POSTGRES_PASSWORD'] == legacy['POSTGRES_PASSWORD']
    assert values['EASYRAG_OBSERVABILITY_CONTENT_MODE'] == 'redacted'


def test_unified_preparation_rejects_conflicting_secrets(tmp_path, monkeypatch):
    monkeypatch.setattr(local_langfuse, 'ROOT', tmp_path)
    monkeypatch.setattr(local_langfuse, 'ENV', tmp_path / 'langfuse.env')
    local_langfuse.init()
    original = 'LF_POSTGRES_PASSWORD=conflict\n'
    (tmp_path / '.env').write_text(original, encoding='utf-8')
    with pytest.raises(RuntimeError, match='Conflicting LF_POSTGRES_PASSWORD'):
        local_langfuse.prepare_unified()
    assert (tmp_path / '.env').read_text(encoding='utf-8') == original
