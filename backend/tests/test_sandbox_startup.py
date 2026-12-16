from types import SimpleNamespace

import pytest

from app.tools.sandbox.runner_client import runner_token
from deploy.sandbox_runner.init_token import initialize
from deploy.sandbox_runner import server


def test_token_is_generated_once_and_shared(tmp_path):
    path = tmp_path / 'token'
    initialize(path)
    original = path.read_text(encoding='utf-8')
    initialize(path)
    assert len(original) == 64
    assert path.read_text(encoding='utf-8') == original
    settings = SimpleNamespace(SANDBOX_RUNNER_TOKEN='', SANDBOX_RUNNER_TOKEN_FILE=str(path))
    assert runner_token(settings) == original


def test_explicit_token_takes_precedence_and_missing_file_fails_closed(tmp_path):
    settings = SimpleNamespace(SANDBOX_RUNNER_TOKEN='explicit', SANDBOX_RUNNER_TOKEN_FILE=str(tmp_path / 'missing'))
    assert runner_token(settings) == 'explicit'
    settings.SANDBOX_RUNNER_TOKEN = ''
    assert runner_token(settings) == ''


def test_empty_existing_token_is_not_silently_replaced(tmp_path):
    path = tmp_path / 'token'
    path.write_text('', encoding='utf-8')
    with pytest.raises(RuntimeError, match='empty'):
        initialize(path)


def test_runner_reads_same_token_and_respects_explicit_override(tmp_path, monkeypatch):
    path = tmp_path / 'token'
    initialize(path)
    monkeypatch.setenv('SANDBOX_RUNNER_TOKEN_FILE', str(path))
    monkeypatch.delenv('SANDBOX_RUNNER_TOKEN', raising=False)
    assert server.load_token() == path.read_text(encoding='utf-8')
    monkeypatch.setenv('SANDBOX_RUNNER_TOKEN', 'explicit')
    assert server.load_token() == 'explicit'
    monkeypatch.setenv('SANDBOX_RUNNER_TOKEN_FILE', str(tmp_path / 'missing'))
    monkeypatch.delenv('SANDBOX_RUNNER_TOKEN')
    assert server.load_token() == ''
