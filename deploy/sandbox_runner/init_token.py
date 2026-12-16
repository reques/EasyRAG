"""Initialize a persistent private runner token without replacing existing tokens."""
import os
from pathlib import Path
import secrets


def initialize(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    except FileExistsError:
        if not path.read_text(encoding='utf-8').strip():
            raise RuntimeError('Existing sandbox runner token is empty')
        return
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        handle.write(secrets.token_hex(32))


if __name__ == '__main__':
    initialize(Path('/run/easyrag-sandbox/token'))
