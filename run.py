"""Entrypoint launching the Meridian Quantitative Trading Desk v2.0 FastAPI server."""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn


def load_dotenv(env_path: Path | None = None) -> dict[str, str]:
    """Load KEY=VALUE pairs from `.env` using stdlib without overriding existing env vars."""
    path = env_path or (Path(__file__).resolve().parent / ".env")
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded

    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
                val = val[1:-1]
            if key not in os.environ:
                os.environ[key] = val
                loaded[key] = val
    except OSError:
        pass

    return loaded


def main() -> None:
    load_dotenv()
    uvicorn.run(
        "backend.api.server:app",
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )


if __name__ == "__main__":
    main()
