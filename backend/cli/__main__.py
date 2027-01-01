"""`python -m backend.cli` 可执行包入口。"""

from __future__ import annotations

from backend.cli.entrypoint import main

if __name__ == "__main__":
    raise SystemExit(main())
