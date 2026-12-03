"""Local web app to view and run the pipeline steps.

Usage: python scripts/serve_web.py [--data DIR] [--port 8000]   (listens on 127.0.0.1 only)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from tagdrive.coc.openai_client import load_env_file
from tagdrive.pipeline import default_data_root
from tagdrive.server.app import create_app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=default_data_root(), help="data root (default: $TAGDRIVE_DATA or VF/data)")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    load_env_file()  # tagdrive/.env: OPENAI_API_KEY for the paid steps (an exported key wins)
    static = Path(__file__).resolve().parents[1] / "src" / "tagdrive" / "server" / "static"
    uvicorn.run(create_app(args.data, static_dir=static), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
