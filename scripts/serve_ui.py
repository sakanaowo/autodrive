"""Local web UI: pipeline graph, clip player, VLM labels and review (tagdrive.server).

Usage:
  python scripts/serve_ui.py                 # http://127.0.0.1:8000, paths from configs/ui.yaml
  python scripts/serve_ui.py --port 8010

Listens on loopback only. Never calls OpenAI; writes only <run>/review.yaml and offline-rebuilt C samples.
The frontend is served from web/dist when built (npm run build); during development run `npm run dev` in web/.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import uvicorn

from tagdrive.server.app import create_app
from tagdrive.server.config import UiConfig

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=REPO / "configs" / "ui.yaml")
    ap.add_argument("--port", type=int, help="overrides the config port")
    args = ap.parse_args()
    cfg = UiConfig.from_yaml(args.config)
    if args.port:
        cfg = dataclasses.replace(cfg, port=args.port)
    print(f"tagdrive UI on http://{cfg.host}:{cfg.port}  (data: {cfg.processed_dir.parent})")
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
