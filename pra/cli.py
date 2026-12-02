"""Command line entry point.

  python -m pra.cli generate-data
  python -m pra.cli run --portfolio examples/portfolio_airline_heavy.json \
        --question "What happens to my portfolio if oil rises 30%?"
  python -m pra.cli no-retrieval ...   (same run with retrieval switched off)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pra", description="Portfolio Risk Research Agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate-data", help="write the synthetic dataset to ./data")
    r = sub.add_parser("run", help="analyse a portfolio")
    r.add_argument("--portfolio", required=True, type=Path)
    r.add_argument("--question", required=True)
    r.add_argument("--no-retrieval", action="store_true")
    r.add_argument("--as-of", default=None)
    r.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = p.parse_args(argv)

    if a.cmd == "generate-data":
        from pra.data.synthetic import generate
        print(generate())
        return 0

    from pra.config import default_config
    from pra.pipeline import run
    cfg = default_config()
    cfg.use_retrieval = not a.no_retrieval
    res = run(a.question, json.loads(a.portfolio.read_text()), cfg=cfg, as_of=a.as_of)
    if a.json:
        print(json.dumps(res, indent=2, default=str))
    else:
        print(f"status: {res['status']}  run: {res['run_id']}  seconds: {res.get('seconds')}")
        if res.get("escalations"):
            print("human review needed:")
            for e in res["escalations"]:
                print(f"  - [{e['category']}] {e['reason']}")
        print()
        print(res.get("memo") or res.get("message"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
