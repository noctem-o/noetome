import argparse
from pathlib import Path

from .engine import Engine
from .experiment import run_to
from .model import DEFAULT, Model, decode


def main():
    p = argparse.ArgumentParser(description="Noetome • strict CPU fixed-token measurement")
    p.add_argument(
        "--tokens", required=True, type=Path, help="JSON array of explicit IDs, 1..512 rows"
    )
    p.add_argument("--request", type=Path, help="optional JSON observation and intervention plan")
    p.add_argument("--out", required=True, type=Path, help="new run directory")
    p.add_argument("--model", default=DEFAULT, type=Path)
    args = p.parse_args()
    try:
        ids = decode(args.tokens.read_text())
        plan = decode(args.request.read_text()) if args.request else {}
        result = run_to(ids, plan, args.out, Engine(Model(args.model)))
    except (OSError, ValueError, TypeError, ArithmeticError, RecursionError) as exc:
        p.error(str(exc))
    print(result["numerical_sha256"], args.out / "manifest.json")


if __name__ == "__main__":
    main()
