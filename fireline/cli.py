"""Command-line interface for THE FIRELINE benchmarking and API server launch."""

from __future__ import annotations

import argparse

from .eval import benchmark


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="THE FIRELINE CLI")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    bench_parser = subparsers.add_parser("benchmark", help="Run policy benchmark")
    bench_parser.add_argument("--steps", type=int, default=48)
    bench_parser.add_argument("--seed", type=int, default=7)

    serve_parser = subparsers.add_parser("serve", help="Start the FastAPI backend server")
    serve_parser.add_argument("--host", type=str, default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--reload", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "benchmark":
        for row in benchmark(args.steps, args.seed):
            print(row)
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("fireline.api:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
