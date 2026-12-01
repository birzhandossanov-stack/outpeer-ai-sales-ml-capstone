"""python -m api [--host H] [--port P]: refuses to listen beyond localhost without CLASSIFIER_API_KEY."""
import argparse
import sys

import uvicorn

from classifier_core.config import api_key, load_config

LOCAL = {"127.0.0.1", "localhost", "::1"}


def main(argv=None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=cfg.api.host)
    parser.add_argument("--port", type=int, default=cfg.api.port)
    args = parser.parse_args(argv)
    if args.host not in LOCAL and not api_key():
        print("ERROR: set CLASSIFIER_API_KEY before listening on a non-local address.", file=sys.stderr)
        return 2
    uvicorn.run("api.main:app", host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
