"""Print the model ids a provider actually offers on this account.

Exists because guessing a model id is expensive in a way that is easy to miss:
an invalid id fails only at request time, so a 257-task batch discovers it after
the harness has already been set up, and a *valid but wrong* id spends real
money producing numbers attributed to the wrong model. Reading the list is
free and takes a second.

Run:  uv run --env-file .env --extra agent python -m scripts.list_provider_models
      uv run --env-file .env --extra agent python -m scripts.list_provider_models --filter gpt

Reads OPENAI_API_KEY from the environment (hence `--env-file .env`). No id is
printed with its key, and nothing is written to disk.
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.list_provider_models")
    parser.add_argument(
        "--provider",
        choices=("openai", "anthropic"),
        default="openai",
        help="which provider's catalog to list (default: openai)",
    )
    parser.add_argument(
        "--filter",
        default=None,
        metavar="SUBSTRING",
        help="only ids containing this substring, case-insensitive",
    )
    args = parser.parse_args()

    if args.provider == "openai":
        key_name, module, client_cls = "OPENAI_API_KEY", "openai", "OpenAI"
    else:
        key_name, module, client_cls = "ANTHROPIC_API_KEY", "anthropic", "Anthropic"

    if not os.environ.get(key_name):
        print(
            f"{key_name} is not set. Run with `uv run --env-file .env ...` so the key "
            "is loaded from the project's .env.",
            file=sys.stderr,
        )
        return 1

    try:
        sdk = __import__(module)
    except ImportError:
        print(f"The {module!r} package is not installed in this environment.", file=sys.stderr)
        return 1

    client = getattr(sdk, client_cls)()
    ids = sorted(model.id for model in client.models.list())

    if args.filter:
        needle = args.filter.lower()
        ids = [model_id for model_id in ids if needle in model_id.lower()]

    print(f"{len(ids)} model id(s) from {args.provider}:")
    for model_id in ids:
        print(f"  {model_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
