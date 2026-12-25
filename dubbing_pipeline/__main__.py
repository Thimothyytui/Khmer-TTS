"""Allow running the package via `python -m dubbing_pipeline`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
