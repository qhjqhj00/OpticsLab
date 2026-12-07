"""Entrypoint for `python -m opticslab` and Nuitka standalone compilation."""
from opticslab.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
