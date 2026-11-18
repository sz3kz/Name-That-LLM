"""Entrypoint so the downloader can be run as ``python -m name_that_llm``."""

from name_that_llm import main

if __name__ == "__main__":
    raise SystemExit(main())
