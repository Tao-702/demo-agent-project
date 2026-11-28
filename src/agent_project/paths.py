"""Runtime data lives outside the installed Python package."""
from os import environ
from pathlib import Path

DATA_DIRECTORY = Path(environ.get("DATA_DIRECTORY", "data")).resolve()
