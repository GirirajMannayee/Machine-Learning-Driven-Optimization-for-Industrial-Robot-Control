"""Paths used by all scripts. Set ROBOTML_RAW to write/read raw results elsewhere (e.g. a fresh re-run)."""
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = pathlib.Path(os.environ.get("ROBOTML_RAW", ROOT / "data" / "raw"))
BUILD = pathlib.Path(os.environ.get("ROBOTML_BUILD", ROOT / "build"))
RAW.mkdir(parents=True, exist_ok=True); BUILD.mkdir(parents=True, exist_ok=True)
CACHE = str(RAW) + "/"          # name used inside the original analysis code
