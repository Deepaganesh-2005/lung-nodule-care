"""Run the automated test suite without touching either persistent database."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
with tempfile.TemporaryDirectory(prefix="lung-tests-") as directory:
    os.environ["LUNG_INSTANCE"] = directory
    os.environ.pop("DATABASE_URL", None)
    from app.db import engine, initialize_database
    initialize_database()
    try:
        suite = unittest.defaultTestLoader.discover(str(root / "tests"))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    finally:
        engine.dispose()
    raise SystemExit(not result.wasSuccessful())
