"""Trusted import command: python -m app.importer"""

import json
import os
from pathlib import Path

from app.rag import import_guides

if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    db = Path(os.environ.get("APP_DB", root / "data" / "fixit.sqlite3"))
    record = import_guides(root / "guides", db)
    print(json.dumps(record, indent=2))
