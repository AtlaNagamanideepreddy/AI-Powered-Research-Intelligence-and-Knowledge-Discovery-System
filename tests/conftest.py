# Pytest configuration ensuring faiss-cpu loads cleanly on Windows before other native extensions.

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import faiss  # noqa: F401,E402
