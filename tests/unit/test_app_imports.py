"""Import guard (T11): the demo modules must run in the light app image (no torch, no config).

Seam: importing ``stacktagger.app_client`` and ``stacktagger.app_reports`` in a fresh process.
"""

from __future__ import annotations

import subprocess
import sys

FORBIDDEN = [
    "torch",
    "sklearn",
    "mlflow",
    "pydantic",
    "fastapi",
    "transformers",
    "yaml",
    "stacktagger.config",
    "stacktagger.export_val",
]


def test_demo_modules_import_neither_heavy_libraries_nor_the_project_config():
    code = (
        "import sys\n"
        "import stacktagger.app_client, stacktagger.app_reports\n"
        f"loaded = [m for m in {FORBIDDEN!r} if m in sys.modules]\n"
        "print(','.join(loaded))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == ""
