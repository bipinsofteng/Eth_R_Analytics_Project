"""Bridge between Python market data and the R investment analytics engine."""

import csv
import os
import shutil
import subprocess
import sys
from typing import Iterable, Sequence


HERE = os.path.dirname(os.path.abspath(__file__))
R_SCRIPT = os.path.join(HERE, "R", "analysis.R")

HISTORY_COLUMNS = ["date", "ticker", "asset_type", "adjusted_close", "data_source"]
FUNDAMENTAL_COLUMNS = [
    "ticker",
    "asset_type",
    "current_ratio",
    "debt_to_equity",
    "roe",
    "health_score",
    "fundamental_source",
]


def find_rscript() -> str:
    """Find the Rscript executable, or raise a helpful installation error."""
    candidates = [
        os.environ.get("RSCRIPT"),
        shutil.which("Rscript"),
    ]

    if sys.platform == "win32":
        import glob

        for root in (
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs"),
        ):
            candidates += sorted(
                glob.glob(os.path.join(root, "R", "R-*", "bin", "Rscript.exe")),
                reverse=True,
            )

    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(
        "Rscript not found. Install R (https://cran.r-project.org/) "
        "or set the RSCRIPT environment variable to the Rscript executable."
    )


def _write_csv(rows: Iterable[dict], columns: Sequence[str], path: str) -> None:
    """Write dictionaries to a UTF-8 CSV file with a stable column order."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


class REngine:
    """Run the R analytics script using CSV files exchanged with Python."""

    def __init__(self, rscript: str | None = None):
        self.rscript = rscript or find_rscript()

    def analyze(self, history, fundamentals, out_dir, risk_free_rate):
        """
        Run R analysis.

        Returns:
            (performance_rows, performance_csv_path, comparison_png_path)
        """
        if not os.path.isfile(R_SCRIPT):
            raise FileNotFoundError(f"R analysis script not found: {R_SCRIPT}")

        os.makedirs(out_dir, exist_ok=True)

        history_path = os.path.join(out_dir, "market_history.csv")
        fundamentals_path = os.path.join(out_dir, "fundamentals.csv")
        result_path = os.path.join(out_dir, "performance.csv")
        png_path = os.path.join(out_dir, "investment_comparison.png")

        _write_csv(history, HISTORY_COLUMNS, history_path)
        _write_csv(fundamentals, FUNDAMENTAL_COLUMNS, fundamentals_path)

        command = [
            self.rscript,
            "--vanilla",
            R_SCRIPT,
            history_path,
            fundamentals_path,
            str(risk_free_rate),
            result_path,
            png_path,
        ]

        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=180,
            creationflags=flags,
            check=False,
        )

        if process.returncode:
            output = process.stderr.strip() or process.stdout.strip()
            raise RuntimeError(f"R engine failed:\n{output}")

        if not os.path.isfile(result_path) or not os.path.isfile(png_path):
            raise RuntimeError(
                "R engine completed without creating the expected result files."
            )

        with open(result_path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        return rows, result_path, png_path
