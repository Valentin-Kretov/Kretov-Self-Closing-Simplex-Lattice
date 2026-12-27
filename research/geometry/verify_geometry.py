"""Reproduce §§12–29 in isolation without overwriting published tables."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SCRIPTS = ("closure", "memory", "kscsl26", "ports", "spectrum27",
           "symmetry27", "bridge28", "constraint29")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def main():
    with tempfile.TemporaryDirectory() as work:
        dest = Path(work)
        for name in SCRIPTS:
            shutil.copyfile(ROOT / (name + ".py"), dest / (name + ".py"))
        for name in SCRIPTS:
            subprocess.run([sys.executable, "-B", "-W", "error", name + ".py"],
                           cwd=dest, check=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
        tables = {p.name for p in dest.glob("*.csv")}
        if tables != {p.name for p in ROOT.glob("*.csv")} or len(tables) != 10:
            raise ValueError("CSV inventory mismatch")
        for table in sorted(tables):
            a, b = rows(ROOT / table), rows(dest / table)
            if a != b:
                if table not in ("clock.csv", "closure_test.csv"):
                    raise ValueError(table)
                import numpy as np
                if a[0] != b[0]:
                    raise ValueError(table)
                np.testing.assert_allclose(np.array(a[1:],float), np.array(b[1:],float),
                                           atol=1e-10, rtol=1e-9, equal_nan=False)
        print("PASS | 8 scripts | 10 CSV tables")


if __name__ == "__main__":
    main()
