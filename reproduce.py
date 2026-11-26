"""Regenerate the Lab 3 results and the figures and tables used in the talk."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "lab3")
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [sys.executable, "project1_disaggregation.py", "--output", str(output)],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, "validate_project1.py", "--output", str(output)],
        cwd=ROOT,
        check=True,
    )
    with TemporaryDirectory(prefix="lab3-matplotlib-") as cache:
        subprocess.run(
            [
                sys.executable, "render_results.py", "--results-dir", str(output),
                "--output-dir", str(output / "presentation"),
            ],
            cwd=ROOT,
            env={**os.environ, "MPLCONFIGDIR": cache},
            check=True,
        )
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
