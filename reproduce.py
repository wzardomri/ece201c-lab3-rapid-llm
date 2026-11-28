"""Regenerate the Lab 3 results and the figures and tables used in the talk."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "lab3")
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()

    print("1/3  Running the prescribed cases, system sweeps, and sensitivity studies", flush=True)
    subprocess.run(
        [sys.executable, "project1_disaggregation.py", "--output", str(output), "--sensitivities"],
        cwd=ROOT,
        check=True,
    )
    print("2/3  Running the published benchmark comparisons", flush=True)
    subprocess.run(
        [sys.executable, "validate_project1.py", "--output", str(output)],
        cwd=ROOT,
        check=True,
    )
    print("3/3  Rendering presentation figures and tables", flush=True)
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
    elapsed = perf_counter() - started
    print(f"Results written to {output} in {elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
