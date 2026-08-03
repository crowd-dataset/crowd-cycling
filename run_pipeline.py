from __future__ import annotations

import subprocess
import sys


def run(script: str) -> None:
    print(f"\n=== Running {script} ===", flush=True)
    subprocess.run([sys.executable, script], check=True)


def main() -> None:
    run("analysis.py")
    run("convoy_traffic_light_pipeline.py")


if __name__ == "__main__":
    main()
