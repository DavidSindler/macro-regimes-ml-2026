# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Reproduce the project on frozen snapshots, from any working directory.

Run python main.py --help for the optional stage range and explicit refresh mode.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent

STAGES = [
    ("00_download_data.py", ["--offline"]),
    ("01_prepare_data.py", []),
    ("02_exploratory_analysis.py", []),
    ("03_pca.py", []),
    ("04_clustering.py", []),
    ("05_regime_analysis.py", []),
    ("06_recession_prediction.py", []),
    ("07_robustness.py", []),
    ("08_volatility_prediction.py", []),
    ("09_expanded_data.py", ["--offline"]),
    ("10_extended_model_comparison_v2.py", ["--run", "--data-use-confirmed"]),
    ("11_dynamic_regime_forecasting.py", ["--run", "--data-use-confirmed"]),
    ("12_forecast_uncertainty.py", []),
    ("13_case_studies_and_figures.py", []),
    ("14_incremental_regime_forecasting.py", ["--run", "--data-use-confirmed"]),
    ("15_generate_paper_tables.py", []),
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-stage", type=int, default=0, choices=range(len(STAGES)),
                        metavar="N", help="Start at stage N; earlier inputs must already exist.")
    parser.add_argument("--to-stage", type=int, default=15, choices=range(len(STAGES)),
                        metavar="N", help="Finish at stage N.")
    parser.add_argument("--refresh-data", action="store_true",
                        help="Explicitly allow live acquisition (changes data vintage; not the paper replication).")
    args = parser.parse_args()
    if args.from_stage > args.to_stage:
        parser.error("--from-stage must be <= --to-stage")
    if args.refresh_data and args.from_stage != 0:
        parser.error("--refresh-data requires --from-stage 0")
    env = os.environ.copy()
    # Deterministic thread count and noninteractive rendering on laptops, servers and CI.
    env.update({"MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1"})
    start = time.monotonic()
    for number in range(args.from_stage, args.to_stage + 1):
        script, flags = STAGES[number]
        flags = list(flags)
        if args.refresh_data and number in (0, 9):
            flags = [f for f in flags if f != "--offline"]
        cmd = [sys.executable, str(ROOT / "scripts" / script), *flags]
        stage_start = time.monotonic()
        print(f"\n== Stage {number:02d}: {script} ==", flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        print(f"Stage {number:02d} completed in {time.monotonic()-stage_start:.1f}s", flush=True)
    print(f"\nCompleted stages {args.from_stage:02d}–{args.to_stage:02d} "
          f"in {time.monotonic()-start:.1f}s. Results: output/core and output/extension.",
          flush=True)

if __name__ == "__main__":
    main()
