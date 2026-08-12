"""
run_pipeline.py
----------------
End-to-end pipeline runner for the Predictive Maintenance project.

Executes all 6 phases in sequence with progress tracking.
Use this script to reproduce the entire project from scratch.

Usage:
    python run_pipeline.py               # All phases
    python run_pipeline.py --from 3      # Resume from Phase 3
    python run_pipeline.py --phase 5     # Run Phase 5 only
"""

import argparse
import subprocess
import sys
import time
import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

PHASES = {
    1: ("Data Ingestion",       "src/data_ingestion.py"),
    2: ("Preprocessing",        "src/preprocessing.py"),
    3: ("Feature Engineering",  "src/feature_engineering.py"),
    4: ("Model Training",       "src/train_rf_gb.py"),
    5: ("Evaluation",           "src/evaluate.py"),
    6: ("Inference & Report",   None),   # multi-step
}


def run_script(script_path: str) -> bool:
    """Run a Python script and return True on success."""
    cmd = [sys.executable, script_path]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(cmd, cwd=ROOT_DIR, env=env)
    return result.returncode == 0


def run_phase(phase_num: int) -> bool:
    name, script = PHASES[phase_num]
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  PHASE {phase_num}: {name}")
    print(sep)
    t0 = time.time()

    if phase_num == 6:
        # Phase 6 runs two scripts
        ok1 = run_script("src/inference.py")
        ok2 = run_script("src/generate_technical_report.py")
        ok  = ok1 and ok2
    else:
        ok = run_script(script)

    elapsed = time.time() - t0
    status  = "DONE" if ok else "FAILED"
    print(f"\n  Phase {phase_num} {status} in {elapsed:.1f}s")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Run the full PdM pipeline.")
    parser.add_argument("--from",  dest="from_phase", type=int, default=1,
                        help="Start from this phase number (default: 1)")
    parser.add_argument("--phase", dest="only_phase", type=int, default=None,
                        help="Run only this single phase")
    args = parser.parse_args()

    if args.only_phase:
        phases_to_run = [args.only_phase]
    else:
        phases_to_run = range(args.from_phase, 7)

    print("=" * 60)
    print("  PREDICTIVE MAINTENANCE — FULL PIPELINE")
    print("=" * 60)
    print(f"  Phases to run: {list(phases_to_run)}")

    t_start = time.time()
    for p in phases_to_run:
        success = run_phase(p)
        if not success:
            print(f"\n  Pipeline stopped at Phase {p} due to error.")
            sys.exit(1)

    total = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  ALL PHASES COMPLETE in {total/60:.1f} minutes")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
