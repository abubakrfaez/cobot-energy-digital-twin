"""
Compute every result of Chapter 4 and Appendices J to M again, then compare with the
dissertation.

Runs the scripts of code/5_analysis in order and code/verify_dissertation_numbers.py at
the end. Needs no robot and no raw training recordings. Takes about two minutes.

Usage: python code/reproduce_chapter4.py
"""
import subprocess, sys, time
from pathlib import Path

CODE = Path(__file__).resolve().parent
steps = [CODE/'1_calibration'/'validate_heldout.py', *sorted((CODE/'5_analysis').glob('[0-9][0-9]_*.py')), CODE/'verify_dissertation_numbers.py']
start = time.time()
for script in steps:
    print(f"\n{'='*70}\n{script.relative_to(CODE.parent)}\n{'='*70}", flush=True)
    if subprocess.run([sys.executable, str(script)]).returncode != 0:
        sys.exit(f"stopped: {script.name} failed")
print(f"\nfinished in {time.time() - start:.0f} s, tables in results/tables and figures in results/figures")
