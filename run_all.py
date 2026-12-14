"""Run the complete pipeline: experiments -> statistics/tables -> figures -> datasheet.
Total runtime is about 16-20 min on a two-core CPU. Use --skip-experiments to rebuild tables, figures and the datasheet from data/raw only.
To re-run the experiments into a separate folder (keeping the shipped results), set ROBOTML_RAW, e.g.  ROBOTML_RAW=build/raw python run_all.py"""
import subprocess, sys, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parent
EXP = ["01_inverse_kinematics.py", "02_tracking_control.py", "03_gain_tuning.py", "04_motion_planning.py"]
POST = ["05_statistics_and_tables.py", "06_make_figures.py", "07_export_datasheet.py"]
steps = (POST if "--skip-experiments" in sys.argv else EXP + POST)
for s in steps:
    t0 = time.time(); print(f"\n=== {s} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / s)], check=True)
    print(f"--- {s} finished in {time.time()-t0:.0f} s", flush=True)
