"""Regenerate every figure (600-dpi JPEG) from the raw results, then copy them to build/figures_final with manuscript numbering.
Each step runs in its own Python process, in the order used for the paper (later steps overwrite earlier drafts)."""
import sys, pathlib, subprocess, shutil, os
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from robotml.config import BUILD
os.chdir(BUILD)
for step in sorted((ROOT / "scripts" / "figures").glob("step*.py")):
    print("==", step.name, flush=True)
    subprocess.run([sys.executable, str(step)], check=True, cwd=BUILD)
MAP = {1: "figures_v2/Fig00_literature_landscape", 2: "figures/Fig01_framework", 3: "figures_v2/Fig02_robot_configurations",
       4: "figures/Fig02_ik_learning", 5: "figures/Fig03_ik_comparison", 6: "figures/Fig05_residual_parity",
       7: "figures_v2/FigN1_gp_relevance_errors", 8: "figures/Fig04_tracking_timeseries", 9: "figures/Fig06_montecarlo_distributions",
       10: "figures/Fig09_effect_sizes", 11: "figures/Fig08_accuracy_energy", 12: "figures_v2/FigN2_payload_sensitivity",
       13: "figures/Fig07_robustness_heatmap", 14: "figures/Fig10_planning_scene", 15: "figures/Fig11_planning_metrics",
       16: "figures_v2/FigN3_planning_paired", 17: "figures/Fig12_planning_convergence", 18: "figures/Fig13_bo_convergence",
       19: "figures/Fig14_latency_budget", 20: "figures/Fig15_radar_summary"}
out = BUILD / "figures_final"; out.mkdir(exist_ok=True)
for n, src in MAP.items():
    name = src.split("/")[1].split("_", 1)[1]
    shutil.copy(BUILD / f"{src}.jpg", out / f"Figure_{n:02d}_{name}.jpg")
shutil.copy(BUILD / "figures_v2/Graphical_Abstract.jpg", out / "Graphical_Abstract.jpg")
print("figures written to", out)
