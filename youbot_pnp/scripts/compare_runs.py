"""python youbot_pnp/scripts/compare_runs.py run26_hybrid_4cube_bok_grasp run32_4c_swap_cubeheads --steps 10000 30000 55000"""
import argparse

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = ["rollout/success_rate", "eval/success_rate", "primitives/success_grasp", "primitives/success_reach",
        "primitives/success_open", "primitives/failure_rate", "primitives/aff", "primitives/chosen_grasp",
        "primitives/chosen_reach", "primitives/chosen_open", "train/q_mean"]

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--steps", type=int, nargs="+", default=[10000, 30000, 55000])
a = p.parse_args()

acc = {}
for r in a.runs:
    ea = EventAccumulator(f"runs/{r}/tb", size_guidance={"scalars": 0}); ea.Reload()
    keep = [t for t in ea.Tags()["scalars"] if t in TAGS or t.startswith("primitives/grasp_head")]
    acc[r] = {t: ea.Scalars(t) for t in keep}

def val(r, tag, step):   # mean of the logs in the 5000 steps up to `step`
    ev = [e.value for e in acc[r].get(tag, []) if step - 5000 < e.step <= step]
    return float(np.mean(ev)) if ev else float("nan")

tags = TAGS + sorted({t for r in acc for t in acc[r] if t.startswith("primitives/grasp_head")})
for step in a.steps:
    print(f"\n--- hasta {step} pasos")
    print(f"{'':28s}" + "".join(f"{r[:14]:>16s}" for r in a.runs))
    for t in tags:
        print(f"{t:28s}" + "".join(f"{val(r, t, step):16.2f}" for r in a.runs))