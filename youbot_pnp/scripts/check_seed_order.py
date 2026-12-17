"""Scripted run of a given cube order on one task (cube-heads action layout):
   python youbot_pnp/scripts/check_seed_order.py --variant fixed_goals --seed 20006 --order green yellow blue red"""
import argparse

import numpy as np

from youbot_pnp.rl.env import YouBotPnPEnv

p = argparse.ArgumentParser()
p.add_argument("--variant", default="swap")
p.add_argument("--seed", type=int, required=True)
p.add_argument("--order", nargs="+", required=True, help="cube colours in the order to move them")
a = p.parse_args()

env = YouBotPnPEnv(n_cubes=4, variant=a.variant, rearrange=True, cube_heads=True)
env.reset(seed=a.seed)
n = env.n_prim                                   # 4 grasp heads, then reach, then open


def act(choice):
    v = np.zeros(n + 4, np.float32)
    v[:n] = -1.0
    v[choice] = 1.0
    return v


info = {}
for color in a.order:
    cube = f"cube_{color}"
    for name, choice in (("grasp", env.cubes.index(cube)), ("reach", n - 2), ("open", n - 1)):
        _, r, term, trunc, info = env.step(act(choice))
        print(f"{cube:12s} {name:5s} success {info['success']!s:5s} aff {info['aff']:.2f} reward {r:+.2f} "
              f"target {np.round(info['target'], 3)}", flush=True)
        if not info["success"] or term or trunc:
            break
print("solved:", info.get("is_success"))
env.close()