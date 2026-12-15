r"""Headless evaluation on unseen tasks:
   python youbot_pnp/scripts/eval_policy.py runs/<run>/best_model.pt --episodes 50 --seed 20000 [--stochastic]
   python youbot_pnp/scripts/eval_policy.py runs/<run>/best_model.pt --seeds 20004 20005 [--mask-noop]"""
import argparse
import contextlib
import io
import json
import pathlib

import numpy as np
import torch
from ompl import util as ou

from youbot_pnp.rl.env import YouBotPnPEnv
from youbot_pnp.rl.hybrid_sac import HybridSAC
from youbot_pnp.rl.masking import masked_action

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--episodes", type=int, default=50)
p.add_argument("--seed", type=int, default=20_000)
p.add_argument("--seeds", type=int, nargs="+", default=None)
p.add_argument("--stochastic", action="store_true")
p.add_argument("--mask-noop", action="store_true", help="diagnostic: a reach with affordance 0 becomes open")
p.add_argument("--mask-invalid", action="store_true")
p.add_argument("--variant", default=None, help="task variant to evaluate on (default: the one the run was trained on)")
a = p.parse_args()

ou.setLogLevel(ou.LOG_WARN)
cfg = json.loads((pathlib.Path(a.model).parent / "config.json").read_text())
env = YouBotPnPEnv(n_cubes=cfg["cubes"], variant=a.variant or cfg["variant"], time_obs=cfg.get("time_obs", False),
                   snap_grasp_aff=cfg.get("snap_grasp_aff", False), grasp_heads=cfg.get("grasp_heads", 1),
                   rearrange=cfg.get("rearrange", False), cube_heads=cfg.get("cube_heads", False),
                   status_obs=cfg.get("status_obs", False))
agent = HybridSAC.load(a.model)
obs_dim = env.reset(seed=0)[0].shape[0]
assert obs_dim == agent.obs_dim, f"the env gives {obs_dim} observation values but the model expects {agent.obs_dim}"
agent.n_candidates, agent.cand_std_scale = cfg.get("best_of_k", 1), cfg.get("cand_std_scale", 1.0)


def rle(seq):
    out, i = [], 0
    while i < len(seq):
        j = i
        while j < len(seq) and seq[j] == seq[i]:
            j += 1
        out.append(seq[i] if j - i == 1 else f"{seq[i]} x{j - i}")
        i = j
    return " | ".join(out)


seeds = a.seeds or [a.seed + i for i in range(a.episodes)]
solved, parked_solved, lengths = [], [], []

for seed in seeds:
    obs, _ = env.reset(seed=seed)
    done, parks, masked, info, seq = False, 0, 0, {}, []
    while not done:
        act, _ = agent.predict(obs, deterministic=not a.stochastic)
        held = env._held_cube()
        forced = False
        if a.mask_invalid:
            act, forced = masked_action(env, agent, obs)
            masked += int(forced)
        parking = bool(env.rearrange and held is not None and env._reach_targets(held)[1])
        with contextlib.redirect_stdout(io.StringIO()):
            obs, r, term, trunc, info = env.step(act)
        name = info["primitive"]
        if name == "grasp" and env.cube_heads:
            name += f"[{env.cubes[info['choice']][5:]}]"
        elif name == "reach":
            name += "(park)" if parking else ("[noop]" if info["aff"] == 0.0 else "")
        seq.append(name + ("" if info["success"] else "!") + ("*" if forced else ""))
        parks += int(parking and info["primitive"] == "reach" and info["success"])
        done = term or trunc
    solved.append(bool(info["is_success"]))
    lengths.append(env.n_steps)
    parked_solved.append(solved[-1] and parks >= 1)
    print(f"seed {seed}: solved {solved[-1]}  steps {env.n_steps}  parks {parks}  masked {masked}", flush=True)
    if not solved[-1]:
        print("     ", rle(seq), flush=True)
        print("      cm to goal:", {c[5:]: round(float(np.linalg.norm(env.world.scene.cube_pos(c) - env.cfg.goals[c])) * 100, 1)
                                    for c in env.cubes}, flush=True)

print(f"\nsolved {np.mean(solved):.2f} ({sum(solved)}/{len(solved)}), mean length {np.mean(lengths):.1f}, "
      f"solved with >=1 park {sum(parked_solved)}")
env.close()