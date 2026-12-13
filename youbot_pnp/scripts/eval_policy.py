"""Headless evaluation on unseen tasks"""
import argparse
import contextlib
import io
import json
import pathlib

import numpy as np
from ompl import util as ou

from youbot_pnp.rl.env import YouBotPnPEnv
from youbot_pnp.rl.hybrid_sac import HybridSAC

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--episodes", type=int, default=50)
p.add_argument("--seed", type=int, default=20_000)
p.add_argument("--stochastic", action="store_true")
p.add_argument("--seeds", type=int, nargs="+", default=None)
p.add_argument("--mask-noop", action="store_true", help="diagnostic: a reach with affordance 0 becomes open")
a = p.parse_args()

ou.setLogLevel(ou.LOG_WARN)
cfg = json.loads((pathlib.Path(a.model).parent / "config.json").read_text())
env = YouBotPnPEnv(n_cubes=cfg["cubes"], variant=cfg["variant"], time_obs=cfg.get("time_obs", False),
                   snap_grasp_aff=cfg.get("snap_grasp_aff", False), grasp_heads=cfg.get("grasp_heads", 1),
                   rearrange=cfg.get("rearrange", False), cube_heads=cfg.get("cube_heads", False))
agent = HybridSAC.load(a.model)
agent.n_candidates, agent.cand_std_scale = cfg.get("best_of_k", 1), cfg.get("cand_std_scale", 1.0)

solved, parked_solved, lengths = [], [], []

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

for seed in seeds:
    obs, _ = env.reset(seed=seed)
    done, parks, info, seq = False, 0, {}, []
    while not done:
        act, _ = agent.predict(obs, deterministic=not a.stochastic)
        if a.mask_noop and held is not None:
            c = int(np.argmax(act[:env.n_prim]))
            if env.prim_names[c] == "reach":
                tgt = env._to_workspace(act[env.n_prim:])
                if env.cube_heads:
                    tgt = env._object_centric_target("reach", c, act[env.n_prim:], tgt)
                if env._affordance("reach", tgt) == 0.0:
                    act = act.copy(); act[:env.n_prim] = -1.0; act[env.n_prim - 1] = 1.0   # open is the last choice
        held = env._held_cube()
        parking = bool(env.rearrange and held is not None and env._reach_targets(held)[1])
        with contextlib.redirect_stdout(io.StringIO()):
            obs, r, term, trunc, info = env.step(act)
            name = info["primitive"]
            if name == "grasp" and env.cube_heads:
                name += f"[{env.cubes[info['choice']][5:]}]"
            elif name == "reach" and parking:
                name += "(park)"
            seq.append(name)
        parks += int(parking and info["primitive"] == "reach" and info["success"])
        done = term or trunc
    solved.append(bool(info["is_success"])); lengths.append(env.n_steps)
    parked_solved.append(solved[-1] and parks >= 1)
    print(f"seed {seed}: solved {solved[-1]}  steps {env.n_steps}  parks {parks}", flush=True)
    if not solved[-1]:
        print("     ", rle(seq), flush=True)
print(f"\nsolved {np.mean(solved):.2f} ({sum(solved)}/{len(solved)}), mean length {np.mean(lengths):.1f}, "
      f"solved with >=1 park {sum(parked_solved)}")
env.close()