r"""Headless evaluation on unseen tasks:
   python youbot_pnp/scripts/eval_policy.py runs/<run>/best_model.pt --episodes 50 --seed 20000 [--stochastic]
   python youbot_pnp/scripts/eval_policy.py runs/<run>/best_model.pt --seeds 20004 20005 [--mask-noop]"""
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
p.add_argument("--seeds", type=int, nargs="+", default=None)
p.add_argument("--stochastic", action="store_true")
p.add_argument("--mask-noop", action="store_true", help="diagnostic: a reach with affordance 0 becomes open")
a = p.parse_args()

ou.setLogLevel(ou.LOG_WARN)
cfg = json.loads((pathlib.Path(a.model).parent / "config.json").read_text())
env = YouBotPnPEnv(n_cubes=cfg["cubes"], variant=cfg["variant"], time_obs=cfg.get("time_obs", False),
                   snap_grasp_aff=cfg.get("snap_grasp_aff", False), grasp_heads=cfg.get("grasp_heads", 1),
                   rearrange=cfg.get("rearrange", False), cube_heads=cfg.get("cube_heads", False))
agent = HybridSAC.load(a.model)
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
        if a.mask_noop and held is not None:
            c = int(np.argmax(act[:env.n_prim]))
            if env.prim_names[c] == "reach":
                p_ = np.clip(act[env.n_prim:], -1, 1)
                tgt = env._to_workspace(p_)
                if env.cube_heads:
                    tgt = env._object_centric_target("reach", c, p_, tgt)
                if env._affordance("reach", tgt) == 0.0:
                    act = act.copy()
                    act[:env.n_prim] = -1.0
                    act[env.n_prim - 1] = 1.0          # open is the last choice
                    forced, masked = True, masked + 1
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
    if not solved[-1]:
        print("      cm to goal:", {c[5:]: round(float(np.linalg.norm(env.world.scene.cube_pos(c) - env.cfg.goals[c])) * 100, 1)
                                    for c in env.cubes})
    parked_solved.append(solved[-1] and parks >= 1)
    print(f"seed {seed}: solved {solved[-1]}  steps {env.n_steps}  parks {parks}  masked {masked}", flush=True)
    if not solved[-1]:
        print("     ", rle(seq), flush=True)

print(f"\nsolved {np.mean(solved):.2f} ({sum(solved)}/{len(solved)}), mean length {np.mean(lengths):.1f}, "
      f"solved with >=1 park {sum(parked_solved)}")
env.close()