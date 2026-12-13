"""Can the actor's MLP learn to point at cubes? Behaviour cloning of the scripted first grasp (no RL, no sim steps).

    python youbot_pnp/scripts/bc_check.py --cubes 4 --variants fixed_goals random swap --samples 1200
"""
import argparse
import time

import numpy as np
import torch

from youbot_pnp.rl.env import YouBotPnPEnv, WS_LOW, WS_HIGH
from youbot_pnp.rl.hybrid_sac import HybridPolicy
from youbot_pnp.tasks.ordering import plan_moves

LOW = np.asarray(WS_LOW, float)[:2]
SPAN = np.asarray(WS_HIGH, float)[:2] - LOW
SPAN_T = torch.tensor(SPAN, dtype=torch.float32)


def collect(env, n, label):
    X, Y, t0 = [], [], time.time()
    for seed in range(n):
        obs, _ = env.reset(seed=seed)
        if label == "plan":
            moves = plan_moves(env.cfg, env.cubes)
            if not moves:
                continue
            cube = moves[0][0]
        else:                                    # "cube0": pure localisation, no planning
            cube = env.cubes[0]
        pos = np.asarray(env.world.scene.cube_pos(cube))[:2]
        X.append(obs)
        Y.append(2 * (pos - LOW) / SPAN - 1)             # target in action units
        if (seed + 1) % 200 == 0:
            print(f"    {seed + 1}/{n} resets, {time.time() - t0:.0f}s", flush=True)
    return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(Y), dtype=torch.float32)


def err_cm(pred, y):
    return (0.5 * (pred - y) * SPAN_T).norm(dim=-1) * 100


def fit(Xtr, Ytr, Xte, Yte, steps=6000):
    torch.manual_seed(0)
    pol = HybridPolicy(Xtr.shape[1], 3)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-4)
    point = lambda X: torch.tanh(pol(X)[1][:, 0, :2])    # head 0 = grasp, x and y only
    for i in range(1, steps + 1):
        idx = torch.randint(0, len(Xtr), (256,))
        loss = ((point(Xtr[idx]) - Ytr[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if i % 2000 == 0:
            with torch.no_grad():
                e, etr = err_cm(point(Xte), Yte), err_cm(point(Xtr), Ytr)
            print(f"    step {i}: test median {e.median():.1f} cm, within 2 cm {(e < 2).float().mean():.2f}"
                  f"  |  train within 2 cm {(etr < 2).float().mean():.2f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cubes", type=int, default=4)
    p.add_argument("--variants", nargs="+", default=["fixed_goals", "swap"])
    p.add_argument("--samples", type=int, default=1200)
    p.add_argument("--label", default="cube0", choices=["cube0", "plan"])
    a = p.parse_args()
    for v in a.variants:
        print(f"== {v}", flush=True)
        env = YouBotPnPEnv(n_cubes=a.cubes, variant=v, curriculum=True, time_obs=True, snap_grasp_aff=True,
                           rearrange=v in ("occupied", "swap"))
        X, Y = collect(env, a.samples, a.label)
        env.close()
        perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
        k = int(0.8 * len(X))
        tr, te = perm[:k], perm[k:]
        base = err_cm(Y[tr].mean(0, keepdim=True).expand_as(Y[te]), Y[te])
        print(f"    constant predictor: median {base.median():.1f} cm, within 2 cm {(base < 2).float().mean():.2f}")
        fit(X[tr], Y[tr], X[te], Y[te])


if __name__ == "__main__":
    main()