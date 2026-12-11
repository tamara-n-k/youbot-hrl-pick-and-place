"""Scripted check of occupied/swap: run plan_moves through the env's primitives.

    python youbot_pnp/scripts/check_oracle_swap.py --cubes 4 --variant swap --episodes 20
    python youbot_pnp/scripts/check_oracle_swap.py --cubes 4 --variant swap --episodes 20 --rearrange
"""
import argparse

import numpy as np

from youbot_pnp.rl.env import YouBotPnPEnv, WS_LOW, WS_HIGH
from youbot_pnp.scene.scene import CUBE_Z
from youbot_pnp.tasks.ordering import plan_moves

GRASP, REACH, OPEN = 0, 1, 2


def action(kind, xyz, n_prim=3):
    a = np.full(n_prim + 4, -1.0, np.float32)           # [one_hot(3), x, y, z, yaw]
    a[kind] = 1.0
    a[n_prim:n_prim + 3] = 2 * (np.asarray(xyz) - WS_LOW) / (WS_HIGH - WS_LOW) - 1
    return np.clip(a, -1, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cubes", type=int, default=4)
    parser.add_argument("--variant", default="swap")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--rearrange", action="store_true")
    args = parser.parse_args()

    kw = {"rearrange": True} if args.rearrange else {}
    env = YouBotPnPEnv(n_cubes=args.cubes, variant=args.variant, **kw)
    wins, failed = 0, []
    for seed in range(args.episodes):
        env.reset(seed=seed)
        info, done = {}, False
        for cube, xy, is_park in plan_moves(env.cfg, env.cubes):
            pos = env.world.scene.cube_pos(cube).copy()
            for kind, xyz in ((GRASP, pos), (REACH, [*xy, CUBE_Z]), (OPEN, pos)):
                _, _, term, trunc, info = env.step(action(kind, xyz))
                done = term or trunc
                if done or not info["success"]:
                    break
            if done or not info["success"]:
                break
        ok = bool(info.get("is_success", False))
        wins += ok
        if not ok:
            failed.append((seed, info.get("primitive"), info.get("success")))
    print(f"{wins}/{args.episodes} solved; failures (seed, last primitive, success): {failed}")
    env.close()


if __name__ == "__main__":
    main()