"""Reward of the scripted solution vs doing nothing:
    python youbot_pnp/scripts/check_reward_trace.py --cubes 2 --variant occupied --rearrange --time-obs --snap-grasp-aff
"""
import argparse

from youbot_pnp.rl.env import YouBotPnPEnv
from youbot_pnp.scene.scene import CUBE_Z
from youbot_pnp.scripts.check_oracle_swap import action, GRASP, REACH, OPEN
from youbot_pnp.tasks.ordering import plan_moves


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cubes", type=int, default=2)
    p.add_argument("--variant", default="occupied")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rearrange", action="store_true")
    p.add_argument("--time-obs", action="store_true")
    p.add_argument("--snap-grasp-aff", action="store_true")
    a = p.parse_args()
    env = YouBotPnPEnv(n_cubes=a.cubes, variant=a.variant, rearrange=a.rearrange,
                       time_obs=a.time_obs, snap_grasp_aff=a.snap_grasp_aff)

    env.reset(seed=a.seed)
    total, n, stop, info = 0.0, 0, False, {}
    for cube, xy, is_park in plan_moves(env.cfg, env.cubes):
        pos = env.world.scene.cube_pos(cube).copy()
        for kind, xyz in ((GRASP, pos), (REACH, [*xy, CUBE_Z]), (OPEN, pos)):
            _, r, term, trunc, info = env.step(action(kind, xyz))
            total, n = total + r, n + 1
            print(f"{n:2d} {cube:10s} {info['primitive']:5s} reward {r:+.3f} aff {info['aff']:.2f} "
                  f"success {info['success']}{'  (park)' if is_park else ''}")
            stop = term or trunc or not info["success"]
            if stop:
                break
        if stop:
            break
    print(f"oracle: return {total:+.2f} in {n} steps, solved {info.get('is_success')}")

    env.reset(seed=a.seed)
    idle = 0.0
    for _ in range(n):
        _, r, term, trunc, _ = env.step(action(OPEN, [0.9, 0.35, CUBE_Z]))
        idle += r
        if term or trunc:
            break
    print(f"doing nothing (open x{n}): return {idle:+.2f}")
    env.close()


if __name__ == "__main__":
    main()