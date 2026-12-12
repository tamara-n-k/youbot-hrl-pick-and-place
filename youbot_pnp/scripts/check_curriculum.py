"""Curriculum difficulty: python youbot_pnp/scripts/check_curriculum.py --cubes 4 --variant swap --n 200"""
import argparse, collections

from youbot_pnp.rl.env import YouBotPnPEnv
from youbot_pnp.tasks.ordering import plan_moves

p = argparse.ArgumentParser()
p.add_argument("--cubes", type=int, default=4)
p.add_argument("--variant", default="swap")
p.add_argument("--n", type=int, default=200)
a = p.parse_args()

env = YouBotPnPEnv(n_cubes=a.cubes, variant=a.variant, curriculum=True, rearrange=True)
hist = collections.Counter()
for s in range(a.n):
    env.reset(seed=s)
    moves = plan_moves(env.cfg, env.cubes)                 # 3 primitives per move
    hist[(len(moves), sum(m[2] for m in moves))] += 1
print(f"{a.variant}: (moves, parks) -> episodes")
for k in sorted(hist):
    print(f"  {k}: {hist[k]}")
env.close()