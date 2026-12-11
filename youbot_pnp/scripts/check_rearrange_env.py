"""Sanity check of the rearrange env: python youbot_pnp/scripts/check_rearrange_env.py"""
from youbot_pnp.rl.env import YouBotPnPEnv

env = YouBotPnPEnv(n_cubes=4, variant="swap", rearrange=True)
obs, _ = env.reset(seed=0)
print(obs.shape, env.observation_space.shape)                  # must match (55 without time_obs)
print([env._blocker(c, None) for c in env.cubes])              # swapped pair blocked by each other, others None
print(int(env._buffer_mask().sum()), "free buffer slots")      # 2
env.close()