"""Is a second reach with the cube already on its goal flagged as a no-op (aff 0)?
   python youbot_pnp/scripts/check_noop_aff.py 2>&1 | grep -v "Executing\|Found\|Info:\|nanobind\|leaked" """
from youbot_pnp.rl.env import YouBotPnPEnv
from youbot_pnp.scene.scene import CUBE_Z
from youbot_pnp.scripts.check_oracle_swap import action, GRASP, REACH, OPEN
from youbot_pnp.tasks.ordering import plan_moves

env = YouBotPnPEnv(n_cubes=4, variant="swap", rearrange=True, time_obs=True, snap_grasp_aff=True)
env.reset(seed=20004)
for cube, xy, is_park in plan_moves(env.cfg, env.cubes)[:2]:
    pos = env.world.scene.cube_pos(cube).copy()
    env.step(action(GRASP, pos))
    _, _, _, _, info = env.step(action(REACH, [*xy, CUBE_Z]))
    print(cube, "park" if is_park else "goal", "-> first reach aff", info["aff"])
    if not is_park:
        break                                  # keep the cube in the gripper, on its goal
    env.step(action(OPEN, pos))
act = action(REACH, [*xy, CUBE_Z])
tgt = env._to_workspace(act[3:])
print("held:", env._held_cube(), "| affordance of a second reach:", env._affordance("reach", tgt), "(expected 0.0)")
_, r, _, _, info = env.step(act)
print("second reach step: aff", info["aff"], "reward", round(r, 2), "(expected aff 0.0, reward about -1.0)")
env.close()