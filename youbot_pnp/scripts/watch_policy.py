"""Watch a trained policy in the viewer (real time) and print every primitive it chooses.
   python youbot_pnp/scripts/watch_policy.py runs/<run>/best_model.pt --episodes 5 --seed 20000
   cubes / variant default to the ones in the run's config.json"""

import argparse
import contextlib
import io
import json
import pathlib

import mujoco.viewer
import numpy as np
from ompl import util as ou
from stable_baselines3 import SAC
import torch

from youbot_pnp.rl.env import YouBotPnPEnv
from youbot_pnp.rl.hybrid_sac import HybridSAC
from youbot_pnp.scene.scene import CUBE_HALF_SIZE
from youbot_pnp.utils.viewer_utils import GOAL_ALPHA, geom_rgba, set_fixed_camera, show_goals
from youbot_pnp.rl.masking import masked_action


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="path to a .zip saved by train_sac.py or a .pt saved by train_hybrid.py")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--cubes", type=int, default=None, help="default: from the run's config.json")
    parser.add_argument("--variant", default=None, help="default: from the run's config.json")
    parser.add_argument("--seed", type=int, default=10_000,
                        help="first task seed; 10000-10019 are the eval tasks (the best model was picked on them), "
                             "20000+ are unseen")
    parser.add_argument("--mask-invalid", action="store_true")
    args = parser.parse_args()

    ou.setLogLevel(ou.LOG_WARN)
    config_file = pathlib.Path(args.model).parent / "config.json"  # written by the training script
    config = json.loads(config_file.read_text()) if config_file.exists() else {}
    env = YouBotPnPEnv(n_cubes=args.cubes or config.get("cubes", 1),
                       variant=args.variant or config.get("variant", "random"),
                       time_obs=config.get("time_obs", False), snap_grasp_aff=config.get("snap_grasp_aff", False),
                       grasp_heads=config.get("grasp_heads", 1), rearrange=config.get("rearrange", False),
                       cube_heads=config.get("cube_heads", False), status_obs=config.get("status_obs", False))
    if args.model.endswith(".pt"):  # saved by train_hybrid.py; predict() has the same signature as SB3's
        model = HybridSAC.load(args.model)
        model.n_candidates = config.get("best_of_k", 1)  # best-of-K is action selection, not saved in the checkpoint
        model.cand_std_scale = config.get("cand_std_scale", 1.0)
    else:
        model = SAC.load(args.model, device="cpu")
    m = env.world.robot.model

    with mujoco.viewer.launch_passive(m, env.world.robot.data) as viewer:
        with viewer.lock():
            set_fixed_camera(viewer, m)
        env.task.viewer = viewer  # the primitives now redraw the viewer and run in real time

        for ep in range(args.episodes):
            seed = args.seed + ep
            obs, _ = env.reset(seed=seed)
            show_goals(viewer, [(env.cfg.goals[c], geom_rgba(m, f"{c}_geom"), GOAL_ALPHA) for c in env.cubes],
                       CUBE_HALF_SIZE)
            print(f"\nepisode {ep} (seed {seed})")
            for c in env.cubes:   # who blocks whom at the start
                b = env._blocker(c, None) if env.rearrange else None
                if b:
                    print(f"  {c}: goal occupied by {b}")
            done, ret = False, 0.0
            while not done and viewer.is_running():
                if args.mask_invalid:
                    action, _ = masked_action(env, model, obs)
                else:
                    action, _ = model.predict(obs, deterministic=True)
                if isinstance(model, HybridSAC):
                    with torch.no_grad():
                        logits = model.policy(torch.as_tensor(obs[None], dtype=torch.float32))[0]
                    probs = torch.softmax(logits, -1)[0].tolist()
                    print("      p: " + " ".join(f"{k}={p:.2f}" for k, p in zip(model.kinds, probs)))
                held = env._held_cube()
                parking = bool(env.rearrange and held is not None and env._reach_targets(held)[1])
                with contextlib.redirect_stdout(io.StringIO()):
                    obs, r, term, trunc, info = env.step(action)
                ret += r
                done = term or trunc
                label = info["primitive"]
                if label == "grasp" and env.cube_heads:
                    label += f"[{env.cubes[info['choice']]}]"
                elif label == "grasp" and env.n_prim > 3:
                    label += str(info["choice"])
                elif label == "reach" and parking:
                    label += " (park)"
                print(f"  {label:26s} target {np.round(info['target'], 3)}  success {info['success']!s:5s}  "
                      f"aff {info['aff']:.2f}  reward {r:+.2f}")
            print(f"  return {ret:.2f}, solved {info['is_success']}")


if __name__ == "__main__":
    main()