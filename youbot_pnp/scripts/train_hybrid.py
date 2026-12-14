"""Train the MAPLE-style hybrid SAC (youbot_pnp/rl/hybrid_sac.py) on YouBotPnPEnv.

    python youbot_pnp/scripts/train_hybrid.py --cubes 4 --variant fixed_goals --envs 4 --steps 100000 --name run11_hybrid

Output in runs/<name>/: tb/ (TensorBoard), evaluations.npz (same format as SB3's EvalCallback), best_model.pt,
hybrid_<N>_steps.pt checkpoints, final.pt and config.json (all settings of the run).
"""

import argparse
import collections
import json
import time

import numpy as np
import torch
from stable_baselines3.common.vec_env import SubprocVecEnv
from torch.utils.tensorboard import SummaryWriter

from youbot_pnp.rl.env import YouBotPnPEnv, primitive_names
from youbot_pnp.rl.hybrid_sac import HybridSAC
from youbot_pnp.scripts.train_sac import EVAL_SEEDS, PRIMITIVES, RUNS_DIR, make_env
from youbot_pnp.scene.scene import CUBE_Z
from youbot_pnp.scripts.check_oracle_swap import action as oracle_action, GRASP, REACH, OPEN
from youbot_pnp.tasks.ordering import plan_moves

CHECKPOINT_EVERY = 25_000  # primitive steps
LOG_EVERY = 1_000          # primitive steps
DEMO_SEED_OFFSET = 10_000   # demo tasks never overlap the evaluation seeds


def evaluate(agent, env, n_episodes, deterministic=True):
    """policy on the fixed evaluation tasks (env cycles through EVAL_SEEDS on every reset)"""
    returns, lengths, successes = [], [], []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done, ret, n, info = False, 0.0, 0, {}
        while not done:
            action, _ = agent.predict(obs, deterministic=deterministic)            
            obs, r, term, trunc, info = env.step(action)
            ret, n, done = ret + r, n + 1, term or trunc
        returns.append(ret)
        lengths.append(n)
        successes.append(bool(info.get("is_success", False)))
    return np.array(returns), np.array(lengths), np.array(successes)

def collect_demos(agent, args, env_kwargs):
    """scripted solutions (plan_moves) written straight into the replay buffer; only solved episodes are kept"""
    assert args.grasp_heads == 1, "demos assume the 3-primitive action layout"
    env = YouBotPnPEnv(n_cubes=args.cubes, variant=args.variant, **env_kwargs)
    kept, n_trans, seed = 0, 0, DEMO_SEED_OFFSET
    while kept < args.demo_episodes:
        seed += 1
        obs, _ = env.reset(seed=seed)
        episode, info, done = [], {}, False
        for cube, xy, _ in plan_moves(env.cfg, env.cubes):
            pos = env.world.scene.cube_pos(cube).copy()
            for kind, xyz in ((GRASP, pos), (REACH, [*xy, CUBE_Z]), (OPEN, pos)):
                act = oracle_action(kind, xyz, agent.n_prim)
                act[agent.n_prim + 2] = max(act[agent.n_prim + 2], -0.95)   # tanh never reaches -1
                act[agent.n_prim + 3] = 0.0                                  # yaw: the primitives ignore it
                next_obs, r, term, trunc, info = env.step(act)
                done = term or trunc
                episode.append((obs, act, r, next_obs, float(term or (trunc and args.time_obs))))
                obs = next_obs
                if done or not info["success"]:
                    break
            if done or not info["success"]:
                break
        if info.get("is_success", False):
            for tr in episode:
                agent.buffer.add(*tr)
            kept, n_trans = kept + 1, n_trans + len(episode)
        print(f"  demos: {kept}/{args.demo_episodes} kept ({n_trans} transitions)", flush=True)
    env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100_000, help="primitive steps, summed over all envs")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--cubes", type=int, default=1)
    parser.add_argument("--variant", default="random")
    parser.add_argument("--curriculum", action="store_true", help="training episodes start with 1-n cubes still to move")
    parser.add_argument("--learning-starts", type=int, default=5_000, help="random steps before the first update")
    parser.add_argument("--utd", type=int, default=1, help="gradient steps per collected transition")
    parser.add_argument("--high-ent-steps", type=int, default=50_000,
                        help="steps with an almost uniform primitive choice (target entropy 0.97 log 3)")
    parser.add_argument("--one-hot-factor", type=float, default=0.5,
                        help="primitive target entropy after that, as a fraction of log 3")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--tau", type=float, default=0.005, help="target network update rate (MAPLE: 1e-3)")
    parser.add_argument("--reward-scale", type=float, default=1.0, help="task reward scale in the critic target (MAPLE: 5)")
    parser.add_argument("--no-backup-entropy", action="store_true",
                        help="leave the entropy bonus out of the critic target (RLPD's backup_entropy=False)")
    parser.add_argument("--time-obs", action="store_true",
                        help="step count in the observation and time-limit truncation as terminal (Pardo et al. 2018)")
    parser.add_argument("--snap-grasp-aff", action="store_true",
                        help="grasp affordance 1 inside the 2 cm snap and a steep drop outside (instead of 5 mm, 10/m)")
    parser.add_argument("--rearrange", action="store_true",
                        help="occupied/swap tasks: blocked goals, parking in free slots")
    parser.add_argument("--grasp-heads", type=int, default=1,
                        help="Gaussian heads for grasp, chosen by the task policy (mixture actor; 1 = off)")
    parser.add_argument("--best-of-k", type=int, default=1,
                        help="parameters chosen among K candidates by Q, in data collection and evaluation (1 = off)")
    parser.add_argument("--cand-std-scale", type=float, default=1.0,
                        help="spread of the best-of-K candidates relative to the actor's std")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=5_000, help="primitive steps between evaluations")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None, help="run name, default: generated from the settings")
    parser.add_argument("--demo-episodes", type=int, default=0,
                        help="scripted (plan_moves) solutions written into the replay buffer before training")
    parser.add_argument("--cube-heads", action="store_true",
                        help="one grasp head per cube (the head chooses which cube), reach goes to goal/free slot")
    parser.add_argument("--status-obs", action="store_true",
                        help="observation flags: which cubes sit on their goal, whether a reach would be a no-op")
    args = parser.parse_args()

    if args.cube_heads:                      # must come before config.json is written
        args.grasp_heads = args.cubes
    torch.set_num_threads(2)  # leave the other cores to the env processes
    run = args.name or f"hybrid_{args.cubes}cube_{args.variant}_s{args.seed}_{time.strftime('%m%d_%H%M')}"
    out = RUNS_DIR / run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    env_kwargs = dict(time_obs=args.time_obs, snap_grasp_aff=args.snap_grasp_aff,
                      grasp_heads=args.grasp_heads, rearrange=args.rearrange, cube_heads=args.cube_heads,
                      status_obs=args.status_obs)
    envs = SubprocVecEnv([make_env(args.cubes, args.variant, curriculum=args.curriculum, **env_kwargs)
                          for _ in range(args.envs)], start_method="forkserver")
    envs.seed(args.seed)
    eval_env = make_env(args.cubes, args.variant, seeds=EVAL_SEEDS, **env_kwargs)()
    obs = envs.reset()

    agent = HybridSAC(obs.shape[1], lr=args.lr, tau=args.tau, batch_size=args.batch_size,
                      high_ent_steps=args.high_ent_steps, one_hot_factor=args.one_hot_factor,
                      reward_scale=args.reward_scale, backup_entropy=not args.no_backup_entropy,
                      prim_names=primitive_names(args.grasp_heads), n_candidates=args.best_of_k,
                      cand_std_scale=args.cand_std_scale, seed=args.seed, critic_per_head=args.cube_heads)
    writer = SummaryWriter(str(out / "tb"))

    if args.demo_episodes:
        collect_demos(agent, args, env_kwargs)

    ep_returns, ep_lengths, ep_success = (collections.deque(maxlen=100) for _ in range(3))
    prim = collections.defaultdict(list)  # primitive statistics since the last log, like PrimitiveStats
    train_stats = collections.defaultdict(list)
    evals = {"timesteps": [], "results": [], "ep_lengths": [], "successes": [],
             "results_stochastic": [], "ep_lengths_stochastic": [], "successes_stochastic": []}
    best = (-1.0, -1.0, -np.inf)
    t, next_log, next_eval, next_ckpt, t0 = 0, LOG_EVERY, args.eval_every, CHECKPOINT_EVERY, time.time()

    while t < args.steps:
        if t < args.learning_starts:
            actions = agent.random_action(args.envs)
        else:
            actions, _ = agent.predict(obs)
        next_obs, rewards, dones, infos = envs.step(actions)

        for i, info in enumerate(infos):
            # on episode end the VecEnv has already reset: the real last observation is in the info
            real_next = info["terminal_observation"] if dones[i] else next_obs[i]
            terminal = dones[i] and (args.time_obs or not info.get("TimeLimit.truncated", False))
            agent.buffer.add(obs[i], actions[i], rewards[i], real_next, float(terminal))

            name = info["primitive"]
            prim["primitives/aff"].append(info["aff"])
            prim["primitives/failure_rate"].append(float(not info["success"]))
            prim[f"primitives/success_{name}"].append(float(info["success"]))
            if args.grasp_heads > 1 and name == "grasp":  # which head was actually executed
                for h in range(args.grasp_heads):
                    prim[f"primitives/grasp_head{h}"].append(float(info["choice"] == h))
            for p in PRIMITIVES:
                prim[f"primitives/chosen_{p}"].append(float(name == p))
            if "episode" in info:  # added by Monitor at the end of an episode
                ep_returns.append(info["episode"]["r"])
                ep_lengths.append(info["episode"]["l"])
                ep_success.append(float(info.get("is_success", False)))
        obs = next_obs
        t += args.envs

        if t >= args.learning_starts:
            for _ in range(args.utd * args.envs):
                for k, v in agent.update(t).items():
                    train_stats[k].append(v)

        if t >= next_log:
            next_log += LOG_EVERY
            for k, v in {**prim, **train_stats}.items():
                writer.add_scalar(k, np.mean(v), t)
            if ep_returns:
                writer.add_scalar("rollout/ep_rew_mean", np.mean(ep_returns), t)
                writer.add_scalar("rollout/ep_len_mean", np.mean(ep_lengths), t)
                writer.add_scalar("rollout/success_rate", np.mean(ep_success), t)
            fps = t / (time.time() - t0)
            writer.add_scalar("time/fps", fps, t)
            print(f"{t:7d} steps  fps {fps:4.1f}  success {np.mean(ep_success) if ep_success else 0:.2f}  "
                  f"reach {np.mean(prim['primitives/chosen_reach']):.2f}  "
                  f"alpha_s {np.mean(train_stats['train/alpha_s']) if train_stats else float('nan'):.3f}",
                  flush=True)
            prim.clear()
            train_stats.clear()

            if t >= next_eval:
                next_eval += args.eval_every
                r, n, s = evaluate(agent, eval_env, len(EVAL_SEEDS), deterministic=True)
                rs, ns, ss = evaluate(agent, eval_env, len(EVAL_SEEDS), deterministic=False)
                for k, v in zip(evals, (t, r, n, s, rs, ns, ss)):
                    evals[k].append(v)
                np.savez(out / "evaluations.npz", **{k: np.array(v) for k, v in evals.items()})
                writer.add_scalar("eval/success_rate", s.mean(), t)
                writer.add_scalar("eval/mean_reward", r.mean(), t)
                writer.add_scalar("eval/mean_ep_length", n.mean(), t)
                writer.add_scalar("eval_stochastic/success_rate", ss.mean(), t)
                writer.add_scalar("eval_stochastic/mean_reward", rs.mean(), t)
                writer.add_scalar("eval_stochastic/mean_ep_length", ns.mean(), t)
                print(f"  eval at {t}: success {s.mean():.2f}  reward {r.mean():.2f}  length {n.mean():.1f}  |  "
                    f"stochastic: success {ss.mean():.2f}  length {ns.mean():.1f}", flush=True)
                if (s.mean(), ss.mean(), r.mean()) > best:  # deterministic success, then stochastic, then reward
                    best = (s.mean(), ss.mean(), r.mean())
                    agent.save(out / "best_model.pt")

        if t >= next_ckpt:
            next_ckpt += CHECKPOINT_EVERY
            agent.save(out / f"hybrid_{t}_steps.pt")

    agent.save(out / "final.pt")
    writer.close()
    envs.close()
    eval_env.close()


if __name__ == "__main__":
    main()
