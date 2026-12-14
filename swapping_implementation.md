# Cube swapping in the youBot HRL

> Convention: **[confirmed]** = backed by actual outputs or data from the work. **[hypothesis]** = plausible explanation that was not verified. **[error]** = something done wrong and fixed.

---

## 0. Summary

**Goal.** Have the agent solve tasks where a cube's destination is occupied by another cube: move the obstructing one first (to its goal or to a free slot) and then place the second. The hard case is *swap*: two cubes exchanging their slots, which requires parking one in a free slot.

**Result.** A policy trained only on `swap` (run32, 60k steps, 4 cubes) solves unseen tasks across all four variants. Without an invalid-action mask, between 70% and 76%. With the mask, 100% across all four.

| Variant (4 cubes, seeds 20000-20049) | Unmasked | Masked | Mean length with mask (min) |
|---|---|---|---|
| swap | 0.76 (38/50) | 1.00 (50/50) | 15.2 (15) |
| occupied | 0.70 (35/50) | 1.00 (50/50) | 13.5 (12) |
| random | 0.70 (35/50) | 1.00 (50/50) | 12.1 (12) |
| fixed_goals | 0.76 (38/50) | 1.00 (50/50) | 12.0 (12) |

In `swap`, stochastic evaluation without a mask: 0.80 (40/50), mean length 20.0. With 50 episodes per cell, uncertainty is ±0.06 to ±0.07.

**Two caveats that must accompany any figure.**
1. The 1.00 is *policy + mask*. The mask uses the environment's own affordance (privileged simulator information: which cube is placed, whether one is held).
2. The agent does not learn to aim. With `--cube-heads` the head chooses *which cube* and the environment decides where to go. What it learns is the sequence: order, when to park, and when to release.

**What went wrong along the way (in one line).** Runs with traditional grasp heads and varied start positions did not take off (success 0.00 up to 150k steps). Diagnostics pointed to grasping rather than swap mechanics, and one head per cube solved it in under 10k steps.

### The runs

| Run | Cubes | Variant | Key flags | Outcome |
|---|---|---|---|---|
| run20 | 4 | occupied `--rearrange` | no best-of-K | success 0.00 up to 124k |
| run26 | 4 | fixed_goals | best-of-K 64, `--cand-std-scale 30` | eval 0.60 det. / 0.65 stoch. at 150k; takeoff ~22k |
| run27 | 2 | random | best-of-K | train 0.11-0.14 at 40k |
| run28 | 2 | occupied `--rearrange` | best-of-K | train 0.01-0.04 at 60k |
| run29 | 2 | occupied, no rearrange | best-of-K | train 0.00 up to 41k (truncated log) |
| run30 | 4 | swap `--rearrange` | best-of-K + 150 demos | 0.00 up to 59k (truncated log) |
| run31 | 4 | swap `--rearrange` | + staged curriculum + demos | 0.00 at 150k |
| **run32** | 4 | swap `--rearrange --cube-heads` | no best-of-K, no demos | **train 0.96; eval 0.75-0.80 at 60k** |
| run33 | 4 | swap `--rearrange --cube-heads --status-obs` | + reach no-op penalty | in progress |

---

## 1. Starting point

### 1.1 The project
MAPLE-style hierarchical reinforcement learning, with parameterized primitives, for KUKA youBot pick-and-place in MuJoCo. Each RL step executes one full primitive (RRT planning plus execution):

- `grasp(x, y, z, yaw)`: attaches the closest unplaced cube to `(x, y)` if within `SNAP_TOL` = 2 cm. Ignores z and yaw (uses simulator pose).
- `reach(x, y, z, yaw)`: moves the held cube to a destination. If the destination is within `REACH_SNAP` = 3 cm of the cube's goal, snaps to the exact goal.
- `open()`: opens the gripper.

Environment action: `[one_hot(choice), x, y, z, yaw]` (3 + 4 dimensions with a single grasp head).

### 1.2 The agent (`rl/hybrid_sac.py`)
- Task policy: softmax over primitives. Parameter policy: one tanh-Gaussian head per primitive.
- Critics Q1 and Q2 taking `[obs, one_hot(type), x]`. Two temperatures (`alpha_s` for primitive choice, `alpha_p` for parameters).
- Target choice entropy: `0.97·log(n_types)` at the start and `one_hot_factor·log(n_types)` afterwards.

### 1.3 Reward
`r = ΔΦ + 10 (all placed) − 0.1 (failed primitive) − 5 (dropped cube) − λ·(1 − aff)`, with λ = 1.
Φ = number of placed cubes (within `PLACE_TOL` = 1 cm of their goal) + `0.25 + 0.5·(1 − tanh(10·d))` for the held cube.

### 1.4 The starting commit: best-of-K
`HybridSAC._best_of_k`: for the chosen primitive it generates K parameter candidates (the mean plus K−1 samples with `cand_std_scale`), scores them with `min(Q1, Q2)`, and keeps the best. The last commit restricts it to `grasp`: `reach` and `open` use the actor's mean, because widely dispersed candidates find spurious maxima in `reach`. The actor is trained as before. The reason was the failure noted in the README: a unimodal Gaussian head aims *between* two cubes.

### 1.5 Task variants (`tasks/task_generator.py`)
Eight slots in two rows (`x` = 0.93 and 0.86; `y` = 0.26, 0.32, 0.38, 0.44), with 1 cm jitter on start positions.
- `nominal`, `random`, `fixed_goals`: no conflicts. In `fixed_goals` cubes start in the back row and goals are in the front row.
- `occupied`: a cube's goal is another cube's start slot (a chain, no cycle).
- `swap`: two cubes swap their slots (a cycle, requires parking).

`occupied` and `swap` were already in the generator but had never been tested with RL.

### 1.6 Prior baseline
Run26 (4 cubes, `fixed_goals`, best-of-K 64): took off around ~22k steps and reached eval 0.60 (deterministic) and 0.65 (stochastic) at 150k.

---

## 2. Swapping design

### 2.1 Concepts
- **Block**: a cube's goal is blocked if another cube (not held) is within `SLOT_TOL` = 3 cm of it.
- **Buffer**: a slot that is nobody's goal and has no cube on it.
- **Parking**: leaving a cube in a buffer to free another cube's goal.
- **Chain** (`occupied`): solved with the right ordering, without parking. **Cycle** (`swap`): requires parking a cube.

### 2.2 Scripted oracle (`tasks/ordering.py`, `plan_moves`)
Returns `[(cube, xy, is_park)]` in execution order: places any cube whose goal is free; if all are blocked (cycle), parks a cube *that blocks someone* in a free slot and continues. Parking a cube that blocks nobody could cause an infinite loop, so the blocker of `todo[0]` is chosen.

```python
import numpy as np
from youbot_pnp.tasks.task_generator import SLOTS

def plan_moves(cfg, cubes, tol=0.03, place_tol=0.01):
    """[(cube, xy, is_park)] in execution order; parks a cube in a free slot to break cycles"""
    pos = {c: np.asarray(cfg.starts[c][:2], float) for c in cubes}
    goal = {c: np.asarray(cfg.goals[c][:2], float) for c in cubes}
    near = lambda p, q: np.linalg.norm(p - q) < tol
    todo = [c for c in cubes if np.linalg.norm(pos[c] - goal[c]) >= place_tol]
    blocker = lambda c: next((o for o in cubes if o != c and near(pos[o], goal[c])), None)

    def free_slot():
        for s in SLOTS:
            if not any(near(pos[o], s) or near(goal[o], s) for o in cubes):
                return s
        raise RuntimeError("no free buffer slot")

    moves = []
    while todo:
        ready = [c for c in todo if blocker(c) is None]
        if ready:
            c = ready[0]; pos[c] = goal[c]; todo.remove(c)
            moves.append((c, goal[c], False))
        else:                          # all blocked -> there is a cycle: park a cube that blocks someone
            c = blocker(todo[0])
            s = free_slot(); pos[c] = s
            moves.append((c, s, True))
    return moves
```

### 2.3 Design decisions and rationale
| Decision | Rationale |
|---|---|
| `rearrange` flag enabling all new mechanics | Reproduce earlier runs and avoid breaking checkpoints (changes `obs_dim`). |
| `max_steps = 5·n_cubes + 3` (fixed) | A 4-cube swap needs 15 primitives (12 + 3 for parking) and the previous limit of 20 was tight. Fixed rather than computed from `plan_moves` so `time_obs` stays consistent across episodes. |
| `reach` with blocked goal snaps to the **nearest** free buffer, at **any distance** | The Gaussian `reach` head is unimodal: with two buffers 6 cm apart, the mean lands right in the middle. Since all buffers are equivalent, spatial precision is unnecessary. |
| Blocked `reach` affordance = 1 if any buffer exists | With a 3 cm tolerance and `scale = 10`, the penalty for aiming at the blocked goal was only 0.29. |
| `UNBLOCK_W = 0.1` term in the potential | Parking a blocker is progress: it frees another cube's goal. Placed inside Φ so it preserves potential-based shaping. |
| Expanded observation with a block flag per cube and an 8-slot free mask | The policy needs to see which goals are blocked and where buffers are available. |
| Curriculum that does not stack cubes | The original curriculum placed "already solved" cubes at their goal, which in `occupied`/`swap` is another cube's slot. |

---

## 3. Step-by-step implementation

### 3.1 Best-of-K fix (commit A, `hybrid_sac.py`)
**[error] Missing exploration in `reach` and `open`.** With `n_candidates > 1`, `_best_of_k` always replaced `reach` and `open` parameters with `tanh(mean)`, even when collecting data in stochastic mode. Only `grasp` kept exploring. **Fix**: pass `_best_of_k` the value `predict` had already computed (mean when deterministic, sample when stochastic).

```python
# predict
if self.n_candidates > 1:
    x_a = self._best_of_k(obs_t, a, mean, std, x_a)

# _best_of_k(self, obs_t, a, mean, std, x_default)
best[~is_grasp] = x_default[~is_grasp]
```

In deterministic mode the result is identical to before.

### 3.2 `reach` with alternative destinations (`rl/primitives.py`)
`Reach` takes `targets_of`: a function that, given the held cube, returns `(candidate_positions, snap_any)`. With `targets_of=None` it behaves as before.

```python
class Reach(Primitive):
    def __init__(self, *args, targets_of=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.targets_of = targets_of    # held cube -> (candidate positions, snap_any); None = old behaviour

    def _run(self, target):
        held = self.held()
        if held is not None and self.targets_of is not None:
            cands, snap_any = self.targets_of(held)
            d = [np.linalg.norm(c[:2] - target[:2]) for c in cands]
            if d and (snap_any or min(d) < REACH_SNAP):
                target = np.asarray(cands[int(np.argmin(d))], dtype=float)
            elif snap_any:
                return False            # goal blocked and no free slot: nothing to do
        elif held is not None and self.goal_of is not None:   # old behaviour
            goal = np.asarray(self.goal_of(held), dtype=float)
            if np.linalg.norm(goal[:2] - target[:2]) < REACH_SNAP:
                target = goal
        q_drop, _, q_app = self.task.grasp_sampler.find_valid_placement(
            target[:3], self.robot.get_arm_qpos(), held)
        if q_drop is None:
            return False
        self._lift()
        fp = FINGER_CLOSED if held else None
        return (self.task.execute_move(q_app, held, finger_pos=fp) and
                self.task.execute_move(q_drop, held, linear=True, finger_pos=fp))

    def _recover(self):
        pass                                   # don't open: that would drop the cube
```

The buffer's z (`CUBE_Z`) matters: without snapping, an arbitrary workspace z would leave the cube in mid-air.

**[unverified hypothesis with a dedicated test]** `find_valid_placement` only ignores the held cube, so `reach` onto an occupied goal should fail cleanly (without motion) due to collision with the occupying cube. Deduced from the planner code.

### 3.3 Changes in `rl/env.py` (`rearrange` flag)
1. **Constants**: `SLOT_TOL = 0.03`, `UNBLOCK_W = 0.1`, and import `SLOTS`.
2. **Constructor**: `rearrange=False` argument; `max_steps = 5·n_cubes + (3 if rearrange else 0)`; `targets_of=self._reach_targets if rearrange else None` in `Reach`; `obs_dim` adding `n_cubes + len(SLOTS)` when `rearrange` is enabled.
3. **Helpers**:

```python
def _blocker(self, cube, held):
    """another cube (not the one in the gripper) sitting on this cube's goal, or None"""
    g = np.asarray(self.cfg.goals[cube][:2])
    for o in self.cubes:
        if o in (cube, held):
            continue
        if np.linalg.norm(self.world.scene.cube_pos(o)[:2] - g) < SLOT_TOL:
            return o
    return None

def _buffer_mask(self):
    """(len(SLOTS),) bool: slots that are nobody's goal and have no cube on them"""
    pts = [np.asarray(self.cfg.goals[c][:2]) for c in self.cubes]
    pts += [self.world.scene.cube_pos(c)[:2] for c in self.cubes]
    d = np.linalg.norm(SLOTS[:, None, :] - np.array(pts)[None], axis=-1)
    return ~(d < SLOT_TOL).any(axis=1)

def _reach_targets(self, cube):
    """goal free -> ([goal], False); goal blocked -> (free buffer slots, True)"""
    goal = np.asarray(self.cfg.goals[cube], dtype=float)
    if self._blocker(cube, cube) is None:
        return [goal], False
    return [np.array([*s, CUBE_Z]) for s in SLOTS[self._buffer_mask()]], True
```

4. **Potential**: `phi += UNBLOCK_W · (number of cubes whose goal is free)` if `rearrange`.
5. **Observation**: a "my goal is blocked" flag per cube and the buffer mask, before the `time_obs` term.
6. **Curriculum**: first version that only moved cubes nobody was occupying to their goal. (Replaced in §6.1.)

### 3.4 Scripts and flags
- `train_hybrid.py`: `--rearrange` flag passed to `env_kwargs`.
- `watch_policy.py` and `analyze_failures.py` read `rearrange` (and later `cube_heads`, `status_obs`) from the run's `config.json`.
- `scripts/check_oracle_swap.py`: runs `plan_moves` with the real primitives (3 env steps per move).
- `scripts/check_rearrange_env.py`: quick check of `obs_dim`, blocks, and buffers.

### 3.5 Non-RL checks
| Check | Result |
|---|---|
| Oracle on `swap`, without `--rearrange` | 20/20 |
| Oracle on `swap`, with `--rearrange` | 20/20 |
| Oracle on `occupied`, with `--rearrange` | 20/20 |
| `check_rearrange_env.py` | obs `(55,) (55,)`; blocks `['cube_blue', None, 'cube_red', None]`; 2 free buffers |

The first result (without `--rearrange`) validates the primitives and parking in a free slot. The others validate the new mechanics.

---

## 4. Training runs that did not learn

### 4.1 run20: `occupied`, 4 cubes, `--rearrange`
Success 0.00 over 124k steps. **[my error]** The command I used was an ad-hoc recipe without best-of-K, not the best run's recipe. Therefore, it was not a valid comparison against run26.

### 4.2 run27, run28, run29: 2 cubes (best-of-K 64, `--cand-std-scale 30`)
| Run | Task | Outcome |
|---|---|---|
| run27 | `random`, no rearrange | takes off around 36-39k; train 0.11-0.14 at 40k |
| run28 | `occupied`, `--rearrange` | train 0.01-0.04 over 60k, no takeoff |
| run29 | `occupied`, no rearrange | train 0.00 up to 41k (truncated log) |

Reading **[confirmed]** from the oracle's reward trace (2 cubes, `occupied`): +12.10 in 6 steps, vs. −6.00 doing nothing, with `aff` 1.00 on every step. The reward is well-aligned. Placing the first cube adds little (+0.26 on open) and almost all reward (+10.26) arrives upon completing all cubes: sparse reward for tasks with mandatory ordering.

Run28 and run29 did not allow any conclusion about swap: they changed both task and mechanics at once. From this point on, it was decided to **run all tests with 4 cubes** to avoid mixing results.

### 4.3 run30: `swap`, 4 cubes, `--rearrange`, 150 demonstrations
Added seeding the replay buffer with oracle solutions (RLPD-style), with `--demo-episodes` and `collect_demos` in `train_hybrid.py`: 15 transitions per episode, 2,250 total, solved episodes only. Outcome: success 0.00 up to 59k steps (truncated log, mean fps 0.6, likely due to laptop sleep).

**[my error]** The demo seed offset (10,000) overlapped with evaluation seeds (10000-10019). It did not affect run30 (did not learn) or run32 (no demos), but another offset—such as 50,000—must be used if reused. Also, `collect_demos` assumes `grasp_heads == 1`, so it is incompatible with `--cube-heads`.

### 4.4 run31: `swap`, 4 cubes, demos + staged curriculum
Success 0.00 at 150k steps (eval 0.00, reward −6.38, length 23.0). Neither demos nor the fixed curriculum (§6.1) unlocked learning.

---

## 5. Diagnostics that narrowed down the cause

### 5.1 Curriculum without a ramp
`scripts/check_curriculum.py` (200 resets per variant), in `(moves, parks)` pairs:

| Variant | Distribution |
|---|---|
| fixed_goals | (1,0): 41 · (2,0): 42 · (3,0): 56 · (4,0): 61 |
| occupied | (1,0): 23 · (2,0): 46 · (3,0): 51 · (4,0): 80 |
| swap (before) | (3,1): 26 · (4,1): 79 · (5,1): 95 |

**[confirmed]** In `swap` the swapped pair can never be left "already solved," so every episode required parking and relocating. There were no easy 1-cube episodes like those that let `fixed_goals` take off.

### 5.2 Which primitive fails: run26 vs. run30 (TensorBoard, at 55k steps)
| Metric | run26 (fixed) | run30 (swap) |
|---|---|---|
| `success_grasp` | 0.34 | **0.07** |
| `success_reach` | 0.98 | 0.93 |
| `success_open` | 1.00 | 1.00 |
| `aff` | 0.71 | 0.45 |
| `train/q_mean` | −4.8 (rising) | −30.9 (flat) |

**[confirmed]** The bottleneck was grasping, not parking or swapping: when the agent manages to hold a cube, `reach` and `open` work well.

### 5.3 Observations
Positions already come normalized over ~0.6-0.7 m, and the 2 cm snap is about 0.06 units: scale was not the issue. The structural difference: in `fixed_goals` cube x has std 0.01 (a single row) and goal features have std 0, so the agent only aims at 4 fixed points. In `swap` cubes are spread across 8 slots and must be read from the observation.

### 5.4 Behavioral cloning (`scripts/bc_check.py`)
Trains only the actor's grasp head, supervised, with no RL or simulation steps.

| Label | Variant | Test within 2 cm | Test median |
|---|---|---|---|
| "first cube in plan" (1,200 samples) | fixed_goals | 0.88 | 0.7-0.8 cm |
| "first cube in plan" (1,200 samples) | swap | 0.25 | 3.8-4.1 cm (train 1.00: memorizes) |
| "cube 0" (1,200 samples) | fixed_goals | 1.00 | 0.2 cm |
| "cube 0" (1,200 samples) | swap | 0.99-1.00 | 0.5 cm |
| "cube 0" (4,000 samples) | swap | 1.00 | 0.3-0.4 cm |

**[confirmed]** Locating cubes is trivial for the network, even in `swap`. The gap on the first label mixed localization with deciding which cube to move first.

**[hypothesis, best fitting]** The problem is learning to aim *through the critic*: with `--best-of-k 64 --cand-std-scale 30` grasp candidates cover almost the entire workspace and Q must learn the observation-(x, y) relationship at 2 cm resolution. In `fixed_goals` memorizing 4 points suffices.

---

## 6. The solution: one grasp head per cube (`--cube-heads`)

### 6.1 Staged curriculum (kept in all subsequent runs)
With `rearrange`, the episode starts from an intermediate state of the oracle's plan: the first moves of `plan_moves` are executed and the episode is handed over from there. Histogram after the change (200 resets, `swap`): (1,0): 34 · (2,0): 31 · (3,1): 40 · (4,1): 44 · (5,1): 51.

```python
if self.curriculum:
    if self.rearrange:   # start from an intermediate state of the scripted solution
        moves = plan_moves(self.cfg, self.cubes)
        if moves:
            k = int(self.np_random.integers(1, len(moves) + 1))      # moves still to do
            for cube, xy, _ in moves[:len(moves) - k]:
                self.cfg.starts[cube] = (float(xy[0]), float(xy[1]), 0.0)
    else:                # unchanged: only k cubes still need to be moved
        ...
```

### 6.2 Idea
Grasp head `i` grasps cube `i`, and the parameter is just a ±1 cm offset within the 2 cm snap. `reach` always goes to the goal, or to the first free slot if blocked. The problem becomes discrete (with 4 cubes, 6 choices: 4 grasp, reach, open). The critic distinguishes the head (`critic_per_head`): each grasp head is its own "type" for Q.

### 6.3 Changes
**`rl/env.py`**: `cube_heads=False` argument (forces `grasp_heads = n_cubes`); in `step`, `target = self._object_centric_target(...)`; and `info["target"]` with the executed target:

```python
def _object_centric_target(self, name, choice, p, target):
    """cube_heads: the head chooses WHICH cube (offset of +-1 cm, inside the 2 cm snap); reach goes to
    the goal, or to a free slot if the goal is blocked"""
    if name == "grasp":
        pos = self.world.scene.cube_pos(self.cubes[choice])
        return np.array([pos[0] + 0.01 * p[0], pos[1] + 0.01 * p[1], pos[2], target[3]])
    if name == "reach":
        held = self._held_cube()
        if held is not None:
            cands, _ = self._reach_targets(held)
            if len(cands):
                return np.array([*cands[0][:3], target[3]])
    return target
```

Note: with `cube_heads`, `reach` uses `cands[0]` (the first free slot in `SLOTS` order), not the nearest one, and its parameters are ignored.

**`rl/hybrid_sac.py`**: `critic_per_head` argument; `self.kinds` (each grasp head with its own name, `grasp0`, `grasp1`...), `self.types` and `self.type_map` derived from `kinds`; `random_action` and the `train/pi_{t}` log use `kinds`; `save`/`load` store `critic_per_head`.

**`scripts/train_hybrid.py`**: `--cube-heads` flag (sets `args.grasp_heads = args.cubes` before writing `config.json`), `cube_heads` in `env_kwargs`, and `critic_per_head=args.cube_heads`.

### 6.4 Bugs during rollout
- **[error] `SyntaxError: unmatched ']'`** in `hybrid_sac.py` (line 178, `random_action`): while editing, the opening bracket of the list of lists was lost. Must be `groups = [[i for i, k in enumerate(self.kinds) if k == t] for t in self.types]`.
- **[error] Misleading log**: `train/pi_{t}` still used `prim_names` and `p == t`, which does not match `grasp0..3` names, so `pi_grasp` would have logged 0 silently. Changed to `kinds`.

---

## 7. Run32: the main result

```bash
python youbot_pnp/scripts/train_hybrid.py --cubes 4 --variant swap --rearrange --cube-heads --curriculum --envs 4 \
    --reward-scale 5 --high-ent-steps 10000 --no-backup-entropy --time-obs --snap-grasp-aff \
    --seed 0 --steps 60000 --name run32_4c_swap_cubeheads
```

No best-of-K, no demos. About 3.4 fps (≈ 5 h).

**Early smoke check**: at 1,000 steps, with nearly random actions, training success was already 0.09 (0.00 in all previous runs).

**Curve [confirmed]**: training success 0.51 at 10k, 0.70 at 20k, 0.92 at 30k, 0.96 at 60k. Deterministic eval: 0.00 (10k), 0.15 (20k), 0.40 (30k), 0.55 (40k), 0.75 (45k), 0.80 (55k), 0.75 (60k). Stochastic: 0.05 (10k), 0.25 (20k), 0.65 (30k), 0.85 (40k), 0.95 (55k), 0.85 (60k).

**Evaluation on 50 new seeds (20000-20049)**, with `scripts/eval_policy.py`: deterministic 0.76 (38/50), mean length 18.1; stochastic 0.80 (40/50), length 20.0. All 38 solutions parked at least once, and the 12 failures did too.

**Viewer (`watch_policy.py`)**: in solved episodes the sequence matches expectations: grasp one cube of the blocked pair, `reach (park)` to a free slot, place the other two, and at the end the parked cube and its partner. 15 steps, the minimum possible.

### Fixes in `watch_policy.py`
- **[error]** Did not pass `cube_heads` to the environment, so it did not reproduce the run.
- **[error]** Printed the policy's raw target, not the executed one (now uses `info["target"]`).
- `--cubes` and `--variant` default to values from the run's `config.json`, and seeds 20000+ are recommended (`best_model` was chosen on 10000-10019).
- **Segmentation fault** when closing the viewer on Wayland, after printing results: harmless. `os._exit(0)` at the end was proposed.

---

## 8. Residual failures in run32 and how they were diagnosed

Using `eval_policy.py` (run-length compressed sequences, `!` marking a failed primitive), the 12 seeds that failed in deterministic evaluation were analyzed: 20004, 20005, 20006, 20019, 20021, 20023, 20025, 20028, 20033, 20039, 20040, 20041.

### 8.1 Patterns [confirmed]
1. **`reach` loop (11 of the 12 sequences).** After placing a cube, the policy repeats `reach` 2 to 16 times with `success True` instead of releasing. That `reach` had `aff 1.00` and reward −0.00, so it cost nothing. The cube was placed properly: the following `open` gave the same reward (+0.27) as a normal placement.
2. **Tie between `reach` and `open`.** In the viewer's `p:` lines (seed 20004), during repeated `reach` calls `reach` was 0.43-0.45 and `open` 0.40-0.42. Deterministic `argmax` picked `reach`, and the tie broke only at the end (step 17, when `reach` drops to 0.39).
3. **Repeated grasps on an already-placed cube (20021, 20025 and, after fixing the loop, 20004, 20033 and 20039).** They appear as `grasp[yellow]! x14`: all fail. They have `aff 0.05` and −1.05 reward per step, yet the policy repeats them. The probability of the placed cube rises from 0.38 to 0.83 over retries, while the remaining cube's drops toward 0.00. **[hypothesis]** The policy learned "after a failed grasp, retry the same cube," which is often right during training.
4. **One isolated case (20041):** `grasp[blue] | open` without `reach`, dropping the cube in mid-air. `open` has affordance 1 solely because a cube is in hand.

**Discarded hypothesis [confirmed]:** that "placed" cubes were inaccurate. `cm to goal` showed 0.1-0.4 cm on placed cubes, and 6-9 cm on the remaining one.

### 8.2 Likely cause of the tie: the entropy target
`train/entropy_s` tracks `train/target_entropy_s` in both runs. With `--cube-heads` types go from 3 to 6, and the target `0.5·log(n_types)` rises from 0.549 (run26) to **0.896** (run32). **[hypothesis]** That entropy forces spreading probability across nearly equivalent actions and manufactures ties like `reach` vs. `open`. Untested fix: `--one-hot-factor 0.3` (0.54 nats with 6 types, the same absolute target as run26). Final `alpha_s` was 2.28 in run32 and 3.29 in run26.

### 8.3 No-op `reach` penalty
In `_affordance`, a `reach` whose destination already holds the held cube (within `PLACE_TOL`) returns affordance 0, costing −1.0 per step (`LAMBDA·(1 − aff)`), or −5 with `--reward-scale 5`. The observation does not change, so it can be checked on an already-trained checkpoint. Final version:

```python
def _affordance(self, name, target):
    held = self._held_cube()
    if name == "grasp":
        keypoints = [] if held else [self.world.scene.cube_pos(c) for c in self._unplaced()]
        if self.snap_grasp_aff:
            return aff_score(name, target, keypoints, tol=SNAP_TOL, scale=GRASP_AFF_SCALE)
        return aff_score(name, target, keypoints)
    if name == "reach":
        if held is None:
            return 0.0
        if self.rearrange:
            cands, snap_any = self._reach_targets(held)
            if len(cands):   # the held cube is already on the slot this reach would go to: nothing to do
                dest = min(cands, key=lambda c: np.linalg.norm(c[:2] - target[:2]))
                if np.linalg.norm(self.world.scene.cube_pos(held)[:2] - dest[:2]) < PLACE_TOL:
                    return 0.0
            if snap_any:                       # goal blocked: any free slot is fine
                return 1.0 if len(cands) else 0.0
            return aff_score(name, target, cands, tol=REACH_SNAP)
        return aff_score(name, target, [self.cfg.goals[held]], tol=REACH_SNAP)
    return 1.0 if held else 0.0                   # open: useful only when holding a cube
```

### 8.4 The indentation bug [error]
The `if name == "reach":` block was left **indented inside `if name == "grasp":`**, after its `return`: dead code. A `reach` fell straight through to `return 1.0 if held else 0.0` and was always 1 whenever holding a cube. It was spotted because `--mask-noop` never triggered (`masked 0` across all 12 seeds) and no action showed the `[noop]` tag. `scripts/check_noop_aff.py` confirmed it: second `reach` with affordance 1.0 and reward −0.0 (expected 0.0 and −1.0). After fixing indentation: affordance 0.0 and reward −1.0.

**Run32 is unaffected**: it trained on an earlier version of the file where the block was properly indented, though still without the penalty line. The bug affected later runs, including run33, and runs without `--rearrange`, which lacked the final return for the non-`rearrange` case.

### 8.5 Mask for no-op `reach` only
With the environment fixed, `eval_policy.py --mask-noop` on the 12 seeds: **8 of 12 are solved** (0.67), with 1 or 2 forced actions per episode. 20004, 20025, 20033, and 20039 remain, all stuck in repeated grasps of an already-placed cube (pattern 3).

### 8.6 Correction of a hypothesis of mine
I said stochastic mode would break the loop. It gave 0.80 vs. 0.76 across 50 seeds (two episodes, within noise) and a longer mean length (20.0 vs. 18.1). **Not confirmed.**

---

## 9. Invalid-action mask (`rl/masking.py`)

Generalizes the earlier mask: any choice with affordance below 0.5 is discarded (logit −∞) and the best remaining one is chosen. Discards grasping an already-placed cube, a no-op `reach`, an `open` with an empty hand, etc. It is deterministic and does not apply best-of-K (run32 did not use it).

```python
def masked_action(env, agent, obs, threshold=0.5):
    """deterministic action of `agent` restricted to the valid primitives -> (action, changed)"""
    with torch.no_grad():
        logits, mean, _ = agent.policy(torch.as_tensor(obs[None], dtype=torch.float32))
    logits, x = logits[0].clone(), torch.tanh(mean[0]).numpy()      # x: one parameter set per choice
    best = int(torch.argmax(logits))
    for c in range(env.n_prim):
        tgt = env._to_workspace(x[c])
        if env.cube_heads:
            tgt = env._object_centric_target(env.prim_names[c], c, x[c], tgt)
        if env._affordance(env.prim_names[c], tgt) < threshold:
            logits[c] = -float("inf")
    c = int(torch.argmax(logits)) if torch.isfinite(logits).any() else best   # nothing valid: keep the policy's choice
    return np.concatenate([np.eye(env.n_prim, dtype=np.float32)[c], x[c]]), c != best
```

Used with `--mask-invalid` in `eval_policy.py` and `watch_policy.py`.

### 9.1 Results [confirmed]
See the summary table (§0). Two observations:
- **Unmasked failure is similar across all four variants** (24-30%). Not specific to swap: it is the same habit of repeating invalid actions.
- **In `occupied`, 21 of 50 solutions parked even though it wasn't needed** (a chain's optimal plan does not park). That costs 3 extra steps, and 21 × 3 / 50 ≈ 1.3 matches 13.5 − 12. **[hypothesis]** The policy solves `occupied` with the rule "if my goal is blocked, park," learned in `swap`, rather than topological ordering.

### 9.2 How to present the figure
- Always both columns (with and without mask).
- 1.00 is policy + mask, and the mask uses privileged simulator information.
- Single training seed, simulation, 50 episodes per cell (±0.06).
- Uncontrolled comparison with run26: different action space (per-cube heads), different seed, and run26's eval was 20 internal tasks at 150k steps.

---

## 10. Run33 (in progress): state flags in the observation

**Idea.** What the mask knows and the policy does not: which cubes are already on their goal and whether a `reach` would do nothing. Currently the policy would have to deduce that by comparing positions to 1 cm precision (0.03 in normalized units). Adds 5 flags (one per cube, "is on its goal," plus one for "a `reach` now would do nothing"): `obs_dim` goes from 56 to 61 with `--time-obs`. **[hypothesis]** That will be enough to drop the mask; no guarantee.

```python
# env.py: status_obs=False argument in __init__, and
obs_dim = (9 * n_cubes + 7 + (n_cubes + len(SLOTS) if rearrange else 0)
           + (n_cubes + 1 if status_obs else 0) + int(time_obs))

def _reach_is_noop(self, held):
    cands, _ = self._reach_targets(held)
    return len(cands) > 0 and np.linalg.norm(self.world.scene.cube_pos(held)[:2] - cands[0][:2]) < PLACE_TOL

# in _obs, before the time_obs block
if self.status_obs:
    obs += [float(np.linalg.norm(scene.cube_pos(c) - np.asarray(self.cfg.goals[c])) < PLACE_TOL) for c in self.cubes]
    obs += [float(held is not None and self._reach_is_noop(held))]
```

Also: `--status-obs` flag in `train_hybrid.py` (passed to `env_kwargs`), and `status_obs` read from `config.json` in `eval_policy.py`, `watch_policy.py`, and `analyze_failures.py`.

```bash
nohup python youbot_pnp/scripts/train_hybrid.py --cubes 4 --variant swap --rearrange --cube-heads --status-obs --curriculum --envs 4 \
    --reward-scale 5 --high-ent-steps 10000 --no-backup-entropy --time-obs --snap-grasp-aff \
    --seed 0 --steps 60000 --name run33_4c_swap_status > runs/run33.log 2>&1 &
```

**Two changes at once** relative to run32: the state flags and the no-op `reach` penalty (already in `env.py`, which run32 lacked). If the goal is simply a working policy without a mask, attribution matters less.

**How to decide (same seed set, unmasked):**
```bash
python youbot_pnp/scripts/eval_policy.py runs/run33_4c_swap_status/best_model.pt --episodes 50 --seed 20000 2>&1 | grep -v "Executing\|Found\|Info:\|nanobind\|leaked" | tail -2
```
- Around 0.9 or higher: information was the bottleneck.
- Around 0.76: failure is not perceptual. Next step: train with the mask on (touches `hybrid_sac.py`, very invasive: must store the mask in replay for the critic target).

---

## 11. Bugs and fixes

| What failed | Why | How it was fixed |
|---|---|---|
| `ModuleNotFoundError: youbot_pnp` | Ran with system `python3` instead of the `hrl` conda env | `conda activate hrl`; editable package install |
| `NameError: rearrange` | `max_steps` already used `rearrange`, but it was missing from `__init__` signature | Add `rearrange=False` and `self.rearrange` |
| Patches against wrong `env.py` | Initially only `main`'s could be read; `sac-hybrid` branch had `grasp_heads`, `primitive_names`, and `info["choice"]` | Paste the branch's `env.py` and adjust anchor points |
| `reach` and `open` without exploration under best-of-K | `_best_of_k` always replaced them with `tanh(mean)` | Pass `x_default` (see §3.1) |
| `SyntaxError: unmatched ']'` | Lost bracket in `random_action` | Restore `[[ ... ]]` |
| `pi_grasp` log always 0 with `--cube-heads` | Still used `prim_names` and `p == t` | Use `kinds` |
| Run20 failed to learn | Ad-hoc recipe without best-of-K, plus task and mechanics changed together | Use the exact command from the best run |
| Runs 27-29 inconclusive | Changed two things at once; 2 cubes and 4 cubes mixed | All runs with 4 cubes and one change per experiment |
| Curriculum without a ramp on `swap` | Swapped pair could never be left solved | Staged curriculum from oracle plan (§6.1) |
| Runs 28-31 failed to take off | Grasping through critic with best-of-K over 8 slots (best-supported hypothesis, §5) | `--cube-heads` + `critic_per_head` |
| Demo seeds overlapping eval seeds | `DEMO_SEED_OFFSET = 10_000` collides with 10000-10019 | Use another offset (e.g., 50,000); did not affect any reported result |
| `watch_policy.py` did not reproduce run32 | Missing `cube_heads` in env, raw target printed, incompatible default `--cubes` and `--variant` | Read from `config.json`, `info["target"]`, per-cube labels, and `(park)` |
| `eval_policy.py`: `NameError` (`seed`, `held`) and `SyntaxWarning` | Variables defined after use; `\|` inside a docstring | Reorder; `r` prefix on docstring |
| `_affordance`: `reach` always affordance 1 | Block indented inside `grasp` (dead code) | Fix indentation and add `return` for non-`rearrange` case (§8.4) |
| `cm to goal` line printed before its seed | Order of `print` calls | Reorder |
| Truncated logs | Terminal closed; `tmux` not installed; mean fps counted laptop sleep | `nohup ... &`, `tee`, logs in `runs/` |
| Segfault closing viewer | MuJoCo viewer teardown on Wayland, after printing | Harmless; `os._exit(0)` at end |
| `nanobind: leaked N instances` | OMPL warning on exit | Harmless; filtered with `grep -v` |

### Discarded hypotheses
- **Observation scale**: already normalized and 2 cm snap is 0.06 units.
- **Curriculum as main cause**: a real issue (§5.1), but fixing it did not unlock learning (run31).
- **Actor unable to locate cubes**: behavioral cloning ruled this out (§5.4).
- **Imprecise placement**: placed cubes were within 0.1-0.4 cm.
- **"Stochastic mode breaks loops"**: not confirmed (§8.6).
- **Grasp snapping to nearest cube at any distance**: proposal dropped before testing; with cubes 6-7 cm apart it barely expands the current ±2 cm snap.

---

## 12. Lessons

1. **Validate mechanics with an oracle before training.** Checks with `plan_moves` (20/20) ruled out primitive and environment bugs before spending CPU hours.
2. **One change per experiment.** Run28 vs. run29 mixed task and mechanics and taught nothing.
3. **Check which primitive fails** (`success_grasp`, `success_reach`, `success_open`) before touching the reward.
4. **Cheap supervised diagnostics** (behavioral cloning) to rule out hypotheses without running RL.
5. **Read failed episode sequences.** Success rate hid that 90% of failures were the same loop.
6. **A no-op action should cost something**, and watch out for the entropy target growing with the number of action types.
7. **Select `best_model` on one set of seeds and evaluate on another** (here 10000-10019 and 20000+).
8. **State the mask** and always report figures with and without it.
9. **Save logs from the start** (`tee` or `nohup`), and don't combine long runs with heavy diagnostics.
10. **Review every pasted code patch**: two bugs in this story (`_affordance` indentation and `random_action` bracket) were editing mistakes, not design flaws.

---

## 13. Reference commands

```bash
# non-RL checks
python youbot_pnp/scripts/check_oracle_swap.py --cubes 4 --variant swap --episodes 20 --rearrange
python youbot_pnp/scripts/check_rearrange_env.py
python youbot_pnp/scripts/check_noop_aff.py

# training (run32)
python youbot_pnp/scripts/train_hybrid.py --cubes 4 --variant swap --rearrange --cube-heads --curriculum --envs 4 \
    --reward-scale 5 --high-ent-steps 10000 --no-backup-entropy --time-obs --snap-grasp-aff \
    --seed 0 --steps 60000 --name run32_4c_swap_cubeheads

# evaluation on unseen seeds (with and without mask; another variant via --variant)
python youbot_pnp/scripts/eval_policy.py runs/<run>/best_model.pt --episodes 50 --seed 20000 [--mask-invalid] [--variant occupied]
python youbot_pnp/scripts/eval_policy.py runs/<run>/best_model.pt --seeds 20004 20005 [--mask-noop]

# viewer
python youbot_pnp/scripts/watch_policy.py runs/<run>/best_model.pt --episodes 3 --seed 20025 [--mask-invalid]

# compare curves across runs
python youbot_pnp/scripts/compare_runs.py <run_a> <run_b> --steps 10000 30000 55000
```

OMPL warnings are filtered with `2>&1 | grep -v "Executing\|Found\|Info:\|nanobind\|leaked"`.

---

## 14. Open items

1. **Run33 outcome**: evaluate unmasked on seeds 20000-20049 and compare against 0.76 (§10).
2. **Decide** between training with the mask on (more invasive) or wrapping up swap with the two result columns.
3. **`mixed` variant**: a mix of `fixed_goals`, `occupied`, and `swap` per episode, so the policy learns topological ordering on `occupied` instead of over-parking.
4. **Other training seeds**: all work so far uses `--seed 0`.
5. **`--one-hot-factor 0.3`**: the entropy-target fix (§8.2) remains untested.
6. **`UNBLOCK_W` and `open` after parking**: that `open` gets −0.3 to −0.5 immediate reward (losing the holding bonus and gaining only +0.1 unblocking), making it the only `open` with negative reward. The policy does it anyway, though a future run might raise `UNBLOCK_W`.
7. **Demos with `--cube-heads`**: `collect_demos` doesn't support it and its seed offset collides with evaluation (§4.3).
8. **Clean baseline vs. run26**: evaluate both on the same seeds and training step count.
9. **Commit and tag** current state (`git tag swap-run32-mask`) so we can return to this point.

---

## Appendix A: touched files

**Modified**: `rl/hybrid_sac.py` (best-of-K with `x_default`, `kinds`, `critic_per_head`), `rl/primitives.py` (`Reach` with `targets_of`), `rl/env.py` (`rearrange`, `cube_heads`, `status_obs`, helpers, curriculum, affordance, potential, observation, `info["target"]`), `scripts/train_hybrid.py` (`--rearrange`, `--demo-episodes`, `--cube-heads`, `--status-obs`), `scripts/watch_policy.py`, `scripts/analyze_failures.py` (reading flags from `config.json`).

**New**: `tasks/ordering.py`, `rl/masking.py`, `scripts/eval_policy.py`, `scripts/check_oracle_swap.py`, `scripts/check_rearrange_env.py`, `scripts/check_reward_trace.py`, `scripts/check_curriculum.py`, `scripts/bc_check.py`, `scripts/compare_runs.py`, `scripts/check_noop_aff.py`.

## Appendix B: what each script is for

| Script | Question it answers |
|---|---|
| `check_oracle_swap.py` | Do the real primitives solve the oracle's plan? (20/20 on swap and occupied) |
| `check_rearrange_env.py` | Are `obs_dim`, blocks, and buffers as expected? |
| `check_reward_trace.py` | Does the oracle earn clearly more reward than doing nothing? |
| `check_curriculum.py` | How difficult are the episodes generated by the curriculum? |
| `bc_check.py` | Can the actor learn to aim at a cube under direct supervision? |
| `compare_runs.py` | How do two runs differ at the same steps (per primitive)? |
| `check_noop_aff.py` | Does a redundant `reach` have affordance 0 and reward ≈ −1? |
| `eval_policy.py` | How many unseen tasks does the model solve, with or without mask, and how do they fail? |
| `watch_policy.py` | What does the policy do in the viewer, step by step? |