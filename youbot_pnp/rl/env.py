import gymnasium as gym
from gymnasium import spaces
import numpy as np

from youbot_pnp.fsm.pick_and_place_fsm import finger_contacts
from youbot_pnp.planners.motion_planner import MotionPlanner
from youbot_pnp.rl.primitives import Grasp, Reach, Open, REACH_SNAP, SNAP_TOL
from youbot_pnp.robot.robot import FINGER_OPEN
from youbot_pnp.scene.scene import CUBES, CUBE_HALF_SIZE, TABLE_TOP, CUBE_Z
from youbot_pnp.tasks.ordering import plan_moves
from youbot_pnp.tasks.pick_and_place import PickAndPlace
from youbot_pnp.tasks.task_generator import generate_task
from youbot_pnp.utils.kinematics_solver import KinematicsSolver
from youbot_pnp.world import World
from youbot_pnp.rl.affordance import aff_score
from youbot_pnp.tasks.task_generator import SLOTS


LAMBDA = 1.0
GRASP_AFF_SCALE = 50.0  # 1/m: with snap_grasp_aff, how fast the grasp affordance drops outside the snap
PLACE_TOL = 0.01
SLOT_TOL = 0.03    # m: a goal counts as blocked / a slot as occupied if a cube is within 3 cm
UNBLOCK_W = 0.1    # potential bonus per cube whose goal is free
WS_LOW, WS_HIGH = np.array([0.82, 0.22, CUBE_Z]), np.array([0.98, 0.48, 0.16])    # actions
OBS_LOW, OBS_HIGH = np.array([0.40, 0.00, 0.10]), np.array([1.00, 0.70, 0.60])  # observations


def primitive_names(grasp_heads=1):
    """discrete choices of the hybrid policy: all grasp heads run the same grasp primitive"""
    return ["grasp"] * grasp_heads + ["reach", "open"]


class YouBotPnPEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, n_cubes=1, variant="random", curriculum=False, time_obs=False, snap_grasp_aff=False,
                 grasp_heads=1, rearrange=False, cube_heads=False, status_obs=False):
        self.status_obs = status_obs
        self.cubes = CUBES[:n_cubes]
        self.cube_heads = cube_heads   # grasp head i <-> cube i; reach ignores its parameters
        if cube_heads:
            grasp_heads = n_cubes
        self.variant = variant
        self.curriculum = curriculum
        self.time_obs = time_obs  # append n_steps / max_steps to the observation
        self.snap_grasp_aff = snap_grasp_aff  # grasp affordance 1 inside the snap, steep drop outside
        self.rearrange = rearrange   # occupied/swap: blocked goals, parking in free slots
        self.max_steps = 5 * n_cubes + (3 if rearrange else 0)   # +3: one parking move
        self.world = World()
        robot = self.world.robot
        self.kin = KinematicsSolver(robot)
        self.task = PickAndPlace(robot, MotionPlanner(robot), self.kin)
        goal_of = lambda c: self.cfg.goals[c]
        self.primitives = {
            "grasp": Grasp(self.task, self.cubes, self._unplaced, self._held_cube, lift=True, goal_of=goal_of),
            "reach": Reach(self.task, self.cubes, self._unplaced, self._held_cube, lift=True, goal_of=goal_of,
                           targets_of=self._reach_targets if rearrange else None),
            "open":  Open(self.task, self.cubes, self._unplaced, self._held_cube, lift=True, goal_of=goal_of),
        }

        self.prim_names = primitive_names(grasp_heads)  # discrete choices, e.g. grasp x3, reach, open
        self.n_prim = len(self.prim_names)
        self.action_space = spaces.Box(-1.0, 1.0, (self.n_prim + 4,), np.float32)
        obs_dim = (9 * n_cubes + 7 + (n_cubes + len(SLOTS) if rearrange else 0)
                   + (n_cubes + 1 if status_obs else 0) + int(time_obs))
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.rearrange = rearrange   # occupied/swap: blocked goals, parking in free slots

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        task_seed = int(self.np_random.integers(2**31))
        self.cfg = generate_task(task_seed, self.variant, cubes=self.cubes)
        if self.curriculum:
            if self.rearrange:   # start from an intermediate state of the scripted solution
                moves = plan_moves(self.cfg, self.cubes)
                if moves:
                    k = int(self.np_random.integers(1, len(moves) + 1))      # moves still to do
                    for cube, xy, _ in moves[:len(moves) - k]:
                        self.cfg.starts[cube] = (float(xy[0]), float(xy[1]), 0.0)
            else:                # unchanged: only k cubes still need to be moved
                k = int(self.np_random.integers(1, len(self.cubes) + 1))
                for cube in self.np_random.permutation(self.cubes)[k:]:
                    gx, gy, _ = self.cfg.goals[cube]
                    taken = any(np.hypot(sx - gx, sy - gy) < SLOT_TOL
                                for o, (sx, sy, _) in self.cfg.starts.items() if o != cube)
                    if not taken:
                        self.cfg.starts[cube] = (gx, gy, 0.0)
        self.world.reset(self.cfg)
        self._park_unused_cubes()
        self.task.run_for(0.5)
        self.n_steps, self.last_success = 0, True
        self._grasp_xy = None
        self.prev_phi = self._potential()
        return self._obs(), {} # returns first obs

    def step(self, action):
        # runs one whole primitive and returns the result
        action = np.clip(action, -1, 1)
        choice = int(np.argmax(action[:self.n_prim]))  # which head; several heads can run the same primitive
        name = self.prim_names[choice]
        target = self._to_workspace(action[self.n_prim:])  # map p1-p4 to x, y, z, yaw
        if self.cube_heads:
            target = self._object_centric_target(name, choice, action[self.n_prim:], target)

        aff = self._affordance(name, target)          # before the robot moves
        success, sim_time = self.primitives[name].execute(target)
        if name == "grasp" and success:     # remember where the cube was picked up
            h = self._held_cube()
            self._grasp_xy = None if h is None else self.world.scene.cube_pos(h)[:2].copy()

        self.n_steps += 1
        self.last_success = success
        reward = self._task_reward(success) - LAMBDA * (1 - aff)
        terminated = self._all_placed() or self._cube_lost()
        truncated = self.n_steps >= self.max_steps
        info = {"primitive": name, "choice": choice, "success": success, "aff": aff, "sim_time": sim_time,
                "is_success": self._all_placed(), "target": target[:3].copy()}
        return self._obs(), reward, terminated, truncated, info

    def _is_placed(self, cube):
        close = np.linalg.norm(self.world.scene.cube_pos(cube) - self.cfg.goals[cube]) < PLACE_TOL
        return close and not all(finger_contacts(self.world.robot, cube))

    def _park_unused_cubes(self):
        for i, cube in enumerate(CUBES[len(self.cubes):]):
            self.world.scene.place_cube(cube, -1.0, 0.1 * i, 0.0, z=CUBE_HALF_SIZE + 0.001)

    def _to_workspace(self, p):
        xyz = WS_LOW + (p[:3] + 1) / 2 * (WS_HIGH - WS_LOW)
        yaw = (p[3] + 1) / 2 * (np.pi / 2) % (np.pi / 2)
        return np.append(xyz, yaw)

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
                if self._reach_is_redundant(held):     # nothing would change: the cube is already where this reach goes
                    return 0.0
                cands, snap_any = self._reach_targets(held)
                if snap_any:                       # goal blocked: any free slot is fine
                    return 1.0 if len(cands) else 0.0
                return aff_score(name, target, cands, tol=REACH_SNAP)
        
        if held is None:
            return 0.0                    # open: useful only when holding a cube...
        if self.rearrange and not self._moved_since_grasp(held):
            return 0.0                    # ...that has been moved: grasp -> open on the spot changes nothing
        return 1.0

    def _held_cube(self):
        for cube in self.cubes:
            if all(finger_contacts(self.world.robot, cube)):
                return cube
        return None

    def _all_placed(self):
        return all(self._is_placed(c) for c in self.cubes)

    def _cube_lost(self):
        return any(self.world.scene.cube_pos(c)[2] < TABLE_TOP for c in self.cubes)

    def _unplaced(self):
        return [c for c in self.cubes if not self._is_placed(c)]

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
        """where a held cube may be set down: (positions, snap_any)
        goal free    -> ([goal], False): snap only within REACH_SNAP, as before
        goal blocked -> (free buffer slots, True): snap to the nearest one at any distance"""
        goal = np.asarray(self.cfg.goals[cube], dtype=float)
        if self._blocker(cube, cube) is None:
            return [goal], False
        return [np.array([*s, CUBE_Z]) for s in SLOTS[self._buffer_mask()]], True

    def _reach_is_noop(self, held):
        """with cube_heads a reach always goes to cands[0]: it is a no-op if the held cube is already there"""
        cands, _ = self._reach_targets(held)
        return len(cands) > 0 and np.linalg.norm(self.world.scene.cube_pos(held)[:2] - cands[0][:2]) < PLACE_TOL

    def _moved_since_grasp(self, held):
        return self._grasp_xy is None or np.linalg.norm(self.world.scene.cube_pos(held)[:2] - self._grasp_xy) > PLACE_TOL

    def _reach_is_redundant(self, held):
        """a reach changes nothing: the cube is already on the goal, or (goal blocked) already parked on a slot nobody needs"""
        pos = self.world.scene.cube_pos(held)[:2]
        cands, snap_any = self._reach_targets(held)
        if snap_any:
            if not self._moved_since_grasp(held):
                return False
            goals = np.array([self.cfg.goals[c][:2] for c in self.cubes])
            on_slot = np.linalg.norm(SLOTS - pos, axis=1) < PLACE_TOL
            is_goal = (np.linalg.norm(SLOTS[:, None] - goals[None], axis=-1) < SLOT_TOL).any(axis=1)
            return bool((on_slot & ~is_goal).any())
        return len(cands) > 0 and np.linalg.norm(pos - cands[0][:2]) < PLACE_TOL

    def _potential(self):
        phi = float(sum(self._is_placed(c) for c in self.cubes))
        held = self._held_cube()
        if self.rearrange:   # parking a blocker is progress: it frees somebody's goal
            phi += UNBLOCK_W * sum(self._blocker(c, held) is None for c in self.cubes)
        if held is not None:
            d = np.linalg.norm(self.world.scene.cube_pos(held) - self.cfg.goals[held])
            phi += 0.25 + 0.5 * (1 - np.tanh(10 * d))
        return phi

    def _task_reward(self, success):
        phi = self._potential()
        reward = phi - self.prev_phi  # only progress pays: holding still earns 0
        self.prev_phi = phi
        if self._all_placed():
            reward += 10.0
        if not success:
            reward -= 0.1
        if self._cube_lost():
            reward -= 5.0
        return float(reward)


    def _obs(self):
        robot, scene = self.world.robot, self.world.scene
        unit = lambda p: 2 * (np.asarray(p) - OBS_LOW) / (OBS_HIGH - OBS_LOW) - 1
        yaw_feat = lambda R: [np.cos(4 * np.arctan2(R[1, 0], R[0, 0])),
                            np.sin(4 * np.arctan2(R[1, 0], R[0, 0]))]
        obs = []
        for cube in self.cubes:
            R = robot.data.body(cube).xmat.reshape(3, 3)
            obs += [*unit(scene.cube_pos(cube)), *yaw_feat(R), *unit(self.cfg.goals[cube])]
        tcp_pos, tcp_rot = self.kin.forward_kinematics(robot.get_arm_qpos())
        obs += [*unit(tcp_pos), *yaw_feat(tcp_rot)]
        obs += [robot.data.qpos[robot.finger_qadr].sum() / (2 * FINGER_OPEN) * 2 - 1]
        held = self._held_cube()
        obs += [float(c == held) for c in self.cubes]
        obs += [float(self.last_success)]
        if self.rearrange:
            obs += [float(self._blocker(c, held) is not None) for c in self.cubes]
            obs += self._buffer_mask().astype(float).tolist()
        if self.status_obs:
            obs += [float(np.linalg.norm(scene.cube_pos(c) - np.asarray(self.cfg.goals[c])) < PLACE_TOL)
                    for c in self.cubes]
            obs += [float(held is not None and self._reach_is_noop(held))]
        if self.time_obs:
            obs += [self.n_steps / self.max_steps]  # 0 at reset, 1 when the step limit is hit
        return np.array(obs, dtype=np.float32)

