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