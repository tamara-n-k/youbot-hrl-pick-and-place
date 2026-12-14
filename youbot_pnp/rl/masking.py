"""Action masking from the environment's affordances: an action is valid if its affordance is >= threshold
(grasp: the cube is unplaced and the hand is empty; reach: holding a cube that is not already on its destination;
open: holding a cube). Deterministic; best-of-K is not applied (run32 did not use it)."""
import numpy as np
import torch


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