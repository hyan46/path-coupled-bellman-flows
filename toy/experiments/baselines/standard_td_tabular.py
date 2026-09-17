# standard_td_tabular.py
"""Classical (Sutton & Barto) tabular TD(0) -- no neural network, no flow
matching, no batching. V is a literal length-n_states array, updated by a
single sequential online trajectory walk (not the reset-per-sample i.i.d.
coverage the neural baselines use):

    V[s] <- V[s] + alpha * (r + gamma * (1-done) * V[s'] - V[s])

CORRECTED 2026-09-17: alpha is a CONSTANT step size (default 0.05), not a
per-state visit-count schedule 1/N(s). An earlier version used 1/N(s)
(textbook Robbins-Monro, asymptotically "optimal") and it produced a
persistent, non-shrinking ~-88% bias on discrete_mc at gamma=0.995 even
after 5,000,000 steps (1.24M visits to the eval state) -- initially
mistaken for a genuine finding. Verified as an ARTIFACT, not a real effect,
by (a) confirming the oracle is exact via independent linear algebra on the
real env's own transition matrix (env.get_transition_matrix(), solving
(I-gamma*P)V=r directly: V[10]=114.6623, matches _exact_law to 10 decimals
-- no oracle/dynamics mismatch), then (b) re-running with alpha=0.05
constant, which converges to +0.16% bias in 2M steps. Root cause: 1/N(s)
gives old, badly-initialized early targets (from when EVERY state's V was
still near 0) the same running-average weight as later, accurate ones --
in a deep 20-state chain where states need correct information from many
neighbors before their own bootstrap targets are trustworthy, this decays
so slowly it looks like a converged fixed-point bias when it's actually
still just very early in a Cesaro-mean convergence. A constant step size
forgets stale targets geometrically and converges practically, at the cost
of the strict asymptotic-zero-variance guarantee -- irrelevant here since
we only need finite-step convergence, not the limit. This is the cleanest
possible "does even the simplest exact bootstrap method show the same mean
bias" control: no function-approximation capacity limits, no distributional
representation, no eps/t construction -- just the bare one-step bootstrap
recursion the whole day's mean-bias theory (gamma_lambda amplification) is
fundamentally about.

Since this is NOT a neural network, CPU is the correct execution mode (not a
violation of the project's no-CPU-for-NN-training rule) -- it also runs in
under a second even for 500k online steps, so no GPU is warranted.

Uses the environment's own real transitions (env.step()), a genuine online
trajectory (persistent walk with natural episode restarts on termination),
evaluated against the CORRECTED oracle (env._exact_law(gamma, kmax=6000)).

Usage:
    python standard_td_tabular.py --env discrete_mc --gamma 0.995 --steps 500000
    python standard_td_tabular.py --env solitaire --gamma 0.9 --steps 500000
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from gym_environments.solitaire_dice_env import SolitaireDiceEnv
from gym_environments.discrete_mc_env import DiscreteMCEnv

EVAL_STATE_DMC = 10
KMAX_CORRECTED = 6000


def true_mean_solitaire():
    gamma, p_fail = 0.9, 1 / 6
    return (5 / 6) / (1 - (5 / 6) * gamma)


def true_mean_discrete_mc(gamma, state=EVAL_STATE_DMC):
    env = DiscreteMCEnv(n=20)
    atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
    w = p[state]
    return float((atoms * w).sum() / w.sum())


def train_tabular_td0(env, gamma, seed, steps, n_states, start_state=None, alpha=0.05):
    rng = np.random.default_rng(seed)
    V = np.zeros(n_states, dtype=np.float64)
    N = np.zeros(n_states, dtype=np.int64)

    if n_states > 1:
        obs, _ = env.reset(seed=seed, options={"start_state": start_state} if start_state is not None else None)
    else:
        obs, _ = env.reset(seed=seed)
    s = int(obs)

    for step in range(steps):
        next_obs, r, terminated, truncated, _ = env.step(0)
        done = terminated or truncated
        s_next = int(next_obs) if not done else s  # value of a terminal transition's "next" is irrelevant (masked by done)
        N[s] += 1
        td_target = r + gamma * (0.0 if done else V[s_next])
        V[s] += alpha * (td_target - V[s])
        if done:
            obs, _ = env.reset(seed=int(rng.integers(0, 2**31)))
            s = int(obs)
        else:
            s = s_next

    return V, N


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=["solitaire", "discrete_mc"], required=True)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=2000000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out_path", type=str, default=None)
    args = p.parse_args()

    if args.env == "solitaire":
        gamma = args.gamma or 0.9
        env = SolitaireDiceEnv(gamma=gamma)
        n_states = 1
        true_mean = true_mean_solitaire()
        eval_state = 0
    else:
        gamma = args.gamma or 0.95
        env = DiscreteMCEnv(n=20)
        n_states = 20
        true_mean = true_mean_discrete_mc(gamma)
        eval_state = EVAL_STATE_DMC

    out_path = Path(args.out_path or f"results/standard_td_tabular_{args.env}_g{gamma}_20260917.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"env={args.env} gamma={gamma} true_mean={true_mean:.4f}", flush=True)
    t0 = _time.time()
    V, N = train_tabular_td0(env, gamma, args.seed, args.steps, n_states,
                              start_state=eval_state if n_states > 1 else None,
                              alpha=args.alpha)
    v_final = float(V[eval_state])
    bias_pct = 100 * (v_final - true_mean) / true_mean
    print(f"FINAL [{args.env} gamma={gamma}]: V={v_final:.4f} true_mean={true_mean:.4f} "
          f"bias={bias_pct:+.2f}% visits[state={eval_state}]={int(N[eval_state])} "
          f"({_time.time()-t0:.1f}s, CPU, tabular -- no GPU needed)", flush=True)

    with open(out_path, "w") as f:
        json.dump({"env": args.env, "gamma": gamma, "true_mean": true_mean,
                    "learned_V": v_final, "bias_pct": bias_pct,
                    "visits_at_eval_state": int(N[eval_state]),
                    "full_V": V.tolist() if n_states > 1 else None}, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
