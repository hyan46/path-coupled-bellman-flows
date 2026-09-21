"""Run the Value Flows critic loss on the toy MRPs and sweep its BCFM/DCFM mixing ratio.

Sweeps kappa_vf := dcfm_lambda / (bcfm_lambda + dcfm_lambda), parameterised as
(bcfm_lambda, dcfm_lambda) = (1 - kappa_vf, kappa_vf).

kappa_vf is an ANALOGUE of our kappa, NOT the same object, and the difference is the point:
our kappa is a gain on a correction inside ONE regression target at ONE query point, while
kappa_vf is the relative weight of TWO regressions at TWO DIFFERENT query points (they coincide
only at t=1). Plot it beside our kappa curve, never on the same axis as if they were one dial.

BUILT-IN VALIDATION. At kappa_vf=0 the loss reduces to the BCFM term alone, which is exactly
our (same_time, rho=1, kappa=0) arm. So that end of the sweep MUST reproduce the existing BCFM
numbers (solitaire ~0.147 W1 at gamma=0.9). If it does not, the port is wrong and nothing else
in the sweep should be believed. --validate prints that comparison and exits non-zero on a gross
mismatch rather than letting a broken port produce a plausible-looking curve.

Scoring: exact closed-form return law (exact_law.py), same readout as every other arm.
Fidelity caveats (single critic vs their twin-min, confidence weights off by default) are in
agent/jax_agent_value_flows.py's header and must travel with any number from here.

Usage:
  python real_value_flows.py --env solitaire --kappa_vf 0.5 --seed 0 --out results/x.json
  python real_value_flows.py --env solitaire --validate
"""
import argparse, json, sys, time as _time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fixes"))
from exact_law import exact_law
from agent.jax_agent_value_flows import JaxValueFlowsRL
from jax_evaluation import get_learned_distribution_flow
from scipy.stats import wasserstein_distance

import experiments.fixes.confirm_rebf_vs_pcbf as C

N_TRUE, N_LEARNED = 20000, 4000
# our (same_time, rho=1, kappa=0) arm's W1 -- what kappa_vf=0 MUST reproduce
BCFM_REFERENCE_W1 = {"solitaire": 0.1467, "discrete_mc": 0.5165, "bernoulli": 0.0181}


def laws_and_states(env_name, env, gamma, seed):
    laws = exact_law(env_name, env, gamma)
    rng = np.random.default_rng(10_000 + seed)
    out = {}
    for s, (a, p) in ((s, (np.asarray(v[0], float), np.asarray(v[1], float)))
                      for s, v in laws.items()):
        out[s] = (rng.choice(a, N_TRUE, p=p / p.sum()), float((a * (p / p.sum())).sum()))
    return out


def run(env_name, gamma, kappa_vf, seed, steps, eval_ode_steps=50, confidence_weights=False):
    mk, default_g, eval_state = C.ENVS[env_name]
    gamma = gamma or default_g
    env = mk(gamma); env.reset(seed=seed)
    np.random.seed(seed)
    agent = JaxValueFlowsRL.create_value_flows(
        env=env, batch_size=512, gamma=gamma, seed=seed,
        bcfm_lambda=1.0 - kappa_vf, dcfm_lambda=kappa_vf,
        confidence_weights=confidence_weights)
    t0 = _time.time()
    for i in range(steps):
        agent.train_step()
    ref = laws_and_states(env_name, env, gamma, seed)
    states = [eval_state] if eval_state is not None else sorted(ref)
    agent.eval_ode_steps = eval_ode_steps
    per_w1, per_mu, per_ref = {}, {}, {}
    for s in states:
        x = np.asarray(get_learned_distribution_flow(agent, state=s, n_samples=N_LEARNED))
        per_w1[s] = float(wasserstein_distance(x, ref[s][0]))
        per_mu[s] = float(x.mean()); per_ref[s] = ref[s][1]
    mu = float(np.mean(list(per_mu.values()))); rf = float(np.mean(list(per_ref.values())))
    return {"env": env_name, "gamma": gamma, "kappa_vf": kappa_vf,
            "bcfm_lambda": 1.0 - kappa_vf, "dcfm_lambda": kappa_vf, "seed": seed,
            "steps": steps, "eval_ode_steps": eval_ode_steps,
            "w1": float(np.mean(list(per_w1.values()))),
            "mean": mu, "ref_mean": rf, "mean_bias_pct": 100.0 * (mu - rf) / rf,
            "per_state_w1": per_w1, "per_state_mean": per_mu,
            "confidence_weights": confidence_weights,
            "seconds": _time.time() - t0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=["solitaire", "discrete_mc", "bernoulli"], default="solitaire")
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--kappa_vf", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--eval_ode_steps", type=int, default=50)
    p.add_argument("--confidence_weights", action="store_true")
    p.add_argument("--validate", action="store_true",
                   help="run kappa_vf=0 and check it reproduces the known BCFM W1")
    p.add_argument("--out", type=str, default=None)
    a = p.parse_args()

    if a.validate:
        r = run(a.env, a.gamma, 0.0, a.seed, a.steps, a.eval_ode_steps)
        want = BCFM_REFERENCE_W1[a.env]
        got = r["w1"]
        ok = abs(got - want) < 0.5 * want          # within 50%: a port check, not a seed check
        print(f"VALIDATE kappa_vf=0 on {a.env}: W1={got:.4f}  expected ~{want:.4f} (our BCFM arm)  "
              f"-> {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            raise SystemExit(f"port does not reproduce BCFM at dcfm_lambda=0 "
                             f"({got:.4f} vs {want:.4f}); do not trust the sweep")
        return

    r = run(a.env, a.gamma, a.kappa_vf, a.seed, a.steps, a.eval_ode_steps, a.confidence_weights)
    print(f"[value_flows {a.env} kappa_vf={a.kappa_vf:g} s{a.seed}] "
          f"W1={r['w1']:.4f} bias={r['mean_bias_pct']:+.2f}% ({r['seconds']:.0f}s)", flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(r, open(a.out, "w"))


if __name__ == "__main__":
    main()
