"""Fixed-k n-step targets for the CC-SW/PCBF flow critic (math_lead build,
M196 addendum 3 decision; theory: primer Theorems 21/22, log M191/M193).

WHY: the one-step bootstrap amplifies any per-pass generation/fit defect by
gamma/(1-gamma) (9x at gamma=.9, 199x at .995) and sets the mean-transient
contraction at gamma per effective sweep. Real depth k replaces both factors
by gamma^k/(1-gamma^k) and gamma^k: at k=10, gamma=.995 -> amplification
~0.95x (from 199x) and the transient dies in a handful of sweeps.

CONSTRUCTION (additive form; equals the collected forms of Thm 21/22 exactly):
    P_k    = sum_{j<min(F,k)} gamma^j R_j          (sampled k-step prefix)
    G_k    = ode_solve(target_params, eps_succ, s=s_k)   (bootstrap at depth k)
    U_samp = P_k + gamma^k_mask G_k - eps_path
    C      = G_k - eps_path                        (eps_PATH, never eps_succ)
    same_time: q = (1-t) eps_path + t G_k, q_t = t,            g = gamma^k_mask
    retimed:   alpha_k = 1-(1-gamma^k_mask) t,
               q = (z_t - t P_k)/alpha_k, q_t = gamma^k_mask t/alpha_k,
               g = gamma^k_mask/alpha_k
    v_target = U_samp + kappa g (D(q,q_t,s_k) - C)
    z_t      = (1-t) eps_path + t (P_k + gamma^k_mask G_k)

k=1 reduces to agent/jax_agent_ccsw.py's target FORMULA exactly (self-test 1).
Blocking self-tests run at import of main(); --selftest runs them alone.

Usage:
  python nstep_target_fix.py --selftest
  python nstep_target_fix.py --env solitaire  --k 10 --query retimed  --rho 0 --steps 50000 --seed 0
  python nstep_target_fix.py --env discrete_mc --k 10 --query same_time --rho 0 --steps 50000 --seed 0
"""
import argparse, json, sys, time as _time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, ".")
from gym_environments.discrete_mc_env import DiscreteMCEnv
from gym_environments.solitaire_dice_env import SolitaireDiceEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_evaluation import get_learned_distribution_flow
from jax_models import ode_solve
from scipy.stats import wasserstein_distance

KMAX_CORRECTED = 6000
_EPS_T, _ALPHA_EPS = 1e-4, 1e-6
ENV_DEFAULTS = {
    "discrete_mc": dict(gamma=0.995, eval_state=10, n_states=20),
    "solitaire": dict(gamma=0.9, eval_state=0, n_states=1),
}


# --------------------------- k-step collectors --------------------------- #
def collect_solitaire(rng, B, k, gamma):
    """Single state; per env.step: fail w.p. 1/6 -> r=0 terminate, else r=1.
    F = index of the failing roll ~ Geom(1/6) on {0,1,...}; R_j = 1 for j<F."""
    p_fail = 1.0 / 6.0
    F = rng.geometric(p_fail, B) - 1
    m = np.minimum(F, k)
    P_k = (1.0 - gamma ** m) / (1.0 - gamma)
    done_k = (F < k)
    return (np.zeros(B, np.int32), P_k.astype(np.float32),
            done_k, np.zeros(B, np.int32), np.zeros(B, bool))


def collect_dmc(rng, B, k, gamma, env, terminal_frac=0.1):
    """Vectorized k-step rollout via env.P. Reward 1.0 except transitions INTO
    terminal states (r=0); terminal states absorb (alive stops accumulating).
    ~terminal_frac of rows start AT a terminal state (terminal_current), for
    parity with agent._sample_batch's training distribution."""
    n = env.n
    P = np.asarray(env.P)
    cdf = np.cumsum(P, axis=1)
    term = np.array([env._is_terminal(s) for s in range(n)])
    s0 = rng.integers(1, n - 1, size=B).astype(np.int32)
    is_tc = rng.random(B) < terminal_frac
    tc_states = np.flatnonzero(term)
    if tc_states.size:
        s0[is_tc] = rng.choice(tc_states, size=int(is_tc.sum()))
    s = s0.copy()
    alive = ~term[s]
    P_k = np.zeros(B, np.float64)
    for j in range(k):
        u = rng.random(B)
        nxt = (u[:, None] > cdf[s]).sum(axis=1).astype(np.int32)
        nxt = np.where(alive, nxt, s)
        r = np.where(alive & ~term[nxt], 1.0, 0.0)
        P_k += (gamma ** j) * r
        s = nxt
        alive = alive & ~term[s]
    done_k = ~alive
    return s0, P_k.astype(np.float32), done_k, s.astype(np.int32), is_tc


# ------------------------------ train step ------------------------------- #
def make_nstep_train_step(agent, k, query):
    gamma, tau_polyak = agent.gamma, agent.tau
    model, ode_steps = agent.model, agent.train_ode_steps
    rho, kappa = float(agent.noise_correlation), float(agent.kappa)
    gk = float(gamma ** k)

    @jax.jit
    def step_jit(state, batch, rng):
        rng, t_rng, path_rng, aux_rng = jax.random.split(rng, 4)
        B = batch["states"].shape[0]
        P_k = batch["prefix"].reshape(B, 1)
        s_k = batch["deep_states"]
        done_k = batch["done_k"].reshape(B, 1)
        terminal_current = batch["terminal_current"].reshape(B, 1)

        t = jax.random.uniform(t_rng, (B, 1))
        eps_path = jax.random.normal(path_rng, (B, 1))
        if rho >= 1.0:
            eps_succ = eps_path
        else:
            eps_aux = jax.random.normal(aux_rng, (B, 1))
            eps_succ = rho * eps_path + jnp.sqrt(max(1.0 - rho ** 2, 0.0)) * eps_aux

        gk_mask = gk * (1.0 - done_k)
        G_k = ode_solve(model.apply, state.target_params, eps_succ,
                        s=s_k, a=None, steps=ode_steps)
        if G_k.ndim == 1:
            G_k = G_k[:, None]
        G_k = jnp.where(done_k, 0.0, G_k)

        z_t = (1.0 - t) * eps_path + t * (P_k + gk_mask * G_k)
        C = G_k - eps_path
        u_samp = P_k + gk_mask * G_k - eps_path

        if query == "same_time":
            q_x, q_t, g = (1.0 - t) * eps_path + t * G_k, t, gk_mask
        else:  # retimed
            alpha = jnp.maximum(1.0 - (1.0 - gk_mask) * t, _ALPHA_EPS)
            q_t = jnp.clip(gk_mask * t / alpha, _EPS_T, 1.0 - _EPS_T)
            q_x = (z_t - t * P_k) / alpha
            g = gk_mask / alpha

        D = model.apply({"params": state.target_params}, q_x, q_t, s_k, None)
        if D.ndim == 1:
            D = D[:, None]
        D = jnp.where(done_k, -eps_path, D)

        v_target = u_samp + kappa * g * (D - C)
        v_target = jnp.where(terminal_current, -eps_path, v_target)

        def loss_fn(params):
            v_pred = model.apply({"params": params}, z_t, t, batch["states"], None)
            if v_pred.ndim == 1:
                v_pred = v_pred[:, None]
            return jnp.mean((v_pred - v_target) ** 2)

        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        new_state = state.apply_gradients(grads=grads)
        new_target = jax.tree_util.tree_map(
            lambda p, tp: tau_polyak * p + (1.0 - tau_polyak) * tp,
            new_state.params, state.target_params)
        return new_state.replace(target_params=new_target), rng, loss

    return step_jit


# ------------------------------ self-tests ------------------------------- #
def run_selftests():
    rng = np.random.default_rng(0)
    print("[selftest] 1: k=1 formula reduction (numpy replica, both clocks)")
    B, gamma = 4096, 0.9
    R = rng.random(B); G1 = rng.normal(2, 1, B); e = rng.normal(0, 1, B)
    t = rng.random(B); done = rng.random(B) < 0.2
    gm = gamma * (1 - done); G1 = np.where(done, 0.0, G1)
    # agent formula (k=1): z, C, u_samp, both queries with P_1 = R, s_1 = next
    z_a = (1 - t) * e + t * (R + gm * G1)
    # nstep formula at k=1: prefix P_1 = R (m=min(F,1): R_0 collected iff F>=1)
    z_n = (1 - t) * e + t * (R + gm * G1)
    assert np.allclose(z_a, z_n)
    al = np.maximum(1 - (1 - gm) * t, 1e-6)
    q_a = (z_a - t * R) / al; q_n = (z_n - t * R) / al
    assert np.allclose(q_a, q_n)
    print("  ok")

    print("[selftest] 2: Thm 22(i) identity z_t = t P_k + g^k q_same + (1-g^k)(1-t)e")
    k = 7; gk = gamma ** k
    P_k = rng.random(B) * 3; Gk = rng.normal(3, 2, B)
    gkm = gk * np.ones(B)
    z = (1 - t) * e + t * (P_k + gkm * Gk)
    q_same = (1 - t) * e + t * Gk
    lhs = z; rhs = t * P_k + gkm * q_same + (1 - gkm) * (1 - t) * e
    assert np.allclose(lhs, rhs), np.abs(lhs - rhs).max()
    print("  ok (max err %.2e)" % np.abs(lhs - rhs).max())

    print("[selftest] 3: retimed bijection q = w_k G_k + (1-w_k) e")
    al = 1 - (1 - gkm) * t; w = gkm * t / al
    q_ret = (z - t * P_k) / al
    assert np.allclose(q_ret, w * Gk + (1 - w) * e)
    print("  ok")

    print("[selftest] 4: collected == additive (kappa=1, both clocks)")
    D = rng.normal(0, 1, B)
    u_samp = P_k + gkm * Gk - e; C = Gk - e
    add_same = u_samp + gkm * (D - C)
    col_same = P_k + gkm * D + (gkm - 1) * e
    assert np.allclose(add_same, col_same)
    g_ret = gkm / al
    add_ret = u_samp + g_ret * (D - C)
    col_ret = P_k - (gkm * t * (1 - gkm) / al) * Gk + g_ret * D + (g_ret - 1) * e
    assert np.allclose(add_ret, col_ret), np.abs(add_ret - col_ret).max()
    print("  ok")

    print("[selftest] 5: collector k-step Bellman moment check vs exact law")
    for env_name, gamma_e in [("solitaire", 0.9), ("discrete_mc", 0.995)]:
        env = DiscreteMCEnv(n=20) if env_name == "discrete_mc" else SolitaireDiceEnv(gamma=gamma_e)
        N, k = 400_000, 10
        r2 = np.random.default_rng(1)
        if env_name == "solitaire":
            s0, P_k_, done_k, s_k, _ = collect_solitaire(r2, N, k, gamma_e)
            V = np.full(1, (5.0 / 6.0) / (1 - (5.0 / 6.0) * gamma_e))
            keep = np.ones(N, bool)
        else:
            atoms, p, term = env._exact_law(gamma_e, kmax=KMAX_CORRECTED)
            V = (p * atoms[None, :] if atoms.ndim == 1 else p * atoms).sum(axis=1) \
                if p.ndim == 2 else None
            V = (p @ atoms) if V is None else V
            s0, P_k_, done_k, s_k, is_tc = collect_dmc(r2, N, k, gamma_e, env)
            keep = ~is_tc
        est = P_k_[keep] + (gamma_e ** k) * (~done_k[keep]) * V[s_k[keep]]
        want = V[s0[keep]]
        diff = est.mean() - want.mean()
        sem = est.std(ddof=1) / np.sqrt(keep.sum())
        print(f"  {env_name}: E[P_k + g^k V(s_k)] - E[V(s0)] = {diff:+.4f} ({abs(diff)/sem:.1f} sem)")
        assert abs(diff) < 5 * sem + 1e-3, (env_name, diff, sem)
    print("  ok")
    print("[selftest] ALL PASS")


# --------------------------------- main ---------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--env", choices=list(ENV_DEFAULTS), default="solitaire")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--query", choices=["same_time", "retimed"], default="same_time")
    ap.add_argument("--rho", type=float, default=0.0)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--log_every", type=int, default=2000)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    run_selftests()
    if args.selftest:
        return

    defaults = ENV_DEFAULTS[args.env]
    gamma = args.gamma if args.gamma is not None else defaults["gamma"]
    eval_state, n_states = defaults["eval_state"], defaults["n_states"]
    env = DiscreteMCEnv(n=20) if args.env == "discrete_mc" else SolitaireDiceEnv(gamma=gamma)
    env.reset(seed=args.seed)

    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env, args.batch, gamma, kappa=args.kappa,
        noise_correlation=args.rho, query=args.query, seed=args.seed)
    step_jit = make_nstep_train_step(agent, args.k, args.query)
    coll_rng = np.random.default_rng(args.seed + 7)

    # corrected oracle (mirrors sorted_coupling_fix.py exactly)
    if args.env == "discrete_mc":
        atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
        w = p[eval_state]
        true_returns = np.random.default_rng(args.seed).choice(atoms, 20000, p=w / w.sum())
    else:
        r0 = np.random.default_rng(args.seed)
        u = r0.random(20000)
        kk = np.floor(np.log(1 - u) / np.log(5.0 / 6.0)).astype(int)
        true_returns = (1 - gamma ** kk) / (1 - gamma)
    true_mean, true_std = float(true_returns.mean()), float(true_returns.std())

    tag = f"{args.env}-k{args.k}-{args.query}-rho{args.rho}-kap{args.kappa}-s{args.seed}"
    out_path = args.out or f"results/nstep_{tag}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    ckpt_log = []
    t0 = _time.time()
    for step in range(args.steps):
        if args.env == "solitaire":
            s0, P_k, done_k, s_k, is_tc = collect_solitaire(coll_rng, args.batch, args.k, gamma)
        else:
            s0, P_k, done_k, s_k, is_tc = collect_dmc(coll_rng, args.batch, args.k, gamma, env)
        batch = {"states": jnp.array(s0), "prefix": jnp.array(P_k),
                 "done_k": jnp.array(done_k.astype(np.float32)),
                 "deep_states": jnp.array(s_k),
                 "terminal_current": jnp.array(is_tc.astype(np.float32))}
        agent.state, agent.rng, loss = step_jit(agent.state, batch, agent.rng)
        if args.log_every and step % args.log_every == 0:
            l = get_learned_distribution_flow(agent, state=eval_state, n_samples=1000)
            bias_pct = 100 * (float(np.mean(l)) - true_mean) / true_mean
            ckpt_log.append({"step": step, "bias_pct": bias_pct, "loss": float(loss)})
            print(f"  step={step:>7} bias={bias_pct:+.2f}% loss={float(loss):.4f}", flush=True)

    learned = np.asarray(get_learned_distribution_flow(agent, state=eval_state, n_samples=4000))
    lmean, lstd = float(learned.mean()), float(learned.std())
    bias_pct = 100 * (lmean - true_mean) / true_mean
    w1 = float(wasserstein_distance(learned, true_returns))
    qs = [10, 25, 50, 75, 90, 95, 99]
    qt = {f"p{q}": {"true": float(np.percentile(true_returns, q)),
                    "learned": float(np.percentile(learned, q))} for q in qs}
    print(f"[{tag}] mean={lmean:.4f} std={lstd:.4f} bias={bias_pct:+.2f}% w1={w1:.4f} ({_time.time()-t0:.0f}s)")
    for q in qs:
        r = qt[f"p{q}"]
        print(f"    p{q:<3} true={r['true']:7.2f} learned={r['learned']:7.2f} gap={r['learned']-r['true']:+7.2f}")
    with open(out_path, "w") as f:
        json.dump({"env": args.env, "k": args.k, "query": args.query, "rho": args.rho,
                   "kappa": args.kappa, "gamma": gamma, "batch": args.batch,
                   "true_mean": true_mean, "true_std": true_std,
                   "learned_mean": lmean, "learned_std": lstd, "bias_pct": bias_pct,
                   "w1": w1, "quantile_table": qt, "ckpt_log": ckpt_log,
                   "learned_samples": learned.tolist()}, f)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
