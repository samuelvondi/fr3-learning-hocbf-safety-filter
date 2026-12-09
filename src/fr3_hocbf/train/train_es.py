"""Evolution-strategies training of state-dependent HOCBF gains gamma(s), beta(s) on the real evaluation stack.

Rollouts are compare_rollout_policies.rollout_one_policy unchanged (mode nn_g12_fallback_recover: hard QP, no
slack, G1/G2 fallback, recover, brake rows, stop on QP fail); the policy enters through its opt-in gain_fn hook.
No gradients through the controller: OpenAI-ES with antithetic noise, centered ranks and Adam.

Per iteration: n_pairs noise vectors eps (regenerated in the workers from (seed, iter, pair)), candidates
theta +- sigma*eps, all on the same batch of M training scenarios (common random numbers). Fitness = mean episode
reward over the batch. The center is evaluated every --eval-every iterations on a fixed validation subset.

Reward (per episode, disjoint outcomes as in the analyses, violation first):
  violation (min h over substeps < -tol)  --r-violation          (-10)
  QP fail (stop)                          --r-qpfail             (-2)
  safe success                            1 + w_time * (T_max - T_goal) / T_max
  timeout                                 w_timeout * clip(1 - d_final / d_0, 0, 1)   (< any success)
  minus --w-intervention * mean_k ||u - u_nom|| / ||u_nom||  (default 0)

Outputs in --out-dir: config.json, stats.npz, val_list.txt, theta/center_XXXX.npy (every iteration),
adam.npz, log.jsonl, val/iter_XXXX.csv (per-run val results), best_theta.npy + best.json (best center by val reward).

Evaluation of a saved policy: --eval-theta PATH|anchor --eval-list LIST --eval-out PREFIX (summary CSV, optional
steps CSV with --eval-steps); uses the stats and config of --out-dir.

Run from src/: python -m fr3_hocbf.train.train_es --train-list ... --out-dir ...
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from fr3_hocbf.common_io import write_csv  # noqa: E402
from fr3_hocbf.policy.es_gain_net import BASE_DIM, EXTRA_DIM, ESGainNet, raw_features  # noqa: E402

MODE = "nn_g12_fallback_recover"
OUTCOMES = ("safe_success", "violation", "qp_fail", "timeout")


# ---------------------------------------------------------------------
# config
# ---------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--train-list", default="/repo/data/es_train/train_set.txt")
    p.add_argument("--val-list", default="/repo/data/hard_env/p4/set_A.txt")
    p.add_argument("--val-n", type=int, default=100, help="Fixed random subset of --val-list for center validation.")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--n-pairs", type=int, default=8)
    p.add_argument("--batch", type=int, default=12, help="Training scenarios per iteration (shared by all candidates).")
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--weight-decay", type=float, default=0.005, help="L2 pull on all parameters except the output bias.")
    p.add_argument("--adam-b1", type=float, default=0.9)
    p.add_argument("--adam-b2", type=float, default=0.999)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--chunksize", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    # policy
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--gamma-range", type=float, nargs=2, default=(1.0, 80.0))
    p.add_argument("--beta-range", type=float, nargs=2, default=(0.05, 15.0))
    p.add_argument("--anchor-gamma", type=float, default=40.0)
    p.add_argument("--anchor-beta", type=float, default=2.0)
    p.add_argument("--extra-features", action="store_true",
                   help="Add per obstacle min h, min Lf_h (fastest closing) and time since start (+11 inputs).")
    p.add_argument("--feat-clip", type=float, default=5.0)
    p.add_argument("--bias-only", action="store_true", help="Perturb/train only the output bias (= a constant gamma/beta).")
    p.add_argument("--train-max-s", type=float, default=None,
                   help="Cap the training rollouts (candidates) at this many simulated seconds (timeout = progress "
                        "reward at the cap). Validation, stats and --eval-theta keep the scenario horizon (60 s).")
    p.add_argument("--stats-scenarios", type=int, default=48,
                   help="Feature stats from anchor-constant rollouts on the first N training scenarios.")
    # reward
    p.add_argument("--r-violation", type=float, default=-10.0)
    p.add_argument("--r-qpfail", type=float, default=-2.0)
    p.add_argument("--w-time", type=float, default=1.0)
    p.add_argument("--w-timeout", type=float, default=0.5)
    p.add_argument("--w-intervention", type=float, default=0.0)
    p.add_argument("--viol-tol", type=float, default=1e-4)
    # controller stack (as Part 4)
    p.add_argument("--recover-beta", type=float, default=200.0)
    p.add_argument("--brake-margin", type=float, default=0.05)
    p.add_argument("--nominal-ns-damping", type=float, default=20.0)
    p.add_argument("--sim-substeps", type=int, default=1)
    p.add_argument("--obstacle-timing", default="measured", choices=("legacy", "measured"))
    p.add_argument("--qp-backend", default="cvxpy", choices=("cvxpy", "osqp_direct"),
                   help="Hard QP solver of the rollouts (compare_rollout_policies --qp-backend).")
    p.add_argument("--qp-warm-start", action="store_true", help="osqp_direct only (compare_rollout_policies --qp-warm-start).")
    # evaluation of a saved policy
    p.add_argument("--eval-theta", default=None, help="Path to a theta .npy, or 'anchor' (initial policy).")
    p.add_argument("--eval-list", default=None)
    p.add_argument("--eval-out", default=None, help="Output prefix: <prefix>_summary.csv (+ _steps.csv.gz).")
    p.add_argument("--eval-steps", action="store_true", help="Also write the per-step CSV (gz).")
    p.add_argument("--eval-features", action="store_true",
                   help="Also write <prefix>_features.npz: per gain call (= per step, incl. a final failed QP) the raw "
                        "network input z (float32), the network output gamma/beta, run index and step k.")
    return p


def eval_args(cfg: dict):
    from fr3_hocbf.evaluation.compare_rollout_policies import build_arg_parser
    if cfg.get("qp_warm_start") and cfg.get("qp_backend") != "osqp_direct":
        raise ValueError("--qp-warm-start needs --qp-backend osqp_direct")
    return build_arg_parser().parse_args([
        "unused", "--modes", MODE, "--recover-beta", str(cfg["recover_beta"]), "--joint-limit-mode", "brake",
        "--brake-margin", str(cfg["brake_margin"]), "--nominal-ns-damping", str(cfg["nominal_ns_damping"]),
        "--qp-fail-backup", "stop", "--sim-substeps", str(cfg["sim_substeps"]),
        "--obstacle-timing", cfg["obstacle_timing"], "--qp-backend", cfg.get("qp_backend", "cvxpy"),
    ] + (["--qp-warm-start"] if cfg.get("qp_warm_start") else []))


def make_net(cfg: dict) -> ESGainNet:
    return ESGainNet(BASE_DIM + (EXTRA_DIM if cfg["extra_features"] else 0), cfg["hidden"], cfg["gamma_range"],
                     cfg["beta_range"], (cfg["anchor_gamma"], cfg["anchor_beta"]), cfg["feat_clip"])


def noise(cfg: dict, net: ESGainNet, it: int, pair: int) -> np.ndarray:
    rng = np.random.default_rng([cfg["seed"], it, pair])
    if cfg["bias_only"]:
        eps = np.zeros(net.n_params)
        eps[net.bias_index()] = rng.standard_normal(len(net.bias_index()))
        return eps
    return rng.standard_normal(net.n_params)


def read_list(path: str) -> list[str]:
    return [ln.strip() for ln in open(path) if ln.strip()]


# ---------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------
_W: dict = {}


def _init_worker(cfg: dict, with_stats: bool):
    from fr3_hocbf.sim.rollout import make_rollout_context
    _W.clear()
    _W.update(cfg=cfg, args=eval_args(cfg), context=make_rollout_context(), net=make_net(cfg), theta_key=None)
    _W["args_train"] = _W["args"]
    if cfg.get("train_max_s") is not None:
        _W["args_train"] = argparse.Namespace(**vars(_W["args"]))
        _W["args_train"].max_steps = int(round(cfg["train_max_s"] / _W["args"].dt))
    if with_stats:
        st = np.load(Path(cfg["out_dir"]) / "stats.npz")
        _W["net"].set_stats(st["mean"], st["std"])


def _params(theta_src) -> dict:
    """theta_src: ('center', it) | ('file', path) | ('theta0',). Cached per worker."""
    if _W["theta_key"] != theta_src:
        net, cfg = _W["net"], _W["cfg"]
        if theta_src[0] == "center":
            th = np.load(Path(cfg["out_dir"]) / "theta" / f"center_{theta_src[1]:04d}.npy")
        elif theta_src[0] == "file":
            th = np.load(theta_src[1])
        else:
            th = net.init_theta(cfg["seed"])
        _W.update(theta_key=theta_src, theta=th)
    return _W["theta"]


def reward_of(s: dict, rows: list[dict], cfg: dict) -> tuple[float, str]:
    if s["min_h"] < -cfg["viol_tol"]:
        out, r = "violation", cfg["r_violation"]
    elif s["qp_fail_count"] > 0:
        out, r = "qp_fail", cfg["r_qpfail"]
    elif s["success"]:
        T = s["max_sim_duration_s"]
        out, r = "safe_success", 1.0 + cfg["w_time"] * (T - s["task_completion_time_s"]) / T
    else:
        out = "timeout"
        r = cfg["w_timeout"] * float(np.clip(1.0 - s["final_dist_to_goal"] / max(s["initial_dist_to_goal"], 1e-9), 0, 1))
    if cfg["w_intervention"] and rows:
        ratio = [x["intervention_l2"] / max(x["ddq_nom_norm"], 1e-9) for x in rows if np.isfinite(x["intervention_l2"])]
        r -= cfg["w_intervention"] * (float(np.mean(ratio)) if ratio else 0.0)
    return float(r), out


def _run(job: dict) -> dict:
    """job: tag, theta (source), it, pair, sign, scenario, rec_feat, keep_gains, keep_rows."""
    from fr3_hocbf.evaluation.compare_rollout_policies import rollout_one_policy
    cfg, net = _W["cfg"], _W["net"]
    th = _params(job["theta"])
    if job["sign"]:
        th = th + job["sign"] * cfg["sigma"] * noise(cfg, net, job["it"], job["pair"])
    P = net.unpack(th)
    feats, g_out = [], []

    def gain_fn(**kw):
        z = raw_features(k=kw["k"], q_arm=kw["q_arm"], dq_arm=kw["dq_arm"], ddq_nominal=kw["ddq_nominal"],
                         all_pair_terms=kw["all_pair_terms"], dt=kw["dt"], extra=cfg["extra_features"])
        if job["rec_feat"]:
            feats.append(z)
        g = net.gains(P, z)
        g_out.append(g)
        return g

    t0 = time.time()
    args = _W["args_train"] if job["tag"] == "cand" else _W["args"]
    s, rows = rollout_one_policy(_W["context"], job["scenario"], MODE, args, gain_fn=gain_fn)
    r, out = reward_of(s, rows, cfg)
    g = np.asarray(g_out)
    res = {k: job[k] for k in ("tag", "it", "pair", "sign", "scenario")}
    res.update(reward=r, outcome=out, steps=s["steps"], t_goal=s["task_completion_time_s"],
               fallback_count=s["fallback_count"], gamma_mean=float(g[:, 0].mean()), beta_mean=float(g[:, 1].mean()),
               wall=time.time() - t0)
    if job["keep_gains"]:
        res["gains"] = g
    if job["rec_feat"]:
        res["feats"] = np.asarray(feats)
    if job["keep_rows"]:
        res["summary"], res["rows"] = s, rows
    return res


def job(tag, theta, scenario, it=-1, pair=-1, sign=0, rec_feat=False, keep_gains=False, keep_rows=False) -> dict:
    return dict(tag=tag, theta=theta, scenario=scenario, it=it, pair=pair, sign=sign, rec_feat=rec_feat,
                keep_gains=keep_gains, keep_rows=keep_rows)


def run_jobs(pool, jobs: list[dict], chunksize: int) -> list[dict]:
    return list(pool.imap_unordered(_run, jobs, chunksize=chunksize))


# ---------------------------------------------------------------------
# main
# ---------------------------------------------------------------------
def shares(res: list[dict]) -> dict:
    n = max(1, len(res))
    return {o: 100.0 * sum(r["outcome"] == o for r in res) / n for o in OUTCOMES}


def center_val_summary(res: list[dict]) -> dict:
    g = np.concatenate([r["gains"] for r in res])
    succ = [r["t_goal"] for r in res if r["outcome"] == "safe_success"]
    return {"reward": float(np.mean([r["reward"] for r in res])), **shares(res),
            "t_goal_mean": float(np.mean(succ)) if succ else float("nan"),
            "gamma_mean": float(g[:, 0].mean()), "gamma_p05": float(np.percentile(g[:, 0], 5)),
            "gamma_p95": float(np.percentile(g[:, 0], 95)), "beta_mean": float(g[:, 1].mean()),
            "beta_p05": float(np.percentile(g[:, 1], 5)), "beta_p95": float(np.percentile(g[:, 1], 95)),
            "n": len(res)}


def evaluate(cfg: dict, a) -> None:
    out_dir = Path(cfg["out_dir"])
    theta = ("theta0",) if a.eval_theta == "anchor" else ("file", str(Path(a.eval_theta).resolve()))
    scen = read_list(a.eval_list)
    with_stats = (out_dir / "stats.npz").exists()
    if not with_stats and theta[0] != "theta0":
        raise RuntimeError(f"{out_dir}/stats.npz missing")
    jobs = [job("eval", theta, s, keep_gains=True, keep_rows=True, rec_feat=a.eval_features) for s in scen]
    t0 = time.time()
    with mp.Pool(cfg["workers"], _init_worker, (cfg, with_stats)) as pool:
        res = run_jobs(pool, jobs, 1)
    order = {s: i for i, s in enumerate(scen)}
    res.sort(key=lambda r: order[r["scenario"]])
    write_csv(f"{a.eval_out}_summary.csv", [dict(r["summary"], reward=r["reward"], outcome=r["outcome"]) for r in res])
    if a.eval_features:
        np.savez_compressed(
            f"{a.eval_out}_features.npz", z=np.concatenate([r["feats"] for r in res]).astype(np.float32),
            gains=np.concatenate([r["gains"] for r in res]),
            run=np.concatenate([np.full(len(r["gains"]), i) for i, r in enumerate(res)]),
            k=np.concatenate([np.arange(len(r["gains"])) for r in res]),
            scenario=np.array([r["scenario"] for r in res]), outcome=np.array([r["outcome"] for r in res]))
    if a.eval_steps:
        tmp = f"{a.eval_out}_steps.csv"
        write_csv(tmp, [x for r in res for x in r["rows"]])
        with open(tmp, "rb") as fi, gzip.open(tmp + ".gz", "wb") as fo:
            shutil.copyfileobj(fi, fo)
        os.remove(tmp)
    v = center_val_summary(res)
    print(json.dumps({k: round(x, 4) if isinstance(x, float) else x for k, x in v.items()}))
    print(f"eval {len(res)} runs in {time.time() - t0:.0f} s -> {a.eval_out}_summary.csv")


def compute_stats(cfg: dict, net: ESGainNet, train: list[str]) -> None:
    """Feature mean/std from anchor-constant rollouts (theta0: output independent of the stats)."""
    jobs = [job("stats", ("theta0",), s, rec_feat=True) for s in train[: cfg["stats_scenarios"]]]
    t0 = time.time()
    with mp.Pool(cfg["workers"], _init_worker, (cfg, False)) as pool:
        res = run_jobs(pool, jobs, 1)
    Z = np.concatenate([r["feats"] for r in res])
    mean, std = Z.mean(axis=0), np.clip(Z.std(axis=0), 1e-6, None)
    np.savez(Path(cfg["out_dir"]) / "stats.npz", mean=mean, std=std, n_steps=len(Z), n_runs=len(res))
    print(f"stats: {len(res)} anchor runs, {len(Z)} steps, {time.time() - t0:.0f} s; outcomes {shares(res)}")


def main():
    a = build_parser().parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(a).items()}
    cfg["out_dir"] = str(out_dir.resolve())

    if a.eval_theta is not None:
        if (out_dir / "config.json").exists():  # policy/stack settings of the training run
            saved = json.load(open(out_dir / "config.json"))
            for k in ("hidden", "gamma_range", "beta_range", "anchor_gamma", "anchor_beta", "extra_features",
                      "feat_clip", "seed", "recover_beta", "brake_margin", "nominal_ns_damping", "obstacle_timing",
                      "viol_tol", "r_violation", "r_qpfail", "w_time", "w_timeout", "w_intervention"):
                cfg[k] = saved[k]
        return evaluate(cfg, a)

    train = read_list(a.train_list)
    val_all = read_list(a.val_list)
    val = sorted(np.random.default_rng(a.seed + 7).choice(val_all, size=min(a.val_n, len(val_all)), replace=False).tolist())
    assert not set(train) & set(val_all), "training and validation scenarios overlap"
    net = make_net(cfg)
    theta_dir = out_dir / "theta"
    theta_dir.mkdir(exist_ok=True)

    # resume or start
    log_path = out_dir / "log.jsonl"
    centers = sorted(theta_dir.glob("center_*.npy"))
    if centers and (out_dir / "adam.npz").exists():
        it0 = int(centers[-1].stem.split("_")[1])
        st = np.load(out_dir / "adam.npz")
        m, v, t_adam = st["m"], st["v"], int(st["t"])
        theta = np.load(centers[-1])
        best = json.load(open(out_dir / "best.json")) if (out_dir / "best.json").exists() else {"reward": -np.inf}
        print(f"resume at iteration {it0}")
    else:
        it0, t_adam = 0, 0
        theta = net.init_theta(a.seed)
        m, v = np.zeros_like(theta), np.zeros_like(theta)
        best = {"reward": -np.inf}
        np.save(theta_dir / "center_0000.npy", theta)
        json.dump(cfg, open(out_dir / "config.json", "w"), indent=1)
        open(out_dir / "val_list.txt", "w").write("\n".join(val) + "\n")
        log_path.unlink(missing_ok=True)
    if not (out_dir / "stats.npz").exists():
        compute_stats(cfg, net, train)

    decay_mask = np.ones(net.n_params)
    decay_mask[net.bias_index()] = 0.0
    train_mask = np.zeros(net.n_params)
    if a.bias_only:
        train_mask[net.bias_index()] = 1.0
    else:
        train_mask[:] = 1.0
    print(f"params {net.n_params}, {'bias-only' if a.bias_only else 'full'}; train {len(train)}, val {len(val)}; "
          f"{2 * a.n_pairs} candidates x {a.batch} scenarios per iteration, {a.workers} workers")

    with mp.Pool(a.workers, _init_worker, (cfg, True)) as pool:
        for it in range(it0, a.iters + 1):
            t0 = time.time()
            do_val = it % a.eval_every == 0 or it == a.iters
            train_step = it < a.iters
            rng = np.random.default_rng([a.seed, it, 999])
            batch = rng.choice(len(train), size=a.batch, replace=False) if train_step else []
            jobs = [job("val", ("center", it), s, keep_gains=True) for s in val] if do_val else []
            jobs += [job("cand", ("center", it), train[i], it, pair, sign)
                     for pair in range(a.n_pairs) for sign in (1, -1) for i in batch]
            res = run_jobs(pool, jobs, a.chunksize)
            rec = {"iter": it}
            cand = [r for r in res if r["tag"] == "cand"]
            if train_step:
                F = np.zeros((a.n_pairs, 2))
                for pair in range(a.n_pairs):
                    for j, sign in enumerate((1, -1)):
                        F[pair, j] = np.mean([r["reward"] for r in cand if r["pair"] == pair and r["sign"] == sign])
                w = (rankdata(F.ravel()) - 1) / (F.size - 1) - 0.5  # centered ranks, ties averaged
                w = w.reshape(F.shape)
                g = np.zeros(net.n_params)
                for pair in range(a.n_pairs):
                    g += (w[pair, 0] - w[pair, 1]) * noise(cfg, net, it, pair)
                g /= 2 * a.n_pairs * a.sigma
                # Adam on the loss -fitness + weight decay (not on the output bias)
                grad = (-g + a.weight_decay * decay_mask * theta) * train_mask
                t_adam += 1
                m = a.adam_b1 * m + (1 - a.adam_b1) * grad
                v = a.adam_b2 * v + (1 - a.adam_b2) * grad ** 2
                mh, vh = m / (1 - a.adam_b1 ** t_adam), v / (1 - a.adam_b2 ** t_adam)
                theta = theta - a.lr * mh / (np.sqrt(vh) + 1e-8)
                np.save(theta_dir / f"center_{it + 1:04d}.npy", theta)
                np.savez(out_dir / "adam.npz", m=m, v=v, t=t_adam)
                Fr = np.array([r["reward"] for r in cand])
                rec.update(fit_mean=float(F.mean()), fit_max=float(F.max()), fit_min=float(F.min()),
                           fit_std=float(F.std()), n_distinct=int(len(np.unique(F))), grad_norm=float(np.linalg.norm(g)),
                           cand_outcomes=shares(cand), cand_gamma_mean=float(np.mean([r["gamma_mean"] for r in cand])),
                           cand_beta_mean=float(np.mean([r["beta_mean"] for r in cand])),
                           cand_reward_mean=float(Fr.mean()), batch=[Path(train[i]).stem for i in batch])
                if a.train_max_s is not None:  # % of candidate runs stopped by the training cap
                    cap = int(round(a.train_max_s / eval_args(cfg).dt))
                    rec["cand_capped"] = 100.0 * float(np.mean([r["outcome"] == "timeout" and r["steps"] >= cap
                                                                for r in cand]))
            th0 = net.init_theta(a.seed)
            P = net.unpack(theta)
            rec["bias_gains"] = list(net.gains({**P, "W3": np.zeros_like(P["W3"])}, net.mean))  # gains at W3 = 0
            rec["dtheta_norm"] = float(np.linalg.norm(theta - th0))
            rec["w3_norm"] = float(np.linalg.norm(P["W3"]))
            if do_val:
                vres = sorted((r for r in res if r["tag"] == "val"), key=lambda r: r["scenario"])
                vr = center_val_summary(vres)
                (out_dir / "val").mkdir(exist_ok=True)
                write_csv(str(out_dir / "val" / f"iter_{it:04d}.csv"),
                          [{k: r[k] for k in ("scenario", "reward", "outcome", "steps", "t_goal", "fallback_count",
                                              "gamma_mean", "beta_mean")} for r in vres])
                rec["val"] = vr
                if vr["reward"] > best["reward"]:
                    best = {"iter": it, **vr}
                    shutil.copy(theta_dir / f"center_{it:04d}.npy", out_dir / "best_theta.npy")
                    json.dump(best, open(out_dir / "best.json", "w"), indent=1)
            rec["wall_s"] = time.time() - t0
            rec["job_wall_max_s"] = float(max(r["wall"] for r in res)) if res else 0.0
            rec["job_wall_sum_s"] = float(sum(r["wall"] for r in res))
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            msg = f"[{it:4d}] {rec['wall_s']:6.0f}s"
            if train_step:
                msg += (f" fit {rec['fit_mean']:+.3f} (max {rec['fit_max']:+.3f}, std {rec['fit_std']:.3f}, "
                        f"{rec['n_distinct']} distinct) cand gamma/beta {rec['cand_gamma_mean']:.1f}/{rec['cand_beta_mean']:.2f}")
                if "cand_capped" in rec:
                    msg += f" capped {rec['cand_capped']:.0f}%"
            if do_val:
                msg += (f" | val R {vr['reward']:+.3f} safe {vr['safe_success']:.0f} viol {vr['violation']:.0f} "
                        f"qpf {vr['qp_fail']:.0f} to {vr['timeout']:.0f} g {vr['gamma_mean']:.1f} b {vr['beta_mean']:.2f}")
            print(msg, flush=True)


if __name__ == "__main__":
    main()
