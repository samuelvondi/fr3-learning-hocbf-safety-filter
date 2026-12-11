"""Imitation learning: teach the pure-NN nominal (sim/gym_env.py, direct variant) what 40/2 does, as a start for PPO.

Round 0: 40/2 drives on the training scenarios; only its successful runs (inside --max-s, no violation) are kept.
Rounds 1..N (DAgger): the NN drives, and at every state it visits the expert's answer is recorded, so that it learns to
correct its own drift. All rounds are pooled, and the network is fitted again (warm start).

Label (--label), without the null-space damping, which is added to the NN outside (u_nom = 40 tanh(NN) - Kd N dq):
  u_safe : the acceleration 40/2 applies (QP output), clipped to the NN's range. No label where the expert's QP fails.
  pd     : what the PD asks for before the QP, scaled down to the NN's range (same direction). Does not depend on the
           obstacles, so it is smooth; the QP corrects the NN just as it corrects the PD.
After every round: the mean policy on the 150 val scenarios (2 cm, --max-s), paired with 40/2.

--obs-target adds the PD's smoothed target (a filtered goal) to the observation: 40/2 depends on it, so without it the
same observation can have different expert answers.

Outputs in --out-dir: config.json, log.jsonl, policy_round_*.npz (format of policy/rl_policy.NumpyMlp), best_policy.npz.

Run from src/: python -m fr3_hocbf.train.train_imitation --out-dir ...
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from fr3_hocbf.policy.rl_policy import DDQ_SCALE, NumpyMlp, obs_dim  # noqa: E402
from fr3_hocbf.sim.gym_env import OUTCOMES, FR3CbfEnv  # noqa: E402
from fr3_hocbf.train.train_ppo import split_scenarios  # noqa: E402

NS_DAMPING = 20.0


class ImitationEnv(FR3CbfEnv):
    """Direct variant with the PD running alongside (the expert), optionally with the smoothed target observed."""

    def __init__(self, scenarios, max_s: float, obs_target: bool, end_on_violation: bool = False):
        super().__init__(scenarios, "direct", end_on_violation=end_on_violation, track_pd=True, max_s=max_s,
                         ns_damping=NS_DAMPING, obs_target=obs_target)

    def expert(self, label: str):
        """Label at the current state, or None if there is none (u_safe: the expert's QP fails)."""
        if label == "pd":
            u = self.pd_nominal() - self._damping
            return (u * min(1.0, 1.0 / max(float(np.max(np.abs(u) / DDQ_SCALE)), 1e-9))).astype(np.float32)
        u_safe, ok, _ = self._filter(self.pd_nominal(), self.q[:7].copy(), self.dq[:7].copy())
        return np.clip(u_safe - self._damping, -DDQ_SCALE, DDQ_SCALE).astype(np.float32) if ok else None


def run(job: dict) -> dict:
    """One episode. kind: expert (40/2 drives), dagger (NN drives, expert labels), val (NN drives)."""
    env = ImitationEnv([job["scenario"]], job["max_s"], job["obs_target"])
    o, _ = env.reset(options={"scenario": job["scenario"]})
    kind, rng = job["kind"], np.random.default_rng(job.get("seed", 0))
    net = None if kind == "expert" else NumpyMlp(job["weights"])
    X, Y = [], []
    while True:
        x = o
        if kind == "expert" or (kind == "dagger" and env.k % job["every"] == 0):
            y = env.expert(job["label"])
            if y is not None:
                X.append(x)
                Y.append(y)
        if kind == "expert":
            step = env.step_ddq(env.pd_nominal())
        else:
            a = net(x)
            step = env.step(a + job["noise"] * rng.normal(size=7) if job.get("noise") else a)
        o = step[0]
        if step[2] or step[3]:
            st = step[4]["episode_stats"]
            keep = kind == "dagger" or (kind == "expert" and st["outcome"] == "safe_success")
            return {"scenario": job["scenario"], "stats": st, "X": np.array(X) if keep else None, "Y": np.array(Y) if keep else None}


def shares(stats: list[dict]) -> dict:
    out = {k: 100.0 * sum(s["outcome"] == k for s in stats) / len(stats) for k in OUTCOMES}
    out["end_within_5cm"] = 100.0 * sum(s["final_dist"] < 0.05 for s in stats) / len(stats)
    out["cbf_norm"] = float(np.mean([s["cbf_norm_mean"] for s in stats]))
    return out


def short(v: dict) -> str:
    return " / ".join(f"{v[k]:.0f}" for k in OUTCOMES) + f" (safe/viol/QP fail/timeout %), <5cm {v['end_within_5cm']:.0f}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--init", default=None, metavar="NPZ",
                   help="Start from this policy: round 0 only collects the expert runs and validates it, without a fit.")
    p.add_argument("--rounds", type=int, default=4, help="DAgger rounds after the expert round.")
    p.add_argument("--obs-target", action="store_true")
    p.add_argument("--label", choices=("u_safe", "pd"), default="u_safe")
    p.add_argument("--save-data", action="store_true", help="Write the pooled training data (~250 MB).")
    p.add_argument("--max-s", type=float, default=30.0, help="Episode cap of the expert and val runs.")
    p.add_argument("--dagger-s", type=float, default=12.0, help="Episode cap of the DAgger runs (a success takes ~8 s).")
    p.add_argument("--dagger-every", type=int, default=2, help="Record every n-th DAgger step.")
    p.add_argument("--noise", type=float, default=0.1, help="DAgger: action noise std (before the tanh) on every second run.")
    p.add_argument("--n-train", type=int, default=None, help="Only the first n training scenarios (test runs).")
    p.add_argument("--val-n", type=int, default=150)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--fit-steps", type=int, default=5000, help="Gradient steps per fit.")
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--torch-threads", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    return p


def main():
    a = build_parser().parse_args()
    import torch
    from scipy.stats import binomtest

    torch.set_num_threads(a.torch_threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "log.jsonl").exists():
        raise SystemExit(f"{out} already holds a run")
    train, val = split_scenarios(val_n=a.val_n)
    train = train[: a.n_train]
    json.dump({**vars(a), "n_train_scenarios": len(train), "val": val}, open(out / "config.json", "w"), indent=1)

    dim = obs_dim("direct", a.obs_target)
    nn = torch.nn
    net = nn.Sequential(nn.Linear(dim, a.hidden), nn.Tanh(), nn.Linear(a.hidden, a.hidden), nn.Tanh(), nn.Linear(a.hidden, 7))

    if a.init:
        z = np.load(a.init)
        with torch.no_grad():
            for i, m in enumerate((net[0], net[2], net[4])):
                m.weight.copy_(torch.as_tensor(z[f"W{i}"]))
                m.bias.copy_(torch.as_tensor(z[f"b{i}"]))

    def weights() -> dict:
        w = {}
        for i, m in enumerate((net[0], net[2], net[4])):
            w[f"W{i}"], w[f"b{i}"] = m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()
        return w

    def fit(X: np.ndarray, Y: np.ndarray) -> float:
        """Smooth L1 on the squashed output (rad/s^2 / 40); returns the mean abs error (rad/s^2) on 5 % held-out steps."""
        perm = rng.permutation(len(X))
        n_te = len(X) // 20
        te, tr = perm[:n_te], torch.as_tensor(perm[n_te:])
        Xt, Yt = torch.as_tensor(X), torch.as_tensor(Y / DDQ_SCALE.astype(np.float32))
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.fit_steps, eta_min=a.lr / 100)
        for _ in range(a.fit_steps):
            idx = tr[torch.randint(len(tr), (a.batch,))]
            loss = nn.functional.smooth_l1_loss(torch.tanh(net(Xt[idx])), Yt[idx], beta=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            return float((torch.tanh(net(Xt[te])) - Yt[te]).abs().mean()) * float(DDQ_SCALE[0])

    common = {"obs_target": a.obs_target, "label": a.label}
    data_x, data_y, best = [], [], None
    with mp.Pool(a.workers) as pool:
        base = {r["scenario"]: r["stats"] for r in pool.map(run, [{"kind": "expert", "scenario": s, "max_s": a.max_s, **common} for s in val], chunksize=1)}
        print(f"40/2 on val: {short(shares(list(base.values())))}", flush=True)
        for rnd in range(a.rounds + 1):
            t0 = time.time()
            if rnd == 0:
                jobs = [{"kind": "expert", "scenario": s, "max_s": a.max_s, **common} for s in train]
            else:
                w = weights()
                jobs = [{"kind": "dagger", "scenario": s, "max_s": a.dagger_s, "weights": w, "every": a.dagger_every,
                         "noise": a.noise if i % 2 else 0.0, "seed": 1000 * rnd + i, **common} for i, s in enumerate(train)]
            R = pool.map(run, jobs, chunksize=1)
            new = [(r["X"], r["Y"]) for r in R if r["X"] is not None and len(r["X"])]
            data_x += [x for x, _ in new]
            data_y += [y for _, y in new]
            X, Y = np.concatenate(data_x), np.concatenate(data_y)
            t1 = time.time()
            err = fit(X, Y) if rnd > 0 or not a.init else float("nan")
            t2 = time.time()
            w = weights()
            name = out / f"policy_round_{rnd}.npz"
            np.savez(name, **w, ns_damping=NS_DAMPING)
            V = {r["scenario"]: r["stats"] for r in pool.map(run, [{"kind": "val", "scenario": s, "max_s": a.max_s, "weights": w, **common} for s in val], chunksize=1)}
            v = shares(list(V.values()))
            ok = lambda d, s: d[s]["outcome"] == "safe_success"  # noqa: E731
            g, l = sum(ok(V, s) and not ok(base, s) for s in val), sum(ok(base, s) and not ok(V, s) for s in val)
            rec = {"round": rnd, "runs_used": len(new), "steps_total": len(X), "err_rad_s2": err, "val": v, "gained": g, "lost": l,
                   "p": float(binomtest(g, g + l).pvalue) if g + l else 1.0, "train": shares([r["stats"] for r in R]),
                   "wall_collect_s": t1 - t0, "wall_fit_s": t2 - t1, "wall_val_s": time.time() - t2,
                   "val_runs": [{"scenario": s, "outcome": V[s]["outcome"], "base": base[s]["outcome"], "final_dist": V[s]["final_dist"]} for s in val]}
            open(out / "log.jsonl", "a").write(json.dumps(rec) + "\n")
            if best is None or v["safe_success"] > best:
                best = v["safe_success"]
                shutil.copy(name, out / "best_policy.npz")
            print(f"round {rnd} ({time.time() - t0:.0f} s): {len(new)} runs, {len(X)} steps in total, error {err:.1f} rad/s2 | "
                  f"val {short(v)} | vs 40/2 gained {g} lost {l} p {rec['p']:.2g}", flush=True)
    if a.save_data:
        np.savez_compressed(out / "data.npz", X=X, Y=Y)


if __name__ == "__main__":
    main()
