"""PPO (stable-baselines3) training of the RL policy in front of the hard HOCBF-QP filter (sim/gym_env.py).

Scenarios: the 1000 ES training scenarios; --val-n of them (fixed split) are held out for validation, sets A and B are
never read here. Episodes are capped at --max-s (30 s) in training and validation. Every --val-every steps the mean
policy runs the validation episodes (in the env workers; as in the evaluation, a violation does not stop the run);
best_policy.npz is the checkpoint with the most safe successes there (ties: fewer QP fails). Validation of 40/2 on the
same split is written to val_base.json first.

--ubar (Cheng et al. 2019, "guiding" version): a second network u_bar(obs) is added to the policy's output in front of the
QP. After every PPO iteration it is refitted on the states of that iteration to decay * u_bar + (u_safe - u_nom), i.e.
the past corrections of the stack. Cheng sums them without forgetting (decay 1); here that drives the arm into deadlocks (the
QP only ever corrects away from obstacles, so u_bar never shrinks; data/rl_cbf/check_ubar_decay.py). Use --corr-ref policy with it, so that u_bar costs reward too.

Outputs in --out-dir: config.json, val_base.json, log.jsonl (one line per validation), policy/step_*.npz (network of
policy/rl_policy.NumpyMlp), best_policy.npz + best.json, model.zip + vecnorm.pkl (for --resume).

Run from src/: python -m fr3_hocbf.train.train_ppo --variant residual --total-steps 1e7 --out-dir ...
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from fr3_hocbf.common_io import read_list_file  # noqa: E402
from fr3_hocbf.policy.rl_policy import DDQ_SCALE, VARIANTS, NumpyMlp  # noqa: E402
from fr3_hocbf.sim.gym_env import OUTCOMES, FR3CbfEnv, RewardCfg  # noqa: E402

TRAIN_LIST = "/repo/data/es_train/train_set.txt"
SPLIT_SEED = 20261210


def split_scenarios(train_list: str = TRAIN_LIST, val_n: int = 50) -> tuple[list[str], list[str]]:
    """(train, val): val_n fixed random scenarios of the list are held out."""
    scen = read_list_file(train_list)
    held = set(np.random.default_rng(SPLIT_SEED).permutation(len(scen))[:val_n].tolist())
    return [s for i, s in enumerate(scen) if i not in held], [s for i, s in enumerate(scen) if i in held]


class WorkerEnv(FR3CbfEnv):
    """Training env that can also run its share of the validation episodes in a second, separate env."""

    def __init__(self, rank: int, n_envs: int, train: list[str], val: list[str], variant: str, use_filter: bool,
                 reward: RewardCfg, max_s: float | None, ns_damping: float = 0.0, ubar_decay: float | None = None,
                 goal_tol: float | None = None, obs_target: bool = False):
        super().__init__(train, variant, use_filter, reward, max_s=max_s, ns_damping=ns_damping, ubar_decay=ubar_decay,
                         goal_tol=goal_tol, obs_target=obs_target)
        self._share = val[rank::n_envs]
        self._val_env = FR3CbfEnv(val, variant, use_filter, reward, end_on_violation=False, max_s=max_s,
                                  ns_damping=ns_damping, obs_target=obs_target)

    def set_ubar(self, weights) -> None:
        super().set_ubar(weights)
        self._val_env.set_ubar(weights)

    def run_val(self, weights: dict) -> list[dict]:
        policy = NumpyMlp(weights)
        return [self._val_env.run_episode(s, policy) for s in self._share]

    def run_base(self) -> list[dict]:
        env = FR3CbfEnv(self._share, "residual", True, self.rw, end_on_violation=False, max_s=self.max_s)
        return [env.run_episode(s, None) for s in self._share]


def policy_weights(policy) -> dict:
    """SB3 MlpPolicy actor -> arrays for NumpyMlp."""
    import torch
    lin = [m for m in policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)] + [policy.action_net]
    out = {}
    for i, m in enumerate(lin):
        out[f"W{i}"], out[f"b{i}"] = m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()
    return out


class UbarFit:
    """u_bar: tanh MLP obs -> rad/s^2 / DDQ_SCALE, refitted (warm start) on each PPO iteration. Starts at exactly 0."""

    def __init__(self, dim: int, hidden: int = 256, lr: float = 1e-3, epochs: int = 5, batch: int = 512):
        import torch
        nn = torch.nn
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 7))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.epochs, self.batch = epochs, batch

    def fit(self, X: np.ndarray, Y: np.ndarray) -> float:
        """Y in rad/s^2; returns R^2 on the data before this refit (how well u_bar already matched its new target)."""
        import torch
        X, Y = torch.as_tensor(X), torch.as_tensor(Y / DDQ_SCALE.astype(np.float32))
        with torch.no_grad():
            r2 = 1.0 - float(((self.net(X) - Y) ** 2).sum() / (Y ** 2).sum().clamp(min=1e-9))
        for _ in range(self.epochs):
            for idx in torch.randperm(len(X)).split(self.batch):
                loss = ((self.net(X[idx]) - Y[idx]) ** 2).mean()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
        return r2

    def weights(self, prefix: str = "") -> dict:
        out = {}
        for i, m in enumerate((self.net[0], self.net[2], self.net[4])):
            out[f"{prefix}W{i}"], out[f"{prefix}b{i}"] = m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()
        return out

    def state(self) -> dict:
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict()}

    def load(self, st: dict) -> None:
        self.net.load_state_dict(st["net"])
        self.opt.load_state_dict(st["opt"])


def summary(stats: list[dict]) -> dict:
    n = max(1, len(stats))
    out = {"n": len(stats), **{o: 100.0 * sum(s["outcome"] == o for s in stats) / n for o in OUTCOMES}}
    for k in ("ep_reward", "progress", "corr", "act", "steps", "cbf_norm_mean", "cbf_active_rate", "corr_norm_mean",
              "out_of_limits_rate", "final_dist", "ubar_norm_mean"):
        out[k] = float(np.mean([s[k] for s in stats])) if stats else float("nan")
    out["end_within_5cm"] = 100.0 * sum(s["final_dist"] < 0.05 for s in stats) / n
    t = [s["t_s"] for s in stats if s["outcome"] == "safe_success"]
    out["t_success"] = float(np.mean(t)) if t else float("nan")
    return out


def short(s: dict) -> str:
    return (f"safe {s['safe_success']:.0f} viol {s['violation']:.0f} qpf {s['qp_fail']:.0f} to {s['timeout']:.0f} "
            f"R {s['ep_reward']:+.1f} d {s['final_dist']:.2f} <5cm {s['end_within_5cm']:.0f} |u_cbf| {s['cbf_norm_mean']:.0f}"
            + (f" |u_bar| {s['ubar_norm_mean']:.0f}" if s["ubar_norm_mean"] else ""))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--variant", choices=VARIANTS, default="residual", help="residual: PD + policy; direct: policy only.")
    p.add_argument("--no-filter", action="store_true", help="Ablation: u = u_nom, no HOCBF-QP.")
    p.add_argument("--total-steps", type=float, default=1e7)
    p.add_argument("--resume", action="store_true", help="Continue from model.zip in --out-dir up to --total-steps.")
    p.add_argument("--init-from", default=None, metavar="DIR",
                   help="New run in --out-dir that starts from the last checkpoint of another run: networks and step "
                        "count carry on; all other settings are the ones given here.")
    p.add_argument("--train-list", default=TRAIN_LIST)
    p.add_argument("--val-n", type=int, default=50)
    p.add_argument("--val-every", type=float, default=5e5)
    p.add_argument("--max-s", type=float, default=30.0,
                   help="Episode cap in s, training and validation (incl. the 40/2 reference); the eval CLI keeps 60 s.")
    p.add_argument("--n-envs", type=int, default=12)
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    # reward (sim/gym_env.RewardCfg)
    d = RewardCfg()
    p.add_argument("--w-p", type=float, default=d.w_p)
    p.add_argument("--w-near", type=float, default=d.w_near)
    p.add_argument("--near-scale", type=float, default=d.near_scale)
    p.add_argument("--goal-tol", type=float, default=None,
                   help="Goal tolerance in m of the training episodes (default 0.02); validation keeps the scenario's 0.02.")
    p.add_argument("--w-c", type=float, default=d.w_c)
    p.add_argument("--w-a", type=float, default=d.w_a)
    p.add_argument("--corr-ref", choices=("nom", "box", "policy"), default=d.corr_ref)
    # nominal
    p.add_argument("--ns-damping", type=float, default=0.0, help="Null-space damping Kd in u_nom, direct variant only.")
    p.add_argument("--obs-target", action="store_true", help="Direct variant: observe the smoothed goal (as train_imitation).")
    p.add_argument("--init-policy", default=None, metavar="NPZ",
                   help="New run whose actor starts from this policy (train/train_imitation.py); the critic starts untrained.")
    p.add_argument("--critic-warmup", type=float, default=0.0, help="First steps in which only the critic is trained.")
    p.add_argument("--ubar", action="store_true", help="Learn u_bar, the past corrections of the stack (see above).")
    p.add_argument("--ubar-decay", type=float, default=0.5)
    p.add_argument("--stop-check", type=float, nargs=2, default=None, metavar=("STEPS", "SAFE"),
                   help="Stop at the first validation after STEPS if no validation so far reached SAFE %% safe success.")
    p.add_argument("--stop-below", type=float, nargs=2, default=None, metavar=("SAFE", "N"),
                   help="Stop when N validations in a row have less than SAFE %% safe success.")
    # PPO
    p.add_argument("--discount", type=float, default=0.998, help="0.998 at 50 Hz = 10 s horizon (a success takes ~8 s).")
    p.add_argument("--gae-lambda", type=float, default=0.95, help="Credit window 0.02 s / (1 - discount * lambda): 0.95 = 0.4 s.")
    p.add_argument("--n-steps", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--log-std", type=float, default=None, help="Initial log std before the tanh (default: residual -2, direct -1).")
    return p


def main():
    a = build_parser().parse_args()
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

    torch.set_num_threads(a.torch_threads)
    out = Path(a.out_dir)
    (out / "policy").mkdir(parents=True, exist_ok=True)
    if not a.resume and (out / "log.jsonl").exists():
        raise SystemExit(f"{out} already holds a run (use --resume or another --out-dir)")
    train, val = split_scenarios(a.train_list, a.val_n)
    src = Path(a.init_from) if a.init_from else (out if a.resume else None)  # checkpoint to continue from
    reward = RewardCfg(w_p=a.w_p, w_near=a.w_near, near_scale=a.near_scale, w_c=a.w_c, w_a=a.w_a, corr_ref=a.corr_ref)
    total = int(a.total_steps)
    if not a.resume:
        json.dump({**vars(a), "reward": asdict(reward), "val": val}, open(out / "config.json", "w"), indent=1)

    def make(rank):
        return lambda: WorkerEnv(rank, a.n_envs, train, val, a.variant, not a.no_filter, reward, a.max_s, a.ns_damping,
                                 a.ubar_decay if a.ubar else None, a.goal_tol, a.obs_target)

    class Val(BaseCallback):
        """Validation before an update cycle, every --val-every steps; logs the training episodes in between."""

        def __init__(self):
            super().__init__()
            self.next, self.eps, self.t = 0, [], time.time()
            self.best = json.load(open(out / "best.json")) if a.resume and (out / "best.json").exists() else None
            self.stop, self.X, self.Y, self.r2 = False, [], [], float("nan")
            self.low, self.frozen = 0, False

        def _on_training_start(self) -> None:
            if a.ubar:
                self.training_env.env_method("set_ubar", ubar.weights())

        def _on_step(self) -> bool:
            infos = self.locals["infos"]
            self.eps += [i["episode_stats"] for i in infos if "episode_stats" in i]
            if a.ubar:  # model._last_obs is still the observation before this step
                keep = [j for j, i in enumerate(infos) if "ubar_target" in i]
                self.X.append(self.model._last_obs[keep].copy())
                self.Y += [infos[j]["ubar_target"] for j in keep]
            return not self.stop

        def _on_rollout_end(self) -> None:
            if a.ubar:
                self.r2 = ubar.fit(np.concatenate(self.X), np.stack(self.Y))
                self.X, self.Y = [], []
                self.training_env.env_method("set_ubar", ubar.weights())

        def _on_rollout_start(self) -> None:
            frozen = self.num_timesteps < a.critic_warmup
            if frozen != self.frozen:
                pi = self.model.policy
                for q in (*pi.mlp_extractor.policy_net.parameters(), *pi.action_net.parameters(), pi.log_std):
                    q.requires_grad_(not frozen)
                self.frozen = frozen
                print(f"[{self.num_timesteps:>9d}] actor {'fixed, training the critic only' if frozen else 'released'}", flush=True)
            if self.num_timesteps >= self.next:
                self.next = self.num_timesteps + int(a.val_every)
                self.validate()

        def validate(self) -> None:
            w = policy_weights(self.model.policy)
            full = {**w, **(ubar.weights("ubar_") if a.ubar else {}), "ns_damping": a.ns_damping}
            step, t0 = self.num_timesteps, time.time()
            res = [s for part in self.training_env.env_method("run_val", w) for s in part]
            v, tr = summary(res), summary(self.eps)
            name = out / "policy" / f"step_{step:010d}.npz"
            np.savez(name, **full)
            key = (v["safe_success"], -v["qp_fail"])
            if self.best is None or key > tuple(self.best["key"]):
                self.best = {"key": key, "step": step, "val": v}
                shutil.copy(name, out / "best_policy.npz")
                json.dump(self.best, open(out / "best.json", "w"), indent=1)
            if a.stop_check and step >= a.stop_check[0] and self.best["key"][0] < a.stop_check[1]:
                self.stop = True
                print(f"stop: best val safe success {self.best['key'][0]:.0f} % < {a.stop_check[1]:.0f} %", flush=True)
            if a.stop_below:
                self.low = self.low + 1 if v["safe_success"] < a.stop_below[0] else 0
                if self.low >= a.stop_below[1]:
                    self.stop = True
                    print(f"stop: {self.low} validations in a row below {a.stop_below[0]:.0f} %", flush=True)
            self.model.save(out / "model.zip")
            if a.ubar:
                torch.save(ubar.state(), out / "ubar.pt")
            self.training_env.save(str(out / "vecnorm.pkl"))
            log = self.model.logger.name_to_value
            rec = {"step": step, "val": v, "train": tr, "std": float(np.exp(self.model.policy.log_std.detach().numpy()).mean()),
                   "ubar_r2": self.r2, "wall_s": time.time() - self.t, "val_wall_s": time.time() - t0,
                   **{k.split("/")[1]: float(log[k]) for k in ("train/approx_kl", "train/explained_variance") if k in log},
                   "val_runs": [{k: s[k] for k in ("scenario", "outcome", "steps", "ep_reward")} for s in res]}
            open(out / "log.jsonl", "a").write(json.dumps(rec) + "\n")
            print(f"[{step:>9d}] {rec['wall_s']:5.0f}s  val {short(v)} | train n {tr['n']} {short(tr)} std {rec['std']:.2f}",
                  flush=True)
            self.eps, self.t = [], time.time()

    vec = SubprocVecEnv([make(i) for i in range(a.n_envs)])
    try:
        if not a.resume:
            base = [s for part in vec.env_method("run_base") for s in part]
            json.dump({"val": summary(base), "val_runs": base}, open(out / "val_base.json", "w"), indent=1)
            print(f"40/2 on the {len(val)} val scenarios: {short(summary(base))}", flush=True)
        ppo = dict(n_steps=a.n_steps, batch_size=a.batch_size, n_epochs=a.epochs, learning_rate=a.lr, gamma=a.discount,
                   gae_lambda=a.gae_lambda, ent_coef=a.ent_coef, target_kl=a.target_kl)
        if src is not None:
            env = VecNormalize.load(str(src / "vecnorm.pkl"), vec)
            model = PPO.load(src / "model.zip", env=env, device="cpu", **ppo)
            print(f"continue from {src} at step {model.num_timesteps}: gae {model.rollout_buffer.gae_lambda}, "
                  f"buffer {model.rollout_buffer.buffer_size} x {a.n_envs}, lr {model.lr_schedule(1.0)}, "
                  f"std {float(model.policy.log_std.exp().mean()):.2f}", flush=True)
        else:
            env = VecNormalize(vec, norm_obs=False, norm_reward=True, gamma=a.discount)
            log_std = a.log_std if a.log_std is not None else (-2.0 if a.variant == "residual" else -1.0)
            net = [a.hidden, a.hidden]
            model = PPO("MlpPolicy", env, seed=a.seed, **ppo,
                        policy_kwargs=dict(net_arch=dict(pi=net, vf=net), log_std_init=log_std), device="cpu")
        if a.init_policy:
            z = np.load(a.init_policy)
            lin = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)] + [model.policy.action_net]
            with torch.no_grad():
                for i, m in enumerate(lin):
                    m.weight.copy_(torch.as_tensor(z[f"W{i}"]))
                    m.bias.copy_(torch.as_tensor(z[f"b{i}"]))
        # the NumPy policy used in validation and evaluation must be the SB3 mean policy
        x = np.random.default_rng(0).normal(size=(64, env.observation_space.shape[0])).astype(np.float32)
        mlp = NumpyMlp(policy_weights(model.policy))
        ref = model.policy.get_distribution(torch.as_tensor(x)).distribution.mean.detach().numpy()
        assert np.allclose(np.stack([mlp(o) for o in x]), ref, atol=1e-4)
        if a.ubar:
            ubar = UbarFit(env.observation_space.shape[0])
            if src is not None:
                ubar.load(torch.load(src / "ubar.pt"))
        cb = Val()
        model.learn(total - model.num_timesteps, callback=cb, reset_num_timesteps=src is None)
        cb.validate()
    finally:
        vec.close()


if __name__ == "__main__":
    main()
