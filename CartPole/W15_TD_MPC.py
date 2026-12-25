# -*- coding: utf-8 -*-
"""W15. TD-MPC  ·  CartPole   (단일 파일: 다른 모듈을 import하지 않음)

계보     : PlaNet  →  TD-MPC
바뀐 것   : 잠재 TOLD 모델 + TD 학습 가치 + 잠재 MPPI 계획
게임     : CartPole-v1 
실행     : python CartPole/W15_TD_MPC.py --seed 10          (예산 --steps = 환경 step 수, 결과: runs/TD_MPC_CartPole/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
행동     : 연속 계획값 a ∈ [−1, 1]을 쓰고 환경에는 a > 0 이면 오른쪽(1), 아니면 왼쪽(0)을 준다.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — TD-MPC   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : TOLD latent model: encoder z = h(s), dynamics z' = d(z, a), reward R(z, a), Q-functions, policy π(z);
             target copy (2 Q)
Parameters : planning horizon H, samples N, policy samples N_π, iterations, elites K, temperature τ, ρ
(CartPole only: a termination head c(z) is added; planning multiplies by Π(1 − c), BCE on the done flag)
for each environment step do
    Latent MPPI: N Gaussian sequences + N_π policy sequences; value = Σ γ^t R + γ^H Q(z_H, π(z_H));
        refit mean/std to the top K weighted by exp(τ · value); act with a sampled elite (random during seed steps)
    Sample sequences (s_t, a_t, r_t, s_{t+1}), t = 0 … H_train − 1
    Unroll z_{t+1} = d(z_t, a_t) from z_0 = h(s_0): Σ ρ^t [c_1 ‖z_{t+1} − h⁻(s_{t+1})‖² + c_2 ℓ(R, r_t)
        + c_3 ℓ(Q, r_t + γ min Q⁻(h⁻(s_{t+1}), π(·)))]  (ℓ = squared error)
    Policy: −Σ ρ^t min Q(z_t, π(z_t)) on detached latents (exploration std decays linearly)
    Polyak update of the target copy
end for
"""

import argparse
import copy
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "TD_MPC_CartPole"
ENV_ID = "CartPole-v1"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    latent=50, hidden=256, lr=0.001, batch_size=256,
    horizon=5, train_horizon=5, samples=512, pi_samples=24,
    iterations=6, elites=64, temperature=0.5, momentum=0.1,
    min_std=0.05, max_std=2.0, max_explore_std=0.5, gamma=0.99,
    rho=0.5, c_cons=2.0, c_rew=0.5, c_val=0.1,
    tau=0.01, grad_clip=10.0, total_steps=30000, seed_steps=1000,
    std_decay_steps=10000,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """CartPole·InvertedPendulum: 쓰러지면 terminated → 시간 끝까지 버티면(terminated 아님) 성공."""
    return not bool(terminated)


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


def mlp(i, o, h, out_act=None):
    layers = [nn.Linear(i, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, o)]
    return nn.Sequential(*layers, *([out_act] if out_act else []))


class TOLD(nn.Module):
    """잠재 모델: encoder h(s), dynamics d(z, a), reward R(z, a), Q(z, a) 여럿, 정책 π(z)."""

    def __init__(self, n, m, cfg, device):
        super().__init__()
        L, H = cfg["latent"], cfg["hidden"]
        self.enc = mlp(n, L, H)
        self.dyn = mlp(L + m, L, H)
        self.rew = mlp(L + m, 1, H)
        self.qs = nn.ModuleList([mlp(L + m, 1, H) for _ in range(2)])
        self.pi = mlp(L, m, H)
        self.term = mlp(L, 1, H)              # CartPole: 종료 예측 (보상이 늘 1이라 종료를 모르면 계획이 행동을 구별하지 못함)
        self.to(device)

    def next(self, z, a):
        za = torch.cat([z, a], -1)
        return self.dyn(za), self.rew(za)

    def q_all(self, z, a):
        za = torch.cat([z, a], -1)
        return torch.stack([q(za) for q in self.qs])

    def policy(self, z, std=0.0):
        a = torch.tanh(self.pi(z))
        return (a + std * torch.randn_like(a)).clamp(-1, 1), None


def q_value(model, z, a, two=None, rand=True):
    q = model.q_all(z, a)
    return torch.min(q[0], q[1]).squeeze(-1)


@torch.no_grad()
def estimate(model, z, acts, cfg, two):
    G, disc = 0.0, torch.ones(len(z), device=z.device)
    for t in range(acts.shape[1]):
        z, r = model.next(z, acts[:, t])
        r = r.squeeze(-1)
        G = G + disc * r
        disc = disc * (1 - torch.sigmoid(model.term(z)).squeeze(-1))
        disc = disc * cfg["gamma"]
    return G + disc * q_value(model, z, model.policy(z, cfg["min_std"])[0], two)


@torch.no_grad()
def plan(model, s, prev_mean, cfg, std_pi, device, m, two):
    """잠재 MPPI: 정책 궤적 N_π개 + Gaussian 표본 N개, 상위 K개를 exp(τ·값) 가중으로 평균·표준편차 갱신."""
    H, N, Np = cfg["horizon"], cfg["samples"], cfg["pi_samples"]
    z0 = model.enc(torch.as_tensor(s, device=device, dtype=torch.float32)[None])
    zp = z0.expand(Np, -1)
    pi_acts = []
    for t in range(H):
        a = model.policy(zp, std_pi)[0]
        pi_acts.append(a)
        zp = model.next(zp, a)[0]
    pi_acts = torch.stack(pi_acts, 1)
    mean = prev_mean.clone()
    std = torch.full((H, m), cfg["max_std"], device=device)
    for _ in range(cfg["iterations"]):
        acts = torch.cat([(mean + std * torch.randn(N, H, m, device=device)).clamp(-1, 1), pi_acts])
        val = estimate(model, z0.expand(len(acts), -1), acts, cfg, two).nan_to_num(0.0)
        top = val.topk(min(cfg["elites"], len(val))).indices
        ev, ea = val[top], acts[top]
        w = torch.exp(cfg["temperature"] * (ev - ev.max()))
        w = w / w.sum()
        new_mean = (w[:, None, None] * ea).sum(0)
        std = ((w[:, None, None] * (ea - new_mean) ** 2).sum(0)).sqrt().clamp(cfg["min_std"], cfg["max_std"])
        mean = cfg["momentum"] * mean + (1 - cfg["momentum"]) * new_mean
    i = torch.multinomial(w, 1)[0]
    a = (ea[i, 0] + std[0] * torch.randn(m, device=device)).clamp(-1, 1)
    return a, mean


def env_action(a):
    """연속 계획값 a ∈ [−1, 1] → 이산 행동 (a > 0 이면 오른쪽)."""
    return int(a[0] > 0)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(samples=32, pi_samples=4, iterations=1, batch_size=32, seed_steps=300, update_every=4)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n = env.observation_space.shape[0]
    m = 1 if isinstance(env.action_space, gym.spaces.Discrete) else env.action_space.shape[0]
    two = TwoHot(cfg["bins"], -10.0, 10.0, device) if cfg.get("bins") else None
    # [PC] Input  : TOLD latent model: encoder z = h(s), dynamics z' = d(z, a), reward R(z, a), Q-functions, policy π(z);
    model = TOLD(n, m, cfg, device)
    target = copy.deepcopy(model)
    pi_params = list(model.pi.parameters())
    mopt = optim.Adam([p for k, p in model.named_parameters() if not k.startswith("pi.")], lr=cfg["lr"])
    popt = optim.Adam(pi_params, lr=cfg["lr"])
    # [PC] Parameters : planning horizon H, samples N, policy samples N_π, iterations, elites K, temperature τ, ρ
    H, Hs = cfg["horizon"], cfg["train_horizon"]
    Sb = np.zeros((total_steps + 1, n), np.float32)
    Ab = np.zeros((total_steps + 1, m), np.float32)
    Rb = np.zeros(total_steps + 1, np.float32)
    S2b = np.zeros((total_steps + 1, n), np.float32)
    Db = np.zeros(total_steps + 1, np.float32)
    Eb = np.zeros(total_steps + 1, np.int64)
    q_scale, ep, t0 = 1.0, 0, time.time()
    s, _ = env.reset(seed=seed)
    mean = torch.zeros(H, m, device=device)
    ret, length = 0.0, 0
    # [PC] for each environment step do
    for step in range(total_steps):
        std_pi = max(cfg["min_std"], cfg["max_explore_std"] * (1 - step / cfg["std_decay_steps"]))
        # [PC] Latent MPPI: N Gaussian sequences + N_π policy sequences; value = Σ γ^t R + γ^H Q(z_H, π(z_H));
        if step < cfg["seed_steps"]:
            a = rng.uniform(-1, 1, m).astype(np.float32)
        else:
            at, mean = plan(model, s, mean, cfg, std_pi, device, m, two)
            a = at.cpu().numpy()
            mean = torch.cat([mean[1:], torch.zeros(1, m, device=device)])
        s2, r, terminated, truncated, _ = env.step(env_action(a))
        Sb[step], Ab[step], Rb[step], S2b[step], Db[step], Eb[step] = s, a, r, s2, float(terminated), ep
        s, ret, length = s2, ret + float(r), length + 1
        if terminated or truncated:
            rec.episode(step + 1, ret, length, is_success(terminated, r))
            print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} length={length} step={step + 1} ({time.time() - t0:.0f}s)", flush=True)
            s, _ = env.reset()
            ret, length, ep = 0.0, 0, ep + 1
            mean = torch.zeros(H, m, device=device)
        if step + 1 < cfg["seed_steps"] or step < Hs:
            continue
        if step + 1 > cfg["seed_steps"] and step % cfg.get("update_every", 1):
            continue
        n_upd = cfg["seed_steps"] if step + 1 == cfg["seed_steps"] else 1
        for _ in range(n_upd):
            # [PC] Sample sequences (s_t, a_t, r_t, s_{t+1}), t = 0 … H_train − 1
            idx = rng.integers(0, step - Hs + 1, cfg["batch_size"] * 2)
            idx = idx[Eb[idx] == Eb[idx + Hs - 1]][:cfg["batch_size"]]
            seq = idx[:, None] + np.arange(Hs)[None]
            f = lambda x: torch.as_tensor(x[seq], device=device).transpose(0, 1)
            bs, ba, br, bs2, bd = f(Sb), f(Ab), f(Rb), f(S2b), f(Db)
            # [PC] Unroll z_{t+1} = d(z_t, a_t) from z_0 = h(s_0): Σ ρ^t [c_1 ‖z_{t+1} − h⁻(s_{t+1})‖² + c_2 ℓ(R, r_t)
            z = model.enc(bs[0])
            loss, zs = 0.0, []
            for t in range(Hs):
                with torch.no_grad():
                    zt = target.enc(bs2[t])
                    a2 = model.policy(zt, cfg["min_std"])[0]
                    td = br[t] + cfg["gamma"] * (1 - bd[t]) * q_value(target, zt, a2)
                zs.append(z.detach())
                qs = model.q_all(z, ba[t])
                z, rp = model.next(z, ba[t])
                w = cfg["rho"] ** t
                loss = loss + w * (cfg["c_cons"] * ((z - zt) ** 2).mean() + cfg["c_rew"] * ((rp.squeeze(-1) - br[t]) ** 2).mean()
                                   + cfg["c_val"] * sum(((q.squeeze(-1) - td) ** 2).mean() for q in qs))
                loss = loss + w * F.binary_cross_entropy_with_logits(model.term(z).squeeze(-1), bd[t])
            mopt.zero_grad()
            (loss / Hs).backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            mopt.step()
            # [PC] Policy: −Σ ρ^t min Q(z_t, π(z_t)) on detached latents (exploration std decays linearly)
            ploss = 0.0
            for t, zd in enumerate(zs):
                a_pi, logp = model.policy(zd, std_pi)
                ploss = ploss - cfg["rho"] ** t * q_value(model, zd, a_pi).mean()
            popt.zero_grad()
            (ploss / Hs).backward()
            popt.step()
            # [PC] Polyak update of the target copy
            with torch.no_grad():
                for p, tp in zip(model.parameters(), target.parameters()):
                    tp.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
    env.close()
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

