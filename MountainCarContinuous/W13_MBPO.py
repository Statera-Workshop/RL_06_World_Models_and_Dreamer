# -*- coding: utf-8 -*-
"""W13. MBPO  ·  MountainCarContinuous   (단일 파일: 다른 모듈을 import하지 않음)

계보     : PETS + SAC  →  MBPO
바뀐 것   : 앙상블 모델의 짧은 branched rollout을 SAC 학습 자료에 섞음
게임     : MountainCarContinuous-v0 
실행     : python MountainCarContinuous/W13_MBPO.py --seed 10          (예산 --steps = 환경 step 수, 결과: runs/MBPO_MountainCarContinuous/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — MBPO   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : probabilistic ensemble for (Δs, r), SAC policy π_φ, twin critics Q_θ1, Q_θ2   ◀
Parameters : rollout length k, rollouts per model update, real-data ratio, policy updates G per step
for each environment step do
    Take a ~ π_φ (uniform random during warm-up); add the transition to D_env
    every F steps: train the ensemble on D_env   ◀
        Branched rollouts: from real states of D_env, roll π_φ k steps in a random member; add to D_model   ◀
    G SAC updates on minibatches of D_env (ratio) ∪ D_model   ◀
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


NAME = "MBPO_MountainCarContinuous"
ENV_ID = "MountainCarContinuous-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=30000, warmup=2000, ensemble=5, model_hidden=200,
    model_lr=0.001, model_updates=1000, model_train_every=250, model_retain=5,
    rollout_batch=5000, rollout_length=1, real_ratio=0.05, updates_per_step=10,
    hidden=256, lr=0.0003, gamma=0.99, tau=0.005,
    batch_size=256,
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
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)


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


class EnsembleLinear(nn.Module):
    """E개 선형층을 한 번에 (가중치 (E, in, out), 입력 (E, B, in))."""

    def __init__(self, E, i, o):
        super().__init__()
        self.w = nn.Parameter(torch.randn(E, i, o) / np.sqrt(i))
        self.b = nn.Parameter(torch.zeros(E, 1, o))

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.w)


class ProbEnsemble(nn.Module):
    """확률적 앙상블 (Chua 2018): 구성원마다 N(μ, σ²) 출력, log σ²는 학습한 [min, max] 안으로 부드럽게 제한.
    입력은 (s, a) 정규화, 출력은 (Δs[, r]) 정규화."""

    def __init__(self, E, i, o, hidden, device):
        super().__init__()
        self.E, self.o = E, o
        self.net = nn.ModuleList([EnsembleLinear(E, i, hidden), EnsembleLinear(E, hidden, hidden),
                                  EnsembleLinear(E, hidden, hidden), EnsembleLinear(E, hidden, 2 * o)])
        self.max_lv = nn.Parameter(torch.full((1, 1, o), 0.5))
        self.min_lv = nn.Parameter(torch.full((1, 1, o), -10.0))
        self.register_buffer("in_mu", torch.zeros(i))
        self.register_buffer("in_sd", torch.ones(i))
        self.register_buffer("out_mu", torch.zeros(o))
        self.register_buffer("out_sd", torch.ones(o))
        self.to(device)

    def fit_norm(self, X, Y):
        self.in_mu.copy_(X.mean(0))
        self.in_sd.copy_(X.std(0) + 1e-6)
        self.out_mu.copy_(Y.mean(0))
        self.out_sd.copy_(Y.std(0) + 1e-6)

    def forward(self, x):
        """x (E, B, i) 원래 단위 → 정규화 공간의 (μ, log σ²)."""
        h = (x - self.in_mu) / self.in_sd
        for k, layer in enumerate(self.net):
            h = layer(h)
            if k < len(self.net) - 1:
                h = F.silu(h)
        mu, lv = h.split(self.o, -1)
        lv = self.max_lv - F.softplus(self.max_lv - lv)
        lv = self.min_lv + F.softplus(lv - self.min_lv)
        return mu, lv

    def loss(self, x, y):
        mu, lv = self(x)
        yn = (y - self.out_mu) / self.out_sd
        nll = (((mu - yn) ** 2) * torch.exp(-lv) + lv).mean()
        return nll + 0.01 * (self.max_lv.sum() - self.min_lv.sum())

    def sample(self, x):
        """원래 단위의 표본 (구성원별 입력 x (E, B, i))."""
        mu, lv = self(x)
        y = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return y * self.out_sd + self.out_mu


def train_ensemble(model, opt, X, Y, updates, batch, rng):
    """구성원마다 따로 뽑은 minibatch (bootstrap)로 NLL 최소화."""
    n = len(X)
    model.fit_norm(X, Y)
    last = 0.0
    for _ in range(updates):
        idx = torch.as_tensor(rng.integers(0, n, (model.E, batch)), device=X.device)
        loss = model.loss(X[idx], Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss)
    return last


class Actor(nn.Module):
    """tanh Gaussian 정책 (SAC)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2 * m))

    def forward(self, s, deterministic=False):
        mu, ls = self.net(s).chunk(2, -1)
        ls = ls.clamp(-5, 2)
        u = mu if deterministic else mu + torch.randn_like(mu) * ls.exp()
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - torch.log(1 - a ** 2 + 1e-6).sum(-1)
        return a, logp


class Critic(nn.Module):
    def __init__(self, n, m, h):
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(n + m, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.q2 = nn.Sequential(nn.Linear(n + m, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, s, a):
        x = torch.cat([s, a], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


def model_done(s2):
    """MountainCarContinuous 종료 = 위치 >= 0.45 (알려진 종료 함수, MBPO 원 구현과 같음)."""
    return (s2[:, 0] >= 0.45).float()


class Buffer:
    def __init__(self, n, m, cap, device):
        self.s, self.a = np.zeros((cap, n), np.float32), np.zeros((cap, m), np.float32)
        self.r, self.s2, self.d = np.zeros(cap, np.float32), np.zeros((cap, n), np.float32), np.zeros(cap, np.float32)
        self.cap, self.i, self.full, self.device = cap, 0, False, device

    def add_batch(self, s, a, r, s2, d):
        for k in range(len(s)):
            j = self.i
            self.s[j], self.a[j], self.r[j], self.s2[j], self.d[j] = s[k], a[k], r[k], s2[k], d[k]
            self.i = (j + 1) % self.cap
            self.full = self.full or self.i == 0

    def __len__(self):
        return self.cap if self.full else self.i

    def sample(self, k, rng):
        idx = rng.integers(0, len(self), k)
        f = lambda x: torch.as_tensor(x[idx], device=self.device)
        return f(self.s), f(self.a), f(self.r), f(self.s2), f(self.d)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(updates_per_step=2, rollout_batch=500, model_updates=50, warmup=500, model_train_every=500)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n, m = env.observation_space.shape[0], env.action_space.shape[0]
    hi = float(env.action_space.high[0])
    # [PC] Input  : probabilistic ensemble for (Δs, r), SAC policy π_φ, twin critics Q_θ1, Q_θ2
    model = ProbEnsemble(cfg["ensemble"], n + m, n + 1, cfg["model_hidden"], device)
    mopt = optim.Adam(model.parameters(), lr=cfg["model_lr"], weight_decay=1e-5)
    actor, critic = Actor(n, m, cfg["hidden"]).to(device), Critic(n, m, cfg["hidden"]).to(device)
    target = copy.deepcopy(critic)
    aopt, copt = optim.Adam(actor.parameters(), lr=cfg["lr"]), optim.Adam(critic.parameters(), lr=cfg["lr"])
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    alpha_opt = optim.Adam([log_alpha], lr=cfg["lr"])
    # [PC] Parameters : rollout length k, rollouts per model update, real-data ratio, policy updates G per step
    real = Buffer(n, m, total_steps + 1, device)
    fake = Buffer(n, m, cfg["rollout_batch"] * cfg["rollout_length"] * cfg["model_retain"], device)
    s, _ = env.reset(seed=seed)
    ret, length, t0, nll = 0.0, 0, time.time(), float("nan")
    # [PC] for each environment step do
    for step in range(1, total_steps + 1):
        # [PC] Take a ~ π_φ (uniform random during warm-up); add the transition to D_env
        if step <= cfg["warmup"]:
            a = env.action_space.sample() / hi
        else:
            with torch.no_grad():
                a = actor(torch.as_tensor(s, device=device, dtype=torch.float32)[None])[0][0].cpu().numpy()
        s2, r, terminated, truncated, _ = env.step((a * hi).astype(np.float32))
        real.add_batch([s], [a], [r], [s2], [float(terminated)])
        s, ret, length = s2, ret + float(r), length + 1
        if terminated or truncated:
            rec.episode(step, ret, length, is_success(terminated, r))
            print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} step={step} model_nll={nll:.3f} alpha={log_alpha.exp().item():.3f} ({time.time() - t0:.0f}s)", flush=True)
            s, _ = env.reset()
            ret, length = 0.0, 0
        if step < cfg["warmup"]:
            continue
        if step % cfg["model_train_every"] == 0 or step == cfg["warmup"]:
            # [PC] every F steps: train the ensemble on D_env
            k = len(real)
            X = torch.as_tensor(np.concatenate([real.s[:k], real.a[:k]], 1), device=device)
            Y = torch.as_tensor(np.concatenate([real.s2[:k] - real.s[:k], real.r[:k, None]], 1), device=device)
            nll = train_ensemble(model, mopt, X, Y, cfg["model_updates"], cfg["batch_size"], rng)
            # [PC] Branched rollouts: from real states of D_env, roll π_φ k steps in a random member; add to D_model
            with torch.no_grad():
                ss = real.sample(cfg["rollout_batch"], rng)[0]
                for _ in range(cfg["rollout_length"]):
                    aa = actor(ss)[0]
                    out = model.sample(torch.cat([ss, aa], -1).expand(model.E, -1, -1))
                    pick = out[torch.as_tensor(rng.integers(0, model.E, len(ss)), device=device), torch.arange(len(ss), device=device)]
                    s2m, rm = ss + pick[:, :n], pick[:, n]
                    dm = model_done(s2m)
                    fake.add_batch(ss.cpu().numpy(), aa.cpu().numpy(), rm.cpu().numpy(), s2m.cpu().numpy(), dm.cpu().numpy())
                    keep = dm < 0.5
                    if keep.sum() == 0:
                        break
                    ss = s2m[keep]
        # [PC] G SAC updates on minibatches of D_env (ratio) ∪ D_model
        for _ in range(cfg["updates_per_step"]):
            nr = int(cfg["batch_size"] * cfg["real_ratio"])
            b1, b2 = real.sample(nr, rng), fake.sample(cfg["batch_size"] - nr, rng)
            bs, ba, br, bs2, bd = (torch.cat([x, y]) for x, y in zip(b1, b2))
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                a2, lp2 = actor(bs2)
                q1t, q2t = target(bs2, a2)
                y = br + cfg["gamma"] * (1 - bd) * (torch.min(q1t, q2t) - alpha * lp2)
            q1, q2 = critic(bs, ba)
            closs = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            copt.zero_grad()
            closs.backward()
            copt.step()
            an, lp = actor(bs)
            q1n, q2n = critic(bs, an)
            aloss = (alpha * lp - torch.min(q1n, q2n)).mean()
            aopt.zero_grad()
            aloss.backward()
            aopt.step()
            al = -(log_alpha * (lp.detach() - m)).mean()
            alpha_opt.zero_grad()
            al.backward()
            alpha_opt.step()
            with torch.no_grad():
                for p, tp in zip(critic.parameters(), target.parameters()):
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

