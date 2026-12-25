# -*- coding: utf-8 -*-
"""W12. PETS  ·  CartPole   (단일 파일: 다른 모듈을 import하지 않음)

계보     : PlaNet  →  PETS
바뀐 것   : 확률적 앙상블 동역학 + TS∞ 입자 전파 + CEM 계획 (보상은 알려진 함수)
게임     : CartPole-v1 
실행     : python CartPole/W12_PETS.py --seed 10          (예산 --steps = 환경 step 수, 결과: runs/PETS_CartPole/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
행동     : 연속 계획값 a ∈ [−1, 1]을 쓰고 환경에는 a > 0 이면 오른쪽(1), 아니면 왼쪽(0)을 준다.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — PETS   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : probabilistic ensemble of E networks f_e(s, a) = N(μ_e, Σ_e) for Δs; known reward and termination   ◀
Parameters : candidates N, particles P, horizon H, CEM iterations, elites
Collect episodes with random actions
for episode = 1, … until the step budget is used do
    Train every member on its own bootstrap minibatches of all data: Gaussian NLL (+ bounds on log σ²)   ◀
    for each step of the episode do
        CEM over action sequences: each candidate is simulated with P particles (TS-∞: particle p stays with member   ◀
            p mod E, s' ~ N(μ, Σ)); score = mean predicted return; refit mean and std to the elites
        Execute the first action of the mean sequence; store (s, a, s'); shift the mean
    end for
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


NAME = "PETS_CartPole"
ENV_ID = "CartPole-v1"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=15000, prefill=1000, ensemble=5, hidden=200,
    lr=0.001, batch_size=256, model_updates=500, candidates=200,
    particles=20, horizon=25, cem_iters=5, elites=20,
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


# ======================================================================
# 알려진 보상·종료 함수 (PETS 원 논문처럼 보상은 학습하지 않는다)
# ======================================================================
def step_reward(s, a, s2, alive):
    """CartPole: 살아 있는 step마다 1, 종료 = |x| > 2.4 또는 |θ| > 0.2095."""
    dead = (s2[:, 0].abs() > 2.4) | (s2[:, 2].abs() > 0.2095)
    return alive.float(), alive & ~dead


def env_action(a):
    """연속 계획값 a ∈ [−1, 1] → 이산 행동 (a > 0 이면 오른쪽)."""
    return int(a[0] > 0)


def model_action(a):
    return torch.sign(a) + (a == 0).float()


@torch.no_grad()
def plan_cem(model, s, mean, cfg, device, m):
    """CEM + TS∞ 전파: 후보 N개 × 입자 P개, 입자 p는 구성원 p mod E에 고정. 점수 = 입자 평균 반환."""
    N, P, H, E = cfg["candidates"], cfg["particles"], cfg["horizon"], model.E
    std = torch.full_like(mean, 0.5)
    for _ in range(cfg["cem_iters"]):
        acts = (mean + std * torch.randn(N, H, m, device=device)).clamp(-1, 1)
        x = torch.as_tensor(s, device=device, dtype=torch.float32).expand(N * P, -1).clone()
        alive = torch.ones(N * P, dtype=torch.bool, device=device)
        ret = torch.zeros(N * P, device=device)
        for h in range(H):
            a = model_action(acts[:, h].repeat_interleave(P, 0))
            inp = torch.cat([x, a], -1).view(N, P, -1).transpose(0, 1).reshape(P, N, -1)
            inp = inp.reshape(E, P // E * N, -1)
            ds = model.sample(inp).view(P, N, -1).transpose(0, 1).reshape(N * P, -1)
            x2 = x + ds
            r, alive = step_reward(x, a, x2, alive)
            ret += r
            x = x2
        score = ret.view(N, P).mean(1)
        elite = acts[score.topk(cfg["elites"]).indices]
        mean = 0.1 * mean + 0.9 * elite.mean(0)
        std = 0.1 * std + 0.9 * elite.std(0).clamp_min(0.02)
    return mean


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(candidates=40, particles=cfg["ensemble"], horizon=8, cem_iters=2, model_updates=50, prefill=500)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n = env.observation_space.shape[0]
    m = 1 if isinstance(env.action_space, gym.spaces.Discrete) else env.action_space.shape[0]
    # [PC] Input  : probabilistic ensemble of E networks f_e(s, a) = N(μ_e, Σ_e) for Δs; known reward and termination
    model = ProbEnsemble(cfg["ensemble"], n + m, n, cfg["hidden"], device)
    opt = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    # [PC] Parameters : candidates N, particles P, horizon H, CEM iterations, elites
    S, A, S2 = [], [], []
    step, first, t0 = 0, True, time.time()
    # [PC] Collect episodes with random actions
    while step < min(cfg["prefill"], total_steps):
        s, _ = env.reset(seed=seed if first else None)
        first, ret, length = False, 0.0, 0
        while True:
            a_env = env.action_space.sample()
            a = np.array([1.0 if a_env == 1 else -1.0]) if m == 1 and not hasattr(a_env, "__len__") else np.asarray(a_env)
            s2, r, terminated, truncated, _ = env.step(a_env)
            S.append(s); A.append(a); S2.append(s2)
            s, ret, length, step = s2, ret + float(r), length + 1, step + 1
            if terminated or truncated:
                break
        rec.episode(step, ret, length, is_success(terminated, r))
    # [PC] for episode = 1, … until the step budget is used do
    while step < total_steps:
        # [PC] Train every member on its own bootstrap minibatches of all data: Gaussian NLL (+ bounds on log σ²)
        X = torch.as_tensor(np.concatenate([np.asarray(S), np.asarray(A)], 1), device=device, dtype=torch.float32)
        Y = torch.as_tensor(np.asarray(S2) - np.asarray(S), device=device, dtype=torch.float32)
        nll = train_ensemble(model, opt, X, Y, cfg["model_updates"], cfg["batch_size"], rng)
        s, _ = env.reset()
        mean = torch.zeros(cfg["horizon"], m, device=device)
        ret, length = 0.0, 0
        # [PC] for each step of the episode do
        while True:
            # [PC] CEM over action sequences: each candidate is simulated with P particles (TS-∞: particle p stays with member
            mean = plan_cem(model, s, mean, cfg, device, m)
            # [PC] Execute the first action of the mean sequence; store (s, a, s'); shift the mean
            a = mean[0].cpu().numpy()
            a_env = env_action(a)
            s2, r, terminated, truncated, _ = env.step(a_env)
            S.append(s); A.append(model_action(torch.as_tensor(a)).numpy()); S2.append(s2)
            mean = torch.cat([mean[1:], torch.zeros(1, m, device=device)])
            s, ret, length, step = s2, ret + float(r), length + 1, step + 1
            if terminated or truncated or step >= total_steps:
                break
        rec.episode(step, ret, length, is_success(terminated, r))
        print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} length={length} step={step} model_nll={nll:.3f} ({time.time() - t0:.0f}s)", flush=True)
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

