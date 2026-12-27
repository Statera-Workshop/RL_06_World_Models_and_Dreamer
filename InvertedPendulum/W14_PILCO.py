# -*- coding: utf-8 -*-
"""W14. PILCO  ·  InvertedPendulum   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Dynamics Model (1-step)  →  PILCO
바뀐 것   : Gaussian process 동역학 + 입자 전파로 기대 비용의 정책 경사 (원 논문은 moment matching)
게임     : InvertedPendulum-v5 
실행     : python InvertedPendulum/W14_PILCO.py --seed 10          (예산 --steps = 환경 step 수, 결과: runs/PILCO_InvertedPendulum/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — PILCO   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : Gaussian-process dynamics (one GP per state dimension, SE-ARD kernel) for Δs,   ◀
             RBF policy u = u_max (9 sin ũ + sin 3ũ)/8, saturating cost c(s) = 1 − exp(−½ (s − s*)ᵀ W (s − s*))
Parameters : planning horizon T, particles, policy and GP iterations, data cap
for episode = 1, … until the step budget is used do   (the first one with random actions)
    Run the current policy on the real system; add (s, u, Δs) to D
    Fit the GP hyperparameters by maximizing the marginal likelihood on D (capped subset)   ◀
    Policy improvement: propagate particles from the start-state distribution through the GP predictive   ◀
        distribution for T steps (reparameterized samples, instead of the original moment matching);
        gradient step on the expected cost Σ_t E[c(s_t)]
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


NAME = "PILCO_InvertedPendulum"
ENV_ID = "InvertedPendulum-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=12000, max_points=400, gp_iters=100, basis=30,
    policy_lr=0.01, policy_iters=100, particles=64, horizon=40,
    target=[0.0, 0.0, 0.0, 0.0], cost_weights=[0.5, 25.0, 0.0, 0.0],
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


def safe_cholesky(K):
    """수치적으로 양의 정부호가 아니면 대각에 jitter를 키워 가며 다시 (가까운 입력이 겹칠 때)."""
    eye = torch.eye(K.shape[-1], device=K.device)
    for jitter in (1e-4, 1e-3, 1e-2, 1e-1):
        L, info = torch.linalg.cholesky_ex(K + jitter * eye)
        if int(info.max()) == 0:
            return L
    return torch.linalg.cholesky(K + eye)


class GP(nn.Module):
    """출력 차원마다 따로인 정확한 GP (SE-ARD 커널). 입력·목표는 정규화한 값."""

    def __init__(self, D, O, device):
        super().__init__()
        self.log_ell = nn.Parameter(torch.zeros(O, D, device=device))
        self.log_sf = nn.Parameter(torch.zeros(O, device=device))
        self.log_sn = nn.Parameter(torch.full((O,), -2.0, device=device))

    def reset(self):
        """초기값으로 (하이퍼파라미터가 NaN·발산했을 때)."""
        with torch.no_grad():
            self.log_ell.zero_()
            self.log_sf.zero_()
            self.log_sn.fill_(-2.0)

    def ok(self):
        return all(bool(torch.isfinite(p).all()) for p in self.parameters())

    # 하이퍼파라미터 범위 제한 (rl32): 균형이 잡혀 자료가 거의 같아지면 잡음이 0으로, 길이 척도가 극단으로 가서
    # 공분산이 양의 정부호가 아니게 되었다 (PC InvertedPendulum 시드 0·1·10·12, 12/22~25).
    def ell(self):
        return self.log_ell.clamp(-4.0, 4.0).exp()

    def sf2(self):
        return self.log_sf.clamp(-4.0, 4.0).exp() ** 2

    def sn2(self):
        return self.log_sn.clamp(-5.0, 0.0).exp() ** 2 + 1e-4

    def kern(self, A, B):
        """(O, n, m) 공분산."""
        ell = self.ell()[:, None, :]
        d = ((A[None, :, None, :] - B[None, None, :, :]) / ell[:, :, None, :]) ** 2
        return self.sf2()[:, None, None] * torch.exp(-0.5 * d.sum(-1))

    def nll(self, X, Y):
        K = self.kern(X, X) + self.sn2()[:, None, None] * torch.eye(len(X), device=X.device)
        L = safe_cholesky(K)
        a = torch.cholesky_solve(Y.T.unsqueeze(-1), L)
        return (0.5 * (Y.T.unsqueeze(1) @ a).squeeze() + torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(-1)).sum() / len(X)

    def condition(self, X, Y):
        with torch.no_grad():
            K = self.kern(X, X) + self.sn2()[:, None, None] * torch.eye(len(X), device=X.device)
            self.L = safe_cholesky(K)
            self.alpha = torch.cholesky_solve(Y.T.unsqueeze(-1), self.L)
        self.X = X

    def predict(self, x):
        """x (P, D) → 평균 (P, O), 분산 (P, O). 정책 파라미터로 미분 가능."""
        k = self.kern(self.X, x)                                   # (O, n, P)
        mean = (k.transpose(1, 2) @ self.alpha).squeeze(-1).T
        v = torch.cholesky_solve(k, self.L)
        var = self.sf2()[:, None] - (k * v).sum(1) + self.sn2()[:, None]
        return mean, var.T.clamp_min(1e-6)


class RBFPolicy(nn.Module):
    """PILCO RBF 제어기: ũ = Σ_i w_i exp(−½‖(s − c_i)/λ‖²),  u = u_max (9 sin ũ + sin 3ũ) / 8."""

    def __init__(self, centers, m, u_max):
        super().__init__()
        self.c = nn.Parameter(centers.clone())
        self.log_l = nn.Parameter(torch.zeros(centers.shape[1], device=centers.device))
        self.w = nn.Parameter(0.1 * torch.randn(len(centers), m, device=centers.device))
        self.u_max = u_max

    def forward(self, s):
        phi = torch.exp(-0.5 * (((s[:, None, :] - self.c[None]) / self.log_l.exp()) ** 2).sum(-1))
        u = phi @ self.w
        return self.u_max * (9 * torch.sin(u) + torch.sin(3 * u)) / 8


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(policy_iters=10, particles=16, gp_iters=20, horizon=min(cfg["horizon"], 20))
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n, m = env.observation_space.shape[0], env.action_space.shape[0]
    u_max = float(env.action_space.high[0])
    target = torch.as_tensor(cfg["target"], device=device, dtype=torch.float32)
    wcost = torch.as_tensor(cfg["cost_weights"], device=device, dtype=torch.float32)
    # [PC] Input  : Gaussian-process dynamics (one GP per state dimension, SE-ARD kernel) for Δs,
    gp = GP(n + m, n, device)
    policy = None
    # [PC] Parameters : planning horizon T, particles, policy and GP iterations, data cap
    S, A, S2, starts = [], [], [], []
    step, first, t0 = 0, True, time.time()
    # [PC] for episode = 1, … until the step budget is used do   (the first one with random actions)
    while step < total_steps:
        s, _ = env.reset(seed=seed if first else None)
        first, ret, length = False, 0.0, 0
        starts.append(s)
        # [PC] Run the current policy on the real system; add (s, u, Δs) to D
        while True:
            if policy is None:
                a = env.action_space.sample()
            else:
                with torch.no_grad():
                    a = policy(torch.as_tensor(s, device=device, dtype=torch.float32)[None])[0].cpu().numpy()
            s2, r, terminated, truncated, _ = env.step(a.astype(np.float32))
            S.append(s); A.append(a); S2.append(s2)
            s, ret, length, step = s2, ret + float(r), length + 1, step + 1
            if terminated or truncated or step >= total_steps:
                break
        rec.episode(step, ret, length, is_success(terminated, r))
        if step >= total_steps:
            break
        # [PC] Fit the GP hyperparameters by maximizing the marginal likelihood on D (capped subset)
        Xa = np.concatenate([np.asarray(S), np.asarray(A)], 1).astype(np.float32)
        Ya = (np.asarray(S2) - np.asarray(S)).astype(np.float32)
        if len(Xa) > cfg["max_points"]:                            # 최근 절반 + 나머지에서 무작위 (정확한 GP 크기 제한)
            k = cfg["max_points"] // 2
            idx = np.concatenate([np.arange(len(Xa) - k, len(Xa)), rng.choice(len(Xa) - k, cfg["max_points"] - k, replace=False)])
            Xa, Ya = Xa[idx], Ya[idx]
        xm, xs = Xa.mean(0), Xa.std(0) + 1e-3                     # 정규화 하한 1e-3 (변화가 거의 없는 차원 보호, rl32)
        ym, ys = Ya.mean(0), Ya.std(0) + 1e-3
        X = torch.as_tensor((Xa - xm) / xs, device=device)
        Y = torch.as_tensor((Ya - ym) / ys, device=device)
        if not gp.ok():
            gp.reset()
        gopt = optim.Adam(gp.parameters(), lr=0.05)
        for _ in range(cfg["gp_iters"]):
            try:
                loss = gp.nll(X, Y)
            except torch.linalg.LinAlgError:
                gp.reset()
                break
            if not torch.isfinite(loss):
                gp.reset()
                break
            gopt.zero_grad()
            loss.backward()
            gopt.step()
        try:
            gp.condition(X, Y)
        except torch.linalg.LinAlgError:                          # 마지막 안전장치: 초기 하이퍼파라미터로 다시
            gp.reset()
            gp.condition(X, Y)
        xm_t, xs_t = torch.as_tensor(xm, device=device), torch.as_tensor(xs, device=device)
        ym_t, ys_t = torch.as_tensor(ym, device=device), torch.as_tensor(ys, device=device)
        # [PC] Policy improvement: propagate particles from the start-state distribution through the GP predictive
        if policy is None:
            policy = RBFPolicy(torch.as_tensor(np.asarray(S)[rng.choice(len(S), cfg["basis"])], device=device, dtype=torch.float32), m, u_max)
        popt = optim.Adam(policy.parameters(), lr=cfg["policy_lr"])
        s0 = torch.as_tensor(np.asarray(starts), device=device, dtype=torch.float32)
        mu0, sd0 = s0.mean(0), s0.std(0) + 1e-3 if len(s0) > 1 else torch.full((n,), 0.01, device=device)
        for _ in range(cfg["policy_iters"]):
            x = mu0 + sd0 * torch.randn(cfg["particles"], n, device=device)
            J = 0.0
            for h in range(cfg["horizon"]):
                u = policy(x)
                mean, var = gp.predict((torch.cat([x, u], -1) - xm_t) / xs_t)
                x = x + (mean + var.sqrt() * torch.randn_like(mean)) * ys_t + ym_t
                J = J + (1 - torch.exp(-0.5 * (wcost * (x - target) ** 2).sum(-1))).mean()
            popt.zero_grad()
            (J / cfg["horizon"]).backward()
            popt.step()
        print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} length={length} step={step} data={len(X)} "
              f"predicted_cost={float(J) / cfg['horizon']:.3f} ({time.time() - t0:.0f}s)", flush=True)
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

