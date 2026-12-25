# -*- coding: utf-8 -*-
"""W11. World Models  ·  Breakout   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Latent Representation (AE)  →  World Models
바뀐 것   : V(VAE) + M(MDN-RNN) + C(선형 제어기, CMA-ES로 진화)
게임     : ALE/Breakout-v5 
실행     : python Breakout/W11_World_Models.py --seed 10          (예산 --steps = 환경 step 수, 결과: runs/World_Models_Breakout/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
환경     : ALE Breakout, legacy와 같은 전처리 (frame skip 4, 84 × 84 RGB, 목숨을 잃어도 계속, reset 뒤 FIRE)
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — World Models   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : V = VAE (frame → z), M = MDN-RNN (LSTM: [z_t, a_t] → mixture of Gaussians for z_{t+1}, done),   ◀
             C = linear controller a = argmax(W [z_t, h_t] + b)
Parameters : share of random steps, V and M gradient steps, CMA-ES population λ, σ_0
Collect episodes with uniformly random actions
Train V on the collected frames: reconstruction + KL (KL floored at a tolerance)   ◀
Encode the frames with V (mean z); train M on sequences: −log p(z_{t+1} | z_{≤t}, a_{≤t}) + BCE(done)   ◀
for generation = 1, … until the step budget is used do   ◀
      sample λ controller parameter vectors from CMA-ES; score each by its return in the real environment
      (z from V, h from M at every step); update the CMA-ES mean, step size and covariance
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


NAME = "World_Models_Breakout"
ENV_ID = "ALE/Breakout-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=100000, random_frac=0.1, z_dim=32, rnn_hidden=256,
    mixtures=5, lr=0.001, batch_size=64, vae_steps=5000,
    rnn_steps=3000, rnn_batch=16, seq_len=32, kl_tolerance=0.5,
    sigma0=0.1, population=16, rollouts_per_candidate=1, max_episode_steps=200,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    """Breakout: legacy J_*/d_0*_breakout과 같은 전처리 (frame skip 4, 84x84 RGB, 목숨을 잃어도 계속)."""
    import ale_py
    gym.register_envs(ale_py)
    env = gym.make(ENV_ID, frameskip=1, full_action_space=False)
    env = gym.wrappers.AtariPreprocessing(env, noop_max=10, frame_skip=4, screen_size=84, terminal_on_life_loss=False,
                                          grayscale_obs=False, scale_obs=False)
    return gym.wrappers.TimeLimit(env, max_episode_steps=CFG["max_episode_steps"])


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
    """Breakout: 성공 개념 없음 (반환만 본다)."""
    return False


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


def reset_env(env, seed=None):
    """Breakout은 reset 뒤 FIRE를 눌러야 공이 나온다 (legacy maybe_fire와 같음)."""
    obs, _ = env.reset(seed=seed) if seed is not None else env.reset()
    obs, _, terminated, truncated, _ = env.step(1)
    if terminated or truncated:
        obs, _ = env.reset()
    return obs


def chw(x, device):
    """HWC uint8 [0, 255] (… × 84 × 84 × 3) → CHW float [0, 1]."""
    t = torch.as_tensor(np.asarray(x), device=device).float() / 255.0
    return t.movedim(-1, -3)


class ConvEncoder(nn.Module):
    """legacy SmallEncoder: 84 × 84 × 3 → 벡터."""

    def __init__(self, out_dim):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.ELU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ELU(),
                                  nn.Conv2d(64, 64, 4, 2, 1), nn.ELU(), nn.Flatten())
        self.fc = nn.Linear(64 * 10 * 10, out_dim)

    def forward(self, x):
        lead = x.shape[:-3]
        return self.fc(self.conv(x.reshape(-1, *x.shape[-3:]))).reshape(*lead, -1)


class ConvDecoder(nn.Module):
    """legacy SmallDecoder: 벡터 → 84 × 84 × 3 (sigmoid)."""

    def __init__(self, in_dim):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, 64 * 10 * 10), nn.ELU())
        self.deconv = nn.Sequential(nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ELU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ELU(),
                                    nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ELU())
        self.out = nn.Conv2d(16, 3, 3, 1, 1)

    def forward(self, z):
        lead = z.shape[:-1]
        x = self.deconv(self.fc(z.reshape(-1, z.shape[-1])).view(-1, 64, 10, 10))
        x = F.interpolate(x, size=(84, 84), mode="bilinear", align_corners=False)
        return torch.sigmoid(self.out(x)).reshape(*lead, 3, 84, 84)


class VAE(nn.Module):
    """V: 84 × 84 RGB → z (Conv encoder/decoder, legacy 크기)."""

    def __init__(self, z):
        super().__init__()
        self.enc, self.dec = ConvEncoder(2 * z), ConvDecoder(z)

    def encode(self, x):
        return self.enc(x).chunk(2, -1)

    def recon_loss(self, x, xr):
        return ((xr - x) ** 2).sum((-3, -2, -1))

    def loss(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1)
        return (self.recon_loss(x, self.dec(z)) + torch.clamp(kl, min=CFG["kl_tolerance"] * mu.shape[-1])).mean()


class MDNRNN(nn.Module):
    """M: LSTM, 출력 = z_{t+1}의 차원별 Gaussian 혼합 (K개) + 종료 logit."""

    def __init__(self, z, n_act, hidden, K):
        super().__init__()
        self.z, self.K = z, K
        self.lstm = nn.LSTM(z + n_act, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 3 * K * z + 1)

    def forward(self, z, a, state=None):
        h, state = self.lstm(torch.cat([z, a], -1), state)
        out = self.head(h)
        mix, done = out[..., :-1], out[..., -1]
        logpi, mu, ls = mix.view(*mix.shape[:-1], self.z, 3 * self.K).split(self.K, -1)
        return F.log_softmax(logpi, -1), mu, ls.clamp(-5, 3), done, h, state

    def loss(self, z, a, z_next, done):
        logpi, mu, ls, dl, _, _ = self(z, a)
        lp = logpi - 0.5 * ((z_next.unsqueeze(-1) - mu) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)
        return -torch.logsumexp(lp, -1).sum(-1).mean() + F.binary_cross_entropy_with_logits(dl, done)


class CMAES:
    """(μ/μ_w, λ)-CMA-ES (Hansen 2016 tutorial의 기본값). 최소화."""

    def __init__(self, x0, sigma, lam, seed):
        n = len(x0)
        self.n, self.mean, self.sigma, self.lam = n, x0.astype(np.float64), sigma, lam
        self.rng = np.random.default_rng(seed)
        mu = lam // 2
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.w = w / w.sum()
        self.mu, self.mueff = mu, 1.0 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc, self.ps, self.C = np.zeros(n), np.zeros(n), np.eye(n)
        self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.gen = 0

    def ask(self):
        d, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d, 1e-20))
        self.Y = (self.B @ (self.D[:, None] * self.rng.standard_normal((self.n, self.lam)))).T
        return self.mean + self.sigma * self.Y

    def tell(self, cost):
        order = np.argsort(cost)
        y = self.Y[order[:self.mu]]
        yw = self.w @ y
        self.mean = self.mean + self.sigma * yw
        cinv = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * cinv @ yw
        self.gen += 1
        hsig = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chiN < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        rank_mu = (self.w[:, None] * y).T @ y
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * rank_mu)
        self.C = 0.5 * (self.C + self.C.T)
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))


def obs_tensor(o, device):
    return chw(o, device)[None]


@torch.no_grad()
def run_controller(env, vae, rnn, params, cfg, device, n_act):
    """C: a = argmax(W [z, h] + b), z = V의 평균, h = M의 LSTM 은닉 상태 (실제 환경에서 1 episode)."""
    dz, dh = cfg["z_dim"], cfg["rnn_hidden"]
    W = torch.as_tensor(params[:(dz + dh) * n_act].reshape(dz + dh, n_act), device=device, dtype=torch.float32)
    b = torch.as_tensor(params[(dz + dh) * n_act:], device=device, dtype=torch.float32)
    o = reset_env(env)
    h, state = torch.zeros(1, dh, device=device), None
    ret, length = 0.0, 0
    while True:
        z = vae.encode(obs_tensor(o, device))[0]
        a = int(torch.argmax(torch.cat([z, h], -1) @ W + b))
        o, r, terminated, truncated, _ = env.step(a)
        _, _, _, _, hh, state = rnn(z[:, None], F.one_hot(torch.tensor([[a]], device=device), n_act).float(), state)
        h = hh[:, -1]
        ret, length = ret + float(r), length + 1
        if terminated or truncated:
            return ret, length, terminated, r


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(vae_steps=100, rnn_steps=100, population=4)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n_act = int(env.action_space.n)
    t0 = time.time()
    # [PC] Input  : V = VAE (frame → z), M = MDN-RNN (LSTM: [z_t, a_t] → mixture of Gaussians for z_{t+1}, done),
    vae = VAE(cfg["z_dim"]).to(device)
    rnn = MDNRNN(cfg["z_dim"], n_act, cfg["rnn_hidden"], cfg["mixtures"]).to(device)
    # [PC] Parameters : share of random steps, V and M gradient steps, CMA-ES population λ, σ_0
    random_steps = int(cfg["random_frac"] * total_steps)
    eps, step = [], 0
    # [PC] Collect episodes with uniformly random actions
    o = reset_env(env, seed)
    while step < random_steps:
        O, A, D = [o], [], []
        ret, length = 0.0, 0
        while True:
            a = env.action_space.sample()
            o, r, terminated, truncated, _ = env.step(a)
            O.append(o); A.append(a); D.append(float(terminated))
            ret, length, step = ret + float(r), length + 1, step + 1
            if terminated or truncated:
                break
        eps.append((np.asarray(O), np.asarray(A), np.asarray(D, np.float32)))
        rec.episode(step, ret, length, is_success(terminated, r))
        o = reset_env(env)
    frames = np.concatenate([e[0] for e in eps])
    # [PC] Train V on the collected frames: reconstruction + KL (KL floored at a tolerance)
    vopt = optim.Adam(vae.parameters(), lr=cfg["lr"])
    for k in range(cfg["vae_steps"]):
        x = obs_tensor(frames[rng.integers(0, len(frames), cfg["batch_size"])], device)[0]
        loss = vae.loss(x)
        vopt.zero_grad()
        loss.backward()
        vopt.step()
    print(f"[{name}] V trained: loss={float(loss):.3f} frames={len(frames)} ({time.time() - t0:.0f}s)", flush=True)
    # [PC] Encode the frames with V (mean z); train M on sequences: −log p(z_{t+1} | z_{≤t}, a_{≤t}) + BCE(done)
    with torch.no_grad():
        Z = [torch.cat([vae.encode(obs_tensor(e[0][i:i + 256], device)[0])[0] for i in range(0, len(e[0]), 256)]) for e in eps]
    mopt = optim.Adam(rnn.parameters(), lr=cfg["lr"])
    L = cfg["seq_len"]
    usable = [i for i, e in enumerate(eps) if len(e[1]) >= 2]
    for k in range(cfg["rnn_steps"]):
        zs, as_, zn, dn = [], [], [], []
        for i in rng.choice(usable, cfg["rnn_batch"]):
            T = len(eps[i][1])
            st = int(rng.integers(0, max(1, T - L + 1)))
            en = min(T, st + L)
            pad = L - (en - st)
            f = lambda x: F.pad(x, (0, 0, 0, pad)) if x.dim() == 2 else F.pad(x, (0, pad))
            zs.append(f(Z[i][st:en])); zn.append(f(Z[i][st + 1:en + 1]))
            as_.append(f(F.one_hot(torch.as_tensor(eps[i][1][st:en], device=device), n_act).float()))
            dn.append(f(torch.as_tensor(eps[i][2][st:en], device=device)))
        loss = rnn.loss(torch.stack(zs), torch.stack(as_), torch.stack(zn), torch.stack(dn))
        mopt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(rnn.parameters(), 1.0)
        mopt.step()
    print(f"[{name}] M trained: loss={float(loss):.3f} ({time.time() - t0:.0f}s)", flush=True)
    # [PC] for generation = 1, … until the step budget is used do
    dim = (cfg["z_dim"] + cfg["rnn_hidden"]) * n_act + n_act
    es = CMAES(np.zeros(dim), cfg["sigma0"], cfg["population"], seed)
    best = -np.inf
    while step < total_steps:
        cands = es.ask()
        fit = []
        for c in cands:
            r_sum = 0.0
            for _ in range(cfg["rollouts_per_candidate"]):
                ret, length, terminated, r = run_controller(env, vae, rnn, c, cfg, device, n_act)
                step += length
                rec.episode(step, ret, length, is_success(terminated, r))
                r_sum += ret
            fit.append(r_sum / cfg["rollouts_per_candidate"])
            if step >= total_steps:
                break
        if len(fit) < len(cands):
            break
        es.tell(-np.asarray(fit))
        best = max(best, max(fit))
        print(f"[{name}] generation {es.gen} mean={np.mean(fit):.2f} best={max(fit):.2f} sigma={es.sigma:.3f} step={step} ({time.time() - t0:.0f}s)", flush=True)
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

