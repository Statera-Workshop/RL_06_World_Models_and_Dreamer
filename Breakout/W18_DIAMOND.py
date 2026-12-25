# -*- coding: utf-8 -*-
"""W18. DIAMOND  ·  Breakout   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Dreamer V3  →  DIAMOND
바뀐 것   : 픽셀 확산(EDM) 세계 모델 + 상상 행동자-비평자
게임     : ALE/Breakout-v5 
실행     : python Breakout/W18_DIAMOND.py --seed 10          (예산 --steps = 환경 step 수, 결과: runs/DIAMOND_Breakout/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
환경     : ALE Breakout, legacy와 같은 전처리 (frame skip 4, 84 × 84 RGB, 목숨을 잃어도 계속, reset 뒤 FIRE)
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — DIAMOND   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : diffusion world model D(x_σ; σ, C past frames, actions) with EDM preconditioning (small U-Net),   ◀
             reward/termination model, actor-critic on the last C frames
Parameters : warm-up steps, train every N steps, batch, imagination horizon H, denoising steps
for each environment step do
    Act with the actor (random during warm-up); store (o, a, r, done)
    every N steps: denoiser update: σ ~ logN(−0.4, 1.2²), weighted ‖D(x + σε) − x‖² (EDM)   ◀
    Reward-sign / termination model update
    From C real frames: for h = 1 … H: a ~ π; next frame by Euler sampling of D (few steps); r̂, d̂   ◀
    Actor-critic: λ-returns on the imagined trajectory; REINFORCE with value baseline + entropy; value regression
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


NAME = "DIAMOND_Breakout"
ENV_ID = "ALE/Breakout-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=100000, max_episode_steps=200, warmup=5000, train_every=8,
    batch_size=32, imagine=10, hidden=512, lr_ac=0.0001,
    lr_wm=0.0001, gamma=0.99, lam=0.95, entropy=0.001,
    context=4, channels=64, denoise_steps=3,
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

import cv2


def small(o):
    """84 × 84 RGB → 64 × 64 (두 논문의 해상도), uint8 그대로 보관."""
    return cv2.resize(o, (64, 64), interpolation=cv2.INTER_AREA)


def to_x(frames, device):
    """uint8 (…, 64, 64, 3) → float (…, 3, 64, 64) in [−1, 1]."""
    return (torch.as_tensor(np.asarray(frames), device=device).float() / 127.5 - 1.0).movedim(-1, -3)


class EpisodeStore:
    """실제 경험: episode별 프레임 (T+1), 행동·보상 부호·종료 (T)."""

    def __init__(self):
        self.eps = []

    def start(self, o):
        self.eps.append(dict(o=[o], a=[], r=[], d=[]))

    def add(self, a, r, d, o2):
        e = self.eps[-1]
        e["a"].append(a); e["r"].append(r); e["d"].append(d); e["o"].append(o2)

    def sample(self, B, L, rng):
        """길이 L 구간 B개: 프레임 (B, L + 1, 64, 64, 3) (마지막 = 다음 프레임), 행동·보상·종료 (B, L)."""
        ok = [e for e in self.eps if len(e["a"]) >= L]
        O, A, R, D = [], [], [], []
        for k in rng.integers(0, len(ok), B):
            e = ok[k]
            s = int(rng.integers(0, len(e["a"]) - L + 1))
            O.append(np.stack(e["o"][s:s + L + 1])); A.append(e["a"][s:s + L]); R.append(e["r"][s:s + L]); D.append(e["d"][s:s + L])
        return np.stack(O), np.asarray(A), np.asarray(R, np.float32), np.asarray(D, np.float32)


def lambda_returns(r, c, v, gamma, lam):
    """R_t = r_t + γ c_t ((1 − λ) v_{t+1} + λ R_{t+1}),  R_H = v_H.  r, c: (B, H), v: (B, H + 1)."""
    R = [v[:, -1]]
    for t in reversed(range(r.shape[1])):
        R.append(r[:, t] + gamma * c[:, t] * ((1 - lam) * v[:, t + 1] + lam * R[-1]))
    return torch.stack(R[::-1][:-1], 1)


def ac_update(logits, values, acts, rew, cont, opt, cfg):
    """상상 궤적의 REINFORCE + 가치 기준선 + 엔트로피 (IRIS·DIAMOND 공통, 이산 행동)."""
    ret = lambda_returns(rew, cont, values.detach(), cfg["gamma"], cfg["lam"])
    logp = torch.distributions.Categorical(logits=logits[:, :-1]).log_prob(acts)
    ent = torch.distributions.Categorical(logits=logits[:, :-1]).entropy()
    mask = torch.cumprod(torch.cat([torch.ones_like(cont[:, :1]), cont[:, :-1]], 1), 1)   # 상상 속 종료 뒤는 0
    adv = (ret - values[:, :-1]).detach()
    loss = (mask * (-(adv * logp) - cfg["entropy"] * ent + 0.5 * (values[:, :-1] - ret) ** 2)).mean()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 10.0)
    opt.step()
    return float(loss)


class Denoiser(nn.Module):
    """EDM 전처리 D(x_σ; σ, 문맥) = c_skip x_σ + c_out F(c_in x_σ, c_noise, 문맥).
    F = 작은 U-Net: 입력 = 노이즈 낀 다음 프레임 + 앞 C 프레임 (채널로 붙임), 조건 = σ 임베딩 + 행동 C개 임베딩."""

    def __init__(self, C, n_act, ch):
        super().__init__()
        self.C, self.sd = C, 0.5
        self.emb_a = nn.Embedding(n_act, ch)
        self.emb_s = nn.Sequential(nn.Linear(16, ch), nn.SiLU(), nn.Linear(ch, ch))
        self.inp = nn.Conv2d(3 * (C + 1), ch, 3, 1, 1)
        self.d1 = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 2 * ch, 4, 2, 1))
        self.d2 = nn.Sequential(nn.GroupNorm(8, 2 * ch), nn.SiLU(), nn.Conv2d(2 * ch, 2 * ch, 4, 2, 1))
        self.mid = nn.Sequential(nn.GroupNorm(8, 2 * ch), nn.SiLU(), nn.Conv2d(2 * ch, 2 * ch, 3, 1, 1))
        self.u2 = nn.Sequential(nn.GroupNorm(8, 4 * ch), nn.SiLU(), nn.ConvTranspose2d(4 * ch, 2 * ch, 4, 2, 1))
        self.u1 = nn.Sequential(nn.GroupNorm(8, 4 * ch), nn.SiLU(), nn.ConvTranspose2d(4 * ch, ch, 4, 2, 1))
        self.out = nn.Sequential(nn.GroupNorm(8, 2 * ch), nn.SiLU(), nn.Conv2d(2 * ch, 3, 3, 1, 1))
        self.film = nn.Linear(ch, 2 * ch + 2 * ch)
        self.freqs = nn.Parameter(torch.randn(8), requires_grad=False)

    def F_net(self, x, c_noise, ctx, acts):
        f = torch.cat([torch.sin(c_noise[:, None] * self.freqs * 2 * np.pi), torch.cos(c_noise[:, None] * self.freqs * 2 * np.pi)], -1)
        e = self.emb_s(f) + self.emb_a(acts).sum(1)
        s1, s2 = self.film(e).split([2 * self.inp.out_channels, 2 * self.inp.out_channels], -1)
        h0 = self.inp(torch.cat([x, ctx.flatten(1, 2)], 1)) + e[:, :, None, None]
        h1 = self.d1(h0)
        h1 = h1 * (1 + s1[:, :, None, None])
        h2 = self.d2(h1)
        m = self.mid(h2) * (1 + s2[:, :, None, None])
        u2 = self.u2(torch.cat([m, h2], 1))
        u1 = self.u1(torch.cat([u2, h1], 1))
        return self.out(torch.cat([u1, h0], 1))

    def forward(self, x_s, sigma, ctx, acts):
        s = sigma[:, None, None, None]
        c_skip = self.sd ** 2 / (s ** 2 + self.sd ** 2)
        c_out = s * self.sd / (s ** 2 + self.sd ** 2).sqrt()
        c_in = 1 / (s ** 2 + self.sd ** 2).sqrt()
        return c_skip * x_s + c_out * self.F_net(c_in * x_s, sigma.log() / 4, ctx, acts)

    def loss(self, x, ctx, acts):
        sigma = torch.exp(-0.4 + 1.2 * torch.randn(len(x), device=x.device))
        w = (sigma ** 2 + self.sd ** 2) / (sigma * self.sd) ** 2
        d = self(x + sigma[:, None, None, None] * torch.randn_like(x), sigma, ctx, acts)
        return (w[:, None, None, None] * (d - x) ** 2).mean()

    @torch.no_grad()
    def sample(self, ctx, acts, steps):
        """Euler 표본 (Karras σ 일정, σ_max 5 → σ_min 0.002, ρ 7, steps번)."""
        r = 7.0
        ramp = torch.linspace(0, 1, steps, device=ctx.device)
        sig = (5.0 ** (1 / r) + ramp * (0.002 ** (1 / r) - 5.0 ** (1 / r))) ** r
        sig = torch.cat([sig, torch.zeros(1, device=ctx.device)])
        x = torch.randn(len(ctx), 3, 64, 64, device=ctx.device) * sig[0]
        for i in range(steps):
            s = sig[i].expand(len(ctx))
            d = (x - self(x, s, ctx, acts)) / sig[i]
            x = x + d * (sig[i + 1] - sig[i])
        return x.clamp(-1, 1)


class FrameNet(nn.Module):
    """프레임 묶음 (C × 3 채널) → 특징. 보상·종료 모형과 행동자-비평자가 같은 구조를 따로 쓴다."""

    def __init__(self, C, out):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3 * C, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
                                 nn.Conv2d(64, 64, 4, 2, 1), nn.SiLU(), nn.Flatten(), nn.Linear(64 * 8 * 8, out), nn.SiLU())

    def forward(self, frames):
        return self.net(frames.flatten(1, 2))


class RewardEnd(nn.Module):
    """보상 부호(3 class)·종료: 앞 C 프레임 + 다음 프레임과 행동 (원 논문은 CNN-LSTM; 단순화)."""

    def __init__(self, C, n_act, h):
        super().__init__()
        self.f, self.a = FrameNet(C + 1, h), nn.Embedding(n_act, h)
        self.r, self.d = nn.Linear(h, 3), nn.Linear(h, 1)

    def forward(self, frames, a):
        z = self.f(frames) + self.a(a)
        return self.r(z), self.d(z).squeeze(-1)


class ActorCritic(nn.Module):
    """최근 C 프레임 → 정책·가치 (원 논문은 CNN-LSTM; 단순화)."""

    def __init__(self, C, n_act, h):
        super().__init__()
        self.f = FrameNet(C, h)
        self.pi, self.v = nn.Linear(h, n_act), nn.Linear(h, 1)

    def forward(self, frames):
        z = self.f(frames)
        return self.pi(z), self.v(z).squeeze(-1)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(warmup=300, train_every=128, batch_size=4, imagine=2, denoise_steps=1, channels=16)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n_act, C = int(env.action_space.n), cfg["context"]
    # [PC] Input  : diffusion world model D(x_σ; σ, C past frames, actions) with EDM preconditioning (small U-Net),
    den = Denoiser(C, n_act, cfg["channels"]).to(device)
    rend = RewardEnd(C, n_act, cfg["hidden"]).to(device)
    ac = ActorCritic(C, n_act, cfg["hidden"]).to(device)
    o_den, o_re, o_ac = (optim.Adam(m.parameters(), lr=cfg[k]) for m, k in ((den, "lr_wm"), (rend, "lr_wm"), (ac, "lr_ac")))
    # [PC] Parameters : warm-up steps, train every N steps, batch, imagination horizon H, denoising steps
    store = EpisodeStore()
    o = small(reset_env(env, seed))
    store.start(o)
    hist = [o] * C
    ret, length, t0, losses = 0.0, 0, time.time(), (0.0, 0.0, 0.0)
    # [PC] for each environment step do
    for step in range(1, total_steps + 1):
        # [PC] Act with the actor (random during warm-up); store (o, a, r, done)
        if step <= cfg["warmup"]:
            a = int(env.action_space.sample())
        else:
            with torch.no_grad():
                logits, _ = ac(to_x(np.stack(hist), device)[None])
                a = int(torch.distributions.Categorical(logits=logits).sample())
        o2, r, terminated, truncated, _ = env.step(a)
        o2 = small(o2)
        store.add(a, float(r), float(terminated), o2)
        hist = hist[1:] + [o2]
        ret, length = ret + float(r), length + 1
        if terminated or truncated:
            rec.episode(step, ret, length, is_success(terminated, r))
            print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} step={step} losses(den/rew/ac)={losses[0]:.3f}/{losses[1]:.3f}/{losses[2]:.3f} ({time.time() - t0:.0f}s)", flush=True)
            o = small(reset_env(env))
            store.start(o)
            hist, ret, length = [o] * C, 0.0, 0
        if step < cfg["warmup"] or step % cfg["train_every"]:
            continue
        Ob, Ab, Rb, Db = store.sample(cfg["batch_size"], C + 1, rng)
        X = to_x(Ob, device)                                        # (B, C + 2, 3, 64, 64): 프레임 C+1개 + 다음
        A_t = torch.as_tensor(Ab, device=device)
        # [PC] every N steps: denoiser update: σ ~ logN(−0.4, 1.2²), weighted ‖D(x + σε) − x‖² (EDM)
        l1 = den.loss(X[:, C + 1], X[:, 1:C + 1], A_t[:, 1:C + 1])
        o_den.zero_grad(); l1.backward(); nn.utils.clip_grad_norm_(den.parameters(), 10.0); o_den.step()
        # [PC] Reward-sign / termination model update
        lr_, ld_ = rend(X[:, 1:C + 2], A_t[:, C])
        l2 = F.cross_entropy(lr_, (torch.sign(torch.as_tensor(Rb[:, C], device=device)) + 1).long()) \
            + F.binary_cross_entropy_with_logits(ld_, torch.as_tensor(Db[:, C], device=device))
        o_re.zero_grad(); l2.backward(); o_re.step()
        # [PC] From C real frames: for h = 1 … H: a ~ π; next frame by Euler sampling of D (few steps); r̂, d̂
        with torch.no_grad():
            frames, acts_ctx = X[:, 1:C + 1], A_t[:, :C]            # 이동 뒤 a_1 … a_{C−1}, 새 행동
            stacks, acts, rews, dones = [frames], [], [], []
            for h in range(cfg["imagine"]):
                logits, _ = ac(frames)
                a = torch.distributions.Categorical(logits=logits).sample()
                acts_ctx = torch.cat([acts_ctx[:, 1:], a[:, None]], 1)
                nxt = den.sample(frames, acts_ctx, cfg["denoise_steps"])
                rl, dl = rend(torch.cat([frames, nxt[:, None]], 1), a)
                rews.append(rl.argmax(-1).float() - 1)
                dones.append(torch.sigmoid(dl))
                frames = torch.cat([frames[:, 1:], nxt[:, None]], 1)
                stacks.append(frames)
                acts.append(a)
        # [PC] Actor-critic: λ-returns on the imagined trajectory; REINFORCE with value baseline + entropy; value regression
        out = [ac(s) for s in stacks]
        logits = torch.stack([x[0] for x in out], 1)
        values = torch.stack([x[1] for x in out], 1)
        l3 = ac_update(logits, values, torch.stack(acts, 1), torch.stack(rews, 1), 1 - torch.stack(dones, 1), o_ac, cfg)
        losses = (float(l1), float(l2), l3)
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

