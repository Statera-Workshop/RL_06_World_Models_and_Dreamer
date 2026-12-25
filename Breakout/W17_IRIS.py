# -*- coding: utf-8 -*-
"""W17. IRIS  ·  Breakout   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Dreamer V3  →  IRIS
바뀐 것   : 이산 autoencoder 토큰 + Transformer 세계 모델 + 상상 행동자-비평자
게임     : ALE/Breakout-v5 
실행     : python Breakout/W17_IRIS.py --seed 10          (예산 --steps = 환경 step 수, 결과: runs/IRIS_Breakout/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
환경     : ALE Breakout, legacy와 같은 전처리 (frame skip 4, 84 × 84 RGB, 목숨을 잃어도 계속, reset 뒤 FIRE)
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — IRIS   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : discrete autoencoder (VQ: 64 × 64 frame → 16 tokens), Transformer world model over   ◀
             [z_0, a_0, z_1, a_1, …] (next tokens, reward sign, done), actor-critic on token embeddings
Parameters : warm-up steps, train every N steps, batch, imagination horizon H, context C
for each environment step do
    Act with the actor (random during warm-up); store (o, a, r, done)
    every N steps: autoencoder update: reconstruction + codebook + commitment
    Transformer update: cross-entropy of the next frame tokens + reward sign + BCE(done)   ◀
    From C real frames: for h = 1 … H: a ~ π; sample the 16 tokens of the next frame one by one; read r̂, d̂   ◀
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


NAME = "IRIS_Breakout"
ENV_ID = "ALE/Breakout-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=100000, max_episode_steps=200, warmup=5000, train_every=8,
    batch_size=32, imagine=10, hidden=512, lr_ac=0.0001,
    lr_wm=0.0001, gamma=0.99, lam=0.95, entropy=0.001,
    codebook=512, code_dim=64, embed=128, heads=4,
    layers=4, max_frames=20, wm_seq=8, context=4,
    temperature=1.0, lr_tok=0.0001,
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


class Tokenizer(nn.Module):
    """이산 autoencoder (VQ-VAE): 64 × 64 → 4 × 4 = 16 토큰, codebook V개 (straight-through)."""

    def __init__(self, V, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.ELU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ELU(),
                                 nn.Conv2d(64, 128, 4, 2, 1), nn.ELU(), nn.Conv2d(128, d, 4, 2, 1))
        self.dec = nn.Sequential(nn.ConvTranspose2d(d, 128, 4, 2, 1), nn.ELU(), nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ELU(),
                                 nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ELU(), nn.ConvTranspose2d(32, 3, 4, 2, 1))
        self.code = nn.Embedding(V, d)
        nn.init.uniform_(self.code.weight, -1.0 / V, 1.0 / V)

    def encode(self, x):
        """x (N, 3, 64, 64) → 토큰 (N, 16), 양자화 전 z (N, 16, d)."""
        z = self.enc(x).flatten(2).transpose(1, 2)
        dist = (z.pow(2).sum(-1, keepdim=True) - 2 * z @ self.code.weight.T + self.code.weight.pow(2).sum(-1))
        return dist.argmin(-1), z

    def decode(self, tok):
        q = self.code(tok)                                         # (N, 16, d)
        return torch.tanh(self.dec(q.transpose(1, 2).reshape(len(tok), -1, 4, 4)))

    def loss(self, x):
        tok, z = self.encode(x)
        q = self.code(tok)
        q_st = z + (q - z).detach()
        xr = torch.tanh(self.dec(q_st.transpose(1, 2).reshape(len(x), -1, 4, 4)))
        return F.mse_loss(xr, x) + F.mse_loss(q, z.detach()) + 0.25 * F.mse_loss(z, q.detach())


class WorldGPT(nn.Module):
    """Transformer 세계 모델: [z_0(16), a_0, z_1(16), a_1, …] 토큰열, causal attention.
    다음 관측 토큰(교차 엔트로피), 행동 토큰 위치에서 보상 부호(3 class)·종료(BCE)."""

    def __init__(self, V, n_act, cfg):
        super().__init__()
        d, self.K = cfg["embed"], 16
        self.tok, self.act = nn.Embedding(V, d), nn.Embedding(n_act, d)
        self.pos = nn.Embedding(cfg["max_frames"] * (self.K + 1), d)
        layer = nn.TransformerEncoderLayer(d, cfg["heads"], 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, cfg["layers"])
        self.ln = nn.LayerNorm(d)
        self.head_obs, self.head_r, self.head_d = nn.Linear(d, V), nn.Linear(d, 3), nn.Linear(d, 1)

    def embed(self, tok, act):
        """tok (B, T, 16), act (B, T') with T' = T or T − 1 → (B, L, d) 순서 z_0, a_0, z_1, …"""
        B, T, _ = tok.shape
        parts = []
        for t in range(T):
            parts.append(self.tok(tok[:, t]))
            if t < act.shape[1]:
                parts.append(self.act(act[:, t:t + 1]))
        x = torch.cat(parts, 1)
        return x + self.pos(torch.arange(x.shape[1], device=x.device))

    def forward(self, tok, act):
        x = self.embed(tok, act)
        L = x.shape[1]
        mask = torch.triu(torch.full((L, L), float("-inf"), device=x.device), 1)
        return self.ln(self.tf(x, mask=mask))

    def loss(self, tok, act, rew, done):
        """tok (B, T, 16), act·rew·done (B, T): 프레임 t+1의 토큰은 위치 (a_t, z_{t+1,0..14})에서 예측."""
        B, T, K = tok.shape
        h = self(tok, act).view(B, T, K + 1, -1)
        pred = torch.cat([h[:, :-1, K:], h[:, 1:, :K - 1]], 2)      # 앞 프레임의 행동 위치 + 현재 프레임 토큰 0..14
        l_obs = F.cross_entropy(self.head_obs(pred).flatten(0, 2), tok[:, 1:].flatten())
        ha = h[:, :, K]
        l_r = F.cross_entropy(self.head_r(ha).flatten(0, 1), (torch.sign(rew) + 1).long().flatten())
        l_d = F.binary_cross_entropy_with_logits(self.head_d(ha).squeeze(-1), done)
        return l_obs + l_r + l_d


class ActorCritic(nn.Module):
    """토큰 임베딩(현재·직전 프레임 2 × 16 × d)을 펴서 MLP (원 논문은 복원 영상의 CNN-LSTM; 단순화)."""

    def __init__(self, d, n_act, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * 16 * d, h), nn.ELU(), nn.Linear(h, h), nn.ELU())
        self.pi, self.v = nn.Linear(h, n_act), nn.Linear(h, 1)

    def forward(self, q_prev, q_now):
        f = self.net(torch.cat([q_prev.flatten(1), q_now.flatten(1)], -1))
        return self.pi(f), self.v(f).squeeze(-1)


@torch.no_grad()
def imagine(tokz, gpt, ac, O, A, cfg, device):
    """실제 C 프레임 문맥에서 H step 상상: 정책이 행동, GPT가 다음 프레임 토큰 16개를 하나씩 표본."""
    B, C = O.shape[:2]
    tok = tokz.encode(to_x(O, device).flatten(0, 1))[0].view(B, C, 16)
    act = torch.as_tensor(A[:, :C - 1], device=device)
    toks, acts, rews, dones = [tok[:, -2], tok[:, -1]], [], [], []
    for h in range(cfg["imagine"]):
        logits, _ = ac(tokz.code(toks[-2]).detach(), tokz.code(toks[-1]).detach())
        a = torch.distributions.Categorical(logits=logits).sample()
        act = torch.cat([act, a[:, None]], 1)
        new = []
        for k in range(16):
            seq_tok = tok if not new else torch.cat([tok, F.pad(torch.stack(new, 1), (0, 16 - len(new)))[:, None]], 1)
            hstate = gpt(seq_tok, act)
            pos = tok.shape[1] * 17 - 1 + len(new)                 # 마지막 행동 위치 + 이미 만든 토큰 수
            if k == 0:
                ra = hstate[:, pos]
                rews.append(gpt.head_r(ra).argmax(-1).float() - 1)
                dones.append(torch.sigmoid(gpt.head_d(ra)).squeeze(-1))
            nxt = torch.distributions.Categorical(logits=gpt.head_obs(hstate[:, pos]) / cfg["temperature"]).sample()
            new.append(nxt)
        tok = torch.cat([tok, torch.stack(new, 1)[:, None]], 1)
        toks.append(tok[:, -1])
        acts.append(a)
        if tok.shape[1] >= cfg["max_frames"]:                      # 위치 임베딩 한도: 가장 오래된 프레임을 버린다
            tok, act = tok[:, 1:], act[:, 1:]
    return toks, torch.stack(acts, 1), torch.stack(rews, 1), torch.stack(dones, 1)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(warmup=300, train_every=128, batch_size=4, imagine=2, wm_seq=4, context=3, layers=1)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n_act = int(env.action_space.n)
    # [PC] Input  : discrete autoencoder (VQ: 64 × 64 frame → 16 tokens), Transformer world model over
    tokz = Tokenizer(cfg["codebook"], cfg["code_dim"]).to(device)
    gpt = WorldGPT(cfg["codebook"], n_act, cfg).to(device)
    ac = ActorCritic(cfg["code_dim"], n_act, cfg["hidden"]).to(device)
    o_tok, o_wm, o_ac = (optim.Adam(m.parameters(), lr=cfg[k]) for m, k in ((tokz, "lr_tok"), (gpt, "lr_wm"), (ac, "lr_ac")))
    # [PC] Parameters : warm-up steps, train every N steps, batch, imagination horizon H, context C
    store = EpisodeStore()
    o = small(reset_env(env, seed))
    store.start(o)
    prev = o
    ret, length, t0, losses = 0.0, 0, time.time(), (0.0, 0.0, 0.0)
    # [PC] for each environment step do
    for step in range(1, total_steps + 1):
        # [PC] Act with the actor (random during warm-up); store (o, a, r, done)
        if step <= cfg["warmup"]:
            a = int(env.action_space.sample())
        else:
            with torch.no_grad():
                t2 = tokz.encode(to_x(np.stack([prev, o]), device))[0]
                logits, _ = ac(tokz.code(t2[:1]), tokz.code(t2[1:]))
                a = int(torch.distributions.Categorical(logits=logits).sample())
        o2, r, terminated, truncated, _ = env.step(a)
        o2 = small(o2)
        store.add(a, float(r), float(terminated), o2)
        prev, o = o, o2
        ret, length = ret + float(r), length + 1
        if terminated or truncated:
            rec.episode(step, ret, length, is_success(terminated, r))
            print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} step={step} losses(tok/wm/ac)={losses[0]:.3f}/{losses[1]:.3f}/{losses[2]:.3f} ({time.time() - t0:.0f}s)", flush=True)
            o = small(reset_env(env))
            store.start(o)
            prev, ret, length = o, 0.0, 0
        if step < cfg["warmup"] or step % cfg["train_every"]:
            continue
        # [PC] every N steps: autoencoder update: reconstruction + codebook + commitment
        Ob = store.sample(cfg["batch_size"], 1, rng)[0]
        l1 = tokz.loss(to_x(Ob[:, 0], device))
        o_tok.zero_grad(); l1.backward(); o_tok.step()
        # [PC] Transformer update: cross-entropy of the next frame tokens + reward sign + BCE(done)
        Ob, Ab, Rb, Db = store.sample(cfg["batch_size"], cfg["wm_seq"], rng)
        with torch.no_grad():
            tk = tokz.encode(to_x(Ob[:, :cfg["wm_seq"]], device).flatten(0, 1))[0].view(len(Ob), cfg["wm_seq"], 16)
        l2 = gpt.loss(tk, torch.as_tensor(Ab, device=device), torch.as_tensor(Rb, device=device), torch.as_tensor(Db, device=device))
        o_wm.zero_grad(); l2.backward(); nn.utils.clip_grad_norm_(gpt.parameters(), 10.0); o_wm.step()
        # [PC] From C real frames: for h = 1 … H: a ~ π; sample the 16 tokens of the next frame one by one; read r̂, d̂
        Ob, Ab, _, _ = store.sample(cfg["batch_size"], cfg["context"], rng)
        toks, acts, rews, dones = imagine(tokz, gpt, ac, Ob[:, :cfg["context"]], Ab, cfg, device)
        # [PC] Actor-critic: λ-returns on the imagined trajectory; REINFORCE with value baseline + entropy; value regression
        qs = [tokz.code(t).detach() for t in toks]
        out = [ac(qs[i], qs[i + 1]) for i in range(len(qs) - 1)]
        logits = torch.stack([x[0] for x in out], 1)
        values = torch.stack([x[1] for x in out], 1)
        l3 = ac_update(logits, values, acts, rews, 1 - dones, o_ac, cfg)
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

