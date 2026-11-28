"""
Self-Play PPO 强化学习训练与 RLP1 (6156 字节) 导出脚本

Actor 结构: Linear(12, 32) -> Tanh -> Linear(32, 32) -> Tanh -> Linear(32, 2) -> Tanh
共 1538 个 float32 参数，导出为 `firmware/src/policy.bin`。
"""
import argparse
import copy
from pathlib import Path
import struct
import torch
import torch.nn as nn
from torch.distributions import Normal

from sumo_env import VecSumoEnv


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(12, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 2),
            nn.Tanh(),
        )
        self.log_std = nn.Parameter(torch.full((2,), -0.5))
        self.critic = nn.Sequential(
            nn.Linear(12, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def act(self, obs):
        mu = self.actor(obs)
        std = self.log_std.exp().clamp(0.05, 0.8)
        dist = Normal(mu, std)
        action = dist.sample()
        return action, dist.log_prob(action).sum(-1), self.critic(obs).squeeze(-1)

    def evaluate(self, obs, action):
        mu = self.actor(obs)
        std = self.log_std.exp().clamp(0.05, 0.8)
        dist = Normal(mu, std)
        return dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(obs).squeeze(-1)


def export_rlp1(actor: nn.Sequential, out_path: Path):
    """导出为 RLP1 格式: b"RLP1" + 3层小端 float32 (weight + bias) -> 共 6156 字节"""
    buf = bytearray(b"RLP1")
    for layer in actor:
        if isinstance(layer, nn.Linear):
            w = layer.weight.detach().cpu().numpy().astype("<f4")
            b = layer.bias.detach().cpu().numpy().astype("<f4")
            buf.extend(w.tobytes())
            buf.extend(b.tobytes())
    assert len(buf) == 6156, f"RLP1 长度异常: {len(buf)}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    print(f"已导出 RL 策略至 {out_path} ({len(buf)} bytes)")


def evaluate_winrate(actor: nn.Sequential, device: str, episodes: int = 128):
    env = VecSumoEnv(num_envs=episodes, device=device)
    obs = env.reset()
    wins = 0
    losses = 0
    finished = 0
    with torch.no_grad():
        for _ in range(450):
            act = actor(obs)
            obs, _, done, w, l = env.step(act)
            wins += int(w.sum().item())
            losses += int(l.sum().item())
            finished += int(done.sum().item())
            if finished >= episodes:
                break
    total = max(finished, 1)
    print(f"评估对阵脚本联盟 (N={total}): 胜率={wins/total*100:.1f}% | 败率={losses/total*100:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Sim2Real Self-Play PPO 训练")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--export-path",
        default=str(Path(__file__).resolve().parent.parent / "firmware" / "src" / "policy.bin"),
    )
    args = parser.parse_args()

    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"
    env = VecSumoEnv(num_envs=args.num_envs, device=dev)
    ac = ActorCritic().to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=3e-4)

    league = []
    obs = env.reset()
    print(f"启动 Self-Play PPO ({dev}): num_envs={args.num_envs}, updates={args.updates}")

    for upd in range(1, args.updates + 1):
        obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []
        opp_policy = league[upd % len(league)] if (league and upd % 2 == 0) else None

        for _ in range(args.rollout_steps):
            with torch.no_grad():
                act, logp, val = ac.act(obs)
            next_obs, rew, done, _, _ = env.step(act, opp_policy=opp_policy)
            obs_buf.append(obs)
            act_buf.append(act)
            logp_buf.append(logp)
            rew_buf.append(rew)
            done_buf.append(done.float())
            val_buf.append(val)
            obs = next_obs

        with torch.no_grad():
            next_val = ac.critic(obs).squeeze(-1)

        # GAE
        T = args.rollout_steps
        adv = torch.zeros(T, args.num_envs, device=dev)
        last_gae = 0.0
        for t in reversed(range(T)):
            nv = next_val if t == T - 1 else val_buf[t + 1]
            non_term = 1.0 - done_buf[t]
            delta = rew_buf[t] + 0.99 * nv * non_term - val_buf[t]
            last_gae = delta + 0.99 * 0.95 * non_term * last_gae
            adv[t] = last_gae

        b_obs = torch.cat(obs_buf)
        b_act = torch.cat(act_buf)
        b_logp = torch.cat(logp_buf)
        b_adv = adv.reshape(-1)
        b_ret = b_adv + torch.cat(val_buf)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        for _ in range(4):
            new_logp, ent, new_val = ac.evaluate(b_obs, b_act)
            ratio = (new_logp - b_logp).exp()
            surr1 = ratio * b_adv
            surr2 = ratio.clamp(0.8, 1.2) * b_adv
            p_loss = -torch.min(surr1, surr2).mean()
            v_loss = 0.5 * ((new_val - b_ret) ** 2).mean()
            loss = p_loss + 0.5 * v_loss - 0.01 * ent.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
            opt.step()

        if upd % 15 == 0:
            snap = copy.deepcopy(ac.actor).eval()
            league.append(snap)
            if len(league) > 6:
                league.pop(0)
            print(f"Update {upd:3d}/{args.updates} | mean_rew={torch.stack(rew_buf).mean().item():.4f} | league={len(league)}")

    evaluate_winrate(ac.actor, dev)
    export_rlp1(ac.actor, Path(args.export_path))


if __name__ == "__main__":
    main()
