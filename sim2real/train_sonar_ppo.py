"""
纯超声波 全流程 Mini-Batch BC 行为克隆预热 + Mini-Batch Self-Play PPO (RLS1, 6668 字节)
"""
import argparse
import copy
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from sumo_sonar_env import VecSonarSumoEnv


class SonarActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(16, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 2),
            nn.Tanh(),
        )
        self.log_std = nn.Parameter(torch.full((2,), -0.8))
        self.critic = nn.Sequential(
            nn.Linear(16, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def act(self, obs):
        mu = self.actor(obs)
        std = self.log_std.exp().clamp(0.05, 0.5)
        dist = Normal(mu, std)
        action = dist.sample()
        return action, dist.log_prob(action).sum(-1), self.critic(obs).squeeze(-1)

    def evaluate(self, obs, action):
        mu = self.actor(obs)
        std = self.log_std.exp().clamp(0.05, 0.5)
        dist = Normal(mu, std)
        return dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(obs).squeeze(-1)


def teacher_route_a(obs: torch.Tensor, tick: int) -> torch.Tensor:
    d_cur, miss, ram_dur, surge_dur, est_r, last_dir = (
        obs[:, 7], obs[:, 8], obs[:, 10], obs[:, 11], obs[:, 12], obs[:, 13]
    )
    act = torch.zeros(obs.shape[0], 2, device=obs.device)
    phase = 1.0 if (tick // 6) % 2 == 0 else -1.0
    act[:, 0] = 0.65 * last_dir
    act[:, 1] = -0.65 * last_dir
    has_tgt = (d_cur < 0.90) & (miss < 0.35)
    act[has_tgt, 0] = 0.92 + 0.10 * phase
    act[has_tgt, 1] = 0.92 - 0.10 * phase
    anti_fall = (ram_dur > 0.25) & ((miss > 0.2) | (d_cur > 0.45))
    act[anti_fall] = -1.0
    fence = (surge_dur > 0.90) | (est_r > 0.95)
    act[fence, 0] = -0.9
    act[fence, 1] = -0.5
    return act.clamp(-1.0, 1.0)


def export_rls1(actor: nn.Sequential, out_path: Path):
    buf = bytearray(b"RLS1")
    for layer in actor:
        if isinstance(layer, nn.Linear):
            buf.extend(layer.weight.detach().cpu().numpy().astype("<f4").tobytes())
            buf.extend(layer.bias.detach().cpu().numpy().astype("<f4").tobytes())
    assert len(buf) == 6668, f"RLS1 长度异常: {len(buf)}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    print(f"已导出纯超声 RL 策略至 {out_path} ({len(buf)} bytes)")


def evaluate(actor: nn.Sequential, device: str, episodes: int = 512):
    env = VecSonarSumoEnv(num_envs=episodes, device=device)
    obs = env.reset()
    wins = losses = finished = 0
    with torch.no_grad():
        for _ in range(450):
            act = actor(obs)
            anti_fall = (obs[:, 10] > 0.25) & ((obs[:, 8] > 0.2) | (obs[:, 7] > 0.45))
            act[anti_fall] = -1.0
            obs, _, done, w, l = env.step(act)
            wins += int(w.sum().item())
            losses += int(l.sum().item())
            finished += int(done.sum().item())
            if finished >= episodes:
                break
    tot = max(finished, 1)
    return wins / tot, losses / tot, tot


def main():
    parser = argparse.ArgumentParser(description="纯超声 BC + Mini-Batch Self-Play PPO")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--rollout-steps", type=int, default=96)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--export-path",
        default=str(Path(__file__).resolve().parent.parent / "firmware" / "src" / "policy_sonar.bin"),
    )
    args = parser.parse_args()

    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"
    env = VecSonarSumoEnv(num_envs=args.num_envs, device=dev)
    ac = SonarActorCritic().to(dev)

    # 阶段 1: 全流程 Mini-Batch BC 行为克隆预热
    print(f"阶段 1: 采集 200 步全流程示范并做 Mini-Batch BC 预热 ({dev})...")
    obs = env.reset()
    bc_obs, bc_act = [], []
    with torch.no_grad():
        for t in range(200):
            tgt = teacher_route_a(obs, t)
            bc_obs.append(obs)
            bc_act.append(tgt)
            obs, _, _, _, _ = env.step(tgt)
    b_x = torch.cat(bc_obs)
    b_y = torch.cat(bc_act)
    bc_opt = torch.optim.Adam(ac.actor.parameters(), lr=3e-3)
    bs_bc = 2048 if dev == "cuda" else 512
    for _ in range(15):
        perm = torch.randperm(b_x.shape[0], device=dev)
        for i in range(0, b_x.shape[0], bs_bc):
            idx = perm[i : i + bs_bc]
            loss = F.mse_loss(ac.actor(b_x[idx]), b_y[idx])
            bc_opt.zero_grad()
            loss.backward()
            bc_opt.step()

    wr, lr_rate, tot = evaluate(ac.actor, dev, episodes=512)
    best_actor = copy.deepcopy(ac.actor).eval()
    best_score = wr - 1.5 * lr_rate
    print(f"BC 预热后评估 (N={tot}): win={wr*100:.1f}% | lose={lr_rate*100:.1f}% | score={best_score:.3f}")
    export_rls1(best_actor, Path(args.export_path))

    # 阶段 2: Mini-Batch Self-Play PPO 进化
    critic_opt = torch.optim.Adam(ac.critic.parameters(), lr=5e-4)
    actor_opt = torch.optim.Adam(list(ac.actor.parameters()) + [ac.log_std], lr=1.5e-4)
    league = [copy.deepcopy(ac.actor).eval()]
    obs = env.reset()
    print(f"阶段 2: Mini-Batch Self-Play PPO ({dev}): updates={args.updates}, rollout={args.rollout_steps}")

    for upd in range(1, args.updates + 1):
        obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []
        opp_policy = league[upd % len(league)] if (league and upd % 10 < 3) else None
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

        total_n = b_obs.shape[0]
        mb_size = max(total_n // 8, 256)
        ent_coef = 0.012 - (0.011 * upd / args.updates)

        for _ in range(4):
            perm = torch.randperm(total_n, device=dev)
            for i in range(0, total_n, mb_size):
                idx = perm[i : i + mb_size]
                new_logp, ent, new_val = ac.evaluate(b_obs[idx], b_act[idx])
                v_loss = 0.5 * ((new_val - b_ret[idx]) ** 2).mean()
                critic_opt.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(ac.critic.parameters(), 0.5)
                critic_opt.step()

                if upd > 5:
                    ratio = (new_logp - b_logp[idx]).exp()
                    p_loss = -torch.min(ratio * b_adv[idx], ratio.clamp(0.8, 1.2) * b_adv[idx]).mean() - ent_coef * ent.mean()
                    actor_opt.zero_grad()
                    p_loss.backward()
                    nn.utils.clip_grad_norm_(ac.actor.parameters(), 0.5)
                    actor_opt.step()

        if upd % 20 == 0:
            wr, lr_rate, tot = evaluate(ac.actor, dev, episodes=512)
            score = wr - 1.5 * lr_rate
            if score > best_score:
                best_score = score
                best_actor = copy.deepcopy(ac.actor).eval()
                export_rls1(best_actor, Path(args.export_path))
            league.append(copy.deepcopy(ac.actor).eval())
            if len(league) > 6:
                league.pop(0)
            print(f"Update {upd:3d}/{args.updates} | win={wr*100:.1f}% lose={lr_rate*100:.1f}% (N={tot}) | best={best_score:.3f}")

    wr, lr_rate, tot = evaluate(best_actor, dev, episodes=512)
    print(f"最终最优模型评估 (N={tot}): 胜率={wr*100:.1f}% | 败率={lr_rate*100:.1f}%")
    export_rls1(best_actor, Path(args.export_path))


if __name__ == "__main__":
    main()
