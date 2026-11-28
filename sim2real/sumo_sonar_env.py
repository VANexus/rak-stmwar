"""
纯超声波 GPU 向量化相扑博弈物理仿真环境 (零视觉，支持 CUDA 4096 并行)

16 维观测与 Rust `sonar_strategy.rs::build_obs` 100% 同构：
[8帧距离历史, miss_norm, dist_rate_norm, ram_dur_norm, surge_dur_norm,
 est_radius, last_turn_dir, prev_left, prev_right]
"""
import math
import torch


class VecSonarSumoEnv:
    def __init__(self, num_envs: int = 64, device: str = "cpu"):
        self.n = num_envs
        self.dev = torch.device(device)
        self.dt = 0.02
        self.max_steps = 450

        self.ego_x = torch.zeros(self.n, device=self.dev)
        self.ego_y = torch.zeros(self.n, device=self.dev)
        self.ego_th = torch.zeros(self.n, device=self.dev)
        self.opp_x = torch.zeros(self.n, device=self.dev)
        self.opp_y = torch.zeros(self.n, device=self.dev)
        self.opp_th = torch.zeros(self.n, device=self.dev)
        self.prev_opp_r = torch.zeros(self.n, device=self.dev)
        self.prev_dist_true = torch.ones(self.n, device=self.dev)

        self.ego_cmd = torch.zeros(self.n, 2, device=self.dev)
        self.opp_cmd = torch.zeros(self.n, 2, device=self.dev)
        self.step_cnt = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.opp_type = torch.zeros(self.n, dtype=torch.long, device=self.dev)

        self.ring_r = torch.full((self.n,), 0.48, device=self.dev)
        self.v_max = torch.full((self.n,), 0.45, device=self.dev)
        self.w_max = torch.full((self.n,), 3.6, device=self.dev)

        self.dist_hist = torch.ones(self.n, 8, device=self.dev)
        self.miss_cnt = torch.zeros(self.n, device=self.dev)
        self.prev_dist = torch.ones(self.n, device=self.dev)
        self.ram_dur = torch.zeros(self.n, device=self.dev)
        self.surge_dur = torch.zeros(self.n, device=self.dev)
        self.last_turn = torch.ones(self.n, device=self.dev)
        self.prev_obs = torch.zeros(self.n, 16, device=self.dev)

    def reset(self, mask: torch.Tensor | None = None):
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        k = int(mask.sum().item())
        if k == 0:
            return self.prev_obs

        self.ring_r[mask] = torch.empty(k, device=self.dev).uniform_(0.38, 0.72)
        self.v_max[mask] = torch.empty(k, device=self.dev).uniform_(0.35, 0.58)
        self.w_max[mask] = torch.empty(k, device=self.dev).uniform_(2.8, 4.5)
        self.opp_type[mask] = torch.randint(0, 3, (k,), device=self.dev)

        ang = torch.empty(k, device=self.dev).uniform_(-math.pi, math.pi)
        r0 = self.ring_r[mask] * torch.empty(k, device=self.dev).uniform_(0.25, 0.50)
        self.ego_x[mask] = r0 * torch.cos(ang)
        self.ego_y[mask] = r0 * torch.sin(ang)
        self.ego_th[mask] = ang + math.pi + torch.empty(k, device=self.dev).uniform_(-1.2, 1.2)

        self.opp_x[mask] = -r0 * torch.cos(ang)
        self.opp_y[mask] = -r0 * torch.sin(ang)
        self.opp_th[mask] = ang + torch.empty(k, device=self.dev).uniform_(-1.2, 1.2)
        self.prev_opp_r[mask] = torch.sqrt(self.opp_x[mask] ** 2 + self.opp_y[mask] ** 2)
        self.prev_dist_true[mask] = torch.sqrt((self.opp_x[mask] - self.ego_x[mask]) ** 2 + (self.opp_y[mask] - self.ego_y[mask]) ** 2)

        self.ego_cmd[mask] = 0.0
        self.opp_cmd[mask] = 0.0
        self.step_cnt[mask] = 0
        self.dist_hist[mask] = 1.0
        self.miss_cnt[mask] = 0.0
        self.prev_dist[mask] = 1.0
        self.ram_dur[mask] = 0.0
        self.surge_dur[mask] = 0.0
        self.last_turn[mask] = torch.where(torch.rand(k, device=self.dev) > 0.5, 1.0, -1.0)

        obs = self._compute_obs(self.ego_x, self.ego_y, self.ego_th, self.opp_x, self.opp_y, self.ego_cmd, is_ego=True)
        self.prev_obs[mask] = obs[mask]
        return self.prev_obs

    def _wrap(self, a: torch.Tensor) -> torch.Tensor:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def _compute_obs(self, sx, sy, sth, tx, ty, cmd, is_ego: bool) -> torch.Tensor:
        dx = tx - sx
        dy = ty - sy
        dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
        rel = self._wrap(torch.atan2(dy, dx) - sth)

        # 超声波：25° 半角 0.22 rad + 10% 丢波 + 高斯噪声
        hit = (rel.abs() < 0.24) & (dist < 1.0) & (torch.rand_like(dist) > 0.10)
        d_meas = (dist + torch.randn_like(dist) * 0.015).clamp(0.02, 1.0)
        d_norm = torch.where(hit, d_meas, torch.ones_like(dist))

        if is_ego:
            self.dist_hist = torch.cat([self.dist_hist[:, 1:], d_norm.unsqueeze(-1)], dim=-1)
            self.miss_cnt = torch.where(hit, torch.zeros_like(self.miss_cnt), (self.miss_cnt + 1.0).clamp(max=8.0))
            rate = ((d_norm - self.prev_dist) / self.dt * 0.5).clamp(-1.0, 1.0)
            self.prev_dist = d_norm
            self.ram_dur = torch.where(hit & (d_norm < 0.18), (self.ram_dur + self.dt).clamp(max=1.0), torch.zeros_like(self.ram_dur))
            fwd = 0.5 * (cmd[:, 0] + cmd[:, 1])
            self.surge_dur = torch.where(fwd > 0.5, (self.surge_dur + self.dt / 1.2).clamp(max=1.0), torch.zeros_like(self.surge_dur))
            est_r = (torch.sqrt(sx * sx + sy * sy) / self.ring_r).clamp(0.0, 1.2)
            return torch.cat([
                self.dist_hist,
                torch.stack([
                    self.miss_cnt / 8.0,
                    rate,
                    self.ram_dur,
                    self.surge_dur,
                    est_r,
                    self.last_turn,
                    cmd[:, 0],
                    cmd[:, 1],
                ], dim=-1)
            ], dim=-1)
        else:
            est_r = (torch.sqrt(sx * sx + sy * sy) / self.ring_r).clamp(0.0, 1.2)
            return torch.cat([
                d_norm.unsqueeze(-1).repeat(1, 8),
                torch.stack([
                    (~hit).float() * 0.5,
                    torch.zeros_like(d_norm),
                    torch.zeros_like(d_norm),
                    torch.zeros_like(d_norm),
                    est_r,
                    torch.ones_like(d_norm),
                    cmd[:, 0],
                    cmd[:, 1],
                ], dim=-1)
            ], dim=-1)

    def _scripted_opp(self) -> torch.Tensor:
        dx = self.ego_x - self.opp_x
        dy = self.ego_y - self.opp_y
        rel = self._wrap(torch.atan2(dy, dx) - self.opp_th)
        act = torch.zeros(self.n, 2, device=self.dev)
        t0, t1, t2 = self.opp_type == 0, self.opp_type == 1, self.opp_type == 2
        turn = (rel * 2.0).clamp(-1.0, 1.0)
        act[t0, 0] = (0.9 + 0.3 * turn[t0]).clamp(-1.0, 1.0)
        act[t0, 1] = (0.9 - 0.3 * turn[t0]).clamp(-1.0, 1.0)
        see = rel.abs() < 0.35
        act[t1, 0] = torch.where(see[t1], 1.0, 0.65)
        act[t1, 1] = torch.where(see[t1], 1.0, -0.65)
        ft = ((rel + 0.35) * 1.8).clamp(-1.0, 1.0)
        act[t2, 0] = (0.85 + 0.4 * ft[t2]).clamp(-1.0, 1.0)
        act[t2, 1] = (0.85 - 0.4 * ft[t2]).clamp(-1.0, 1.0)

        # 对手底盘红外巡线防掉台：接近白边且车头朝外时强行倒车回场内
        opp_r = torch.sqrt(self.opp_x * self.opp_x + self.opp_y * self.opp_y)
        out_ang = torch.atan2(self.opp_y, self.opp_x)
        facing_out = self._wrap(self.opp_th - out_ang).abs() < 1.35
        near_edge = (opp_r > (self.ring_r - 0.09)) & facing_out
        act[near_edge, 0] = -0.95
        act[near_edge, 1] = -0.55
        return act

    def step(self, ego_action: torch.Tensor, opp_policy=None):
        ego_action = ego_action.clamp(-1.0, 1.0)
        self.ego_cmd = self.ego_cmd + (ego_action - self.ego_cmd).clamp(-0.22, 0.22)
        if opp_policy is not None:
            with torch.no_grad():
                opp_obs = self._compute_obs(self.opp_x, self.opp_y, self.opp_th, self.ego_x, self.ego_y, self.opp_cmd, is_ego=False)
                opp_act = opp_policy(opp_obs).clamp(-1.0, 1.0)
        else:
            opp_act = self._scripted_opp()
        self.opp_cmd = self.opp_cmd + (opp_act - self.opp_cmd).clamp(-0.22, 0.22)

        v_ego = 0.5 * (self.ego_cmd[:, 0] + self.ego_cmd[:, 1]) * self.v_max
        w_ego = 0.5 * (self.ego_cmd[:, 0] - self.ego_cmd[:, 1]) * self.w_max
        self.ego_x += v_ego * torch.cos(self.ego_th) * self.dt
        self.ego_y += v_ego * torch.sin(self.ego_th) * self.dt
        self.ego_th = self._wrap(self.ego_th + w_ego * self.dt)

        v_opp = 0.5 * (self.opp_cmd[:, 0] + self.opp_cmd[:, 1]) * (self.v_max * 0.95)
        w_opp = 0.5 * (self.opp_cmd[:, 0] - self.opp_cmd[:, 1]) * self.w_max
        self.opp_x += v_opp * torch.cos(self.opp_th) * self.dt
        self.opp_y += v_opp * torch.sin(self.opp_th) * self.dt
        self.opp_th = self._wrap(self.opp_th + w_opp * self.dt)

        dx = self.opp_x - self.ego_x
        dy = self.opp_y - self.ego_y
        dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
        col = dist < 0.16
        if col.any():
            nx, ny = dx / dist, dy / dist
            ov = (0.16 - dist).clamp(min=0.0)
            ego_rel = self._wrap(torch.atan2(dy, dx) - self.ego_th).abs()
            ratio = torch.where(ego_rel < 0.45, 0.25, torch.where(ego_rel > 0.96, 0.65, 0.45))
            self.ego_x[col] -= nx[col] * ov[col] * ratio[col]
            self.ego_y[col] -= ny[col] * ov[col] * ratio[col]
            self.opp_x[col] += nx[col] * ov[col] * (1.0 - ratio[col])
            self.opp_y[col] += ny[col] * ov[col] * (1.0 - ratio[col])

        self.step_cnt += 1
        ego_r = torch.sqrt(self.ego_x * self.ego_x + self.ego_y * self.ego_y)
        opp_r = torch.sqrt(self.opp_x * self.opp_x + self.opp_y * self.opp_y)
        win = opp_r > self.ring_r
        lose = (ego_r > self.ring_r) & (~win)
        done = win | lose | (self.step_cnt >= self.max_steps)

        rel_ego = self._wrap(torch.atan2(dy, dx) - self.ego_th).abs()
        rew = torch.zeros(self.n, device=self.dev)
        rew += torch.where(win, 20.0, 0.0)
        rew -= torch.where(lose, 20.0, 0.0)
        rew += 3.0 * (self.prev_dist_true - dist)
        self.prev_dist_true = dist
        rew += 6.0 * (opp_r - self.prev_opp_r)
        self.prev_opp_r = opp_r
        rew += torch.where(col & (rel_ego < 0.45), 0.25, 0.0)
        rew -= torch.where(col & (rel_ego > 0.95), 0.20, 0.0)
        idle_pen = (self.ego_cmd[:, 0].abs() + self.ego_cmd[:, 1].abs()) < 0.15
        rew -= torch.where(idle_pen, 0.015, 0.0)

        obs = self._compute_obs(self.ego_x, self.ego_y, self.ego_th, self.opp_x, self.opp_y, self.ego_cmd, is_ego=True)
        self.prev_obs = obs
        if done.any():
            self.reset(done)
        return obs, rew, done, win, lose
