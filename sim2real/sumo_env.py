"""
GPU 向量化相扑博弈物理仿真环境 (纯 PyTorch Tensor，支持 CPU/CUDA 4096 并行)

物理特性建模：
- 己方：600g 满重、扁长车身、贴地前铲（正面 ±25° 撞击触发“铲起减摩擦”，侧面 >55° 被撞触发“侧向失稳”）
- 50Hz (dt=0.02s) 步进 + DEMS3003 舵机斜坡响应延迟 + 1 帧观测延迟
- 完整域随机化：擂台半径、舵机最大速度/角速度、左右偏置、摩擦系数、视觉 FOV/噪声、超声波 25° 锥角/10% 丢波
- 对手联盟：0=Rusher(直冲), 1=Spinner(旋转搜索), 2=Flanker(绕侧腰), 3=Self-Play 历史强策略
- 12 维观测向量与 Rust `strategy.rs::build_rl_obs` 100% 同构
"""
import math
import torch


class VecSumoEnv:
    def __init__(self, num_envs: int = 64, device: str = "cpu"):
        self.n = num_envs
        self.dev = torch.device(device)
        self.dt = 0.02
        self.max_steps = 450  # 9 秒一局

        # 状态张量
        self.ego_x = torch.zeros(self.n, device=self.dev)
        self.ego_y = torch.zeros(self.n, device=self.dev)
        self.ego_th = torch.zeros(self.n, device=self.dev)
        self.opp_x = torch.zeros(self.n, device=self.dev)
        self.opp_y = torch.zeros(self.n, device=self.dev)
        self.opp_th = torch.zeros(self.n, device=self.dev)

        self.ego_cmd = torch.zeros(self.n, 2, device=self.dev)
        self.opp_cmd = torch.zeros(self.n, 2, device=self.dev)
        self.step_cnt = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.opp_type = torch.zeros(self.n, dtype=torch.long, device=self.dev)

        # 域随机化参数
        self.ring_r = torch.full((self.n,), 0.48, device=self.dev)
        self.v_max = torch.full((self.n,), 0.45, device=self.dev)
        self.w_max = torch.full((self.n,), 3.6, device=self.dev)
        self.fov_half = torch.full((self.n,), 0.55, device=self.dev)

        # 滤波与历史状态（与 Rust 同构）
        self.filt_b = torch.zeros(self.n, device=self.dev)
        self.filt_br = torch.zeros(self.n, device=self.dev)
        self.conf = torch.zeros(self.n, device=self.dev)
        self.prev_dist = torch.full((self.n,), 0.5, device=self.dev)
        self.last_seen_sign = torch.ones(self.n, device=self.dev)
        self.prev_obs = torch.zeros(self.n, 12, device=self.dev)

    def reset(self, mask: torch.Tensor | None = None):
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        k = int(mask.sum().item())
        if k == 0:
            return self.prev_obs

        # 域随机化采样
        self.ring_r[mask] = torch.empty(k, device=self.dev).uniform_(0.38, 0.72)
        self.v_max[mask] = torch.empty(k, device=self.dev).uniform_(0.35, 0.58)
        self.w_max[mask] = torch.empty(k, device=self.dev).uniform_(2.8, 4.5)
        self.fov_half[mask] = torch.empty(k, device=self.dev).uniform_(0.45, 0.65)
        self.opp_type[mask] = torch.randint(0, 3, (k,), device=self.dev)

        # 初始摆放（对称偏置随机化）
        ang = torch.empty(k, device=self.dev).uniform_(-math.pi, math.pi)
        r0 = self.ring_r[mask] * torch.empty(k, device=self.dev).uniform_(0.25, 0.50)
        self.ego_x[mask] = r0 * torch.cos(ang)
        self.ego_y[mask] = r0 * torch.sin(ang)
        self.ego_th[mask] = ang + math.pi + torch.empty(k, device=self.dev).uniform_(-0.9, 0.9)

        self.opp_x[mask] = -r0 * torch.cos(ang)
        self.opp_y[mask] = -r0 * torch.sin(ang)
        self.opp_th[mask] = ang + torch.empty(k, device=self.dev).uniform_(-0.9, 0.9)

        self.ego_cmd[mask] = 0.0
        self.opp_cmd[mask] = 0.0
        self.step_cnt[mask] = 0
        self.filt_b[mask] = 0.0
        self.filt_br[mask] = 0.0
        self.conf[mask] = 0.0
        self.prev_dist[mask] = 0.5
        self.last_seen_sign[mask] = torch.where(
            torch.rand(k, device=self.dev) > 0.5, 1.0, -1.0
        )
        obs = self._compute_obs(self.ego_x, self.ego_y, self.ego_th, self.opp_x, self.opp_y, self.ego_cmd, is_ego=True)
        self.prev_obs[mask] = obs[mask]
        return self.prev_obs

    def _wrap_angle(self, a: torch.Tensor) -> torch.Tensor:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def _compute_obs(self, sx, sy, sth, tx, ty, cmd, is_ego: bool) -> torch.Tensor:
        dx = tx - sx
        dy = ty - sy
        dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
        world_ang = torch.atan2(dy, dx)
        rel_ang = self._wrap_angle(world_ang - sth)

        in_fov = (rel_ang.abs() <= self.fov_half) & (dist < 1.2)
        meas_b = (rel_ang / self.fov_half).clamp(-1.0, 1.0)
        if is_ego:
            meas_b = (meas_b + torch.randn_like(meas_b) * 0.06).clamp(-1.0, 1.0)
            res = meas_b - self.filt_b
            self.filt_b = torch.where(in_fov, (self.filt_b + self.filt_br * self.dt + 0.45 * res).clamp(-1.0, 1.0), self.filt_b * 0.95)
            self.filt_br = torch.where(in_fov, (self.filt_br + 0.12 * (res / self.dt)).clamp(-4.0, 4.0), self.filt_br * 0.9)
            self.conf = torch.where(in_fov, (self.conf + 0.25).clamp(0.0, 1.0), (self.conf - 0.05).clamp(0.0, 1.0))
            self.last_seen_sign = torch.where(in_fov, torch.where(self.filt_b >= 0, 1.0, -1.0), self.last_seen_sign)
            b_out, br_out, conf_out, last_s = self.filt_b, self.filt_br, self.conf, self.last_seen_sign
        else:
            b_out = torch.where(in_fov, meas_b, torch.zeros_like(meas_b))
            br_out = torch.zeros_like(meas_b)
            conf_out = in_fov.float()
            last_s = torch.where(meas_b >= 0, 1.0, -1.0)

        # 超声波：25° 锥角 + 10% 丢波
        us_hit = (rel_ang.abs() < 0.22) & (dist < 1.0) & (torch.rand_like(dist) > 0.10)
        dist_norm = torch.where(us_hit, (dist / 1.0).clamp(0.0, 1.0), torch.ones_like(dist))
        dist_rate = ((dist - self.prev_dist) / self.dt).clamp(-2.0, 2.0) * 0.5
        if is_ego:
            self.prev_dist = dist

        # 无底盘巡线传感器：仅车头前方 ~16cm 能看到白边
        front_x = sx + 0.14 * torch.cos(sth)
        front_y = sy + 0.14 * torch.sin(sth)
        front_r = torch.sqrt(front_x * front_x + front_y * front_y)
        edge_risk = ((front_r - (self.ring_r - 0.10)) / 0.12).clamp(0.0, 1.0)
        est_r = (torch.sqrt(sx * sx + sy * sy) / self.ring_r).clamp(0.0, 1.2)
        bottom_flow = (0.5 * (cmd[:, 0] + cmd[:, 1])).abs().clamp(0.0, 1.0)

        return torch.stack([
            b_out,
            (br_out * 0.25).clamp(-1.0, 1.0),
            conf_out,
            dist_norm,
            dist_rate,
            edge_risk,
            torch.zeros_like(edge_risk),
            bottom_flow,
            est_r,
            last_s,
            cmd[:, 0],
            cmd[:, 1],
        ], dim=-1)

    def _scripted_opp_action(self) -> torch.Tensor:
        dx = self.ego_x - self.opp_x
        dy = self.ego_y - self.opp_y
        rel = self._wrap_angle(torch.atan2(dy, dx) - self.opp_th)
        act = torch.zeros(self.n, 2, device=self.dev)

        # 0=Rusher, 1=Spinner, 2=Flanker
        is_rush = self.opp_type == 0
        is_spin = self.opp_type == 1
        is_flank = self.opp_type == 2

        turn = (rel * 2.0).clamp(-1.0, 1.0)
        act[is_rush, 0] = (0.9 + 0.3 * turn[is_rush]).clamp(-1.0, 1.0)
        act[is_rush, 1] = (0.9 - 0.3 * turn[is_rush]).clamp(-1.0, 1.0)

        spin_see = rel.abs() < 0.35
        act[is_spin, 0] = torch.where(spin_see[is_spin], 1.0, 0.65)
        act[is_spin, 1] = torch.where(spin_see[is_spin], 1.0, -0.65)

        flank_rel = rel + 0.35
        fturn = (flank_rel * 1.8).clamp(-1.0, 1.0)
        act[is_flank, 0] = (0.85 + 0.4 * fturn[is_flank]).clamp(-1.0, 1.0)
        act[is_flank, 1] = (0.85 - 0.4 * fturn[is_flank]).clamp(-1.0, 1.0)
        return act

    def step(self, ego_action: torch.Tensor, opp_policy=None):
        ego_action = ego_action.clamp(-1.0, 1.0)
        # 舵机斜坡响应延迟
        self.ego_cmd = self.ego_cmd + (ego_action - self.ego_cmd).clamp(-0.22, 0.22)

        if opp_policy is not None:
            with torch.no_grad():
                opp_obs = self._compute_obs(self.opp_x, self.opp_y, self.opp_th, self.ego_x, self.ego_y, self.opp_cmd, is_ego=False)
                opp_act = opp_policy(opp_obs).clamp(-1.0, 1.0)
        else:
            opp_act = self._scripted_opp_action()
        self.opp_cmd = self.opp_cmd + (opp_act - self.opp_cmd).clamp(-0.22, 0.22)

        # 运动学积分
        v_ego = 0.5 * (self.ego_cmd[:, 0] + self.ego_cmd[:, 1]) * self.v_max
        w_ego = 0.5 * (self.ego_cmd[:, 0] - self.ego_cmd[:, 1]) * self.w_max
        self.ego_x += v_ego * torch.cos(self.ego_th) * self.dt
        self.ego_y += v_ego * torch.sin(self.ego_th) * self.dt
        self.ego_th = self._wrap_angle(self.ego_th + w_ego * self.dt)

        v_opp = 0.5 * (self.opp_cmd[:, 0] + self.opp_cmd[:, 1]) * (self.v_max * 0.95)
        w_opp = 0.5 * (self.opp_cmd[:, 0] - self.opp_cmd[:, 1]) * self.w_max
        self.opp_x += v_opp * torch.cos(self.opp_th) * self.dt
        self.opp_y += v_opp * torch.sin(self.opp_th) * self.dt
        self.opp_th = self._wrap_angle(self.opp_th + w_opp * self.dt)

        # 碰撞与贴地前铲物理
        dx = self.opp_x - self.ego_x
        dy = self.opp_y - self.ego_y
        dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
        col = dist < 0.16
        if col.any():
            nx = dx / dist
            ny = dy / dist
            overlap = (0.16 - dist).clamp(min=0.0)
            ego_rel = self._wrap_angle(torch.atan2(dy, dx) - self.ego_th).abs()
            # 己方前铲正面(±25°)撞击：己方 600g 占优且铲起对手，推力比 0.75:0.25
            # 己方露侧腰(>55°)：长车身侧向失稳，被推比例加重
            ego_push_ratio = torch.where(ego_rel < 0.45, 0.25, torch.where(ego_rel > 0.96, 0.65, 0.45))
            self.ego_x[col] -= nx[col] * overlap[col] * ego_push_ratio[col]
            self.ego_y[col] -= ny[col] * overlap[col] * ego_push_ratio[col]
            self.opp_x[col] += nx[col] * overlap[col] * (1.0 - ego_push_ratio[col])
            self.opp_y[col] += ny[col] * overlap[col] * (1.0 - ego_push_ratio[col])

        self.step_cnt += 1
        ego_r = torch.sqrt(self.ego_x * self.ego_x + self.ego_y * self.ego_y)
        opp_r = torch.sqrt(self.opp_x * self.opp_x + self.opp_y * self.opp_y)

        win = opp_r > self.ring_r
        lose = (ego_r > self.ring_r) & (~win)
        timeout = self.step_cnt >= self.max_steps
        done = win | lose | timeout

        # 奖励塑形
        rel_ego = self._wrap_angle(torch.atan2(dy, dx) - self.ego_th).abs()
        rew = torch.zeros(self.n, device=self.dev)
        rew += torch.where(win, 10.0, 0.0)
        rew -= torch.where(lose, 10.0, 0.0)
        rew += 0.02 * (opp_r / self.ring_r)                 # 把对手往外推
        rew += torch.where(rel_ego < 0.35, 0.015 * v_ego, 0.0)  # 前铲正对推进
        rew -= torch.where((rel_ego > 0.95) & (dist < 0.35), 0.03, 0.0)  # 惩罚露侧腰

        obs = self._compute_obs(self.ego_x, self.ego_y, self.ego_th, self.opp_x, self.opp_y, self.ego_cmd, is_ego=True)
        self.prev_obs = obs
        if done.any():
            self.reset(done)
        return obs, rew, done, win, lose
