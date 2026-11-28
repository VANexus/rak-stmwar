//! 50Hz 博弈控制与 Lite-MPC 滚动优化引擎
//!
//! 针对“600g 满重 + 扁长车身 + 贴地前铲” vs “方正官方车”设计：
//! - 50Hz Alpha-Beta 目标状态滤波（融合 BNN 连续方位 + SNN 角速度 + 超声波距离）
//! - 在线对手画像（Rusher / Spinner / Flanker）
//! - 11 组候选动作 0.25s 前瞻代价函数（约束不露侧腰、小偏角偏心铲击、三层出界风险惩罚）
//! - 5 秒倒计时预锁开局 + 混合策略随机化 + 压线收割 (Edge-Drop Finisher) + 真假顶牛 SNN 判别

use embassy_time::{Duration, Instant};

use crate::bnn::{BnnResult, TargetPos};
use crate::snn::SnnState;

#[derive(Clone, Copy, Debug, PartialEq, Eq, defmt::Format)]
pub enum State {
    Idle,
    Countdown,
    Combat,
    EdgeFinish,
    EdgeRetreat,
    StallEscape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, defmt::Format)]
pub enum OpponentProfile {
    Unknown,
    Rusher,
    Spinner,
    Flanker,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VisionPacket {
    pub bnn: BnnResult,
    pub snn: SnnState,
    pub geo_edge_risk: f32,
    pub geo_edge_dir: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UsPacket {
    pub dist_cm: Option<u16>,
    pub dist_rate_cm_s: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct DriveCmd {
    pub left: f32,
    pub right: f32,
    /// 是否绕过斜坡限制立即输出（压线收割急刹反脉冲）
    pub immediate: bool,
}

/// 11 组 Lite-MPC 候选动作 (left, right)
const CANDIDATES: [(f32, f32); 11] = [
    (1.0, 1.0),   // 全速正冲
    (0.85, 1.0),  // 微左偏心铲
    (1.0, 0.85),  // 微右偏心铲
    (0.5, 1.0),   // 中左切入
    (1.0, 0.5),   // 中右切入
    (0.15, 0.85), // 急左对准
    (0.85, 0.15), // 急右对准
    (-0.7, 0.7),  // 原地左旋
    (0.7, -0.7),  // 原地右旋
    (-0.6, -0.6), // 稳健后退
    (0.0, 0.0),   // 急停
];

pub struct Strategy {
    pub state: State,
    pub profile: OpponentProfile,
    state_entered_at: Instant,
    // Alpha-Beta 滤波器状态
    filt_bearing: f32,
    filt_bearing_rate: f32,
    target_conf: f32,
    last_seen_right: bool,
    // 航位推算围栏（相对中心估计半径，归一化 0..1）
    est_radius: f32,
    // 堵转计时
    stall_ref_cm: u16,
    stall_timer_start: Instant,
    // 混合策略随机化方向
    rand_right: bool,
}

impl Strategy {
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            state: State::Idle,
            profile: OpponentProfile::Unknown,
            state_entered_at: now,
            filt_bearing: 0.0,
            filt_bearing_rate: 0.0,
            target_conf: 0.0,
            last_seen_right: true,
            est_radius: 0.0,
            stall_ref_cm: 400,
            stall_timer_start: now,
            rand_right: true,
        }
    }

    pub fn start_match(&mut self) {
        if self.state == State::Idle {
            // 用当前硬件时间戳微秒低位做混合策略随机化
            self.rand_right = (Instant::now().as_micros() & 1) == 1;
            self.est_radius = 0.0;
            self.transition(State::Countdown);
        }
    }

    fn transition(&mut self, next: State) {
        if self.state != next {
            defmt::info!("状态切换: {:?} -> {:?} (对手: {:?})", self.state, next, self.profile);
            self.state = next;
            self.state_entered_at = Instant::now();
        }
    }

    /// 50Hz (dt = 0.02s) 控制步进
    pub fn step(&mut self, vis: VisionPacket, us: UsPacket, cur_cmd: (f32, f32)) -> DriveCmd {
        let now = Instant::now();
        let dt = 0.02f32;

        // 1. Alpha-Beta 融合视觉与超声波，更新目标方位与置信度
        if vis.bnn.pos != TargetPos::None && vis.bnn.target_prob > 0.25 {
            let meas_b = vis.bnn.bearing;
            let residual = meas_b - self.filt_bearing;
            self.filt_bearing = (self.filt_bearing + self.filt_bearing_rate * dt + 0.45 * residual).clamp(-1.0, 1.0);
            self.filt_bearing_rate = (self.filt_bearing_rate + 0.12 * (residual / dt)).clamp(-4.0, 4.0);
            if vis.snn.motion_valid {
                self.filt_bearing_rate = 0.7 * self.filt_bearing_rate + 0.3 * vis.snn.vel_x * 15.0;
            }
            self.target_conf = (self.target_conf + 0.25).min(1.0);
            self.last_seen_right = self.filt_bearing >= 0.0;
        } else if matches!(us.dist_cm, Some(d) if d < 45) {
            // 极近距离超声波锁定兜底
            self.filt_bearing *= 0.85;
            self.target_conf = (self.target_conf + 0.2).min(1.0);
        } else {
            self.target_conf = (self.target_conf - 0.04).max(0.0);
        }

        // 2. 在线对手画像辨识
        if self.target_conf > 0.5 {
            if us.dist_rate_cm_s < -35.0 && self.filt_bearing.abs() < 0.35 {
                self.profile = OpponentProfile::Rusher;
            } else if self.filt_bearing_rate.abs() > 1.8 {
                self.profile = OpponentProfile::Flanker;
            } else if matches!(us.dist_cm, Some(d) if d > 60) && vis.snn.spike_count > 12 {
                self.profile = OpponentProfile::Spinner;
            }
        }

        // 3. 航位推算围栏更新（仅在非 Idle/Countdown 时积分前进分量）
        if !matches!(self.state, State::Idle | State::Countdown) {
            let fwd = 0.5 * (cur_cmd.0 + cur_cmd.1);
            self.est_radius = (self.est_radius + fwd * dt * 0.45).clamp(0.0, 1.2);
        }

        // 4. 三层融合白边风险
        let edge_risk = (0.55 * vis.bnn.edge_prob + 0.45 * vis.geo_edge_risk
            + if self.est_radius > 0.9 { 0.25 } else { 0.0 })
        .clamp(0.0, 1.0);

        match self.state {
            State::Idle => DriveCmd { left: 0.0, right: 0.0, immediate: true },

            // 5 秒倒计时期间持续预锁目标，5 秒一到直接出招
            State::Countdown => {
                if now.duration_since(self.state_entered_at) >= Duration::from_secs(5) {
                    self.transition(State::Combat);
                }
                DriveCmd { left: 0.0, right: 0.0, immediate: true }
            }

            State::Combat => {
                let d = us.dist_cm.unwrap_or(400);

                // 压线收割：近距离顶着对手遇到白边，先多推 160ms 把它送出去
                if edge_risk > 0.65 {
                    if d < 22 && cur_cmd.0 > 0.5 && cur_cmd.1 > 0.5 {
                        self.transition(State::EdgeFinish);
                        return DriveCmd { left: 1.0, right: 1.0, immediate: true };
                    } else {
                        self.transition(State::EdgeRetreat);
                        return DriveCmd { left: -0.9, right: -0.9, immediate: true };
                    }
                }

                // 真假顶牛 SNN 判别：近距顶牛且地面光流停滞超过 700ms -> 脱困
                if d < 18 && cur_cmd.0 > 0.6 && cur_cmd.1 > 0.6 && vis.snn.bottom_flow <= 1 {
                    if d.abs_diff(self.stall_ref_cm) <= 2 {
                        if now.duration_since(self.stall_timer_start) >= Duration::from_millis(700) {
                            self.transition(State::StallEscape);
                            return DriveCmd { left: -0.85, right: -0.85, immediate: false };
                        }
                    } else {
                        self.stall_ref_cm = d;
                        self.stall_timer_start = now;
                    }
                } else {
                    self.stall_ref_cm = d;
                    self.stall_timer_start = now;
                }

                // 无目标时：混合策略随机化自旋搜索（向最后看到方向或随机方向）
                if self.target_conf < 0.2 {
                    let dir = if self.last_seen_right ^ self.rand_right { 1.0 } else { -1.0 };
                    return DriveCmd { left: 0.65 * dir, right: -0.65 * dir, immediate: false };
                }

                #[cfg(feature = "rl_policy")]
                {
                    let dist_norm = (d as f32 / 100.0).clamp(0.0, 1.0);
                    let dist_rate_norm = (us.dist_rate_cm_s / 200.0).clamp(-1.0, 1.0);
                    let flow_norm = (vis.snn.bottom_flow as f32 / 16.0).clamp(0.0, 1.0);
                    let obs: [f32; 12] = [
                        self.filt_bearing,
                        (self.filt_bearing_rate * 0.25).clamp(-1.0, 1.0),
                        self.target_conf,
                        dist_norm,
                        dist_rate_norm,
                        edge_risk,
                        vis.geo_edge_dir,
                        flow_norm,
                        self.est_radius,
                        if self.last_seen_right { 1.0 } else { -1.0 },
                        cur_cmd.0,
                        cur_cmd.1,
                    ];
                    let (rl_l, rl_r) = crate::rl_policy::RlPolicy::new().infer(&obs);
                    return DriveCmd { left: rl_l, right: rl_r, immediate: false };
                }

                // Lite-MPC 11 动作 0.25s 前瞻代价最小化
                let horizon = 0.25f32;
                let flank_bias = match self.profile {
                    OpponentProfile::Rusher => 0.12 * if self.rand_right { 1.0 } else { -1.0 },
                    _ => 0.0,
                };
                let mut best_j = 1e9f32;
                let mut best_act = (0.0f32, 0.0f32);

                for &(vl, vr) in CANDIDATES.iter() {
                    let fwd = 0.5 * (vl + vr);
                    let yaw_rate = (vl - vr) * 1.8; // 归一化角速度估计
                    let pred_b = self.filt_bearing + (self.filt_bearing_rate - yaw_rate) * horizon;

                    // 代价项：对准 + 偏心铲击 + 严厉惩罚长车身露侧腰 + 白边风险 - 前进推力
                    let align_cost = (pred_b - flank_bias).abs() * 3.0;
                    let waist_cost = if pred_b.abs() > 0.55 && fwd > 0.2 {
                        (pred_b.abs() - 0.55) * 4.5
                    } else {
                        0.0
                    };
                    let push_reward = if pred_b.abs() < 0.35 { fwd * 2.2 } else { fwd * 0.4 };
                    let edge_cost = edge_risk * fwd.max(0.0) * 4.0;
                    let j = align_cost + waist_cost + edge_cost - push_reward;

                    if j < best_j {
                        best_j = j;
                        best_act = (vl, vr);
                    }
                }

                DriveCmd { left: best_act.0, right: best_act.1, immediate: false }
            }

            // 压线收割：全速顶出 160ms 后转入急刹回撤
            State::EdgeFinish => {
                if now.duration_since(self.state_entered_at) >= Duration::from_millis(160) {
                    self.transition(State::EdgeRetreat);
                    DriveCmd { left: -1.0, right: -1.0, immediate: true }
                } else {
                    DriveCmd { left: 1.0, right: 1.0, immediate: true }
                }
            }

            // 60ms 反脉冲急刹 + 后退转向回场内
            State::EdgeRetreat => {
                let elapsed = now.duration_since(self.state_entered_at);
                if elapsed < Duration::from_millis(240) {
                    DriveCmd { left: -0.95, right: -0.95, immediate: true }
                } else if elapsed < Duration::from_millis(520) {
                    let dir = if self.rand_right { 1.0 } else { -1.0 };
                    DriveCmd { left: 0.8 * dir, right: -0.8 * dir, immediate: false }
                } else {
                    self.est_radius = 0.2;
                    self.transition(State::Combat);
                    DriveCmd { left: 0.0, right: 0.0, immediate: false }
                }
            }

            // 堵转脱困：后退 300ms 后大角度转向再切入
            State::StallEscape => {
                let elapsed = now.duration_since(self.state_entered_at);
                if elapsed < Duration::from_millis(300) {
                    DriveCmd { left: -0.85, right: -0.85, immediate: false }
                } else if elapsed < Duration::from_millis(580) {
                    let dir = if self.last_seen_right { -1.0 } else { 1.0 };
                    DriveCmd { left: 0.85 * dir, right: -0.85 * dir, immediate: false }
                } else {
                    self.transition(State::Combat);
                    DriveCmd { left: 0.0, right: 0.0, immediate: false }
                }
            }
        }
    }
}
