//! 纯超声波 60Hz 雷达博弈引擎（无摄像头版，路线 A + 路线 B）
//!
//! 核心机制：
//! 1. 5 秒倒计时静默预锁：开局前盯死正前方，5 秒一到有敌直铲、无敌随机左右极速雷达扫描
//! 2. 边沿中心锁定：记录目标出现角与消失角，反向急刹回正至目标真实中心
//! 3. 导弹式锁相微摆追踪：4Hz 极小幅左右摆动 + 距离导数锁相解调方位偏置
//! 4. 顶撞骤失防陪葬急刹：近距顶推后突然失锁/距离骤增 -> 80ms 反脉冲急刹 + 后退掉头
//! 5. 微退重铲破僵：死顶 >1.8s 时短抽 140ms + 微偏 12° 二次猛冲，绝不掉头露侧腰
//! 6. 里程预算围栏：空冲 >1.1s 自动急刹回场内

use embassy_time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, defmt::Format)]
pub enum SonarState {
    Idle,
    Countdown,
    RadarScan,
    CenterLock,
    Charge,
    RamLock,
    AntiFallBrake,
    ReScoop,
    Relocate,
    FenceTurn,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SonarPacket {
    pub raw_cm: Option<u16>,
    pub filtered_cm: Option<u16>,
    pub consecutive_miss: u8,
    pub dist_rate_cm_s: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct DriveCmd {
    pub left: f32,
    pub right: f32,
    pub immediate: bool,
}

pub struct SonarStrategy {
    pub state: SonarState,
    state_entered_at: Instant,
    rand_right: bool,
    last_turn_right: bool,
    // 5 秒预锁距离
    prelock_cm: Option<u16>,
    // 雷达边沿锁定
    scan_hit_at: Option<Instant>,
    center_back_ms: u64,
    // 锁相微摆追踪
    wiggle_tick: u32,
    prev_charge_cm: f32,
    bias_est: f32,
    // 贴身碾压与防陪葬
    ram_dur_ms: u32,
    stall_ref_cm: u16,
    stall_ms: u32,
    est_radius: f32,
    // 8 帧距离滑窗（供 sonar_rl 使用）
    dist_hist: [f32; 8],
}

impl SonarStrategy {
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            state: SonarState::Idle,
            state_entered_at: now,
            rand_right: true,
            last_turn_right: true,
            prelock_cm: None,
            scan_hit_at: None,
            center_back_ms: 60,
            wiggle_tick: 0,
            prev_charge_cm: 100.0,
            bias_est: 0.0,
            ram_dur_ms: 0,
            stall_ref_cm: 400,
            stall_ms: 0,
            est_radius: 0.0,
            dist_hist: [1.0; 8],
        }
    }

    pub fn start_match(&mut self) {
        if self.state == SonarState::Idle {
            self.rand_right = (Instant::now().as_micros() & 1) == 1;
            self.last_turn_right = self.rand_right;
            self.est_radius = 0.0;
            self.prelock_cm = None;
            self.transition(SonarState::Countdown);
        }
    }

    fn transition(&mut self, next: SonarState) {
        if self.state != next {
            defmt::info!("超声状态: {:?} -> {:?}", self.state, next);
            self.state = next;
            self.state_entered_at = Instant::now();
        }
    }

    pub fn step(&mut self, pkt: SonarPacket, cur_cmd: (f32, f32)) -> DriveCmd {
        let now = Instant::now();
        let elapsed_ms = now.duration_since(self.state_entered_at).as_millis() as u64;
        let d_opt = pkt.filtered_cm;
        let d = d_opt.unwrap_or(400);

        // 更新 8 帧距离滑窗
        let d_norm = (d as f32 / 100.0).clamp(0.0, 1.0);
        self.dist_hist.copy_within(1..8, 0);
        self.dist_hist[7] = d_norm;

        if !matches!(self.state, SonarState::Idle | SonarState::Countdown) {
            let fwd = 0.5 * (cur_cmd.0 + cur_cmd.1);
            self.est_radius = (self.est_radius + fwd * 0.02 * 0.45).clamp(0.0, 1.2);
        }

        match self.state {
            SonarState::Idle => DriveCmd { left: 0.0, right: 0.0, immediate: true },

            SonarState::Countdown => {
                if d < 85 {
                    self.prelock_cm = Some(d);
                }
                if elapsed_ms >= 5000 {
                    if self.prelock_cm.is_some() {
                        self.transition(SonarState::Charge);
                    } else {
                        self.scan_hit_at = None;
                        self.transition(SonarState::RadarScan);
                    }
                }
                DriveCmd { left: 0.0, right: 0.0, immediate: true }
            }

            SonarState::RadarScan => {
                let dir = if self.last_turn_right { 1.0 } else { -1.0 };
                if d < 90 {
                    if self.scan_hit_at.is_none() {
                        self.scan_hit_at = Some(now);
                    }
                    // 若距离已经很近 (<35cm)，直接切入 Charge 避免扫过头
                    if d < 35 {
                        self.scan_hit_at = None;
                        self.transition(SonarState::Charge);
                        return DriveCmd { left: 1.0, right: 1.0, immediate: false };
                    }
                } else if let Some(hit_t) = self.scan_hit_at {
                    // 扫出目标右/左边界：回正一半脉冲宽度
                    let width_ms = now.duration_since(hit_t).as_millis() as u64;
                    self.center_back_ms = (width_ms / 2).clamp(30, 140);
                    self.scan_hit_at = None;
                    self.transition(SonarState::CenterLock);
                    return DriveCmd { left: -0.7 * dir, right: 0.7 * dir, immediate: true };
                }

                if elapsed_ms > 1600 {
                    self.scan_hit_at = None;
                    self.transition(SonarState::Relocate);
                }
                DriveCmd { left: 0.65 * dir, right: -0.65 * dir, immediate: false }
            }

            SonarState::CenterLock => {
                let dir = if self.last_turn_right { 1.0 } else { -1.0 };
                if elapsed_ms >= self.center_back_ms {
                    self.prev_charge_cm = d as f32;
                    self.bias_est = 0.0;
                    self.transition(SonarState::Charge);
                    DriveCmd { left: 0.9, right: 0.9, immediate: false }
                } else {
                    DriveCmd { left: -0.65 * dir, right: 0.65 * dir, immediate: true }
                }
            }

            SonarState::Charge => {
                if d < 18 {
                    self.ram_dur_ms = 0;
                    self.stall_ms = 0;
                    self.stall_ref_cm = d;
                    self.transition(SonarState::RamLock);
                    return DriveCmd { left: 1.0, right: 1.0, immediate: false };
                }

                // 里程预算围栏：空冲 >1.1s 未贴身 -> 急刹回转
                if elapsed_ms > 1100 || self.est_radius > 0.95 {
                    self.transition(SonarState::FenceTurn);
                    return DriveCmd { left: -0.9, right: -0.9, immediate: true };
                }

                if pkt.consecutive_miss >= 4 && d > 95 {
                    self.scan_hit_at = None;
                    self.transition(SonarState::RadarScan);
                    return DriveCmd { left: 0.0, right: 0.0, immediate: false };
                }

                #[cfg(feature = "sonar_rl")]
                {
                    let obs = self.build_obs(pkt, elapsed_ms, cur_cmd);
                    let (rl_l, rl_r) = crate::sonar_rl_policy::SonarRlPolicy::new().infer(&obs);
                    return DriveCmd { left: rl_l, right: rl_r, immediate: false };
                }

                // 导弹式锁相微摆追踪 (4Hz, ±0.10 差速)
                self.wiggle_tick = self.wiggle_tick.wrapping_add(1);
                let phase = if (self.wiggle_tick / 6) % 2 == 0 { 1.0 } else { -1.0 };
                let dd = d as f32 - self.prev_charge_cm;
                self.prev_charge_cm = d as f32;
                self.bias_est = (self.bias_est * 0.8 + (-dd * phase * 0.02)).clamp(-0.25, 0.25);

                let diff = 0.10 * phase + self.bias_est;
                DriveCmd {
                    left: (0.92 + diff).clamp(-1.0, 1.0),
                    right: (0.92 - diff).clamp(-1.0, 1.0),
                    immediate: false,
                }
            }

            SonarState::RamLock => {
                self.ram_dur_ms = self.ram_dur_ms.saturating_add(20);

                // 顶撞骤失防陪葬急刹：顶推 >= 260ms 后突然失锁或距离骤增 (>45cm)
                if self.ram_dur_ms >= 260 && (pkt.consecutive_miss >= 2 || d > 45) {
                    self.transition(SonarState::AntiFallBrake);
                    return DriveCmd { left: -1.0, right: -1.0, immediate: true };
                }

                // 微退重铲破僵：<12cm 死顶 >1.8s 且距离无变化
                if d < 12 && d.abs_diff(self.stall_ref_cm) <= 1 {
                    self.stall_ms = self.stall_ms.saturating_add(20);
                    if self.stall_ms >= 1800 {
                        self.transition(SonarState::ReScoop);
                        return DriveCmd { left: -0.85, right: -0.85, immediate: true };
                    }
                } else {
                    self.stall_ref_cm = d;
                    self.stall_ms = 0;
                }

                DriveCmd { left: 1.0, right: 1.0, immediate: false }
            }

            // 80ms 反脉冲急刹 + 240ms 后退 + 掉头回场心
            SonarState::AntiFallBrake => {
                if elapsed_ms < 320 {
                    DriveCmd { left: -1.0, right: -1.0, immediate: true }
                } else if elapsed_ms < 620 {
                    let dir = if self.rand_right { 1.0 } else { -1.0 };
                    DriveCmd { left: 0.85 * dir, right: -0.85 * dir, immediate: false }
                } else {
                    self.est_radius = 0.25;
                    self.scan_hit_at = None;
                    self.transition(SonarState::RadarScan);
                    DriveCmd { left: 0.0, right: 0.0, immediate: false }
                }
            }

            // 微退重铲：短抽 140ms + 微偏角 12° (90ms) + 二次猛冲
            SonarState::ReScoop => {
                if elapsed_ms < 140 {
                    DriveCmd { left: -0.85, right: -0.85, immediate: true }
                } else if elapsed_ms < 230 {
                    let dir = if self.rand_right { 1.0 } else { -1.0 };
                    DriveCmd { left: 0.7 * dir, right: -0.7 * dir, immediate: false }
                } else {
                    self.transition(SonarState::Charge);
                    DriveCmd { left: 1.0, right: 1.0, immediate: false }
                }
            }

            SonarState::Relocate => {
                if d < 85 {
                    self.transition(SonarState::Charge);
                    return DriveCmd { left: 0.9, right: 0.9, immediate: false };
                }
                if elapsed_ms >= 260 {
                    self.last_turn_right = !self.last_turn_right;
                    self.transition(SonarState::RadarScan);
                }
                DriveCmd { left: 0.75, right: 0.75, immediate: false }
            }

            SonarState::FenceTurn => {
                if elapsed_ms < 220 {
                    DriveCmd { left: -0.9, right: -0.9, immediate: true }
                } else if elapsed_ms < 480 {
                    let dir = if self.rand_right { 1.0 } else { -1.0 };
                    DriveCmd { left: 0.8 * dir, right: -0.8 * dir, immediate: false }
                } else {
                    self.est_radius = 0.2;
                    self.transition(SonarState::RadarScan);
                    DriveCmd { left: 0.0, right: 0.0, immediate: false }
                }
            }
        }
    }

    #[cfg(feature = "sonar_rl")]
    fn build_obs(&self, pkt: SonarPacket, surge_ms: u64, cur_cmd: (f32, f32)) -> [f32; 16] {
        [
            self.dist_hist[0],
            self.dist_hist[1],
            self.dist_hist[2],
            self.dist_hist[3],
            self.dist_hist[4],
            self.dist_hist[5],
            self.dist_hist[6],
            self.dist_hist[7],
            (pkt.consecutive_miss as f32 / 8.0).clamp(0.0, 1.0),
            (pkt.dist_rate_cm_s / 200.0).clamp(-1.0, 1.0),
            (self.ram_dur_ms as f32 / 1000.0).clamp(0.0, 1.0),
            (surge_ms as f32 / 1200.0).clamp(0.0, 1.0),
            self.est_radius,
            if self.last_turn_right { 1.0 } else { -1.0 },
            cur_cmd.0,
            cur_cmd.1,
        ]
    }
}
