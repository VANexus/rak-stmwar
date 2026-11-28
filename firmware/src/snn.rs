//! 端侧 LIF-SNN 事件层（16x12 双极性脉冲网格）
//!
//! - 将 64x48 灰度图按 4x4 块下采样为 16x12 网格
//! - 支持基于自身偏航角速度 `self_yaw_rate` 的水平自运动补偿
//! - 输出：脉冲总数、底部光流活跃度（真假顶牛判别）、质心横向位置与横向运动速度

use crate::camera::{IMG_H, IMG_W};

pub const SNN_W: usize = 16;
pub const SNN_H: usize = 12;
const SNN_N: usize = SNN_W * SNN_H;

/// LIF 神经元泄漏系数 (0.65) 与发放阈值
const LEAK_NUM: i16 = 65;
const LEAK_DEN: i16 = 100;
const FIRE_THRESH: i16 = 14;

#[derive(Clone, Copy, Debug, Default, defmt::Format)]
pub struct SnnState {
    /// 全局有效脉冲数
    pub spike_count: u16,
    /// 画面底部 4 行脉冲数（用于真假顶牛判别：推进时地面纹理仍在流动）
    pub bottom_flow: u16,
    /// 运动质心横向坐标 [-1.0, +1.0]
    pub centroid_x: f32,
    /// 运动质心横向速度（格/帧，供比例导引提前量使用）
    pub vel_x: f32,
    pub motion_valid: bool,
}

pub struct LifSnn {
    prev_grid: [u8; SNN_N],
    mem_on: [i16; SNN_N],
    mem_off: [i16; SNN_N],
    prev_centroid_x: f32,
    initialized: bool,
}

impl LifSnn {
    pub const fn new() -> Self {
        Self {
            prev_grid: [0; SNN_N],
            mem_on: [0; SNN_N],
            mem_off: [0; SNN_N],
            prev_centroid_x: 0.0,
            initialized: false,
        }
    }

    /// 更新一帧并输出 SNN 脉冲状态
    /// `self_yaw_rate`: 当前自身旋转速度 [-1.0, +1.0]（右转为正），用于水平自运动补偿
    pub fn update(&mut self, frame: &[u8; IMG_W * IMG_H], self_yaw_rate: f32) -> SnnState {
        let mut cur_grid = [0u8; SNN_N];
        for gy in 0..SNN_H {
            for gx in 0..SNN_W {
                let mut sum = 0u16;
                for dy in 0..4 {
                    let row = (gy * 4 + dy) * IMG_W + gx * 4;
                    sum += frame[row] as u16
                        + frame[row + 1] as u16
                        + frame[row + 2] as u16
                        + frame[row + 3] as u16;
                }
                cur_grid[gy * SNN_W + gx] = (sum >> 4) as u8;
            }
        }

        if !self.initialized {
            self.prev_grid = cur_grid;
            self.initialized = true;
            return SnnState::default();
        }

        // 水平自运动补偿（自转时背景反向移动）
        let shift_x = (-self_yaw_rate * 1.5) as i32;
        let mut spike_count = 0u16;
        let mut bottom_flow = 0u16;
        let mut sum_x = 0i32;

        for gy in 0..SNN_H {
            for gx in 0..SNN_W {
                let idx = gy * SNN_W + gx;
                let px_prev_x = (gx as i32 - shift_x).clamp(0, (SNN_W - 1) as i32) as usize;
                let diff = cur_grid[idx] as i16 - self.prev_grid[gy * SNN_W + px_prev_x] as i16;

                let on_in = if diff > 4 { diff } else { 0 };
                let off_in = if diff < -4 { -diff } else { 0 };

                self.mem_on[idx] = (self.mem_on[idx] * LEAK_NUM) / LEAK_DEN + on_in;
                self.mem_off[idx] = (self.mem_off[idx] * LEAK_NUM) / LEAK_DEN + off_in;

                let mut fired = false;
                if self.mem_on[idx] >= FIRE_THRESH {
                    self.mem_on[idx] = 0;
                    fired = true;
                }
                if self.mem_off[idx] >= FIRE_THRESH {
                    self.mem_off[idx] = 0;
                    fired = true;
                }

                if fired {
                    spike_count += 1;
                    if gy >= SNN_H - 4 {
                        bottom_flow += 1;
                    }
                    sum_x += gx as i32;
                }
            }
        }

        self.prev_grid = cur_grid;

        let motion_valid = spike_count >= 4;
        let centroid_x = if motion_valid {
            let mean_gx = sum_x as f32 / spike_count as f32;
            (mean_gx / (SNN_W as f32 - 1.0)) * 2.0 - 1.0
        } else {
            self.prev_centroid_x
        };
        let vel_x = if motion_valid {
            (centroid_x - self.prev_centroid_x).clamp(-0.6, 0.6)
        } else {
            0.0
        };
        self.prev_centroid_x = centroid_x;

        SnnState {
            spike_count,
            bottom_flow,
            centroid_x,
            vel_x,
            motion_valid,
        }
    }
}
