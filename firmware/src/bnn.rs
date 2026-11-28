//! 端侧 3 层 Hybrid BNN-CNN 推理引擎 (BNN2 格式, 4160 字节)
//!
//! - Conv1: 1x48x64 -> 16x24x32 (i8 卷积 + BN 折叠阈值)
//! - Conv2: 16x24x32 -> 32x12x16 (u16 XNOR-popcount)
//! - Conv3: 32x12x16 -> 32x6x8 (u32 XNOR-popcount)
//! - Pool: 3x2 块计数池化 -> 256 维整型特征 (0..6)
//! - 双头: Target (none/left/center/right + 连续方位角) + Edge (safe/left/front/right)

use crate::camera::{IMG_BYTES, IMG_H, IMG_W};

static WEIGHTS: &[u8] = include_bytes!("weights.bin");
const EXPECTED_LEN: usize = 4160;

#[derive(Clone, Copy, Debug, PartialEq, Eq, defmt::Format)]
pub enum TargetPos {
    None = 0,
    Left = 1,
    Center = 2,
    Right = 3,
}

#[derive(Clone, Copy, Debug, defmt::Format)]
pub struct BnnResult {
    pub pos: TargetPos,
    /// 目标存在概率 [0.0, 1.0]
    pub target_prob: f32,
    /// 连续方位角 [-1.0 (最左), +1.0 (最右)]
    pub bearing: f32,
    /// BNN 白边头置信度 [0.0, 1.0]
    pub edge_prob: f32,
    /// 白边偏向 [-1.0 (左), +1.0 (右)]
    pub edge_dir: f32,
}

impl Default for BnnResult {
    fn default() -> Self {
        Self {
            pos: TargetPos::None,
            target_prob: 0.0,
            bearing: 0.0,
            edge_prob: 0.0,
            edge_dir: 0.0,
        }
    }
}

pub struct BnnModel;

impl BnnModel {
    pub const fn new() -> Self {
        Self
    }

    #[inline]
    fn read_i32(off: usize) -> i32 {
        i32::from_le_bytes([WEIGHTS[off], WEIGHTS[off + 1], WEIGHTS[off + 2], WEIGHTS[off + 3]])
    }

    #[inline]
    fn read_i16(off: usize) -> i16 {
        i16::from_le_bytes([WEIGHTS[off], WEIGHTS[off + 1]])
    }

    #[inline]
    fn read_u16(off: usize) -> u16 {
        u16::from_le_bytes([WEIGHTS[off], WEIGHTS[off + 1]])
    }

    #[inline]
    fn read_u32(off: usize) -> u32 {
        u32::from_le_bytes([WEIGHTS[off], WEIGHTS[off + 1], WEIGHTS[off + 2], WEIGHTS[off + 3]])
    }

    pub fn infer(&self, frame: &[u8; IMG_BYTES]) -> BnnResult {
        if WEIGHTS.len() != EXPECTED_LEN || &WEIGHTS[0..4] != b"BNN2" {
            return BnnResult::default();
        }

        // 权重偏移表
        const OFF_C1_W: usize = 4;
        const OFF_C1_TH: usize = OFF_C1_W + 144;
        const OFF_C2_W: usize = OFF_C1_TH + 64;
        const OFF_C2_TH: usize = OFF_C2_W + 576;
        const OFF_C3_W: usize = OFF_C2_TH + 64;
        const OFF_C3_TH: usize = OFF_C3_W + 1152;
        const OFF_HT_W: usize = OFF_C3_TH + 64;
        const OFF_HT_B: usize = OFF_HT_W + 1024;
        const OFF_HE_W: usize = OFF_HT_B + 16;
        const OFF_HE_B: usize = OFF_HE_W + 1024;

        // 1. Conv1: 1x48x64 -> 16x24x32 (u16 位图)
        let mut f1 = [0u16; 24 * 32];
        for oy in 0..24usize {
            let iy0 = oy * 2;
            for ox in 0..32usize {
                let ix0 = ox * 2;
                let mut mask = 0u16;
                for c in 0..16usize {
                    let mut acc = 0i32;
                    let w_base = OFF_C1_W + c * 9;
                    for ky in 0..3usize {
                        let iy = iy0 as isize + ky as isize - 1;
                        if iy >= 0 && iy < IMG_H as isize {
                            let row_off = iy as usize * IMG_W;
                            for kx in 0..3usize {
                                let ix = ix0 as isize + kx as isize - 1;
                                if ix >= 0 && ix < IMG_W as isize {
                                    let x = frame[row_off + ix as usize] as i32 - 128;
                                    let w = WEIGHTS[w_base + ky * 3 + kx] as i8 as i32;
                                    acc += x * w;
                                }
                            }
                        }
                    }
                    if acc >= Self::read_i32(OFF_C1_TH + c * 4) {
                        mask |= 1u16 << c;
                    }
                }
                f1[oy * 32 + ox] = mask;
            }
        }

        // 2. Conv2: 16x24x32 -> 32x12x16 (u32 位图)
        let mut f2 = [0u32; 12 * 16];
        for oy in 0..12usize {
            let iy0 = oy * 2;
            for ox in 0..16usize {
                let ix0 = ox * 2;
                let mut mask = 0u32;
                for c in 0..32usize {
                    let mut pop = 0i32;
                    let w_base = OFF_C2_W + c * 18;
                    for ky in 0..3usize {
                        let iy = iy0 as isize + ky as isize - 1;
                        for kx in 0..3usize {
                            let ix = ix0 as isize + kx as isize - 1;
                            let in_bits = if iy >= 0 && iy < 24 && ix >= 0 && ix < 32 {
                                f1[iy as usize * 32 + ix as usize]
                            } else {
                                0
                            };
                            let w_bits = Self::read_u16(w_base + (ky * 3 + kx) * 2);
                            pop += (!(in_bits ^ w_bits)).count_ones() as i32;
                        }
                    }
                    if pop >= Self::read_i16(OFF_C2_TH + c * 2) as i32 {
                        mask |= 1u32 << c;
                    }
                }
                f2[oy * 16 + ox] = mask;
            }
        }

        // 3. Conv3: 32x12x16 -> 32x6x8 (u32 位图)
        let mut f3 = [0u32; 6 * 8];
        for oy in 0..6usize {
            let iy0 = oy * 2;
            for ox in 0..8usize {
                let ix0 = ox * 2;
                let mut mask = 0u32;
                for c in 0..32usize {
                    let mut pop = 0i32;
                    let w_base = OFF_C3_W + c * 36;
                    for ky in 0..3usize {
                        let iy = iy0 as isize + ky as isize - 1;
                        for kx in 0..3usize {
                            let ix = ix0 as isize + kx as isize - 1;
                            let in_bits = if iy >= 0 && iy < 12 && ix >= 0 && ix < 16 {
                                f2[iy as usize * 16 + ix as usize]
                            } else {
                                0
                            };
                            let w_bits = Self::read_u32(w_base + (ky * 3 + kx) * 4);
                            pop += (!(in_bits ^ w_bits)).count_ones() as i32;
                        }
                    }
                    if pop >= Self::read_i16(OFF_C3_TH + c * 2) as i32 {
                        mask |= 1u32 << c;
                    }
                }
                f3[oy * 8 + ox] = mask;
            }
        }

        // 4. 3x2 块计数池化 -> 256 维整型特征 (0..6)
        let mut feat = [0i32; 256];
        for c in 0..32usize {
            for py in 0..2usize {
                for px in 0..4usize {
                    let mut cnt = 0i32;
                    for dy in 0..3usize {
                        for dx in 0..2usize {
                            let word = f3[(py * 3 + dy) * 8 + (px * 2 + dx)];
                            if ((word >> c) & 1) != 0 {
                                cnt += 1;
                            }
                        }
                    }
                    feat[c * 8 + py * 4 + px] = cnt;
                }
            }
        }

        // 5. 双线性头推理
        let mut t_logits = [0i32; 4];
        let mut e_logits = [0i32; 4];
        for cls in 0..4usize {
            let mut acc_t = Self::read_i32(OFF_HT_B + cls * 4);
            let mut acc_e = Self::read_i32(OFF_HE_B + cls * 4);
            let wt_off = OFF_HT_W + cls * 256;
            let we_off = OFF_HE_W + cls * 256;
            for i in 0..256usize {
                acc_t += feat[i] * (WEIGHTS[wt_off + i] as i8 as i32);
                acc_e += feat[i] * (WEIGHTS[we_off + i] as i8 as i32);
            }
            t_logits[cls] = acc_t;
            e_logits[cls] = acc_e;
        }

        let best_t = argmax4(&t_logits);
        let pos = match best_t {
            1 => TargetPos::Left,
            2 => TargetPos::Center,
            3 => TargetPos::Right,
            _ => TargetPos::None,
        };

        // 软概率近似：用 logit 差值映射到 [0, 1]
        let t_margin = (t_logits[best_t] - t_logits[0]).max(0) as f32;
        let target_prob = if best_t == 0 {
            0.0
        } else {
            (t_margin / (t_margin + 800.0)).clamp(0.0, 1.0)
        };

        // 连续方位角 [-1.0, +1.0]：由 left/center/right 相对得分软加权
        let s_l = (t_logits[1] - t_logits[0]).max(0) as f32;
        let s_c = (t_logits[2] - t_logits[0]).max(0) as f32;
        let s_r = (t_logits[3] - t_logits[0]).max(0) as f32;
        let s_sum = s_l + s_c + s_r + 1.0;
        let bearing = ((s_r - s_l) / s_sum).clamp(-1.0, 1.0);

        let best_e = argmax4(&e_logits);
        let e_margin = (e_logits[best_e] - e_logits[0]).max(0) as f32;
        let edge_prob = if best_e == 0 {
            0.0
        } else {
            (e_margin / (e_margin + 800.0)).clamp(0.0, 1.0)
        };
        let edge_dir = match best_e {
            1 => -0.8,
            3 => 0.8,
            _ => 0.0,
        };

        BnnResult {
            pos,
            target_prob,
            bearing,
            edge_prob,
            edge_dir,
        }
    }
}

fn argmax4(v: &[i32; 4]) -> usize {
    let mut best = 0;
    for i in 1..4 {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}
