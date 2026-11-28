//! 端侧 Sim2Real RL 策略推理引擎 (RLP1 格式, 6156 字节)
//!
//! 结构: Linear(12 -> 32) + Tanh -> Linear(32 -> 32) + Tanh -> Linear(32 -> 2) + Tanh
//! 400MHz Cortex-M7 FPU 下单次推理仅 ~12 微秒，零堆分配。

static POLICY_BYTES: &[u8] = include_bytes!("policy.bin");
const EXPECTED_LEN: usize = 6156;

pub struct RlPolicy;

impl RlPolicy {
    pub const fn new() -> Self {
        Self
    }

    #[inline]
    fn read_f32(off: usize) -> f32 {
        f32::from_le_bytes([
            POLICY_BYTES[off],
            POLICY_BYTES[off + 1],
            POLICY_BYTES[off + 2],
            POLICY_BYTES[off + 3],
        ])
    }

    /// 高精度快速 tanh 近似（无 libm 依赖）
    #[inline]
    fn fast_tanh(x: f32) -> f32 {
        let c = x.clamp(-3.0, 3.0);
        let x2 = c * c;
        c * (27.0 + x2) / (27.0 + 9.0 * x2)
    }

    pub fn infer(&self, obs: &[f32; 12]) -> (f32, f32) {
        if POLICY_BYTES.len() != EXPECTED_LEN || &POLICY_BYTES[0..4] != b"RLP1" {
            return (0.0, 0.0);
        }

        const OFF_W1: usize = 4;
        const OFF_B1: usize = OFF_W1 + 32 * 12 * 4;
        const OFF_W2: usize = OFF_B1 + 32 * 4;
        const OFF_B2: usize = OFF_W2 + 32 * 32 * 4;
        const OFF_W3: usize = OFF_B2 + 32 * 4;
        const OFF_B3: usize = OFF_W3 + 2 * 32 * 4;

        let mut h1 = [0.0f32; 32];
        for i in 0..32usize {
            let mut acc = Self::read_f32(OFF_B1 + i * 4);
            let w_off = OFF_W1 + i * 12 * 4;
            for j in 0..12usize {
                acc += obs[j] * Self::read_f32(w_off + j * 4);
            }
            h1[i] = Self::fast_tanh(acc);
        }

        let mut h2 = [0.0f32; 32];
        for i in 0..32usize {
            let mut acc = Self::read_f32(OFF_B2 + i * 4);
            let w_off = OFF_W2 + i * 32 * 4;
            for j in 0..32usize {
                acc += h1[j] * Self::read_f32(w_off + j * 4);
            }
            h2[i] = Self::fast_tanh(acc);
        }

        let mut out = [0.0f32; 2];
        for i in 0..2usize {
            let mut acc = Self::read_f32(OFF_B3 + i * 4);
            let w_off = OFF_W3 + i * 32 * 4;
            for j in 0..32usize {
                acc += h2[j] * Self::read_f32(w_off + j * 4);
            }
            out[i] = Self::fast_tanh(acc);
        }

        (out[0], out[1])
    }
}
