//! DEMS3003 360° 连续旋转舵机控制模块
//!
//! - 左轮: PA0 (TIM2_CH1)
//! - 右轮: PA1 (TIM2_CH2)
//! - 50Hz PWM (周期 20ms)，1.5ms 为停止，1.0ms 与 2.0ms 分别为全速正/反转。

use core::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, Ordering};
use embassy_stm32::gpio::Output;
use embassy_stm32::peripherals::TIM2;
use embassy_stm32::timer::simple_pwm::SimplePwm;
use embassy_stm32::timer::Channel;
use embassy_time::{Duration, Instant, Timer};
use embedded_hal_02::Pwm;

static SOFT_LEFT_US: AtomicU16 = AtomicU16::new(1500);
static SOFT_RIGHT_US: AtomicU16 = AtomicU16::new(1500);
static SOFT_ACTIVE: AtomicBool = AtomicBool::new(false);
pub static SOFT_PWM_TICKS: AtomicU32 = AtomicU32::new(0);

/// 舵机校准参数（可根据实车直行情况微调）
#[derive(Clone, Copy)]
pub struct ServoTrim {
    /// 左轮中位微调（微秒，默认 0）
    pub left_center_offset_us: i16,
    /// 右轮中位微调（微秒，默认 0）
    pub right_center_offset_us: i16,
    /// 左轮是否取反（默认 false）
    pub invert_left: bool,
    /// 右轮安装方向通常与左轮镜像相反，默认取反
    pub invert_right: bool,
    /// 50Hz 单步最大速度变化量（防止扁长车急加速抬头错失贴地铲底）
    pub max_delta_per_step: f32,
}

impl Default for ServoTrim {
    fn default() -> Self {
        Self {
            left_center_offset_us: 0,
            right_center_offset_us: 0,
            invert_left: false,
            invert_right: true,
            max_delta_per_step: 0.18,
        }
    }
}

pub struct DualServo<'d> {
    pwm: SimplePwm<'d, TIM2>,
    max_duty: u32,
    trim: ServoTrim,
    cur_left: f32,
    cur_right: f32,
}

impl<'d> DualServo<'d> {
    pub fn new(mut pwm: SimplePwm<'d, TIM2>, trim: ServoTrim) -> Self {
        let max_duty = pwm.get_max_duty();
        pwm.enable(Channel::Ch1);
        pwm.enable(Channel::Ch2);
        let mut s = Self {
            pwm,
            max_duty,
            trim,
            cur_left: 0.0,
            cur_right: 0.0,
        };
        s.stop();
        s
    }

    /// 立即停车（1.5ms 中位脉冲）
    pub fn stop(&mut self) {
        self.set_speed_immediate(0.0, 0.0);
    }

    /// 直接设置左右轮原始脉宽（微秒），用于中位校准
    pub fn set_raw_us(&mut self, left_us: f32, right_us: f32) {
        self.pwm.set_duty(Channel::Ch1, self.us_to_duty(left_us));
        self.pwm.set_duty(Channel::Ch2, self.us_to_duty(right_us));
    }

    /// 带加速度斜坡限制的速度输出（常规控制用）
    pub fn set_speed(&mut self, left: f32, right: f32) {
        let d = self.trim.max_delta_per_step;
        let nl = self.cur_left + (left.clamp(-1.0, 1.0) - self.cur_left).clamp(-d, d);
        let nr = self.cur_right + (right.clamp(-1.0, 1.0) - self.cur_right).clamp(-d, d);
        self.set_speed_immediate(nl, nr);
    }

    /// 绕过斜坡限制的立即输出（用于压线收割后的 60ms 急刹反脉冲）
    pub fn set_speed_immediate(&mut self, left: f32, right: f32) {
        self.cur_left = left.clamp(-1.0, 1.0);
        self.cur_right = right.clamp(-1.0, 1.0);

        let l = if self.trim.invert_left { -self.cur_left } else { self.cur_left };
        let r = if self.trim.invert_right { -self.cur_right } else { self.cur_right };

        let left_us = 1500.0 + l * 500.0 + self.trim.left_center_offset_us as f32;
        let right_us = 1500.0 + r * 500.0 + self.trim.right_center_offset_us as f32;

        self.pwm.set_duty(Channel::Ch1, self.us_to_duty(left_us));
        self.pwm.set_duty(Channel::Ch2, self.us_to_duty(right_us));
    }

    fn us_to_duty(&self, us: f32) -> u32 {
        // 50Hz 周期 = 20_000 us
        let clamped = us.clamp(950.0, 2050.0);
        ((clamped / 20_000.0) * self.max_duty as f32) as u32
    }
}

/// 精准软件 50Hz PWM 舵机驱动（用于 PD8/PD9 等无硬件定时器通道的引脚）
pub struct SoftDualServo {
    trim: ServoTrim,
    cur_left: f32,
    cur_right: f32,
}

impl SoftDualServo {
    pub fn new(trim: ServoTrim) -> Self {
        SOFT_LEFT_US.store(1500, Ordering::Relaxed);
        SOFT_RIGHT_US.store(1500, Ordering::Relaxed);
        Self {
            trim,
            cur_left: 0.0,
            cur_right: 0.0,
        }
    }

    pub fn stop(&mut self) {
        self.cur_left = 0.0;
        self.cur_right = 0.0;
        SOFT_ACTIVE.store(false, Ordering::Relaxed);
    }

    pub fn set_raw_us(&self, left_us: u16, right_us: u16) {
        SOFT_LEFT_US.store(left_us.clamp(500, 2500), Ordering::Relaxed);
        SOFT_RIGHT_US.store(right_us.clamp(500, 2500), Ordering::Relaxed);
        SOFT_ACTIVE.store(true, Ordering::Relaxed);
    }

    pub fn set_speed(&mut self, left: f32, right: f32) {
        let d = self.trim.max_delta_per_step;
        let nl = self.cur_left + (left.clamp(-1.0, 1.0) - self.cur_left).clamp(-d, d);
        let nr = self.cur_right + (right.clamp(-1.0, 1.0) - self.cur_right).clamp(-d, d);
        self.set_speed_immediate(nl, nr);
    }

    pub fn set_speed_immediate(&mut self, left: f32, right: f32) {
        self.cur_left = left.clamp(-1.0, 1.0);
        self.cur_right = right.clamp(-1.0, 1.0);
        if self.cur_left.abs() < 0.01 && self.cur_right.abs() < 0.01 {
            SOFT_ACTIVE.store(false, Ordering::Relaxed);
            return;
        }
        let l = if self.trim.invert_left { -self.cur_left } else { self.cur_left };
        let r = if self.trim.invert_right { -self.cur_right } else { self.cur_right };
        let left_us = (1500.0 + l * 1000.0 + self.trim.left_center_offset_us as f32) as u16;
        let right_us = (1500.0 + r * 1000.0 + self.trim.right_center_offset_us as f32) as u16;
        self.set_raw_us(left_us, right_us);
    }
}

/// 50Hz 精准软件 PWM 输出循环（1us 级精度；stop 时强制拉低 0V 零蠕动）
pub async fn run_soft_pwm_loop(mut left: Output<'static>, mut right: Output<'static>) {
    loop {
        let tick_start = Instant::now();
        SOFT_PWM_TICKS.fetch_add(1, Ordering::Relaxed);

        if !SOFT_ACTIVE.load(Ordering::Relaxed) {
            left.set_low();
            right.set_low();
        } else {
            let l_us = SOFT_LEFT_US.load(Ordering::Relaxed) as u64;
            let r_us = SOFT_RIGHT_US.load(Ordering::Relaxed) as u64;

            left.set_high();
            right.set_high();
            let mut l_done = false;
            let mut r_done = false;
            while !l_done || !r_done {
                let el = tick_start.elapsed().as_micros();
                if !l_done && el >= l_us {
                    left.set_low();
                    l_done = true;
                }
                if !r_done && el >= r_us {
                    right.set_low();
                    r_done = true;
                }
            }
        }

        let elapsed = tick_start.elapsed();
        if elapsed < Duration::from_millis(20) {
            Timer::after(Duration::from_millis(20) - elapsed).await;
        }
    }
}
