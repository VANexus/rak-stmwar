//! 前置超声波测距模块 (HC-SR04 兼容)
//!
//! - ECHO: PA7 (EXTI7)
//! - TRIG: PA6 (推挽输出)
//! - 每次触发 10us 高电平，等待 ECHO 上升沿到下降沿的时间差，超时 30ms。
//! - 附带 3 点中值滤波以抑制场地声波干扰。

use embassy_stm32::exti::ExtiInput;
use embassy_stm32::gpio::Output;
use embassy_time::{with_timeout, Duration, Instant, Timer};

#[derive(Clone, Copy, Debug, PartialEq, Eq, defmt::Format)]
pub enum UsErr {
    NoRise,
    NoFall,
}

pub struct Ultrasonic<'d> {
    trig: Output<'d>,
    echo: ExtiInput<'d>,
    history_cm: [u16; 3],
    idx: usize,
}

impl<'d> Ultrasonic<'d> {
    pub fn new(mut trig: Output<'d>, echo: ExtiInput<'d>) -> Self {
        trig.set_low();
        Self {
            trig,
            echo,
            history_cm: [400; 3],
            idx: 0,
        }
    }

    /// 读取当前 ECHO 引脚电平（true = 高电平）
    pub fn echo_level(&self) -> bool {
        self.echo.is_high()
    }

    /// 动态自适应超时测距：近战 (<35cm) 时下降沿超时缩短至 8ms（可达 50~60Hz），远距保持 25ms
    pub async fn measure_adaptive(&mut self, last_cm: Option<u16>) -> Result<u32, UsErr> {
        self.trig.set_low();
        Timer::after_micros(2).await;
        self.trig.set_high();
        Timer::after_micros(10).await;
        self.trig.set_low();

        if with_timeout(Duration::from_millis(4), self.echo.wait_for_rising_edge())
            .await
            .is_err()
        {
            return Err(UsErr::NoRise);
        }
        let start = Instant::now();

        let fall_timeout_ms = if matches!(last_cm, Some(d) if d < 35) {
            8
        } else {
            25
        };
        if with_timeout(Duration::from_millis(fall_timeout_ms), self.echo.wait_for_falling_edge())
            .await
            .is_err()
        {
            return Err(UsErr::NoFall);
        }
        let elapsed_us = start.elapsed().as_micros() as u32;
        let cm = (elapsed_us / 58) as u16;

        self.history_cm[self.idx] = cm;
        self.idx = (self.idx + 1) % 3;

        Ok(elapsed_us)
    }

    /// 获取 3 点中值滤波后的距离（厘米）
    pub fn filtered_cm(&self) -> u16 {
        median3(self.history_cm)
    }

    /// 测量一次原始回波脉宽（微秒），并更新 3 点中值滤波
    pub async fn measure_raw(&mut self) -> Result<u32, UsErr> {
        self.measure_adaptive(None).await
    }

    /// 测量一次距离并更新 3 点中值滤波，返回单位：厘米（无回波返回 `None`）
    pub async fn measure_cm(&mut self) -> Option<u16> {
        self.measure_raw().await.ok().map(|_| median3(self.history_cm))
    }
}

fn median3(mut a: [u16; 3]) -> u16 {
    if a[0] > a[1] {
        a.swap(0, 1);
    }
    if a[1] > a[2] {
        a.swap(1, 2);
    }
    if a[0] > a[1] {
        a.swap(0, 1);
    }
    a[1]
}
