#![no_std]
#![no_main]

#[cfg(not(feature = "sonar_only"))]
mod bnn;
#[cfg(not(feature = "sonar_only"))]
mod camera;
#[cfg(feature = "rl_policy")]
mod rl_policy;
mod servo;
#[cfg(not(feature = "sonar_only"))]
mod snn;
#[cfg(feature = "sonar_rl")]
mod sonar_rl_policy;
#[cfg(feature = "sonar_only")]
mod sonar_strategy;
#[cfg(not(feature = "sonar_only"))]
mod strategy;
mod ultrasonic;

use defmt_rtt as _;
use embassy_executor::Spawner;
#[cfg(not(feature = "sonar_only"))]
use embassy_stm32::dcmi::{self, Dcmi};
use embassy_stm32::exti::ExtiInput;
use embassy_stm32::gpio::{Input, Level, Output, Pull, Speed};
#[cfg(any(feature = "selftest", feature = "bench"))]
use embassy_stm32::gpio::Flex;
#[cfg(not(feature = "sonar_only"))]
use embassy_stm32::i2c::{self, I2c};
use embassy_stm32::rcc::{
    AHBPrescaler, APBPrescaler, Hse, HseMode, Pll, PllDiv, PllMul, PllPreDiv, PllSource, Sysclk,
};
use embassy_stm32::time::Hertz;
use embassy_stm32::timer::simple_pwm::{PwmPin, SimplePwm};
use embassy_stm32::{bind_interrupts, peripherals};
use embassy_sync::blocking_mutex::raw::CriticalSectionRawMutex;
use embassy_sync::signal::Signal;
use embassy_time::{Instant, Timer};
use panic_probe as _;

#[cfg(not(feature = "sonar_only"))]
use crate::bnn::BnnModel;
#[cfg(not(feature = "sonar_only"))]
use crate::camera::{compute_geo_edge, Camera, IMG_BYTES, RAW_WORDS};
#[cfg(not(feature = "sonar_only"))]
use crate::servo::{DualServo, ServoTrim};
#[cfg(feature = "sonar_only")]
use crate::servo::{run_soft_pwm_loop, ServoTrim, SoftDualServo};
#[cfg(not(feature = "sonar_only"))]
use crate::snn::LifSnn;
#[cfg(feature = "sonar_only")]
use crate::sonar_strategy::{SonarPacket, SonarState, SonarStrategy};
#[cfg(not(feature = "sonar_only"))]
use crate::strategy::{State, Strategy, UsPacket, VisionPacket};
use crate::ultrasonic::Ultrasonic;

bind_interrupts!(struct Irqs {
    #[cfg(not(feature = "sonar_only"))]
    I2C1_EV => i2c::EventInterruptHandler<peripherals::I2C1>;
    #[cfg(not(feature = "sonar_only"))]
    I2C1_ER => i2c::ErrorInterruptHandler<peripherals::I2C1>;
    #[cfg(not(feature = "sonar_only"))]
    DCMI => dcmi::InterruptHandler<peripherals::DCMI>;
    #[cfg(feature = "collect")]
    OTG_FS => embassy_stm32::usb::InterruptHandler<peripherals::USB_OTG_FS>;
});

#[cfg(not(feature = "sonar_only"))]
static VISION_SIG: Signal<CriticalSectionRawMutex, VisionPacket> = Signal::new();
#[cfg(not(feature = "sonar_only"))]
static US_SIG: Signal<CriticalSectionRawMutex, UsPacket> = Signal::new();
#[cfg(not(feature = "sonar_only"))]
static STATE_SIG: Signal<CriticalSectionRawMutex, State> = Signal::new();
#[cfg(not(feature = "sonar_only"))]
static YAW_SIG: Signal<CriticalSectionRawMutex, f32> = Signal::new();
#[cfg(feature = "sonar_only")]
static SONAR_SIG: Signal<CriticalSectionRawMutex, SonarPacket> = Signal::new();
#[cfg(feature = "sonar_only")]
static SONAR_STATE_SIG: Signal<CriticalSectionRawMutex, SonarState> = Signal::new();
#[cfg(feature = "collect")]
static FRAME_SIG: Signal<CriticalSectionRawMutex, [u8; IMG_BYTES]> = Signal::new();

#[cfg(not(feature = "sonar_only"))]
static mut RAW_BUF: [u32; RAW_WORDS] = [0; RAW_WORDS];

#[allow(unreachable_code, unused)]
#[embassy_executor::main]
async fn main(spawner: Spawner) {
    let mut config = embassy_stm32::Config::default();
    config.rcc.hse = Some(Hse {
        freq: Hertz(25_000_000),
        mode: HseMode::Oscillator,
    });
    config.rcc.pll1 = Some(Pll {
        source: PllSource::HSE,
        prediv: PllPreDiv::DIV5,
        mul: PllMul::MUL160,
        divp: Some(PllDiv::DIV2), // 400MHz SYSCLK
        divq: Some(PllDiv::DIV8),
        divr: Some(PllDiv::DIV2),
    });
    config.rcc.sys = Sysclk::PLL1_P;
    config.rcc.ahb_pre = AHBPrescaler::DIV2;
    config.rcc.apb1_pre = APBPrescaler::DIV2;
    config.rcc.apb2_pre = APBPrescaler::DIV2;
    config.rcc.apb3_pre = APBPrescaler::DIV2;
    config.rcc.apb4_pre = APBPrescaler::DIV2;
    #[cfg(feature = "collect")]
    {
        config.rcc.hsi48 = Some(Default::default());
        config.rcc.mux.usbsel = embassy_stm32::rcc::mux::Usbsel::HSI48;
    }

    let p = embassy_stm32::init(config);
    // 调试时保持 SWD 时钟并冻结 IWDG1
    embassy_stm32::pac::DBGMCU.cr().modify(|w| {
        w.set_dbgsleep_d1(true);
        w.set_dbgstby_d1(true);
        w.set_dbgstop_d1(true);
        w.set_d1dbgcken(true);
        w.set_d3dbgcken(true);
    });
    embassy_stm32::pac::DBGMCU.apb4fzr1().modify(|w| {
        w.set_iwdg1(true);
    });
    defmt::info!("STM32H750VBT6 相扑小车启动 (BNN-CNN + LIF-SNN + Lite-MPC, 400MHz)");

    #[cfg(feature = "bench")]
    {
        defmt::info!("=== 新板子 H750VBT6 真实外设 Bench 启动 (400MHz) ===");

        // 1. RGB 三色灯体检 (PC0=R, PC1=G, PC2=B)
        {
            let mut r = Output::new(p.PC0, Level::High, Speed::Low);
            let mut g = Output::new(p.PC1, Level::High, Speed::Low);
            let mut b = Output::new(p.PC2, Level::High, Speed::Low);
            defmt::info!("[RGB] 依次测试 PC0(R) / PC1(G) / PC2(B)...");
            r.set_low(); Timer::after_millis(180).await; r.set_high();
            g.set_low(); Timer::after_millis(180).await; g.set_high();
            b.set_low(); Timer::after_millis(180).await; b.set_high();
        }

        // 2. 超声波验证：TRIG=PA6，ECHO=PA7（模块 VCC 独立 5V 供电、GND 共地）
        //    HC-SR04 需 ≥10us 高电平触发；5V 模块对 3.3V 触发电平可能不敏感，这里扫不同脉宽。
        {
            let mut t6 = Flex::new(p.PA6);
            let mut e7 = Flex::new(p.PA7);
            us_pull("PA6(TRIG)", &mut t6).await;
            us_drive("PA6(TRIG)", &mut t6).await;
            us_pull("PA7(ECHO)", &mut e7).await;
            us_drive("PA7(ECHO)", &mut e7).await;

            // 5V 模块对 3.3V 触发电平可能不敏感，扫多档脉宽；60Hz 节奏贴近 sonar 构建实际调用
            for &w in &[10u32, 20, 100, 1_000] {
                us_probe(&mut t6, "PA6", &mut e7, "PA7", 5, w).await;
            }
            us_probe(&mut t6, "PA6@60Hz", &mut e7, "PA7", 33, 20).await;
        }
        loop {
            Timer::after_secs(1).await;
        }
    }

    #[cfg(all(feature = "sonar_only", not(feature = "bench"), not(feature = "selftest")))]
    {
        // 新板子正式接线：左轮 PA0 / 右轮 PA1，超声 ECHO=PA7 / TRIG=PA6，RGB=PC0/PC1/PC2，USER=PC13(自动边沿)
        let pa0 = Output::new(p.PA0, Level::Low, Speed::High);
        let pa1 = Output::new(p.PA1, Level::Low, Speed::High);
        spawner.spawn(soft_pwm_task(pa0, pa1)).unwrap();
        let mut servos = SoftDualServo::new(ServoTrim::default());
        servos.stop();

        let echo = ExtiInput::new(p.PA7, p.EXTI7, Pull::None);
        let trig = Output::new(p.PA6, Level::Low, Speed::Low);
        let ultrasonic = Ultrasonic::new(trig, echo);
        spawner.spawn(sonar_only_ultrasonic_task(ultrasonic)).unwrap();

        let r = Output::new(p.PC0, Level::High, Speed::Low);
        let g = Output::new(p.PC1, Level::High, Speed::Low);
        let b = Output::new(p.PC2, Level::High, Speed::Low);
        spawner.spawn(sonar_only_rgb_task(r, g, b)).unwrap();

        let user_pc13 = Input::new(p.PC13, Pull::Up);
        Timer::after_millis(5).await;
        let user_init = user_pc13.is_high();

        let mut wdg = {
            let mut w = embassy_stm32::wdg::IndependentWatchdog::new(p.IWDG1, 1_500_000);
            w.unleash();
            w
        };

        let mut strat = SonarStrategy::new();
        let mut latest_pkt = SonarPacket::default();
        let mut cur_cmd = (0.0f32, 0.0f32);

        defmt::info!("=== 新板子纯超声模式已启动 (PA0/PA1, PA6/PA7)，按 USER(PC13) 键开始 ===");
        loop {
            let tick_start = Instant::now();
            if user_pc13.is_low() && strat.state == SonarState::Idle {
                strat.start_match();
            }
            if let Some(pkt) = SONAR_SIG.try_take() {
                latest_pkt = pkt;
            }
            let cmd = strat.step(latest_pkt, cur_cmd);
            cur_cmd = (cmd.left, cmd.right);
            if cmd.immediate {
                servos.set_speed_immediate(cmd.left, cmd.right);
            } else {
                servos.set_speed(cmd.left, cmd.right);
            }
            SONAR_STATE_SIG.signal(strat.state);
            wdg.pet();

            let elapsed = tick_start.elapsed();
            if elapsed < embassy_time::Duration::from_millis(20) {
                Timer::after(embassy_time::Duration::from_millis(20) - elapsed).await;
            }
        }
    }

    #[cfg(not(feature = "sonar_only"))]
    {
    #[allow(unused_mut)]
    let mut led = Output::new(p.PC13, Level::High, Speed::Low);
    let key1 = Input::new(p.PC1, Pull::Up);

    let ch1 = PwmPin::new_ch1(p.PA0, embassy_stm32::gpio::OutputType::PushPull);
    let ch2 = PwmPin::new_ch2(p.PA1, embassy_stm32::gpio::OutputType::PushPull);
    let pwm = SimplePwm::new(p.TIM2, Some(ch1), Some(ch2), None, None, Hertz(50), Default::default());
    let mut servos = DualServo::new(pwm, ServoTrim::default());
    servos.stop();

    let echo = ExtiInput::new(p.PA2, p.EXTI2, Pull::None);
    let trig = Output::new(p.PA3, Level::Low, Speed::Low);
    let ultrasonic = Ultrasonic::new(trig, echo);

    #[cfg(feature = "selftest")]
    {
        // 硬件自检：右轮 PD9，左轮 PD8（PD8/PD9 无定时器通道 -> 软件 50Hz PWM）
        // 超声波：VCC 独立 5V 供电、GND 共地，TRIG=PA6，ECHO=PA7
        defmt::info!("=== 自检 selftest：左轮 PD8 / 右轮 PD9（软件 50Hz PWM，1500us 停）===");
        defmt::info!("=== 自检 selftest：超声波 TRIG=PA6 ECHO=PA7 ===");
        defmt::info!("=== 请架空小车！先测超声波 10s，再测左右轮正反转 ===");

        // PA4 实测被外部拉低（本板 PA4 是摄像头 HSYNC），不再驱动为高，避免引脚冲突
        let us_vcc = Output::new(p.PA4, Level::Low, Speed::Low);
        Timer::after_millis(200).await;

        let mut left = Flex::new(p.PD8);
        let mut right = Flex::new(p.PD9);
        left.set_as_output(Speed::Low);
        right.set_as_output(Speed::Low);

        // 先判断 D8/D9 是否被外部硬拉低：内部上拉若能读 1，说明只是负载/未上电钳位
        let mut pins_ok = true;
        for _ in 0..8 {
            left.set_as_input(Pull::Up);
            right.set_as_input(Pull::Up);
            Timer::after_millis(2).await;
            let up8 = left.is_high();
            let up9 = right.is_high();
            pins_ok &= up8 && up9;
            left.set_as_output(Speed::Low);
            right.set_as_output(Speed::Low);
            left.set_high();
            right.set_high();
            Timer::after_millis(2).await;
            defmt::info!(
                "[PROBE] PD8 上拉={} 驱动高={} | PD9 上拉={} 驱动高={}",
                up8,
                left.is_high(),
                up9,
                right.is_high()
            );
            left.set_low();
            right.set_low();
            Timer::after_millis(500).await;
        }
        let mut trig = Output::new(p.PA6, Level::Low, Speed::Low);
        let echo = Input::new(p.PA7, Pull::Up);
        Timer::after_millis(2).await;
        defmt::info!("[US] ECHO(PA7) 上拉后电平: {} (true=悬空/未被模块拉低)", echo.is_high());

        // 输出回读：PA4 实际电平；PD8/PD9 回读用于验证 IDR 读数可信
        left.set_high();
        right.set_high();
        Timer::after_millis(1).await;
        let gpiod = unsafe { core::ptr::read_volatile(0x5802_0C10 as *const u32) };
        let gpioa = unsafe { core::ptr::read_volatile(0x5802_0010 as *const u32) };
        let pd_moder = unsafe { core::ptr::read_volatile(0x5802_0C00 as *const u32) };
        let pd_odr = unsafe { core::ptr::read_volatile(0x5802_0C14 as *const u32) };
        defmt::info!(
            "[PIN] PA4 ODR={} IDR={} | PD8={} PD9={} GPIOD={:08x} MODER={:08x} ODR={:08x}",
            us_vcc.is_set_high(),
            (gpioa >> 4) & 1,
            (gpiod >> 8) & 1,
            (gpiod >> 9) & 1,
            gpiod,
            pd_moder,
            pd_odr
        );
        left.set_low();
        right.set_low();

        // 同端口参考：PD4 在 LQFP100 上是有引脚的，用于判断 GPIOD 回读是否正常
        let mut pd4 = Output::new(p.PD4, Level::Low, Speed::Low);
        pd4.set_high();
        Timer::after_millis(1).await;
        let gd4 = unsafe { core::ptr::read_volatile(0x5802_0C10 as *const u32) };
        defmt::info!("[PIN] PD4 输出高 IDR={} (GPIOD 参考)", (gd4 >> 4) & 1);
        pd4.set_low();

        // 参考引脚 PC13：验证 IDR 回读方法本身是否可靠
        led.set_low();
        Timer::after_millis(1).await;
        let pc_low = unsafe { core::ptr::read_volatile(0x5802_0810 as *const u32) };
        led.set_high();
        Timer::after_millis(1).await;
        let pc_high = unsafe { core::ptr::read_volatile(0x5802_0810 as *const u32) };
        defmt::info!(
            "[PIN] PC13 低电平 IDR={} 高电平 IDR={}",
            (pc_low >> 13) & 1,
            (pc_high >> 13) & 1
        );

        // 直接轮询 ECHO，绕开 EXTI，先判断模块是否真的有回波
        for round in 0..20 {
            trig.set_high();
            Timer::after_micros(1000).await;
            if round == 0 {
                // 直接读 GPIOA IDR：确认 PA6 在输出高时引脚确实为高（未被拉死）
                let idr = unsafe { core::ptr::read_volatile(0x5802_0010 as *const u32) };
                defmt::info!(
                    "[US] GPIOA IDR={:08x} PA6={} PA4={}",
                    idr,
                    (idr >> 6) & 1,
                    (idr >> 4) & 1
                );
            }
            trig.set_low();

            let wait = Instant::now();
            let mut rose = false;
            while wait.elapsed().as_micros() < 5_000 {
                if echo.is_high() {
                    rose = true;
                    break;
                }
            }
            let mut width_us = 0u32;
            let mut fell = false;
            if rose {
                let t_rise = Instant::now();
                while t_rise.elapsed().as_micros() < 30_000 {
                    if !echo.is_high() {
                        fell = true;
                        break;
                    }
                }
                width_us = t_rise.elapsed().as_micros() as u32;
            }
            defmt::info!(
                "[US] #{} 上升沿={} 下降沿={} 脉宽={}us 距离={}cm",
                round,
                rose,
                fell,
                width_us,
                width_us / 58
            );
            Timer::after_millis(200).await;
        }

        if !pins_ok {
            defmt::info!("[SAFE] D8/D9 上拉仍为低：疑似舵机未上电或信号短地，跳过电机测试");
        }
        if pins_ok {
            for _cycle in 0..3 {
            defmt::info!("[MOTOR] 双轮中位 1500/1500 (停止)");
            for _ in 0..25 {
                servo_tick(&mut left, &mut right, 1500, 1500).await;
            }
            defmt::info!("[MOTOR] 左轮 +0.3 -> 1650us");
            for _ in 0..40 {
                servo_tick(&mut left, &mut right, 1650, 1500).await;
            }
            defmt::info!("[MOTOR] 双轮中位 (停止)");
            for _ in 0..25 {
                servo_tick(&mut left, &mut right, 1500, 1500).await;
            }
            defmt::info!("[MOTOR] 左轮 -0.3 -> 1350us");
            for _ in 0..40 {
                servo_tick(&mut left, &mut right, 1350, 1500).await;
            }
            defmt::info!("[MOTOR] 双轮中位 (停止)");
            for _ in 0..25 {
                servo_tick(&mut left, &mut right, 1500, 1500).await;
            }
            defmt::info!("[MOTOR] 右轮 +0.3 -> 1650us");
            for _ in 0..40 {
                servo_tick(&mut left, &mut right, 1500, 1650).await;
            }
            defmt::info!("[MOTOR] 双轮中位 (停止)");
            for _ in 0..25 {
                servo_tick(&mut left, &mut right, 1500, 1500).await;
            }
            defmt::info!("[MOTOR] 右轮 -0.3 -> 1350us");
            for _ in 0..40 {
                servo_tick(&mut left, &mut right, 1500, 1350).await;
            }
            defmt::info!("[MOTOR] 双轮中位 (停止)");
            for _ in 0..25 {
                servo_tick(&mut left, &mut right, 1500, 1500).await;
            }
            defmt::info!("[MOTOR] 双轮 +0.3 -> 1650/1650us");
            for _ in 0..40 {
                servo_tick(&mut left, &mut right, 1650, 1650).await;
            }
        }

            defmt::info!("=== 自检结束：双轮保持中位，可安全断电 ===");
            loop {
                servo_tick(&mut left, &mut right, 1500, 1500).await;
            }
        } else {
            left.set_low();
            right.set_low();
            loop {
                Timer::after_secs(1).await;
            }
        }
    }

    #[cfg(feature = "calib")]
    {
        defmt::info!("=== 进入舵机校准模式 (calib)，请确保小车已架空、轮子悬空！ ===");
        loop {
            defmt::info!("[校准] 1. 左右轮都停 (1500us)");
            servos.set_raw_us(1500.0, 1500.0);
            Timer::after_secs(2).await;
            defmt::info!("[校准] 2. 仅左轮正转 0.3");
            servos.set_speed_immediate(0.3, 0.0);
            Timer::after_secs(2).await;
            servos.stop();
            Timer::after_secs(1).await;
            defmt::info!("[校准] 3. 仅左轮反转 -0.3");
            servos.set_speed_immediate(-0.3, 0.0);
            Timer::after_secs(2).await;
            servos.stop();
            Timer::after_secs(1).await;
            defmt::info!("[校准] 4. 仅右轮正转 0.3");
            servos.set_speed_immediate(0.0, 0.3);
            Timer::after_secs(2).await;
            servos.stop();
            Timer::after_secs(1).await;
            defmt::info!("[校准] 5. 仅右轮反转 -0.3");
            servos.set_speed_immediate(0.0, -0.3);
            Timer::after_secs(2).await;
            servos.stop();
            Timer::after_secs(1).await;
            defmt::info!("[校准] 6. 两轮同时前进 0.3");
            servos.set_speed_immediate(0.3, 0.3);
            Timer::after_secs(2).await;
            servos.stop();
            Timer::after_secs(2).await;
        }
    }

    #[cfg(feature = "sonar_only")]
    {
        spawner.spawn(sonar_only_ultrasonic_task(ultrasonic)).unwrap();
        spawner.spawn(sonar_only_led_task(led)).unwrap();

        let mut wdg = {
            let mut w = embassy_stm32::wdg::IndependentWatchdog::new(p.IWDG1, 1_500_000);
            w.unleash();
            w
        };

        let mut strat = SonarStrategy::new();
        let mut latest_pkt = SonarPacket::default();
        let mut cur_cmd = (0.0f32, 0.0f32);

        defmt::info!("=== 纯超声波雷达博弈模式 (sonar_only) 已启动，按 KEY1 (PC1) 开始 ===");
        loop {
            let tick_start = Instant::now();
            if key1.is_low() && strat.state == SonarState::Idle {
                strat.start_match();
            }
            if let Some(pkt) = SONAR_SIG.try_take() {
                latest_pkt = pkt;
            }
            let cmd = strat.step(latest_pkt, cur_cmd);
            cur_cmd = (cmd.left, cmd.right);
            if cmd.immediate {
                servos.set_speed_immediate(cmd.left, cmd.right);
            } else {
                servos.set_speed(cmd.left, cmd.right);
            }
            SONAR_STATE_SIG.signal(strat.state);
            wdg.pet();

            let elapsed = tick_start.elapsed();
            if elapsed < embassy_time::Duration::from_millis(20) {
                Timer::after(embassy_time::Duration::from_millis(20) - elapsed).await;
            }
        }
    }

    #[cfg(not(feature = "sonar_only"))]
    {
    let i2c = I2c::new(p.I2C1, p.PB8, p.PB9, Irqs, p.DMA1_CH0, p.DMA1_CH1, Hertz(100_000), Default::default());
    let pwdn = Output::new(p.PD14, Level::Low, Speed::Low);
    let dcmi = Dcmi::new_8bit(
        p.DCMI, p.DMA1_CH2, Irqs,
        p.PC6, p.PC7, p.PE0, p.PE1, p.PE4, p.PD3, p.PE5, p.PE6,
        p.PB7, p.PA4, p.PA6, Default::default(),
    );
    let mut cam = Camera::new(i2c, pwdn, dcmi);
    if let Err(e) = cam.init().await {
        defmt::warn!("OV2640 初始化失败: {:?}", e);
    }

    spawner.spawn(camera_task(cam)).unwrap();
    spawner.spawn(ultrasonic_task(ultrasonic)).unwrap();
    spawner.spawn(led_task(led)).unwrap();

    #[cfg(not(any(feature = "calib", feature = "rtt_dump")))]
    let mut wdg = {
        let mut w = embassy_stm32::wdg::IndependentWatchdog::new(p.IWDG1, 1_500_000);
        w.unleash();
        w
    };

    let mut strat = Strategy::new();
    let mut latest_vis = VisionPacket::default();
    let mut latest_us = UsPacket::default();
    let mut cur_cmd = (0.0f32, 0.0f32);

    defmt::info!("进入待机状态 (Idle)，按 KEY1 (PC1) 开始 5 秒倒计时...");

    loop {
        let tick_start = Instant::now();

        #[cfg(not(feature = "rtt_dump"))]
        if key1.is_low() && strat.state == State::Idle {
            strat.start_match();
        }

        if let Some(v) = VISION_SIG.try_take() {
            latest_vis = v;
        }
        if let Some(u) = US_SIG.try_take() {
            latest_us = u;
        }

        let cmd = strat.step(latest_vis, latest_us, cur_cmd);
        cur_cmd = (cmd.left, cmd.right);
        if cmd.immediate {
            servos.set_speed_immediate(cmd.left, cmd.right);
        } else {
            servos.set_speed(cmd.left, cmd.right);
        }

        YAW_SIG.signal((cmd.left - cmd.right) * 0.5);
        STATE_SIG.signal(strat.state);

        #[cfg(not(any(feature = "calib", feature = "rtt_dump")))]
        wdg.pet();

        // 严格 50Hz (20ms) 控制环
        let elapsed = tick_start.elapsed();
        if elapsed < embassy_time::Duration::from_millis(20) {
            Timer::after(embassy_time::Duration::from_millis(20) - elapsed).await;
        }
    }
    }
    }
}

/// 引脚负载判别：内部上拉/下拉各读一次，不驱动引脚。
/// 上拉=1 下拉=0 → 悬空/高阻；两者都 0 → 被外部拉低（负载、模块空闲输出或按下的按键）。
#[cfg(feature = "bench")]
async fn us_pull(tag: &str, p: &mut Flex<'_>) {
    p.set_as_input(Pull::Up);
    Timer::after_millis(1).await;
    let up = p.is_high();
    p.set_as_input(Pull::Down);
    Timer::after_millis(1).await;
    let dn = p.is_high();
    p.set_as_input(Pull::None);
    defmt::info!(
        "[US-PIN] {} 上拉={} 下拉={} -> {}",
        tag,
        up,
        dn,
        if up && !dn {
            "悬空/高阻"
        } else if !up && !dn {
            "被外部拉低"
        } else if up && dn {
            "被外部拉高"
        } else {
            "异常"
        }
    );
}

/// 推挽驱动一回合并回读 IDR：能拉高说明只是电阻负载（板载分压/下拉），
/// 驱动高仍读 0 说明有外部主动驱动器或硬短路到 GND。
#[cfg(feature = "bench")]
async fn us_drive(tag: &str, p: &mut Flex<'_>) {
    p.set_as_output(Speed::Low);
    p.set_high();
    Timer::after_millis(1).await;
    let hi = p.is_high();
    p.set_low();
    Timer::after_millis(1).await;
    let lo = p.is_high();
    p.set_as_input(Pull::None);
    defmt::info!(
        "[US-DRIVE] {} 驱动高回读={} 驱动低回读={} -> {}",
        tag,
        hi,
        lo,
        if hi && !lo {
            "电阻负载/空闲线，可安全驱动"
        } else {
            "外部主动驱动或硬短路，跳过"
        }
    );
}

/// 超声波接线试探：按给定脉宽触发 rounds 次并统计 ECHO 回波宽度。
#[cfg(feature = "bench")]
async fn us_probe(
    trig: &mut Flex<'_>,
    trig_tag: &str,
    echo: &mut Flex<'_>,
    echo_tag: &str,
    rounds: u32,
    pulse_us: u32,
) {
    trig.set_as_output(Speed::High);
    trig.set_low();

    let mut hits = 0u32;
    let mut sum_us = 0u32;
    for _ in 0..rounds {
        trig.set_low();
        Timer::after_micros(2).await;
        trig.set_high();
        Timer::after_micros(pulse_us as u64).await;
        trig.set_low();

        let wait = Instant::now();
        let mut rose = false;
        while wait.elapsed().as_micros() < 5_000 {
            if echo.is_high() {
                rose = true;
                break;
            }
        }
        if rose {
            let t_rise = Instant::now();
            let mut fell = false;
            while t_rise.elapsed().as_micros() < 30_000 {
                if !echo.is_high() {
                    fell = true;
                    break;
                }
            }
            let us = t_rise.elapsed().as_micros() as u32;
            if fell {
                hits += 1;
                sum_us += us;
                defmt::info!("[US] TRIG={} ECHO={} 脉宽={}us ~{}cm", trig_tag, echo_tag, us, us / 58);
            }
        }
        Timer::after_millis(60).await;
    }
    let avg = if hits > 0 { sum_us / hits } else { 0 };
    defmt::info!(
        "[US] TRIG={}({}us) ECHO={} 回波 {}/{} 平均={}us",
        trig_tag,
        pulse_us,
        echo_tag,
        hits,
        rounds,
        avg
    );
}

/// 自检用软件 50Hz PWM：两个舵机脉宽同一周期内输出，周期 20ms。
/// PD8/PD9 在 STM32H750VB 上没有定时器通道，只能用 GPIO 翻转模拟。
#[cfg(feature = "selftest")]
async fn servo_tick(
    left: &mut Flex<'static>,
    right: &mut Flex<'static>,
    left_us: u64,
    right_us: u64,
) {
    left.set_high();
    right.set_high();
    let (left_is_short, short_us, long_us) = if left_us <= right_us {
        (true, left_us, right_us)
    } else {
        (false, right_us, left_us)
    };
    Timer::after_micros(short_us).await;
    if left_is_short {
        left.set_low();
    } else {
        right.set_low();
    }
    Timer::after_micros(long_us - short_us).await;
    if left_is_short {
        right.set_low();
    } else {
        left.set_low();
    }
    Timer::after_micros(20_000 - long_us).await;
}

#[cfg(not(feature = "sonar_only"))]
#[embassy_executor::task]
async fn camera_task(mut cam: Camera<'static>) {
    let bnn = BnnModel::new();
    let mut snn = LifSnn::new();
    let mut frame = [0u8; IMG_BYTES];
    let raw_buf: &mut [u32; RAW_WORDS] = unsafe { &mut *core::ptr::addr_of_mut!(RAW_BUF) };
    let mut self_yaw = 0.0f32;
    let mut fps_cnt = 0u32;
    let mut fps_t0 = Instant::now();
    let mut cam_cnt = 0u32;

    loop {
        if let Some(y) = YAW_SIG.try_take() {
            self_yaw = y;
        }
        if let Err(e) = cam.capture_gray64x48(raw_buf, &mut frame).await {
            defmt::warn!("DCMI 采帧失败: {:?}", e);
            Timer::after_millis(10).await;
            continue;
        }

        let t_inf = Instant::now();
        let bnn_res = bnn.infer(&frame);
        let snn_res = snn.update(&frame, self_yaw);
        let (geo_risk, geo_dir) = compute_geo_edge(&frame);
        let inf_us = t_inf.elapsed().as_micros();

        VISION_SIG.signal(VisionPacket {
            bnn: bnn_res,
            snn: snn_res,
            geo_edge_risk: geo_risk,
            geo_edge_dir: geo_dir,
        });

        #[cfg(feature = "rtt_dump")]
        {
            cam_cnt = cam_cnt.wrapping_add(1);
            if cam_cnt >= 3 {
                defmt::info!("IMG_BEGIN");
                for y in 0..crate::camera::IMG_H {
                    let row = &frame[y * crate::camera::IMG_W..(y + 1) * crate::camera::IMG_W];
                    defmt::info!("IMG_ROW {}: {:02x}", y, row);
                    Timer::after_millis(5).await;
                }
                defmt::info!("IMG_END");
            }
        }

        fps_cnt += 1;
        let dt_ms = fps_t0.elapsed().as_millis();
        if dt_ms >= 1000 {
            let fps_x10 = (fps_cnt as u64 * 10_000) / dt_ms.max(1);
            defmt::info!(
                "视觉: {}.{} FPS | 推理={}us | BNN={:?} b={} p={} | SNN_spk={} flow={} | geo_edge={}",
                fps_x10 / 10, fps_x10 % 10, inf_us,
                bnn_res.pos, bnn_res.bearing, bnn_res.target_prob,
                snn_res.spike_count, snn_res.bottom_flow, geo_risk
            );
            fps_cnt = 0;
            fps_t0 = Instant::now();
        }
    }
}

#[cfg(not(feature = "sonar_only"))]
#[embassy_executor::task]
async fn ultrasonic_task(mut us: Ultrasonic<'static>) {
    let mut last_cm: Option<u16> = None;
    let mut last_t = Instant::now();
    let mut cnt: u8 = 0;
    loop {
        let raw = us.measure_adaptive(last_cm).await;
        let cur_cm = raw.ok().map(|_| us.filtered_cm());
        let dt_s = last_t.elapsed().as_micros().max(1) as f32 / 1_000_000.0;
        let rate = match (last_cm, cur_cm) {
            (Some(p), Some(c)) => (c as f32 - p as f32) / dt_s,
            _ => 0.0,
        };
        last_cm = cur_cm;
        last_t = Instant::now();

        US_SIG.signal(UsPacket {
            dist_cm: cur_cm,
            dist_rate_cm_s: rate,
        });

        cnt = cnt.wrapping_add(1);
        if cnt % 20 == 0 {
            if let Ok(u) = raw {
                defmt::info!("超声波: {} us (~{} cm)", u, u / 58);
            }
        }
        let gap_ms = if matches!(cur_cm, Some(d) if d < 35) { 12 } else { 35 };
        Timer::after_millis(gap_ms).await;
    }
}

#[cfg(not(feature = "sonar_only"))]
#[embassy_executor::task]
async fn led_task(mut led: Output<'static>) {
    let mut cur = State::Idle;
    loop {
        if let Some(s) = STATE_SIG.try_take() {
            cur = s;
        }
        let half_period_ms = match cur {
            State::Idle => 500,
            State::Countdown => 100,
            State::EdgeFinish | State::EdgeRetreat => 60,
            _ => 200,
        };
        led.toggle();
        Timer::after_millis(half_period_ms).await;
    }
}

#[cfg(feature = "sonar_only")]
#[embassy_executor::task]
async fn sonar_only_ultrasonic_task(mut us: Ultrasonic<'static>) {
    let mut last_cm: Option<u16> = None;
    let mut last_t = Instant::now();
    let mut miss: u8 = 0;
    let mut cnt: u8 = 0;
    loop {
        let raw = us.measure_adaptive(last_cm).await;
        let cur_cm = raw.ok().map(|_| us.filtered_cm());
        if cur_cm.is_some() {
            miss = 0;
        } else {
            miss = miss.saturating_add(1);
        }
        let dt_s = last_t.elapsed().as_micros().max(1) as f32 / 1_000_000.0;
        let rate = match (last_cm, cur_cm) {
            (Some(p), Some(c)) => (c as f32 - p as f32) / dt_s,
            _ => 0.0,
        };
        last_cm = cur_cm;
        last_t = Instant::now();

        SONAR_SIG.signal(SonarPacket {
            raw_cm: raw.ok().map(|u| (u / 58) as u16),
            filtered_cm: cur_cm,
            consecutive_miss: miss,
            dist_rate_cm_s: rate,
        });

        cnt = cnt.wrapping_add(1);
        if cnt % 25 == 0 {
            defmt::info!("超声[60Hz]: {:?} cm (miss={})", cur_cm, miss);
        }
        let gap_ms = if matches!(cur_cm, Some(d) if d < 35) { 10 } else { 25 };
        Timer::after_millis(gap_ms).await;
    }
}

#[cfg(feature = "sonar_only")]
#[embassy_executor::task]
async fn sonar_only_led_task(mut led: Output<'static>) {
    let mut cur = SonarState::Idle;
    loop {
        if let Some(s) = SONAR_STATE_SIG.try_take() {
            cur = s;
        }
        let half_period_ms = match cur {
            SonarState::Idle => 500,
            SonarState::Countdown => 100,
            SonarState::AntiFallBrake | SonarState::FenceTurn => 60,
            _ => 200,
        };
        led.toggle();
        Timer::after_millis(half_period_ms).await;
    }
}

#[cfg(feature = "sonar_only")]
#[embassy_executor::task]
async fn soft_pwm_task(left: Output<'static>, right: Output<'static>) {
    run_soft_pwm_loop(left, right).await;
}

#[cfg(feature = "sonar_only")]
#[embassy_executor::task]
async fn sonar_only_rgb_task(
    mut r: Output<'static>,
    mut g: Output<'static>,
    mut b: Output<'static>,
) {
    let mut cur = SonarState::Idle;
    let mut blink = false;
    loop {
        if let Some(s) = SONAR_STATE_SIG.try_take() {
            cur = s;
        }
        blink = !blink;
        // 共阳低有效：Idle=绿, Countdown=黄(红+绿), RadarScan/Charge=蓝, RamLock/AntiFall=红闪
        let (on_r, on_g, on_b) = match cur {
            SonarState::Idle => (false, blink, false),
            SonarState::Countdown => (blink, blink, false),
            SonarState::RamLock | SonarState::AntiFallBrake | SonarState::FenceTurn => (blink, false, false),
            _ => (false, false, blink),
        };
        if on_r { r.set_low(); } else { r.set_high(); }
        if on_g { g.set_low(); } else { g.set_high(); }
        if on_b { b.set_low(); } else { b.set_high(); }
        Timer::after_millis(150).await;
    }
}
