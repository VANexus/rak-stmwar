//! OV2640 摄像头驱动与 DCMI DMA 采集模块
//!
//! 原理图引脚映射（ST-5 STM32H750VBT6）：
//! - SCCB: PB8 (I2C1_SCL), PB9 (I2C1_SDA)
//! - PWDN: PD14 (高电平掉电，低电平工作)
//! - DCMI: HSYNC=PA4, VSYNC=PB7, PIXCLK=PA6
//! - D0..D7: PC6, PC7, PE0, PE1, PE4, PD3, PE5, PE6
//!
//! 输出：160x120 (QQVGA) YUV422 经 DMA 采集后，提取 Y 分量下采样为 64x48 灰度图。

use embassy_stm32::dcmi::{self, Dcmi};
use embassy_stm32::gpio::Output;
use embassy_stm32::i2c::I2c;
use embassy_stm32::mode::Async;
use embassy_stm32::peripherals;
use embassy_time::{with_timeout, Duration, Timer};

pub const IMG_W: usize = 64;
pub const IMG_H: usize = 48;
pub const IMG_BYTES: usize = IMG_W * IMG_H;

pub const RAW_W: usize = 160;
pub const RAW_H: usize = 120;
/// QQVGA YUV422 每像素 2 字节，共 160*120*2 = 38400 字节 = 9600 个 u32
pub const RAW_WORDS: usize = (RAW_W * RAW_H * 2) / 4;

/// OV2640 SCCB 7 位写地址
const OV2640_ADDR: u8 = 0x30;

/// OV2640 QQVGA (160x120) YUV422 精简初始化序列
const OV2640_QQVGA_YUV422: &[(u8, u8)] = &[
    // DSP Bank (0x00)
    (0xFF, 0x00),
    (0x2C, 0xFF),
    (0x2E, 0xDF),
    (0xFF, 0x01),
    (0x3C, 0x32),
    (0x11, 0x01), // CLKRC: 2 分频提速，目标 15~25 FPS
    (0x09, 0x02),
    (0x04, 0x28), // REG04: 水平/垂直镜像按需调整
    (0x13, 0xE5), // COM8: AEC/AGC/AWB 使能
    (0x14, 0x48),
    (0x2C, 0x0C),
    (0x33, 0x78),
    (0x3A, 0x33),
    (0x3B, 0xFB),
    (0x3E, 0x00),
    (0x43, 0x11),
    (0x16, 0x10),
    (0x39, 0x02),
    (0x35, 0x88),
    (0x22, 0x0A),
    (0x37, 0x40),
    (0x23, 0x00),
    (0x34, 0xA0),
    (0x06, 0x02),
    (0x07, 0xC0),
    (0x0D, 0xB7),
    (0x0E, 0x01),
    (0x4C, 0x00),
    (0x4A, 0x81),
    (0x21, 0x99),
    (0x24, 0x40),
    (0x25, 0x38),
    (0x26, 0x82),
    (0x5C, 0x00),
    (0x63, 0x00),
    (0x46, 0x22),
    (0x0C, 0x3A),
    (0x5D, 0x55),
    (0x5E, 0x7D),
    (0x5F, 0x7D),
    (0x60, 0x55),
    (0x61, 0x70),
    (0x62, 0x80),
    (0x7C, 0x05),
    (0x20, 0x80),
    (0x28, 0x30),
    (0x6C, 0x00),
    (0x6D, 0x80),
    (0x6E, 0x00),
    (0x70, 0x02),
    (0x71, 0x94),
    (0x73, 0xC1),
    (0x12, 0x40), // SVGA 模式基础
    (0x17, 0x11),
    (0x18, 0x43),
    (0x19, 0x00),
    (0x1A, 0x4B),
    (0x32, 0x09),
    (0x37, 0xC0),
    (0x4F, 0xCA),
    (0x50, 0xA8),
    (0x5A, 0x23),
    (0x6D, 0x00),
    (0x3D, 0x38),
    // 切回 DSP Bank 设置 YUV422 与 160x120 缩放输出
    (0xFF, 0x00),
    (0xE5, 0x7F),
    (0xF9, 0xC0),
    (0x41, 0x24),
    (0xE0, 0x14),
    (0x76, 0xFF),
    (0x33, 0xA0),
    (0x42, 0x20),
    (0x43, 0x18),
    (0x4C, 0x00),
    (0x87, 0xD5),
    (0x88, 0x3F),
    (0xD7, 0x03),
    (0xD9, 0x10),
    (0xD3, 0x82),
    (0xC8, 0x08),
    (0xC9, 0x80),
    (0x7D, 0x00),
    (0x7C, 0x03),
    (0x7D, 0x48),
    (0x7D, 0x48),
    (0x7C, 0x08),
    (0x7D, 0x20),
    (0x7D, 0x10),
    (0x7D, 0x0E),
    // 输出尺寸: SVGA (800x600) -> 缩放到 160x120 (QQVGA)
    (0xE0, 0x04), // 复位 DVP
    (0xC0, 0x64), // HSIZE8 = 800/8
    (0xC1, 0x4B), // VSIZE8 = 600/8
    (0x8C, 0x00),
    (0x86, 0x3D),
    (0x50, 0x89),
    (0x51, 0xC8), // H_SIZE = 800/4 = 200
    (0x52, 0x96), // V_SIZE = 600/4 = 150
    (0x53, 0x00),
    (0x54, 0x00),
    (0x55, 0x00), // VHYX = 0
    (0x57, 0x00),
    (0x5A, 0x28), // OUTW = 160/4 = 40 (0x28)
    (0x5B, 0x1E), // OUTH = 120/4 = 30 (0x1E)
    (0x5C, 0x00),
    (0xD3, 0x04), // DVP PCLK 提速
    (0xDA, 0x00), // IMAGE_MODE: YUV422
    (0xE0, 0x00),
    (0x05, 0x00), // 启动输出
];

pub struct Camera<'d> {
    i2c: I2c<'d, Async>,
    pwdn: Output<'d>,
    dcmi: Dcmi<'d, peripherals::DCMI, peripherals::DMA1_CH2>,
}

impl<'d> Camera<'d> {
    pub fn new(
        i2c: I2c<'d, Async>,
        mut pwdn: Output<'d>,
        dcmi: Dcmi<'d, peripherals::DCMI, peripherals::DMA1_CH2>,
    ) -> Self {
        pwdn.set_low();
        Self { i2c, pwdn, dcmi }
    }

    /// 初始化 OV2640 为 QQVGA (160x120) YUV422 模式
    pub async fn init(&mut self) -> Result<(), embassy_stm32::i2c::Error> {
        self.pwdn.set_low();
        Timer::after_millis(20).await;

        // 切到 Sensor Bank (0xFF = 0x01) 并软复位 (0x12 = 0x80)
        self.write_reg(0xFF, 0x01).await?;
        self.write_reg(0x12, 0x80).await?;
        Timer::after_millis(50).await;

        let pid = self.read_reg(0x0A).await.unwrap_or(0);
        let ver = self.read_reg(0x0B).await.unwrap_or(0);
        defmt::info!("OV2640 PID=0x{:02x}, VER=0x{:02x} (正常为 0x26, 0x42)", pid, ver);

        for &(reg, val) in OV2640_QQVGA_YUV422 {
            self.write_reg(reg, val).await?;
        }
        Timer::after_millis(30).await;
        defmt::info!("OV2640 QQVGA YUV422 初始化完成");
        Ok(())
    }

    async fn write_reg(&mut self, reg: u8, val: u8) -> Result<(), embassy_stm32::i2c::Error> {
        self.i2c.write(OV2640_ADDR, &[reg, val]).await
    }

    async fn read_reg(&mut self, reg: u8) -> Result<u8, embassy_stm32::i2c::Error> {
        let mut buf = [0u8; 1];
        self.i2c.write_read(OV2640_ADDR, &[reg], &mut buf).await?;
        Ok(buf[0])
    }

    /// 通过 DCMI DMA 采集一帧 160x120 YUV422，下采样为 64x48 灰度图并计算平均绝对帧差
    pub async fn capture_gray64x48(
        &mut self,
        raw_buf: &mut [u32; RAW_WORDS],
        out: &mut [u8; IMG_BYTES],
    ) -> Result<u8, dcmi::Error> {
        with_timeout(Duration::from_millis(500), self.dcmi.capture(raw_buf))
            .await
            .map_err(|_| dcmi::Error::Overrun)??;

        // 将 u32 缓冲视为字节切片（小端序下字节顺序与 DMA 写入一致）
        let bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(raw_buf.as_ptr() as *const u8, RAW_W * RAW_H * 2)
        };

        let mut diff_sum: u32 = 0;
        for y in 0..IMG_H {
            // 扶正上下颠倒：保持左右不变，垂直方向取正序
            let src_x = (y * RAW_W) / IMG_H;
            for x in 0..IMG_W {
                let src_y = (x * RAW_H) / IMG_W;
                let row_off = src_y * RAW_W;
                // YUV422 (YUYV): 偶数字节为 Y 亮度分量
                let luma = bytes[(row_off + src_x) * 2];
                let dst_idx = y * IMG_W + x;
                diff_sum += luma.abs_diff(out[dst_idx]) as u32;
                out[dst_idx] = luma;
            }
        }

        Ok((diff_sum / IMG_BYTES as u32) as u8)
    }
}

/// 黑底白带几何白边检测（仅看画面下半部分 y=28..48）
/// 返回 `(edge_risk: [0.0, 1.0], edge_dir: [-1.0, +1.0])`
pub fn compute_geo_edge(frame: &[u8; IMG_BYTES]) -> (f32, f32) {
    // 统计底部 20 行中“高亮像素(>190)”的横向连续性，过滤单点反光
    let mut white_cols_left = 0u16;
    let mut white_cols_right = 0u16;
    let mut dark_top_sum = 0u32;

    for x in 0..IMG_W {
        dark_top_sum += frame[24 * IMG_W + x] as u32;
        let mut bright_in_col = 0u8;
        for y in 30..IMG_H {
            if frame[y * IMG_W + x] > 190 {
                bright_in_col += 1;
            }
        }
        if bright_in_col >= 2 {
            if x < IMG_W / 2 {
                white_cols_left += 1;
            } else {
                white_cols_right += 1;
            }
        }
    }

    let top_mean = dark_top_sum / IMG_W as u32;
    let total_cols = white_cols_left + white_cols_right;
    // 只有上方偏暗（黑底擂台）且底部出现连续 >= 10 列的白带才判定为有效白边
    if top_mean < 130 && total_cols >= 10 {
        let risk = ((total_cols as f32 - 8.0) / 36.0).clamp(0.0, 1.0);
        let dir = (white_cols_right as f32 - white_cols_left as f32) / (total_cols as f32);
        (risk, dir)
    } else {
        (0.0, 0.0)
    }
}
