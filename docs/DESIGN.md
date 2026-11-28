# 600g 扁长贴地前铲相扑小车：端侧 BNN-CNN + LIF-SNN + Lite-MPC 博弈系统设计

## 1. 战场态势与物理博弈矩阵

| 维度 | 己方（600g DIY：满重 + 扁长 + 贴地前铲） | 对手（方正官方 Baseline 车） | 博弈论应对策略 |
|---|---|---|---|
| **质量与重心** | 600g 官方上限、低重心、贴地前突铲 | 质心偏高、底盘方正 | 正面/小偏角（±15°）铲击可将对手前轮铲离地面使其失去抓地力 |
| **几何外形** | 车身扁长（纵横比大） | 方正短轴 | **长车身怕露侧腰**：Lite-MPC 代价函数严厉惩罚“侧向对敌”，丢失目标时先回撤/急旋对齐，绝不横向绕行 |
| **执行器** | DEMS3003 360° 舵机（扭矩有限、急加速易抬头） | 标准电机/舵机 | 加速度斜坡限制防止抬头错失铲底；“压线收割”后用 60ms 反脉冲急刹 |
| **感知与算力** | STM32H750VBT6 (400MHz M7, 128KB Flash) + OV2640 + 超声波 | 固定脚本巡线+超声 | 5 秒倒计时预锁 + 在线对手画像 + 混合策略随机化 + 三层融合出界自保 |

---

## 2. 端侧 Hybrid BNN-CNN + LIF-SNN 双流感知架构

### 2.1 3 层真卷积 BNN-CNN（`bnn.rs`，4160 字节权重，零浮点）
所有权重与 BatchNorm 阈值折叠为整型，全部放入片内 128KB Flash：
- **输入**：`1 × 48 × 64` 灰度图（中心化 `x_i16 = px - 128`）。
- **Conv1**：`Conv2d(1 -> 16, k=3, s=2, p=1)` + BN 折叠阈值 `thresh1[16]: i32` → 输出 `16 × 24 × 32` 二值特征图。
- **Conv2**：`BitConv2d(16 -> 32, k=3, s=2, p=1)`（`u16` XNOR-popcount）+ BN 折叠阈值 `thresh2[32]: i16` → 输出 `32 × 12 × 16`。
- **Conv3**：`BitConv2d(32 -> 32, k=3, s=2, p=1)`（`u32` XNOR-popcount）+ BN 折叠阈值 `thresh3[32]: i16` → 输出 `32 × 6 × 8`。
- **空间计数池化**：`3×2` 块计数池化为 `32 × 2 × 4 = 256` 维整型特征（每维 `0..6`）。
- **双线性头**（`i8` 权重 + `i32` 偏置）：
  - `head_target`：`none / left / center / right` + 连续方位角 `bearing ∈ [-1.0, +1.0]`；
  - `head_edge`：`safe / edge_left / edge_front / edge_right` + 白边风险 `edge_prob ∈ [0.0, 1.0]`。

### 2.2 LIF-SNN 事件层（`snn.rs`，16×12 双极性脉冲网格）
- 将 `64×48` 帧按 `4×4` 块下采样为 `16×12` 网格，根据当前自身偏航角速度 `self_yaw_rate` 做水平像素偏移自运动补偿后，输入 **ON/OFF 双极性 LIF 神经元**（泄漏系数 `0.65`，发放阈值 `14`）。
- 输出：
  - `vel_x`：目标横向运动角速度（供比例导引提前量使用）；
  - `bottom_flow`：画面底部脉冲活跃度（用于 **真假顶牛判别**——顶着对手推进时地面纹理仍在流动，真僵持时 `bottom_flow` 归零）；
  - `spike_count`：全局运动活跃度。

---

## 3. 50Hz Lite-MPC 博弈控制与四任务解耦架构

```mermaid
flowchart LR
    CAM["camera_task (15~25 FPS)<br/>OV2640 + BNN-CNN + LIF-SNN + 几何白边"] -->|Watch VISION_WATCH| CTRL["control_task (50Hz 硬实时)<br/>Alpha-Beta滤波 + 对手画像 + Lite-MPC + 喂狗"]
    US["ultrasonic_task (近战 60Hz)<br/>自适应超时 8ms/25ms"] -->|Watch US_WATCH| CTRL
    KEY1["KEY1 (PC1)"] --> CTRL
    CTRL --> SERVO["DualServo (PA0/PA1 50Hz + 斜坡/反脉冲)"]
    CTRL -->|Signal STATE_SIG| LED["led_task (PC13)"]
    IWDG["IWDG1 (1.5s 独立看门狗)"] -.->|防电磁卡死| CTRL
```

### 3.1 关键博弈机制
1. **5 秒倒计时预锁**：倒计时期间车身静止但视觉与超声波全速工作，第 5 秒一到直接朝预锁方位出招；若未锁定，则用硬件时间戳低位做随机混合策略左/右短弧线脱险并强扫，防止被官方直线冲锋车开局秒杀。
2. **在线对手画像（`OpponentProfile`）**：根据目标角速度、接近速度与停留时长动态识别 `Rusher`（直冲型）、`Spinner`（旋转搜索型）、`Flanker`（绕侧型）并微调代价权重。
3. **Lite-MPC 11 动作前瞻**：每 20ms 对 11 组 `(v_left, v_right)` 候选动作做 `0.25s` 运动学前瞻，最小化代价函数：
   `J = w_align * |pred_bearing| + w_flank * |pred_bearing - flank_offset| + w_waist * side_exposure + w_edge * edge_risk - w_push * forward_drive`
4. **压线收割（Edge-Drop Finisher）**：当超声波 `< 22cm` 且正在高推力冲撞时，即使见到白边也延迟 `160ms` 再触发 `60ms` 反脉冲急刹回撤，确保把对手送出白线而自己不掉下去。
