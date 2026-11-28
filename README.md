# sumo-war

600 g 扁长贴地相扑小车：STM32H750VBT6 固件（Rust `no_std` + embassy，无堆）+ PyTorch sim2real 训练 + 端侧视觉模型训练脚本。

## 自主栈

| 栈 | 构建 | 感知 | 决策 |
|---|---|---|---|
| 视觉 + Lite-MPC（默认） | `cargo build --release` | BNN-CNN + LIF-SNN + 白边几何 | 11 动作 MPC @50 Hz + 对手画像 + 安全盾 |
| 视觉 + RL | `--features rl_policy` | 同上 | 12-D MLP PPO（`policy.bin`） |
| 纯超声波 | `--features sonar_only` | 60 Hz 超声雷达 | 10 状态雷达博弈 |
| 超声 + RL | `--features sonar_rl` | 同上 | 16-D MLP PPO（`policy_sonar.bin`） |

## 构建与烧录

```bash
cd firmware
cargo build --release                                  # 默认视觉栈
cargo run   --release --features <feature>             # probe-rs 烧录运行
cargo run   --release --features bench                 # 无电机 bench：RGB + 超声波探测
cargo run   --release --features selftest              # 舵机 PWM + 超声波自检（架空小车）
```

## 硬件接线（本板实测）

| 功能 | 引脚 |
|---|---|
| 左/右轮舵机 PWM | PA0 / PA1（TIM2，50 Hz，1500 µs 停） |
| 超声波 | TRIG=PA6，ECHO=PA7（PA7 板载下拉/5V 分压） |
| 按键 / 板载 LED | PC1 / PC13 |
| 摄像头 OV2640 | DCMI 8-bit，PIXCLK=PA6、HSYNC=PA4、VSYNC=PB7 |

`PA6` 同时是 `DCMI PIXCLK`：摄像头与超声波不能同时使用。

## 模型产物

| 文件 | 大小 | 生产者 | 消费者 |
|---|---|---|---|
| `firmware/src/weights.bin` | 4160 | `training/train_bnn.py` | `firmware/src/bnn.rs` |
| `firmware/src/policy.bin` | 6156 | `sim2real/train_ppo.py` | `firmware/src/rl_policy.rs` |
| `firmware/src/policy_sonar.bin` | 6668 | `sim2real/train_sonar_ppo.py` | `firmware/src/sonar_rl_policy.rs` |

布局在 Rust 读取端与 Python 写入端各写一份，改格式必须同一提交内改两边。

## 验证

无测试框架。验证 = 编译所有受影响 feature + 上板 defmt 观察 + `train_bnn.py` 的 `verify_int_inference` 数值比对。详见 `AGENTS.md`、`docs/DESIGN.md`。
