# Repository Guidelines

Workspace for a 600 g autonomous sumo robot: STM32H750 firmware (Rust `no_std` + embassy), a PyTorch sim2real RL stack, and the on-device vision model training pipeline. Docs and comments are largely Chinese; code identifiers are English.

## Project Overview

`sumo-war` is a battery-powered 600 g sumo car (STM32H750VBT6, OV2640 camera, HC-SR04 ultrasonic, two continuous-rotation DEMS3003 servos). It runs three selectable autonomy stacks:

| Stack | Build feature | Perception | Policy |
|---|---|---|---|
| Vision + Lite-MPC (default) | *(none)* | 3-layer integer BNN-CNN + LIF-SNN + geometric white-edge heuristic | 11-action receding-horizon MPC @50 Hz, opponent profiling, safety shield |
| Vision + RL | `rl_policy` | same | 12-D MLP PPO policy (`policy.bin`), shield retained |
| Sonar only | `sonar_only` | 60 Hz ultrasonic radar (no camera, frees 38.4 KB buffer) | 10-state radar game |
| Sonar + RL | `sonar_rl` (implies `sonar_only`) | same | 16-D MLP PPO policy (`policy_sonar.bin`) |

Goal of the codebase: shrink perception and control to fit 128 KB flash / 512 KB RAM with no heap, and keep trained artifacts numerically consistent with the firmware's fixed-point implementations.

## Architecture & Data Flow

Single-threaded embassy executor (`executor-thread`), cooperative, **all tasks equal priority**. `main` is not a spawned task — it is the 50 Hz hard-real-time control loop. Cross-task communication is exclusively `embassy_sync::Signal<CriticalSectionRawMutex, T>`: latest-value-only handoff, consumers call `try_take()` once per tick, dropped frames are expected and fine. No `Channel`, no `Mutex`, no queues.

```
                 vision build (default, rl_policy)                sonar build (sonar_only, sonar_rl)
camera_task 15-25 FPS ──VISION_SIG──┐                       sonar_only_ultrasonic_task 40-100 Hz ──SONAR_SIG──┐
ultrasonic_task 28-83 Hz ──US_SIG───┤                                                                       │
KEY1 (PC1) ─────────────────────────┴──> main: 50 Hz loop (20 ms tick) <───────────────────────────────────┘
                                          Strategy::step() | SonarStrategy::step()
                                          -> DriveCmd { left, right, immediate }
                                          -> DualServo::set_speed[_immediate]()  (TIM2, PA0/PA1)
                                          -> STATE_SIG / SONAR_STATE_SIG -> led_task (PC13)
                                          -> YAW_SIG -> camera_task (SNN self-motion compensation)
                                          -> wdg.pet()  (IWDG1, 1.5 s, main loop only)
```

Vision path types: `camera::Camera::capture_gray64x48()` → `[u8; 3072]` (64×48) → `bnn::BnnModel::infer()` → `BnnResult{pos, target_prob, bearing, edge_prob, edge_dir}`; `snn::LifSnn::update(&frame, self_yaw)` → `SnnState{spike_count, bottom_flow, centroid_x, vel_x, motion_valid}`; `camera::compute_geo_edge()` → `(risk, dir)`; bundled into `strategy::VisionPacket` and consumed by `Strategy::step(vis, us, cur_cmd)`.

Control invariants inside `strategy.rs`: 5 s countdown pre-lock, `OpponentProfile` (Rusher/Spinner/Flanker) tuning, MPC cost `J = w_align·|pred_b| + w_flank·|pred_b−flank| + w_waist·side_exposure + w_edge·edge_risk − w_push·forward`, edge-drop finisher (160 ms delay + 60 ms reverse pulse), and a safety shield that survives `rl_policy`. Long-body rule: never expose the flank; when the target is lost, withdraw/re-align instead of orbiting.

### Model artifact contract

Firmware consumes checked-in blobs via `include_bytes!`; each blob's layout is duplicated in Rust readers and Python writers, so **any layout change must edit both sides in the same commit**.

| Blob | Size | Magic | Producer | Consumer |
|---|---|---|---|---|
| `firmware/src/weights.bin` | 4160 | `BNN2` | `training/train_bnn.py` (or `gen_dummy_weights.py`) | `firmware/src/bnn.rs` (`EXPECTED_LEN`, offset consts) |
| `firmware/src/policy.bin` | 6156 | `RLP1` | `sim2real/train_ppo.py` | `firmware/src/rl_policy.rs` (`feature = "rl_policy"`) |
| `firmware/src/policy_sonar.bin` | 6668 | `RLS1` | `sim2real/train_sonar_ppo.py` | `firmware/src/sonar_rl_policy.rs` (`feature = "sonar_rl"`) |

`weights.bin` is integer/bit-packed little-endian; policy blobs are little-endian `f32` (4-byte magic + weights/biases in layer order). Firmware validates magic and length and degrades to a neutral output on mismatch — preserve that guard pattern.

## Key Directories

| Path | Purpose |
|---|---|
| `firmware/` | Cargo package `sumo-war`; all on-device code. Build **from here**, not repo root. |
| `firmware/src/main.rs` | Board init (RCC 400 MHz, pins), static signals, 50 Hz control loop, tasks. |
| `firmware/src/{bnn,snn,camera,ultrasonic,servo}.rs` | Perception drivers and inference; `servo.rs` owns all PWM writes. |
| `firmware/src/{strategy,sonar_strategy}.rs` | Policy/state machines; `rl_policy.rs`, `sonar_rl_policy.rs` are MLP inference. |
| `firmware/.cargo/config.toml` | Target triple, probe-rs runner, linker flags, `DEFMT_LOG`. |
| `training/` | Data capture, dataset, BNN training/quantization, frame preview tools. |
| `training/dataset/{none,left,center,right}/*.npy` | 48×64 `uint8` frames, filename = epoch ms. |
| `sim2real/` | Batched PyTorch sumo envs, PPO self-play, evaluation plot, GCP training script. |
| `docs/DESIGN.md` | Control/perception design rationale and constants (Chinese). |
| `docs/DATA_COLLECTION_SOP.md` | Capture protocol, class quotas, anti-overfit rules, calibration table. |

## Development Commands

All firmware commands run in `firmware/`.

```bash
cd firmware
cargo build --release                                  # vision + Lite-MPC
cargo build --release --features rl_policy             # vision + PPO + shield
cargo build --release --features sonar_only            # ultrasonic route A
cargo build --release --features sonar_rl              # ultrasonic route B (implies sonar_only)
cargo build --release --features calib                 # servo neutral/direction sweep
cargo build --release --features rtt_dump              # hexdump 64×48 frames over RTT
cargo run   --release --features selftest              # bench test: PD8/PD9 servo PWM + PA6/PA7 ultrasonic
cargo run   --release --features bench                 # 无电机 bench：RGB + 超声波 PA6/PA7 探测
cargo run   --release --features <f>                   # probe-rs run --chip STM32H750VBTx
probe-rs run --chip STM32H750VBTx target/thumbv7em-none-eabihf/release/sumo-war
DEFMT_LOG=debug cargo run --release                    # verbose defmt/RTT
```

Python uses the prebuilt CPU-only venv; there is no `requirements.txt`/`pyproject.toml`.

```bash
training/.venv/bin/python training/train_bnn.py --epochs 80 --device cpu    # cwd = training/
training/.venv/bin/python training/auto_collect.py                          # probe-rs + ST-Link, firmware built with rtt_dump
training/.venv/bin/python sim2real/train_ppo.py --num-envs 64 --updates 30 --device cpu
training/.venv/bin/python sim2real/train_sonar_ppo.py --num-envs 256 --updates 120 --device auto
training/.venv/bin/python sim2real/eval_and_plot.py                          # writes sim2real/eval_trajectories.png
sim2real/gcloud_train.sh                                                     # cwd = sim2real/, 4096 envs, L4/T4 spot
```

Working-directory sensitivity is real: `train_bnn.py` resolves `dataset/` and `dataset_edge/` against **cwd**; sim2real scripts use bare imports (`from sumo_env import ...`) so they need `sim2real/` on `sys.path`. Running from the wrong directory silently trains on no data.

## Code Conventions & Common Patterns

### Rust (`firmware/src`)

- Naming: `snake_case` fns, `CamelCase` types, `SCREAMING_SNAKE` consts; suffixes `_SIG` (signal), `_task` (executor task), `_cm/_ms/_us` (units). Chinese `//!` module headers document pin maps and mechanisms.
- **Feature gating is per item, never per block.** Every `mod`, `use`, `static`, task, and its spawn site carries its own `#[cfg(...)]`. Mirrored gating is what keeps `sonar_only` free of camera symbols; an unconditional import of `IMG_BYTES` breaks that build (this is why `collect` is broken today).
- All actuator output goes through `DualServo::set_speed` (slew-limited, ~0.18/step) or `set_speed_immediate` (emergency reverse only). Never write `SimplePwm` duties elsewhere — the ramp prevents wheelies and scoop lift.
- Control loop shape is fixed: `let t = Instant::now(); ...work...; if t.elapsed() < 20ms { Timer::after(20ms - t.elapsed()).await }` plus `wdg.pet()` every iteration. No long blocking work in `main`; it belongs in a producer task.
- Math: `f32` is fine in control (hard-float FPU), **integer-only** inside BNN (`i8/i16/u16/u32`, XNOR-popcount via `count_ones`) and i16 fixed-point SNN (`LEAK_NUM=65/LEAK_DEN=100`, `FIRE_THRESH=14`). No `libm`; activations use the rational `fast_tanh`. Commands are normalized `[-1, 1]`; distances are `u16` cm with `400` as no-target sentinel.
- Tunables are inline consts/tables (`CANDIDATES: [(f32,f32); 11]`, weights in `step()` bodies), not config structs. State machines use `#[derive(Clone, Copy, Debug, PartialEq, Eq, defmt::Format)]` enums with one `step()` returning `DriveCmd` and a logging `transition()`.
- Error handling: HAL errors are `Result`/`?` in drivers, degraded with `unwrap_or(0)`/`ok()` at call sites; task failures `defmt::warn!` + retry/continue. **No panics** and no `unwrap()` on sensor/model data. Missing target = `Option`/sentinel + miss counters.
- Logging is throttled: `cnt % 20`, every 3rd frame, or a 1 s FPS window. `defmt` per 20 ms tick stalls the control loop over RTT.
- Determinism: no RNG crate. Randomization is `Instant::now().as_micros() & 1`.

### Python (`training/`, `sim2real/`)

- Python 3.13, flat scripts, no packages/`__init__`. `snake_case`, `UPPER_CASE` constants, `Path` for IO, `argparse` for CLIs.
- Zero-dependency bias: `.npy` and `.png` are hand-written (`save_npy_u8_2d`, `write_png`); `matplotlib`/`opencv`/`pyserial` are not installed. Don't introduce them for a plotting or capture tweak.
- Envs are **not** gym: `reset(mask)->Tensor[N,D]`, `step(ego_action[N,2], opp_policy)->(obs, rew, done, win, lose)`, batched tensors in a single process. Observation vector ordering is mirrored in `firmware/src/strategy.rs::build_rl_obs` (12-D) and `sonar_strategy.rs::build_obs` (16-D) — change them together.
- Seeding is partial: `np.random.default_rng(42)` for augment/split, but no `torch.manual_seed` and no env seeding, so training runs are not reproducible as-is.
- Logging is `print` (often Chinese); no `logging`, TensorBoard, or checkpointing. Error handling is `assert` on blob magic/length plus Chinese `RuntimeError`s.

## Important Files

- `firmware/src/main.rs` — pin map, PLL setup, DBGMCU freeze, signals, 50 Hz loop, `main`/`camera_task`/`ultrasonic_task`/`led_task`.
- `firmware/src/strategy.rs` — `State`, `VisionPacket`, `UsPacket`, `DriveCmd`, `OpponentProfile`, MPC and shield; RL hook.
- `firmware/src/bnn.rs` — blob offsets (`OFF_C1_W` … `OFF_HE_B`), integer conv/pool/heads, post-hoc `bearing`/`edge_prob` derivation.
- `firmware/src/sonar_strategy.rs` — 10-state sonar game, `SonarPacket`, `build_obs`.
- `firmware/Cargo.toml` — features, `stm32h750vb`, `memory-x`, release profile (`opt-level="s"`, LTO, `codegen-units=1`).
- `training/train_bnn.py` — model, augmentation, BN folding, bit-packing, 4160-byte export.
- `sim2real/sumo_env.py` / `sumo_sonar_env.py` — physics, rewards, domain randomization, scripted opponents.
- `sim2real/train_sonar_ppo.py` — BC warm start + self-play PPO, `export_rls1`.
- `docs/DESIGN.md` — design intent and mechanisms; `docs/DATA_COLLECTION_SOP.md` — dataset QA.

## Runtime/Tooling Preferences

- Rust: edition 2021, no `rust-version` pin, no `rust-toolchain.toml` (verified with rustc/cargo 1.100.0). Target `thumbv7em-none-eabihf`, runner `probe-rs 0.32` with `--chip STM32H750VBTx`. Linker regions come from embassy's generated `memory.x`: flash 128 K @ `0x08000000`, AXI SRAM 512 K @ `0x24000000`; DTCM/ITCM unused.
- Flash budget matters: default vision build is `text 62336 / data 128 / bss 44036`; sonar builds are ~`54892 / 96 / 5576`. Release keeps `debug=2`, so the ELF (~1.4 MB) is far larger than the image — judge size with `arm-none-eabi-size` (or `cargo size`), not file size.
- No heap (`no_std`, no `alloc`), no `libm`, `panic-probe` + `defmt-rtt` always linked. Stack is shared by all tasks because the executor is single-threaded; `camera_task` peaks around 6.6 KB plus the 38.4 KB static DMA `RAW_BUF` (`[u32; 9600]`, word-aligned for DCMI).
- DMA ownership: DCMI = DMA1_CH2, I2C1 = DMA1_CH0/CH1. Don't claim these channels for new peripherals.
- Timing budgets: 20 ms control tick, 4/8 ms (near) or 25 ms ultrasonic echo windows, 500 ms DCMI capture, 1.5 s IWDG petted only by `main`, 50 Hz servo PWM (1500 µs neutral, ±500 µs full scale).
- Python: `training/.venv` (CPython 3.13.13, torch 2.15.0+cpu, numpy 2.5.4). No GPU locally; GPU self-play is remote via `sim2real/gcloud_train.sh` (spot L4/T4, IAP SSH, always deletes the instance on exit).
- Git repo with root `.gitignore`: `firmware/target/` (~640 MB), `training/.venv/` (~900 MB), `training/dataset/`, `__pycache__/`, `.remember/` are ignored working artifacts. Never commit build output or the venv.

## Testing & QA

- There are **no tests** anywhere: no `#[test]`/`#[cfg(test)]`/`tests/`/`benches/` in firmware, no pytest/unittest in `training/` or `sim2real/`, no CI config, no Makefile/justfile. Do not claim `cargo test` or `pytest` as the verification step.
- Verification is build + hardware + numerical replay:
  1. Build every affected feature configuration — a change that compiles only the default vision build can break `sonar_only`. At minimum: `cargo build --release` and `cargo build --release --features sonar_rl` when touching `main.rs`, shared types, or gating.
  2. Run on the board (`cargo run --release --features ...`) with `DEFMT_LOG=info`; behavioral changes need observed defmt state transitions, not just compilation.
  3. For model/blob changes, `train_bnn.py` prints `verify_int_inference`, a bit-exact re-simulation of the Rust integer pipeline on 60 validation samples; `sim2real/eval_and_plot.py` produces `sim2real/eval_trajectories.png` (win/loss traces).
- Existing quality gates are in-process asserts: exact blob sizes (4160/6156/6668), magic strings, and arrays sized from `EXPECTED_LEN`. Keep those asserts when regenerating artifacts.
- 超声波接线（本板实测）：`TRIG=PA6`、`ECHO=PA7`（PA7 有板载下拉/5V 分压，空闲恒低）。`PA6` 同时是摄像头 `DCMI PIXCLK`，摄像头与超声波不能同时使用；默认视觉构建里的 `Ultrasonic(PA2, PA3)` 在此板上无接线。
- Bench bring-up: `--features bench`（RGB + 超声波，不碰电机）先做引脚负载判别（上拉/下拉/推挽回读），再按多档脉宽 `TRIG=PA6 -> ECHO=PA7` 试探；无回波时日志能区分「线没接/模块没电（引脚高阻）」与「被外部钳低」。`--features selftest`（隐含 `sonar_only`，释放 PA4/PA6）额外测 PD8/PD9 舵机 PWM，并在信号线被钳低时跳过电机。
- Data QA comes from `docs/DATA_COLLECTION_SOP.md`: 1200–2000 frames, four distance bands (15/35/60/90 cm), multiple opponent poses, 360° backgrounds plus hard negatives, half-lit/half-backlit, real ground white-edge captures. Target classes are balanced 250–400 each; edge classes 100–150 each.

## Known Gaps and Traps

- `feature = "collect"` and `training/capture_frames.py` are **non-functional**: the USB IRQ and `FRAME_SIG` exist, but no task ever writes frames and no `0xAA55` sync is transmitted. Live capture is `rtt_dump` + `training/auto_collect.py` (which assumes a prebuilt release ELF, so build with `--features rtt_dump` first).
- `training/dataset_edge/` does not exist yet; `train_bnn.py` tolerates its absence, which silently disables white-edge training. Create `training/dataset_edge/{edge_left,edge_front,edge_right}` before expecting `head_edge` to work.
- `docs/DESIGN.md` overstates the model heads: it describes continuous `bearing ∈ [-1,1]` and `edge_prob ∈ [0,1]` outputs, but training is 4-way classification and firmware derives those floats post-hoc from logit margins with hardcoded scaling (`bnn.rs`). Treat the code as the contract.
- `training/.venv` is bound to a uv-managed interpreter (`/home/xrak/.local/share/uv/...`); copying the repo without recreating the venv breaks it.
- `firmware/build.rs` only watches `weights.bin`; policy blobs rely on rustc `include_bytes!` dependency tracking. If a policy appears stale in a build, `cargo clean -p sumo-war` or touch the blob.
- `strategy::DriveCmd` and `sonar_strategy::DriveCmd` are two distinct types with the same name (deliberate duplication across mutually exclusive builds). Don't "unify" them without checking both feature paths.
