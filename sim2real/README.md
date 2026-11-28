# Sim2Real GPU 强化学习与端侧部署说明

## 1. 本机快速冒烟训练
```bash
../training/.venv/bin/python train_ppo.py --num-envs 64 --updates 30 --device cpu
```

## 2. Google Cloud GPU 疯狂迭代（4096 并行 Self-Play）
已为你准备好 [gcloud_train.sh](gcloud_train.sh)（使用 Spot T4 GPU，跑完自动拉回 `weights.bin` 和 `policy.bin` 并删除实例）：
```bash
cd sim2real
chmod +x gcloud_train.sh && ./gcloud_train.sh
```

## 3. 在 STM32H750 上启用 RL 策略
- **Lite-MPC 默认版**：`cargo build --release`
- **RL Self-Play + Safety Shield 版**：`cargo build --release --features rl_policy`
