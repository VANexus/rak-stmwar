#!/usr/bin/env bash
# 一键在 Google Cloud 按需 GPU 上运行 4096 并行 Self-Play PPO 训练
# 带有 trap EXIT 强制清理机制，无论成功或失败都会自动删除 VM 止损。
set -euo pipefail

PROJECT_ID="project-313fc57f-184c-4a92-bef"
VM_NAME="sumo-sim2real-gpu"
IMAGE_FAMILY="pytorch-2-9-cu129-ubuntu-2204-nvidia-580"
IMAGE_PROJECT="deeplearning-platform-release"
CREATED_ZONE=""

cleanup() {
  if [[ -n "${CREATED_ZONE}" ]]; then
    echo ">>> [清理] 正在删除 GPU 实例 ${VM_NAME} (${CREATED_ZONE}) 以停止计费..."
    gcloud compute instances delete "${VM_NAME}" \
      --zone="${CREATED_ZONE}" --project="${PROJECT_ID}" --quiet || true
  fi
}
trap cleanup EXIT

echo ">>> 1. 尝试创建按需 GPU 实例 (全球多区轮询 L4/T4)..."
for z in us-west1-a us-west1-b us-central1-c europe-west1-b europe-west1-c asia-east1-a asia-southeast1-a; do
  if gcloud compute instances create "${VM_NAME}" \
    --project="${PROJECT_ID}" \
    --zone="${z}" \
    --machine-type="g2-standard-4" \
    --accelerator="type=nvidia-l4,count=1" \
    --maintenance-policy=TERMINATE \
    --image-family="${IMAGE_FAMILY}" \
    --image-project="${IMAGE_PROJECT}" \
    --boot-disk-size=100GB \
    --no-address \
    --quiet; then
    CREATED_ZONE="${z}"
    echo ">>> 已成功创建 L4 实例于 ${z}"
    break
  fi
done

if [[ -z "${CREATED_ZONE}" ]]; then
  for z in us-central1-c us-central1-f us-west1-a us-west1-b europe-west1-b europe-west1-c europe-west1-d asia-east1-a asia-northeast1-a; do
    if gcloud compute instances create "${VM_NAME}" \
      --project="${PROJECT_ID}" \
      --zone="${z}" \
      --machine-type="n1-standard-4" \
      --accelerator="type=nvidia-tesla-t4,count=1" \
      --maintenance-policy=TERMINATE \
      --image-family="${IMAGE_FAMILY}" \
      --image-project="${IMAGE_PROJECT}" \
      --boot-disk-size=100GB \
      --no-address \
      --quiet; then
      CREATED_ZONE="${z}"
      echo ">>> 已成功创建 T4 实例于 ${z}"
      break
    fi
  done
fi

if [[ -z "${CREATED_ZONE}" ]]; then
  echo "ERROR: 所有尝试区域的 L4/T4 均创建失败"
  exit 1
fi

echo ">>> 2. 等待 SSH 就绪..."
for i in $(seq 1 18); do
  if gcloud compute ssh "${VM_NAME}" --zone="${CREATED_ZONE}" --project="${PROJECT_ID}" --tunnel-through-iap --command="echo ssh_ready" --quiet 2>/dev/null; then
    break
  fi
  sleep 10
done

echo ">>> 3. 上传 sim2real/ 并启动 4096 并行 GPU 训练..."
gcloud compute scp --recurse --zone="${CREATED_ZONE}" --project="${PROJECT_ID}" --tunnel-through-iap \
  ../sim2real "${VM_NAME}:~/" --quiet

gcloud compute ssh "${VM_NAME}" --zone="${CREATED_ZONE}" --project="${PROJECT_ID}" --tunnel-through-iap --command="
  mkdir -p ~/firmware/src &&
  cd ~/sim2real &&
  python3 train_sonar_ppo.py --device cuda --num-envs 4096 --rollout-steps 128 --updates 250 --export-path ~/firmware/src/policy_sonar.bin
"

echo ">>> 4. 拉回最优策略 policy_sonar.bin ..."
gcloud compute scp --zone="${CREATED_ZONE}" --project="${PROJECT_ID}" --tunnel-through-iap \
  "${VM_NAME}:~/firmware/src/policy_sonar.bin" ../firmware/src/policy_sonar.bin --quiet

echo ">>> 完成！"
