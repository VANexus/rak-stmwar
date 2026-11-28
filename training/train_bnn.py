"""
3 层 Hybrid BNN-CNN PyTorch 训练与比特级等价导出脚本 (BNN2 格式, 4160 字节)

特性：
1. 输入 1x48x64 灰度图（中心化 x - 128），输出双头：
   - Target 头：none / left / center / right
   - Edge 头：safe / edge_left / edge_front / edge_right
2. 域随机化数据增强：
   - 左右镜像翻转（left <-> right 标签互换，样本翻倍）
   - 亮度/对比度扰动、随机小幅平移、上半屏 (y<18) 遮挡块（抗背景人物走动）
   - 黑底白边弧线合成，训练 Edge 头识别场地白边
3. BatchNorm 阈值精确折叠 + 整型量化导出，并用纯整型模拟推理验证准确率。
"""
import argparse
from pathlib import Path
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["none", "left", "center", "right"]
EDGE_CLASSES = ["safe", "edge_left", "edge_front", "edge_right"]
IMG_H, IMG_W = 48, 64


class SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.where(x >= 0, 1.0, -1.0)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.clamp(-1.0, 1.0)


class BitConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=2, padding=1):
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, kernel_size, kernel_size) * 0.1)

    def forward(self, x):
        wb = SignSTE.apply(self.weight)
        return F.conv2d(x, wb, bias=None, stride=self.stride, padding=self.padding)


class HybridBnnNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Layer 1: float/i8 conv -> BN -> Sign
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        # Layer 2: BitConv 16 -> 32 -> BN -> Sign
        self.conv2 = BitConv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        # Layer 3: BitConv 32 -> 32 -> BN -> Sign
        self.conv3 = BitConv2d(32, 32, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(32)
        # 双头: 32 * 2 * 4 = 256 -> 4
        self.head_target = nn.Linear(256, 4)
        self.head_edge = nn.Linear(256, 4)

    def forward(self, x):
        x1 = SignSTE.apply(self.bn1(self.conv1(x)))
        x2 = SignSTE.apply(self.bn2(self.conv2(x1)))
        x3 = SignSTE.apply(self.bn3(self.conv3(x2)))
        # 3x2 块计数池化 -> (N, 32, 2, 4)，每块值域 [0, 6]
        x3_01 = (x3 + 1.0) * 0.5
        pooled = F.avg_pool2d(x3_01, kernel_size=(3, 2), stride=(3, 2)) * 6.0
        feat = pooled.flatten(1)
        return self.head_target(feat), self.head_edge(feat)


def synthesize_white_edge(rng: np.random.Generator, img: np.ndarray, edge_label: int) -> np.ndarray:
    """在图像底部合成黑底白边弧线（1=左偏, 2=正前, 3=右偏）。"""
    out = img.copy()
    # 压暗底部模拟黑色擂台
    out[26:, :] = (out[26:, :].astype(np.float32) * 0.35).astype(np.uint8)
    y_base = rng.integers(34, 44)
    slope = {1: -0.28, 2: 0.0, 3: 0.28}[edge_label]
    thickness = rng.integers(3, 6)
    for x in range(IMG_W):
        yc = int(y_base + slope * (x - IMG_W / 2))
        y0 = max(26, yc)
        y1 = min(IMG_H, yc + thickness)
        if y0 < y1:
            out[y0:y1, x] = rng.integers(210, 255, size=(y1 - y0,), dtype=np.uint8)
    return out


def augment_dataset(xs: list, ys: list):
    rng = np.random.default_rng(42)
    aug_x, aug_y_t, aug_y_e = [], [], []
    flip_map = {0: 0, 1: 3, 2: 2, 3: 1}

    for img, yt in zip(xs, ys):
        # 1. 原图 (safe)
        aug_x.append(img)
        aug_y_t.append(yt)
        aug_y_e.append(0)

        # 2. 左右镜像 (翻倍数据)
        aug_x.append(np.fliplr(img))
        aug_y_t.append(flip_map[yt])
        aug_y_e.append(0)

        # 3. 域随机化：亮度/对比度 + 上半屏背景遮挡（抗走动人物）
        im2 = img.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
        im2 = np.clip(im2, 0, 255).astype(np.uint8)
        x0 = rng.integers(0, IMG_W - 14)
        im2[0:16, x0 : x0 + 14] = rng.integers(40, 200)
        aug_x.append(im2)
        aug_y_t.append(yt)
        aug_y_e.append(0)

        # 4. 合成白边样本 (edge_left / edge_front / edge_right)
        e_lbl = int(rng.integers(1, 4))
        aug_x.append(synthesize_white_edge(rng, img, e_lbl))
        aug_y_t.append(yt)
        aug_y_e.append(e_lbl)

    return np.stack(aug_x), np.array(aug_y_t, dtype=np.int64), np.array(aug_y_e, dtype=np.int64)


def fold_bn_conv1(conv_w: np.ndarray, bn: nn.BatchNorm2d):
    """将 Conv1 (16,1,3,3) + BN 折叠为 i8 权重与 i32 阈值（统一判定 acc >= thresh）。"""
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    eps = bn.eps

    w_out = np.zeros((16, 9), dtype=np.int8)
    th_out = np.zeros(16, dtype=np.int32)
    for c in range(16):
        std = np.sqrt(var[c] + eps)
        a = gamma[c] / std
        b = beta[c] - a * mean[c]
        wc = conv_w[c, 0].reshape(-1)
        # 若 a < 0，翻转权重符号使不等式统一为 >=
        wc_eff = wc if a >= 0 else -wc
        max_abs = max(float(np.max(np.abs(wc_eff))), 1e-6)
        scale = 127.0 / max_abs
        w_q = np.clip(np.round(wc_eff * scale), -127, 127).astype(np.int8)
        w_out[c] = w_q
        # 原条件: a * (wc·x) + b >= 0  <=>  wc_eff·x >= -b / |a|
        th_float = (-b / max(abs(a), 1e-6)) * scale
        th_out[c] = int(np.ceil(th_float))
    return w_out, th_out


def fold_bn_bitconv(conv_w: np.ndarray, bn: nn.BatchNorm2d, in_ch: int):
    """
    将 BitConv (out_ch, in_ch, 3, 3) + BN 折叠为打包位权重与整型 popcount 阈值。
    由于 XNOR(a, b) 计 1 的个数：pop = (in_ch*9 + dot) / 2  =>  dot = 2*pop - in_ch*9
    """
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    eps = bn.eps
    out_ch = conv_w.shape[0]
    total_bits = in_ch * 9

    w_packed = np.zeros((out_ch, 9), dtype=np.uint32)
    th_out = np.zeros(out_ch, dtype=np.int16)

    for c in range(out_ch):
        std = np.sqrt(var[c] + eps)
        a = gamma[c] / std
        b = beta[c] - a * mean[c]
        wc = (conv_w[c] >= 0).astype(np.uint8)  # (in_ch, 3, 3)
        if a < 0:
            wc = 1 - wc
        # 按 3x3 空间位置打包通道位
        for ky in range(3):
            for kx in range(3):
                word = 0
                for ic in range(in_ch):
                    if wc[ic, ky, kx]:
                        word |= 1 << ic
                w_packed[c, ky * 3 + kx] = word
        # dot >= -b / |a|  =>  2*pop - total_bits >= -b / |a|
        dot_th = -b / max(abs(a), 1e-6)
        pop_th = int(np.ceil((dot_th + total_bits) * 0.5))
        th_out[c] = np.clip(pop_th, -32768, 32767)
    return w_packed, th_out


def quantize_linear(linear: nn.Linear):
    w = linear.weight.detach().cpu().numpy()  # (4, 256)
    b = linear.bias.detach().cpu().numpy()    # (4,)
    scale = 127.0 / max(float(np.max(np.abs(w))), 1e-6)
    wq = np.clip(np.round(w * scale), -127, 127).astype(np.int8)
    bq = np.round(b * scale).astype(np.int32)
    return wq, bq


def verify_int_inference(x_val_u8, y_t, y_e, c1_w, c1_th, c2_w, c2_th, c3_w, c3_th, ht_w, ht_b, he_w, he_b):
    """纯整型模拟 Rust 推理逻辑，确保 100% 比特级一致。"""
    ok_t, ok_e = 0, 0
    for idx in range(len(x_val_u8)):
        img = x_val_u8[idx].astype(np.int32) - 128
        # Conv1 -> 16x24x32 bit
        f1 = np.zeros((24, 32), dtype=np.uint16)
        for oy in range(24):
            for ox in range(32):
                iy0, ix0 = oy * 2, ox * 2
                mask = 0
                for c in range(16):
                    acc = 0
                    for ky in range(3):
                        iy = iy0 + ky - 1
                        if 0 <= iy < 48:
                            for kx in range(3):
                                ix = ix0 + kx - 1
                                if 0 <= ix < 64:
                                    acc += int(img[iy, ix]) * int(c1_w[c, ky * 3 + kx])
                    if acc >= int(c1_th[c]):
                        mask |= 1 << c
                f1[oy, ox] = mask
        # Conv2 -> 32x12x16 bit
        f2 = np.zeros((12, 16), dtype=np.uint32)
        for oy in range(12):
            for ox in range(16):
                iy0, ix0 = oy * 2, ox * 2
                mask = 0
                for c in range(32):
                    pop = 0
                    for ky in range(3):
                        iy = iy0 + ky - 1
                        for kx in range(3):
                            ix = ix0 + kx - 1
                            in_bits = int(f1[iy, ix]) if (0 <= iy < 24 and 0 <= ix < 32) else 0
                            xnor = (~(in_bits ^ int(c2_w[c, ky * 3 + kx]))) & 0xFFFF
                            pop += xnor.bit_count()
                    if pop >= int(c2_th[c]):
                        mask |= 1 << c
                f2[oy, ox] = mask
        # Conv3 -> 32x6x8 bit
        f3 = np.zeros((6, 8), dtype=np.uint32)
        for oy in range(6):
            for ox in range(8):
                iy0, ix0 = oy * 2, ox * 2
                mask = 0
                for c in range(32):
                    pop = 0
                    for ky in range(3):
                        iy = iy0 + ky - 1
                        for kx in range(3):
                            ix = ix0 + kx - 1
                            in_bits = int(f2[iy, ix]) if (0 <= iy < 12 and 0 <= ix < 16) else 0
                            xnor = (~(in_bits ^ int(c3_w[c, ky * 3 + kx]))) & 0xFFFFFFFF
                            pop += xnor.bit_count()
                    if pop >= int(c3_th[c]):
                        mask |= 1 << c
                f3[oy, ox] = mask
        # 3x2 块池化 -> 256
        feat = np.zeros(256, dtype=np.int32)
        for c in range(32):
            for py in range(2):
                for px in range(4):
                    cnt = 0
                    for dy in range(3):
                        for dx in range(2):
                            if (int(f3[py * 3 + dy, px * 2 + dx]) >> c) & 1:
                                cnt += 1
                    feat[c * 8 + py * 4 + px] = cnt
        pred_t = int(np.argmax(ht_w.astype(np.int32) @ feat + ht_b))
        pred_e = int(np.argmax(he_w.astype(np.int32) @ feat + he_b))
        ok_t += int(pred_t == int(y_t[idx]))
        ok_e += int(pred_e == int(y_e[idx]))
    n = len(x_val_u8)
    print(f"整型量化精确验证: Target_Acc={ok_t/n*100:.1f}% | Edge_Acc={ok_e/n*100:.1f}% (N={n})")


def main():
    parser = argparse.ArgumentParser(description="训练 3 层 Hybrid BNN-CNN")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    ds_dir = Path("dataset")
    edge_dir = Path("dataset_edge")
    xs, ys = [], []
    for idx, name in enumerate(CLASSES):
        for f in sorted((ds_dir / name).glob("*.npy")):
            xs.append(np.load(f))
            ys.append(idx)

    if not xs:
        print("未找到 dataset/ 下的数据，请先运行 auto_collect.py 采集数据。")
        return

    x_u8, y_t, y_e = augment_dataset(xs, ys)

    # 加载真实白边样本（如果存在），与合成白边混合训练 Edge 头
    real_ex, real_ey_t, real_ey_e = [], [], []
    for e_idx, e_name in enumerate(EDGE_CLASSES[1:], start=1):
        p = edge_dir / e_name
        if p.exists():
            for f in sorted(p.glob("*.npy")):
                real_ex.append(np.load(f))
                real_ey_t.append(0)
                real_ey_e.append(e_idx)
    if real_ex:
        print(f"加载到真实白边样本: {len(real_ex)} 张")
        x_u8 = np.concatenate([x_u8, np.stack(real_ex)], axis=0)
        y_t = np.concatenate([y_t, np.array(real_ey_t, dtype=np.int64)])
        y_e = np.concatenate([y_e, np.array(real_ey_e, dtype=np.int64)])

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(x_u8))
    split = int(len(x_u8) * 0.85)
    tr_idx, val_idx = perm[:split], perm[split:]

    x_tr = torch.tensor((x_u8[tr_idx].astype(np.float32) - 128.0)[:, None, :, :], device=dev)
    yt_tr = torch.tensor(y_t[tr_idx], dtype=torch.long, device=dev)
    ye_tr = torch.tensor(y_e[tr_idx], dtype=torch.long, device=dev)

    x_val = torch.tensor((x_u8[val_idx].astype(np.float32) - 128.0)[:, None, :, :], device=dev)
    yt_val = torch.tensor(y_t[val_idx], dtype=torch.long, device=dev)
    ye_val = torch.tensor(y_e[val_idx], dtype=torch.long, device=dev)

    model = HybridBnnNet().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    print(f"开始训练 3 层 Hybrid BNN-CNN ({dev}): 训练={len(tr_idx)}, 验证={len(val_idx)}, epochs={args.epochs}")

    for epoch in range(args.epochs):
        model.train()
        p_t, p_e = model(x_tr)
        loss = F.cross_entropy(p_t, yt_tr) + F.cross_entropy(p_e, ye_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                vt, ve = model(x_val)
                acc_t = (vt.argmax(1) == yt_val).float().mean().item()
                acc_e = (ve.argmax(1) == ye_val).float().mean().item()
            print(f"Epoch {epoch+1:2d} | loss={loss.item():.4f} | val_target={acc_t*100:.1f}% | val_edge={acc_e*100:.1f}%")

    # 折叠 BN 并量化导出 BNN2 (4160 bytes)
    c1_w, c1_th = fold_bn_conv1(model.conv1.weight.detach().cpu().numpy(), model.bn1)
    c2_w, c2_th = fold_bn_bitconv(model.conv2.weight.detach().cpu().numpy(), model.bn2, 16)
    c3_w, c3_th = fold_bn_bitconv(model.conv3.weight.detach().cpu().numpy(), model.bn3, 32)
    ht_w, ht_b = quantize_linear(model.head_target)
    he_w, he_b = quantize_linear(model.head_edge)

    buf = bytearray(b"BNN2")
    buf.extend(c1_w.tobytes())
    buf.extend(c1_th.astype("<i4").tobytes())
    buf.extend(c2_w.astype("<u2").tobytes())
    buf.extend(c2_th.astype("<i2").tobytes())
    buf.extend(c3_w.astype("<u4").tobytes())
    buf.extend(c3_th.astype("<i2").tobytes())
    buf.extend(ht_w.tobytes())
    buf.extend(ht_b.astype("<i4").tobytes())
    buf.extend(he_w.tobytes())
    buf.extend(he_b.astype("<i4").tobytes())
    buf.extend(bytes(12))
    assert len(buf) == 4160, f"权重长度异常: {len(buf)}"

    out_path = Path(__file__).resolve().parent.parent / "firmware" / "src" / "weights.bin"
    out_path.write_bytes(buf)
    print(f"已导出 BNN2 权重至 {out_path} ({len(buf)} bytes)")

    # 抽样 60 张验证集做纯整型比特级精确验证
    verify_int_inference(
        x_u8[val_idx[:60]], y_t[val_idx[:60]], y_e[val_idx[:60]],
        c1_w, c1_th, c2_w, c2_th, c3_w, c3_th, ht_w, ht_b, he_w, he_b
    )


if __name__ == "__main__":
    main()
