"""
生成兼容 BNN2 (4160 字节) 的占位权重文件，确保无训练数据时固件也可直接编译。
"""
from pathlib import Path
import struct

OUT_PATH = Path(__file__).resolve().parent.parent / "firmware" / "src" / "weights.bin"


def main():
    buf = bytearray()
    buf.extend(b"BNN2")
    buf.extend(bytes(144))              # conv1_w (16*9 i8)
    buf.extend(struct.pack("<16i", *([0] * 16)))  # conv1_th
    buf.extend(bytes(576))              # conv2_w (32*9 u16)
    buf.extend(struct.pack("<32h", *([0] * 32)))  # conv2_th
    buf.extend(bytes(1152))             # conv3_w (32*9 u32)
    buf.extend(struct.pack("<32h", *([0] * 32)))  # conv3_th
    buf.extend(bytes(1024))             # head_target_w (4*256 i8)
    buf.extend(struct.pack("<4i", 10, 0, 0, 0))   # head_target_b (默认偏置 none)
    buf.extend(bytes(1024))             # head_edge_w (4*256 i8)
    buf.extend(struct.pack("<4i", 10, 0, 0, 0))   # head_edge_b (默认偏置 safe)
    buf.extend(bytes(12))               # 16B 对齐填充 -> 4160B
    assert len(buf) == 4160
    OUT_PATH.write_bytes(buf)
    print(f"已写入 BNN2 占位权重: {OUT_PATH} ({len(buf)} bytes)")


if __name__ == "__main__":
    main()
