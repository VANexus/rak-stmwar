"""
PC 端 USB-CDC 图像采集脚本（配合固件 `--features collect` 使用）
将小车上传的 64x48 灰度帧保存为 .npy / .png，按类别存放到 dataset/{none,left,center,right}/。
"""
import argparse
from pathlib import Path
import numpy as np

try:
    import serial
except ImportError:
    serial = None

IMG_W, IMG_H = 64, 48
IMG_BYTES = IMG_W * IMG_H


def main():
    parser = argparse.ArgumentParser(description="采集 64x48 灰度训练帧")
    parser.add_argument("--port", default="/dev/ttyACM0", help="串口设备路径")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--label", choices=["none", "left", "center", "right"], required=True)
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()

    if serial is None:
        raise RuntimeError("请先安装 pyserial: pip install pyserial")

    out_dir = Path("dataset") / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    with serial.Serial(args.port, args.baud, timeout=2.0) as ser:
        saved = 0
        while saved < args.count:
            # 帧同步头: 0xAA 0x55
            if ser.read(1) == b"\xaa" and ser.read(1) == b"\x55":
                buf = ser.read(IMG_BYTES)
                if len(buf) == IMG_BYTES:
                    arr = np.frombuffer(buf, dtype=np.uint8).reshape((IMG_H, IMG_W))
                    np.save(out_dir / f"{saved:05d}.npy", arr)
                    saved += 1
                    print(f"[{args.label}] 已保存 {saved}/{args.count}")


if __name__ == "__main__":
    main()
