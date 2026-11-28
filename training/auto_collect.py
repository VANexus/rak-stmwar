"""
全自动 ST-Link RTT 数据集采集脚本（零第三方依赖，直接生成标准 .npy 供 train_bnn.py 使用）

操作方式（终端运行后直接按键，无需回车）：
  0 : 连续采集 [none]       (无目标/空场地)
  1 : 连续采集 [left]       (对手在左侧)
  2 : 连续采集 [center]     (对手在正中)
  3 : 连续采集 [right]      (对手在右侧)
  4 : 连续采集 [edge_left]  (黑底白边偏左)
  5 : 连续采集 [edge_front] (黑底白边正前)
  6 : 连续采集 [edge_right] (黑底白边偏右)
  空格 : 暂停采集
  q    : 退出
"""
import os
import re
import select
import struct
import subprocess
import sys
import termios
import time
import tty
from pathlib import Path

from preview_usb import IMG_H, IMG_W, upscale4x, write_png

CLASSES = {"0": "none", "1": "left", "2": "center", "3": "right"}
EDGE_CLASSES = {"4": "edge_left", "5": "edge_front", "6": "edge_right"}
ROOT = Path(__file__).resolve().parent
FIRMWARE_DIR = ROOT.parent / "firmware"
DATASET_DIR = ROOT / "dataset"
EDGE_DIR = ROOT / "dataset_edge"


def save_npy_u8_2d(path: Path, data: bytes, h: int, w: int):
    """手写标准 NumPy .npy v1.0 格式（uint8, 2D），无需依赖 numpy。"""
    header_dict = f"{{'descr': '|u1', 'fortran_order': False, 'shape': ({h}, {w}), }}"
    # 魔数(6) + 版本(2) + header_len(2) + header + '\n' 需 64 字节对齐
    pad_len = 64 - ((10 + len(header_dict) + 1) % 64)
    if pad_len == 64:
        pad_len = 0
    header = (header_dict + " " * pad_len + "\n").encode("latin1")
    magic = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header))
    path.write_bytes(magic + header + data)


def count_dataset() -> dict:
    d = {name: len(list((DATASET_DIR / name).glob("*.npy"))) for name in CLASSES.values()}
    for name in EDGE_CLASSES.values():
        d[name] = len(list((EDGE_DIR / name).glob("*.npy")))
    return d


def main():
    for name in CLASSES.values():
        (DATASET_DIR / name).mkdir(parents=True, exist_ok=True)
    for name in EDGE_CLASSES.values():
        (EDGE_DIR / name).mkdir(parents=True, exist_ok=True)

    counts = count_dataset()
    cur_label = None
    cur_is_edge = False
    print("启动 probe-rs RTT 连拍采集...")
    print("按键: [0]=none [1]=left [2]=center [3]=right | [4]=edge_L [5]=edge_F [6]=edge_R | [空格]=暂停 [q]=退出")
    print(f"当前数据集统计: {counts}")

    cmd = [
        "probe-rs",
        "run",
        "--chip",
        "STM32H750VBTx",
        "--speed",
        "1000",
        "target/thumbv7em-none-eabihf/release/sumo-war",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(FIRMWARE_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    fd = sys.stdin.fileno()
    old_term = termios.tcgetattr(fd)
    tty.setcbreak(fd)

    rows = {}
    row_re = re.compile(r"IMG_ROW\s+(\d+):\s*\[([^\]]+)\]")

    try:
        while proc.poll() is None:
            # 非阻塞读取键盘
            if select.select([sys.stdin], [], [], 0)[0]:
                ch = sys.stdin.read(1)
                if ch == "q":
                    print("\n退出采集。")
                    break
                elif ch == " ":
                    cur_label = None
                    print(f"\n[暂停] 当前统计: {counts}")
                elif ch in CLASSES:
                    cur_label = CLASSES[ch]
                    cur_is_edge = False
                    print(f"\n[开始连拍目标 -> {cur_label}] 当前统计: {counts}")
                elif ch in EDGE_CLASSES:
                    cur_label = EDGE_CLASSES[ch]
                    cur_is_edge = True
                    print(f"\n[开始连拍白边 -> {cur_label}] 当前统计: {counts}")

            # 非阻塞读取 probe-rs 输出
            if proc.stdout and select.select([proc.stdout], [], [], 0.02)[0]:
                line = proc.stdout.readline()
                if not line:
                    continue
                if "IMG_BEGIN" in line:
                    rows.clear()
                elif "IMG_END" in line:
                    if len(rows) == IMG_H:
                        frame = b"".join(rows[y] for y in range(IMG_H))
                        write_png(
                            str(ROOT / "preview.png"),
                            IMG_W * 4,
                            IMG_H * 4,
                            upscale4x(frame),
                        )
                        if cur_label is not None:
                            ts = int(time.time() * 1000)
                            base_dir = EDGE_DIR if cur_is_edge else DATASET_DIR
                            out_file = base_dir / cur_label / f"{ts}.npy"
                            save_npy_u8_2d(out_file, frame, IMG_H, IMG_W)
                            counts[cur_label] += 1
                            print(
                                f"\r已存 [{cur_label}] -> {counts}",
                                end="",
                                flush=True,
                            )
                else:
                    m = row_re.search(line)
                    if m:
                        y = int(m.group(1))
                        vals = [
                            int(x.strip(), 16)
                            for x in m.group(2).split(",")
                            if x.strip()
                        ]
                        if len(vals) == IMG_W and 0 <= y < IMG_H:
                            rows[y] = bytes(vals)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_term)
        proc.terminate()
        proc.wait(timeout=3)
        print(f"\n最终数据集统计: {counts}")


if __name__ == "__main__":
    main()
