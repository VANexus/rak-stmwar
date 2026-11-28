"""
从 probe-rs RTT 日志中提取 `IMG_ROW <y>: [...]` 64x48 灰度图并保存为 preview.png (256x192)。
用法: python3 rtt_to_png.py <rtt_log_file>
"""
import re
import sys
from pathlib import Path

from preview_usb import IMG_H, IMG_W, upscale4x, write_png


def main():
    if len(sys.argv) < 2:
        print("用法: python3 rtt_to_png.py <rtt_log_file>")
        sys.exit(1)

    text = Path(sys.argv[1]).read_text(errors="ignore")
    rows = {}
    for m in re.finditer(r"IMG_ROW\s+(\d+):\s*\[([^\]]+)\]", text):
        y = int(m.group(1))
        vals = [int(x.strip(), 16) for x in m.group(2).split(",") if x.strip()]
        if len(vals) == IMG_W and 0 <= y < IMG_H:
            rows[y] = bytes(vals)

    if len(rows) < IMG_H:
        raise RuntimeError(f"只解析到 {len(rows)}/{IMG_H} 行图像数据")

    frame = b"".join(rows[y] for y in range(IMG_H))
    out_path = Path(__file__).resolve().parent / "preview.png"
    write_png(str(out_path), IMG_W * 4, IMG_H * 4, upscale4x(frame))
    print(f"已从 RTT 日志保存预览图: {out_path} (均值={sum(frame)/len(frame):.1f})")


if __name__ == "__main__":
    main()
