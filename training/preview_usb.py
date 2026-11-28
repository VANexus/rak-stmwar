"""
零依赖 USB-CDC 抓图脚本：从 /dev/ttyACM* 读取一帧 64x48 灰度图，保存为 preview.png (256x192)。
"""
import glob
import os
import struct
import termios
import time
import zlib

IMG_W, IMG_H = 64, 48
IMG_BYTES = IMG_W * IMG_H


def write_png(path: str, width: int, height: int, gray_bytes: bytes):
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        raw.extend(gray_bytes[y * width : (y + 1) * width])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    idat = zlib.compress(bytes(raw), 6)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", idat))
        f.write(chunk(b"IEND", b""))


def upscale4x(buf: bytes) -> bytes:
    out = bytearray(IMG_W * 4 * IMG_H * 4)
    for y in range(IMG_H):
        for x in range(IMG_W):
            v = buf[y * IMG_W + x]
            for dy in range(4):
                row = (y * 4 + dy) * (IMG_W * 4)
                for dx in range(4):
                    out[row + x * 4 + dx] = v
    return bytes(out)


def main():
    ports = sorted(glob.glob("/dev/ttyACM*"))
    if not ports:
        raise RuntimeError("未找到 /dev/ttyACM* 设备，请确认 Type-C 数据线已连接")
    port = ports[0]
    print(f"打开串口: {port}")

    fd = os.open(port, os.O_RDWR | os.O_NOCTTY)
    try:
        attrs = termios.tcgetattr(fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] = 0
        attrs[6][termios.VMIN] = 1
        attrs[6][termios.VTIME] = 20
        termios.tcsetattr(fd, termios.TCSANOW, attrs)

        deadline = time.time() + 10.0
        buf = bytearray()
        while time.time() < deadline:
            chunk = os.read(fd, 4096)
            if not chunk:
                continue
            buf.extend(chunk)
            idx = buf.find(b"\xaa\x55")
            if idx != -1 and len(buf) >= idx + 2 + IMG_BYTES:
                frame = bytes(buf[idx + 2 : idx + 2 + IMG_BYTES])
                out_path = os.path.join(os.path.dirname(__file__), "preview.png")
                write_png(out_path, IMG_W * 4, IMG_H * 4, upscale4x(frame))
                print(f"已保存预览图: {out_path} (均值={sum(frame)/len(frame):.1f})")
                return
        raise TimeoutError("10 秒内未收到完整帧")
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
