"""
纯超声路线 A (确定性雷达博弈) vs 路线 B (Self-Play PPO + Safety Shield) 对阵“带真实红外巡线官方车”评估与轨迹可视化
生成 sim2real/eval_trajectories.png (800x800 RGB PNG)
"""
from pathlib import Path
import struct
import zlib
import numpy as np
import torch

from sumo_sonar_env import VecSonarSumoEnv


def load_rls1_actor(path: Path):
    raw = path.read_bytes()
    assert raw[:4] == b"RLS1" and len(raw) == 6668
    floats = np.frombuffer(raw[4:], dtype="<f4")
    idx = 0
    w1 = torch.tensor(floats[idx : idx + 32 * 16].reshape(32, 16)); idx += 32 * 16
    b1 = torch.tensor(floats[idx : idx + 32]); idx += 32
    w2 = torch.tensor(floats[idx : idx + 32 * 32].reshape(32, 32)); idx += 32 * 32
    b2 = torch.tensor(floats[idx : idx + 32]); idx += 32
    w3 = torch.tensor(floats[idx : idx + 2 * 32].reshape(2, 32)); idx += 2 * 32
    b3 = torch.tensor(floats[idx : idx + 2])

    def infer(obs: torch.Tensor) -> torch.Tensor:
        h1 = torch.tanh(obs @ w1.T + b1)
        h2 = torch.tanh(h1 @ w2.T + b2)
        return torch.tanh(h2 @ w3.T + b3)

    return infer


def route_a_policy(obs: torch.Tensor, tick: int) -> torch.Tensor:
    """路线 A 确定性雷达策略向量化等价实现：边沿锁定/4Hz微摆追踪/防陪葬急刹/里程围栏"""
    d_cur = obs[:, 7]       # 0..1 (1.0=无目标或1m)
    miss = obs[:, 8]        # 0..1
    ram_dur = obs[:, 10]    # 0..1
    surge_dur = obs[:, 11]  # 0..1
    est_r = obs[:, 12]
    last_dir = obs[:, 13]

    act = torch.zeros(obs.shape[0], 2, device=obs.device)
    phase = 1.0 if (tick // 6) % 2 == 0 else -1.0

    # 默认雷达扫描
    act[:, 0] = 0.65 * last_dir
    act[:, 1] = -0.65 * last_dir

    # 有目标：4Hz 锁相微摆冲锋
    has_tgt = (d_cur < 0.90) & (miss < 0.35)
    act[has_tgt, 0] = (0.92 + 0.10 * phase)
    act[has_tgt, 1] = (0.92 - 0.10 * phase)

    # 顶撞骤失防陪葬急刹
    anti_fall = (ram_dur > 0.25) & ((miss > 0.2) | (d_cur > 0.45))
    act[anti_fall, 0] = -1.0
    act[anti_fall, 1] = -1.0

    # 里程围栏
    fence = (surge_dur > 0.90) | (est_r > 0.95)
    act[fence, 0] = -0.9
    act[fence, 1] = -0.5

    return act.clamp(-1.0, 1.0)


def run_eval(policy_fn, name: str, num_games: int = 200, record_traces: int = 0):
    env = VecSonarSumoEnv(num_envs=num_games, device="cpu")
    obs = env.reset()
    wins = losses = finished = 0
    traces = [[] for _ in range(record_traces)]

    for t in range(450):
        if record_traces > 0:
            for i in range(record_traces):
                traces[i].append((
                    float(env.ego_x[i]), float(env.ego_y[i]),
                    float(env.opp_x[i]), float(env.opp_y[i]),
                    float(env.ring_r[i]),
                ))
        act = policy_fn(obs, t)
        obs, _, done, w, l = env.step(act)
        wins += int(w.sum().item())
        losses += int(l.sum().item())
        finished += int(done.sum().item())
        if finished >= num_games:
            break

    tot = max(finished, 1)
    draws = max(0, tot - wins - losses)
    print(f"[{name}] 对阵带巡线官方车 (N={tot}): 胜率={wins/tot*100:.1f}% | 败率(含陪葬)={losses/tot*100:.1f}% | 平局={draws/tot*100:.1f}%")
    return traces


def write_rgb_png(path: Path, w: int, h: int, rgb: np.ndarray):
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(rgb[y].tobytes())
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), 6)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", idat))
        f.write(chunk(b"IEND", b""))


def draw_circle(img: np.ndarray, cx: int, cy: int, r: int, color):
    h, w, _ = img.shape
    for deg in range(720):
        a = deg * np.pi / 360.0
        x = int(cx + r * np.cos(a))
        y = int(cy + r * np.sin(a))
        if 0 <= x < w and 0 <= y < h:
            img[y, x] = color


def draw_dot(img: np.ndarray, x: int, y: int, rad: int, color):
    h, w, _ = img.shape
    x0, x1 = max(0, x - rad), min(w, x + rad + 1)
    y0, y1 = max(0, y - rad), min(h, y + rad + 1)
    img[y0:y1, x0:x1] = color


def render_traces(traces, out_path: Path):
    img = np.full((800, 800, 3), 24, dtype=np.uint8)
    centers = [(200, 200), (600, 200), (200, 600), (600, 600)]
    for idx, tr in enumerate(traces[:4]):
        cx, cy = centers[idx]
        if not tr:
            continue
        ring_r = tr[0][4]
        scale = 165.0 / ring_r
        draw_circle(img, cx, cy, 165, (235, 235, 235))  # 白色擂台边线
        for ex, ey, ox, oy, _ in tr:
            draw_dot(img, int(cx + ex * scale), int(cy - ey * scale), 1, (60, 180, 255))   # 己方: 蓝
            draw_dot(img, int(cx + ox * scale), int(cy - oy * scale), 1, (255, 90, 90))    # 对手: 红
        # 终点加粗标记
        ex, ey, ox, oy, _ = tr[-1]
        draw_dot(img, int(cx + ex * scale), int(cy - ey * scale), 4, (0, 255, 140))
        draw_dot(img, int(cx + ox * scale), int(cy - oy * scale), 4, (255, 220, 0))
    write_rgb_png(out_path, 800, 800, img)
    print(f"已保存 4 场典型对战轨迹图: {out_path}")


def main():
    run_eval(route_a_policy, "路线 A: 确定性雷达博弈", num_games=200)
    rls1 = load_rls1_actor(Path(__file__).resolve().parent.parent / "firmware" / "src" / "policy_sonar.bin")

    def route_b_fn(obs, _t):
        act = rls1(obs)
        # 防陪葬 Safety Shield
        anti_fall = (obs[:, 10] > 0.25) & ((obs[:, 8] > 0.2) | (obs[:, 7] > 0.45))
        act[anti_fall] = -1.0
        return act

    traces = run_eval(route_b_fn, "路线 B: Self-Play PPO + Safety Shield", num_games=200, record_traces=4)
    render_traces(traces, Path(__file__).resolve().parent / "eval_trajectories.png")


if __name__ == "__main__":
    main()
