"""Kinematic log playback with synchronized physical clocks. No simulation steps."""

import hashlib
import sys
from pathlib import Path

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from extract import angles
from PIL import Image, ImageDraw, ImageFont

CLIPS = [
    ("01", 8014, 350, "now", "复合扰动   /   放行后的支撑丢失"),
    ("02", 8015, 241, "now", "额外负载   /   能站稳，能否及时恢复速度"),
    ("03", 8016, 351, "now", "复合扰动   /   同一位置的两次失稳"),
    ("04", 8016, 351, "straight", "取消第二次转向   /   终点前的反例"),
    ("05", 8012, 123, "now", "短停 0.4 秒   /   放行前的瞬时超速"),
    ("06", 8013, 123, "now", "短停 0.4 秒   /   更换训练种子后的同一指令"),
    ("07", 8014, 363, "now", "复合扰动   /   停令期间提前倒下"),
    ("08", 7914, 350, "now", "同状态分叉   /   12 秒后的失稳"),
    ("09", 7913, 367, "now", "同状态分叉   /   跟踪修正的反例"),
    ("10", 7913, 321, "now", "同状态分叉   /   撑到 16 秒仍有风险"),
]
FORKS = {"08": ("original", "track"), "09": ("original", "track"), "10": ("track", "knees_swing")}
COLORS = ["#ffbf78", "#55e0cd"]
PAPER = "#f3f6fb"
MUTED = "#b3c2d6"
DARK = "#0e1826"
RED = "#ff8080"
FONTS = {}


def font(n, b=False):
    if (n, b) not in FONTS:
        FONTS[n, b] = ImageFont.truetype("msyhbd.ttc" if b else "msyh.ttc", n)
    return FONTS[n, b]


def get(root, panel, arm, seed, world):
    if seed < 8000:
        prefix = "10_" if seed == 7913 else "15_"
        with np.load(root / "fork.npz") as z:
            i = np.where(z[prefix + "world"] == world)[0][
                ["original", "track", "knees_swing"].index(arm)
            ]
            x = {
                k[len(prefix) :]: z[k][:, i] if len(z[k]) in [800, 8000] else z[k][i]
                for k in z.files
                if k.startswith(prefix)
            }
        x["tilt"] = angles(x["pose"])[0]
        yaw = np.cumsum(0.02 * x["omega"])
        x["forward"] = np.cos(yaw) * x["vel"][:, 0] + np.sin(yaw) * x["vel"][:, 1]
        x["speed"] = np.linalg.norm(x["vxy"], axis=1)
        x["match"] = x["forward"] >= 0.8 * x["request"]
        return x
    for path in root.glob(f"{panel}-{arm}-{seed}-*.npz"):
        with np.load(path) as z:
            idx = np.where(z[panel + "_world"] == world)[0]
            if not len(idx):
                continue
            x = {
                k[len(panel) + 1 :]: z[k][:, idx[0]] if len(z[k]) in [600, 6000] else z[k][idx[0]]
                for k in z.files
            }
        x["tilt"] = angles(x["pose"])[0]
        yaw = np.cumsum(0.02 * x["omega"])
        x["forward"] = np.cos(yaw) * x["vel"][:, 0] + np.sin(yaw) * x["vel"][:, 1]
        x["speed"] = np.linalg.norm(x["vxy"], axis=1)
        x["match"] = x["forward"] >= 0.8 * x["request"]
        return x
    raise FileNotFoundError((panel, arm, seed, world))


def run_count(x, i):
    b = x["restart"]
    best = count = 0
    for good in x["match"][b : min(b + 75, i + 1)]:
        count = count + 1 if good else 0
        best = max(best, count)
    return best


def desc(x, i):
    n = (i + 1) * 10
    a, b = x["stop"], x["restart"]
    if i == x["first"]:
        return "首次终止    %.2f s   ·   画面冻结" % ((i + 1) * 0.02), RED
    if i < a:
        return "停令前行走", MUTED
    if i < b:
        if i - a < 10:
            return "制动中", MUTED
        vmax = x["speed"][n - 101 : n].max()
        return f"近 200 ms 峰速   {1000 * vmax:.1f} / 50 mm/s", RED if vmax > 0.05 else PAPER
    best = run_count(x, i)
    if i < b + 75 and best < 11:
        return f"已连续达速   {best} / 11 点  ·  最长", MUTED
    v = x["speed"][b * 10 - 101 : b * 10].max()
    return f"停稳峰速 {1000 * v:.1f} mm/s    达速 {min(11, best)} / 11", RED if (
        best < 11 or v > 0.05
    ) else PAPER


def model(xml, assets):
    assert (
        hashlib.sha256(xml.read_bytes()).hexdigest()
        == "31bb3a501d6bbf0e282088317cbda94cf6426f5b651a9cfa82320eaf951c446a"
    )
    src = xml.read_text().replace(
        "/root/autodl-tmp/MCP-RL/work/assets/go2/", Path(assets).as_posix() + "/"
    )
    src = src.replace('markrgb="0 0 0"', 'markrgb=".68 .72 .76"')
    m = mj.MjModel.from_xml_string(src)
    assert m.nq == 19
    m.vis.quality.offsamples = 2
    return m


def film(m, r, root, out, clip, quick=False):
    label, seed, world, panel, name = clip
    names = FORKS.get(label, ("coupled", "peak"))
    xs = [get(root, panel, arm, seed, world) for arm in names]
    for k in ("q0", "v0", "stop", "restart", "request", "omega", "bias", "down_N"):
        assert np.array_equal(xs[0][k], xs[1][k])
    total = len(xs[0]["pose"])
    a, b = xs[0]["stop"], xs[0]["restart"]
    save = out / f"{label}-{seed}-{panel}-{world}"
    if not quick:
        stream = ff.write_frames(
            str(save) + ".mp4",
            (1280, 720),
            fps=50,
            codec="libx264",
            quality=None,
            macro_block_size=1,
            output_params=["-preset", "fast", "-crf", "19", "-movflags", "+faststart", "-threads", "4"],
        )
        stream.send(None)
    data = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.distance = 1.25
    cam.azimuth = 116
    cam.elevation = -16
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    last = [None, None]
    for frame in [a - 1, b - 1, 440, 599] if quick else range(total):
        img = Image.new("RGB", (1280, 720), DARK)
        draw = ImageDraw.Draw(img)

        def text(x, y, msg, n=18, color=PAPER, bold=False, anchor="lm", draw=draw):
            draw.text((x, y), msg, font=font(n, bold), fill=color, anchor=anchor)

        text(28, 28, "P08   /   " + label + "     " + name, 23, PAPER, True)
        text(
            1250,
            28,
            f"种子 {seed}    ·    {panel}    ·    世界 {world}    |    原速日志回放",
            18,
            MUTED,
            False,
            "rm",
        )
        for slot, x in enumerate(xs):
            left = 24 + slot * 626
            i = min(frame, int(x["first"]))
            c = COLORS[slot]
            draw.rounded_rectangle((left, 61, left + 605, 609), 12, fill="#182538")
            text(left + 16, 86, names[slot], 23, c, True)
            msg, color = desc(x, i)
            text(left + 586, 86, msg, 18, color, True, "rm")
            if i == frame or last[slot] is None:
                data.qpos[:] = x["pose"][i]
                mj.mj_fwdPosition(m, data)
                cam.lookat[:] = [*data.qpos[:2], 0.19]
                r.update_scene(data, camera=cam, scene_option=opt)
                last[slot] = Image.fromarray(r.render())
            img.paste(last[slot], (left + 3, 111))
            text(
                left + 16,
                466,
                "倾角  {:4.1f}°".format(x["tilt"][i]),
                19,
                RED if x["tilt"][i] >= 20 else PAPER,
                True,
            )
            text(left + 160, 466, "前向  {:+.3f} m/s".format(x["forward"][i]), 18)
            text(left + 586, 466, "指令  {:.3f} m/s".format(x["request"][i]), 18, MUTED, False, "rm")
            n = 10 * (i + 1)
            forces = x["fz"][max(0, n - 500) : n]
            bars = np.zeros((4, 500))
            bars[:, -len(forces) :] = np.clip(forces.T / 100, 0, 1)
            rgb = np.array(list(bytes.fromhex(c[1:])))
            line = ((1 - bars[:, :, None]) * np.array([42, 58, 78]) + bars[:, :, None] * rgb).astype(
                "uint8"
            )
            for j, leg in enumerate(("左前", "右前", "左后", "右后")):
                y = 497 + 22 * j
                text(left + 16, y + 7, leg, 14, MUTED)
                img.paste(Image.fromarray(np.repeat(line[j : j + 1], 14, axis=0)), (left + 60, y))
                draw.line((left + 560, y, left + 560, y + 13), fill=c)
            text(left + 583, 538, "力", 15, c)
            if i == x["first"]:
                draw.rectangle((left + 3, 111, left + 602, 442), outline=RED, width=4)
        y = 635
        t = frame + 1

        def loc(f):
            return 26 + round(f * 1227 / total)

        draw.rounded_rectangle((26, y - 4, 1253, y + 4), 3, fill="#41526b")
        draw.rectangle((loc(a), y - 6, loc(b), y + 6), fill="#c3965e")
        draw.line((loc(t), y - 12, loc(t), y + 12), fill=PAPER, width=4)
        if total > 600:
            for mark in [b + 20, 600]:
                draw.line((loc(mark), y - 10, loc(mark), y + 10), fill=COLORS[1], width=3)
        text(26, 664, f"{t * 0.02:.2f} / {total * 0.02:.2f} s", 18, PAPER, True)
        text(
            627,
            664,
            ("分叉 %.2f s    ·    12 秒后为延长随访" % (0.02 * (b + 20)))
            if total > 600
            else f"停令 {a * 0.02:.2f} s     放行 {b * 0.02:.2f} s     |     "
            + ("进场" if t <= a else "制动与等待" if t <= b else "恢复行走"),
            18,
            PAPER,
            False,
            "mm",
        )
        text(1253, 664, "50 Hz 姿态    /    500 Hz 足力", 17, MUTED, False, "rm")
        text(
            26,
            696,
            "足力条显示最近 1 秒，右侧为当前时刻，亮度在 100 N 截断。达速要求在放行后 1.5 秒内，前向速度连续 11 点达到指令的 80%。",
            16,
            MUTED,
        )
        if quick:
            img.save(out / f"preview-{frame}.png")
        else:
            stream.send(img.tobytes())
    if not quick:
        stream.close()
    print("rendered", save, flush=True)


if __name__ == "__main__":
    root, out, xml, assets = map(Path, sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    m = model(xml, assets)
    with mj.Renderer(m, 332, 600) as r:
        for clip in CLIPS:
            if len(sys.argv) > 5 and clip[0] not in sys.argv[5:]:
                continue
            film(m, r, root, out, clip, "quick" in sys.argv)
