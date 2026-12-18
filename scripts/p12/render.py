"""Visualize logged poses; the renderer never integrates or alters the state."""

import sys, json
from pathlib import Path
import numpy as np
import mujoco as mj
import imageio_ffmpeg as ff
from PIL import Image, ImageDraw
from replay import model, font


def main():
    data, xml, assets, dest = map(Path, sys.argv[1:5])
    d = json.loads(data.read_bytes())
    m = model(xml, assets)
    sim = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.distance = 1.16
    cam.azimuth = 123
    cam.elevation = -17
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    colors = ["#ffbf78", "#55e0cd"]
    muted = "#afc5da"
    out = ff.write_frames(
        str(dest) + ".mp4",
        (1280, 720),
        fps=25,
        codec="libx264",
        quality=None,
        output_params=["-preset", "fast", "-crf", "18", "-movflags", "+faststart", "-threads", "3"],
    )
    out.send(None)
    labels = ["等计算对照   /   不采用修正", "双向反馈   /   允许采用修正"]
    arms = ["blocked_return", "parallel"]
    events = [e["tick"] for e in d["parallel"]["events"]]

    def xp(i):
        return 30 + round(i * 1220 / 450)

    with mj.Renderer(m, height=322, width=600) as renderer:
        for i in range(450):
            canvas = Image.new("RGB", (1280, 720), "#0d1826")
            dr = ImageDraw.Draw(canvas)

            def text(x, y, v, n=18, col="#f5f7ff", bold=False, anchor="lm"):
                dr.text((x, y), v, font=font(n, bold), fill=col, anchor=anchor)

            tick = 3910 + 5 * i
            text(26, 33, "P12C    /    柔顺地面上的两次反馈修正", 26, bold=True)
            text(
                1252,
                33,
                "开发起点 2481     ·     短停     ·     仿真日志回放     ·     ¼ 倍速",
                18,
                muted,
                anchor="rm",
            )
            for j, key in enumerate(arms):
                x = 25 + 626 * j
                row = d[key]
                dr.rounded_rectangle((x, 65, x + 605, 504), 12, fill="#182a3d")
                text(x + 14, 92, labels[j], 21, colors[j], True)
                q = row["q"][i]
                sim.qpos[:] = q[1:]
                mj.mj_fwdPosition(m, sim)
                cam.lookat[:] = [*d["blocked_return"]["q"][i][1:3], 0.18]
                renderer.update_scene(sim, camera=cam, scene_option=opt)
                canvas.paste(Image.fromarray(renderer.render()), (x + 3, 119))
                for z, leg in enumerate(("左前", "右前", "左后", "右后")):
                    mag = row["load"][i][z]
                    left = x + 16 + 147 * z
                    text(left, 462, f"{leg}   {mag:5.1f} N", 16)
                    dr.rectangle((left, 482, left + 129, 488), fill="#3c5166")
                    if mag > 0:
                        dr.rectangle((left, 482, left + min(129, mag), 488), fill=colors[j])
            text(28, 536, f"停令后   {i * 0.01:4.2f} s     /     4.50 s", 20, bold=True)
            text(416, 536, f"两侧指令最大差   {d['max_dq_mrad'][i]:6.3f} mrad", 18)
            text(840, 536, f"单足垂向反力最大差   {d['max_dF_N'][i]:6.3f} N", 18)
            yy = 598
            dr.line((30, yy, 1250, yy), fill="#384e66", width=5)
            dr.line((30, yy, xp(i), yy), fill="#dfe8f0", width=5)
            for k, label in [(4160, "放行"), (events[0], "修正 1"), (events[1], "修正 2")]:
                x = xp((k - 3910) / 5)
                dr.line((x, yy - 12, x, yy + 13), fill=colors[1], width=3)
                text(x, 574, label, 16, colors[1], True, "mm")
            dr.ellipse((xp(i) - 6, yy - 6, xp(i) + 6, yy + 6), fill="#fff5db")
            current = [e for e in d["parallel"]["events"] if e["tick"] <= tick]
            if not current:
                msg = "两侧采用相同的控制方案，首次修正前的命令与测量轨迹已核对一致。"
            else:
                r = current[-1]
                msg = f"第 {len(current)} 次修正    /    第 {r['tick']} 拍    ·    额外计算 {r['elapsed_ns'] / 1e6:.3f} ms    ·    感知至写入 {r['sense_to_port_ns'] / 1e6:.2f} ms"
            text(30, 640, msg, 21, colors[1], True)
            text(
                30,
                685,
                "每帧对应 10 ms。姿态取窗首，足力为窗内均值，色条上限 130 N。地面只作位置参考。两侧均通过该次任务。",
                17,
                muted,
            )
            out.send(np.asarray(canvas).tobytes())
            if i == 96:
                canvas.save(str(dest) + ".jpg", quality=93)
    out.close()


if __name__ == "__main__":
    main()
