"""Render every state side by side from the measured observations and scores."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
KINDS = [
    "Q",
    "E",
    "close",
    "continue_close",
    "hold",
    "prepare",
    "R",
    "continue_release",
]


def get(name):
    return json.loads((OUT / name).read_text())


def main():
    windows = get("windows.json")
    teachers = get("checks.json")["teachers"]
    cases = [
        ("2201-R24", 37),
        ("2202-R24", 35),
        ("2202-R24", 37),
        ("2202-R23", 37),
        ("2202-R23", 38),
    ]
    targets = cases + [
        (name, t + off) for name, t in teachers.items() for off in (-3, -2, -1, 0)
    ]
    lines = [
        "# 逐示范、逐状态对照",
        "",
        "Q 为关节移动，E 为末端位姿移动，R 为首次释放。每个分数格依次列出关节移动、末端移动、首次释放三个 logits。每个成员格为三臂组合减仅 arm_0 的 logit 差；正数偏向三臂。完整八类动作、八种成员组合、支撑分、参与臂以及每个事件的前三帧和当前帧原值见 [windows.json](windows.json)。",
        "",
        "| 轨迹／事件 | 输入三帧间隙 mm | 输入三帧水平偏差 mm | R23 Q/E/R | R24 Q/E/R | R23 → R24 成员分差 |",
        "|---|---|---|---|---|---:|",
    ]
    hist = []

    def series(values):
        return " / ".join(f"{v:.2f}" for v in values)

    for name, i in targets:
        s = windows[name][str(i)]
        frames = s["window"][-3:]
        logits = [
            series(s["scores"][v]["selected"][k] for k in (0, 1, 6))
            for v in ("R23", "R24")
        ]
        member = series(s["scores"][v]["three_minus_one"] for v in ("R23", "R24"))
        gaps, xy = [
            series(f["geometry"][k] for f in frames) for k in ("gap_mm", "xy_mm")
        ]
        lines.append(
            f"| {name} e{i} | {gaps} | {xy} | {logits[0]} | {logits[1]} | {member} |"
        )
        entries = []
        for h in s["history"]:
            kind = {"move_qpos": "Q", "move_ee": "E"}.get(h["kind"], h["kind"])
            members = "".join(str(a) for a, x in enumerate(h["members"]) if x)
            outcome = "✓" if h["accepted"] else "×"
            entries.append(f"{kind}{members}{outcome}{h['steps']}")
        hist.append(f"| {name} e{i} | {' → '.join(entries)} |")
    lines += [
        "",
        "## 前八次执行反馈",
        "",
        "例如 Q012✓114 表示三臂声明持物的关节移动获接受、推进 114 个物理步。× 表示拒绝。各步关节与末端目标、物体和支撑声明保存在 windows.json 的 history.payload。",
        "",
        "| 轨迹／事件 | 从最早到最近 |",
        "|---|---|",
        *hist,
    ]
    (OUT / "WINDOWS.md").write_text("\n".join(lines) + "\n")
    for offset, label in [(-2, "middle"), (0, "release")]:
        rows = cases[:3] + [(n, t + offset) for n, t in teachers.items()]
        sheet = Image.new("RGB", (6 * 150, len(rows) * 136), "white")
        draw = ImageDraw.Draw(sheet)
        for y, (name, i) in enumerate(rows):
            s = windows[name][str(i)]
            for j, event in enumerate(range(i - 2, i + 1)):
                path = (
                    BASE / s["frame_source"] / "decisions" / f"decision-{event:06}.npz"
                )
                with np.load(path) as data:
                    for c, cam in enumerate(("head_camera", "right_camera")):
                        x = (j * 2 + c) * 150
                        image = Image.fromarray(data[cam]).resize((150, 112))
                        sheet.paste(image, (x, 136 * y + 22))
                        draw.text(
                            (x + 2, 136 * y + 1),
                            f"{name} e{event} {('H', 'R')[c]}",
                            fill="black",
                        )
        sheet.save(OUT / f"frames-{label}.jpg", quality=90)


if __name__ == "__main__":
    main()
