"""Render human-readable per-window evidence from verified offline replay."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
w = json.loads((HERE / "windows.json").read_text())
names = ["Q", "E", "关", "续关", "H", "续H", "R", "C"]
kinds = dict(
    zip(
        (
            "move_qpos",
            "move_ee",
            "begin_close",
            "continue_close",
            "hold",
            "continue_hold",
            "begin_release",
            "continue_release",
        ),
        names,
    )
)


def mask(m):
    return "".join("1" if b else "0" for b in m)


def row(rows, *fields):
    rows.append("| " + " | ".join(map(str, fields)) + " |")


def reset(rows, headers):
    rows.append("")
    row(rows, *headers)
    row(rows, *["---"] * len(headers))


def fmt(s):
    return f"{names[s['kind']]}/{mask(s['members'])}/{mask(s['support'])} ({s['release_minus_move']:+.2f}, {s['selected'][6] - s['selected'][1]:+.2f}, {s['three_minus_one']:+.2f})"


def req(r):
    return (
        kinds[r["kind"]]
        + "/"
        + mask(r["members"])
        + "·"
        + str(r["steps"])
        + ("" if r["accepted"] else "×")
    )


lines = [
    "# 三帧窗口、实际请求历史与模型打分",
    "",
    "t 为教师首次释放或相应布局的 event 38。每行打分的输入均为截至该行的连续三帧。Q 为关节移动，E 为末端移动，R 为开始释放，C 为继续释放。三位掩码依次对应 arm_0、arm_1、arm_2。模型列依次给出动作／成员／支撑，以及三个 logit 分差（释放减关节移动、释放减末端移动、三臂减仅 arm_0）。实际请求列末尾为执行步数，× 代表拒绝。几何来自事后物理轨迹。",
]
lines.extend(["", "2201-R21 的 e38 原请求在解码阶段终止，画面及此行的跨权重打分取自重建。原运行的动作、成员与支撑头数值另存于 windows.json 的 native_online_heads；完整性与重建误差见 [recovery-check.json](recovery-check.json)。"])
for n, c in w.items():
    anchor = c["frames"][3]
    lines += [
        "",
        "## " + n,
        "",
        "截至 t 的八条已执行或已拒绝请求（最早在左）。",
        "",
        " → ".join(req(r) for r in anchor["previous_eight"]),
    ]
    reset(
        lines,
        [
            "相对时刻／事件",
            "仿真步",
            "蓝块水平误差／间隙 mm",
            "前一请求推进",
            "接触状态（臂 0/1/2）／pending",
            "实际请求",
            "R19 输出",
            "R21 输出",
        ],
    )
    for f in c["frames"]:
        g = f["geometry"]
        pub = f["public"]
        pending = pub["pending"]
        p = "无" if pending is None else "有"
        states = "/".join(pub["states"][a] for a in ("arm_0", "arm_1", "arm_2"))
        act = req(f["actual"]) if f["actual"] else "解码拒绝，未提交"
        row(
            lines,
            f"{f['event'] - c['event']:+d} / {f['event']}",
            f["step"],
            f"{g['xy_mm']:.2f} / {g['gap_mm']:.3f}",
            pub["feedback"]["executed_steps"],
            states + " / " + p,
            act,
            *[fmt(f["scores"][v]) for v in ("R19", "R21")],
        )
lines.extend(
    [
        "",
        "## 最后一次移动的实际变化",
        "",
        "位移取 t−1 到 t。前三个间隙取 t−2、t−1、t。相机原始图像、各臂腕部和关节、控制目标、夹爪目标、前八个动作的实际载荷和全部原始打分可在对应窗口逐项核查。[完整记录](windows.json)",
    ]
)
reset(
    lines,
    [
        "窗口",
        "三帧间隙 mm",
        "蓝块 ΔX/ΔY mm",
        "arm_0 腕部 ΔX/ΔY/ΔZ mm",
        "t 的 arm_0/1/2 支撑 logits（R21）",
    ],
)
for n, c in w.items():
    a, b = c["frames"][2:4]

    def delta(x, y):
        return "/".join(f"{j - i:+.2f}" for i, j in zip(x, y))

    wrist = lambda f: [x * 1000 for x in f["robot"]["left_ee_position_m"]]
    row(
        lines,
        n,
        " → ".join(f"{f['geometry']['gap_mm']:.3f}" for f in c["frames"][1:4]),
        delta(a["geometry"]["signed_xy_mm"], b["geometry"]["signed_xy_mm"]),
        delta(wrist(a), wrist(b)),
        " / ".join(f"{x:+.2f}" for x in b["scores"]["R21"]["support_logits"]),
    )
(HERE / "WINDOWS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
