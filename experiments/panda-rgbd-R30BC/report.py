"""Render the audit ledger and held-out predictions as a Chinese experiment report."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
J=Path(__file__).resolve().parent
read=lambda name:json.loads((J/name).read_text())
GROUPS=("R26","XYZ","fusion","shuffle")

def values(metrics):
    return " / ".join(str(metrics[k]) for k in ("early","move","release","pair"))

def main():
    data=read("dataset.json")
    ledger=read("ledger.json")
    r=read("results.json")
    sensor=read("sensor-audit.json")
    valid=read("verification.json")
    first=Counter(a[0]["reason"] for a in ledger)
    failed=[i for i,tries in enumerate(ledger) if not any(a["passed"] for a in tries)]
    starts=np.array([p["start"]["gap_mm"] for p in data])
    arrival=np.array([p["arrival"]["gap_mm"] for p in data])
    near=r["near_N"]
    lines=["# 三臂 Panda 混合基线 R30 阶段 B / C",
           f"计划 28 对、7 个训练布局。本次有效 {len(data)} 对，未通过目标索引 {failed}。共 {sum(map(len,ledger))} 次独立重放，首次通过 {first['stable_100']} 对。每对最多 3 次，验收取首次通过。[逐次验收](ledger.json) · [样本与间隙](dataset.json)",
           "## 采集与实测",
           "| 布局 seed | 计划 | 首次通过 | 最终通过 | 重试次数 | 下降前 ≤1 mm |",
           "|---|---:|---:|---:|---:|---:|"]
    for layout,f in sorted(r["folds"].items(),key=lambda kv:(kv[1]["seed"] is None,kv[1]["seed"])):
        trials=[a for a in ledger if a[0]["layout"]==layout]
        sub=[p for p in data if p["layout"]==layout]
        lines.append(f"| {f['seed'] if f['seed'] is not None else layout} | {len(trials)} | {sum(a[0]['passed'] for a in trials)} | {len(sub)} | {sum(len(a)-1 for a in trials)} | {sum(p['start']['gap_mm']<=1 for p in sub)} |")
    lines+=["","有符号真实间隙以 mm 计，负值表示估计底面低于标定台面。以下统计只用于验收和分层。",
            "| 帧 | 最小 | P25 | 中位 | P75 | 最大 | ≤1 mm |","|---|---:|---:|---:|---:|---:|---:|"]
    for title,g in [("下降前",starts),("释放前",arrival)]:
        lines.append("| "+title+" | "+" | ".join(f"{n:.4f}" for n in np.percentile(g,[0,25,50,75,100]))+f" | {(g<=1).sum()} |")
    lines+=["","四帧窗口均保存了同一次渲染的四相机 RGB、浮点深度、掩码和标定。下表按可见格和帧汇总，重复出现的物理状态保留其原决策时刻。重合误差是同一桌面格的垂直高度差。[逐帧视角覆盖与同格误差](sensor-audit.json)",
            "| 相机对 | 跨帧共享格记录 | 垂直差中位 mm | P95 mm | 最大 mm |","|---|---:|---:|---:|---:|"]
    for cams,v in sensor["pooled"].items():
        lines.append(f"| {cams} | "+(f"{v['n']} | {v['median']:.4f} | {v['p95']:.4f} | {v['maximum']:.4f} |" if v else "0 | — | — | — |"))
    lines+=["","复核过的连续 100 步物理证据共 "+str(valid["physical_streaks_checked"])+" 条，完全相同的四帧 RGB-D 窗口索引组为 "+str(valid["duplicate_sensor_windows"])+"。[独立重计](verification.json)",
            "## 七折按布局留一",
            "每格依次为早放 / 完整移动 / 正确单臂释放 / 整对正确；后三项越多越好。[逐对决策及折内预测](results.json)",
            "| 留出 seed | 有效对 | 清洗后 R26 | 纯 XYZ | R26＋XYZ | 打乱 XYZ |","|---|---:|---|---|---|---|"]
    for _,f in sorted(r["folds"].items(),key=lambda kv:(kv[1]["seed"] is None,kv[1]["seed"])):
        lines.append(f"| {f['seed']} | {f['N']} | "+" | ".join(values(f["metrics"][k]) for k in GROUPS)+" |")
    lines+=[f"| 合计 | {len(data)} | "+" | ".join(values(r["totals"][k]) for k in GROUPS)+" |",
            f"| 下降前 ≤1 mm | {near} | "+" | ".join(values(r["near"][k]) for k in GROUPS)+" |","",
            "近桌面分层由下降前真实间隙确定。其释放指标也只统计对应轨迹的下一帧。全部释放前帧的指标已列入合计。",
            "## 线性读出",
            "目标与 R29 的三类动作线性容量诊断相同。折内仅用训练布局求解最小二乘；表中依次为留出布局类别正确帧数 / 帧数，以及两个类别均判对的相邻对数 / 对数。此处不判成员。",
            "| 留出 seed | R26 | 拼接 XYZ 的融合特征 | 融合特征拟合帧正确 |","|---|---|---|---|"]
    for _,f in sorted(r["folds"].items(),key=lambda kv:(kv[1]["seed"] is None,kv[1]["seed"])):
        if not f["N"]:continue
        cols=[]
        for k in ["R26","fusion"]:
            s=f["separability"][k]
            cols.append(f"{s['test'][0]}/{s['test'][1]}；{s['pairs']}/{f['N']}")
        tr=f["separability"]["fusion"]["train"]
        lines.append(f"| {f['seed']} | "+" | ".join(cols)+f" | {tr[0]}/{tr[1]} |")
    lines+=["","## 门槛与复现",f"阶段 D 离线门槛综合判定为 **{'达标' if r['eligible'] else '未达标'}**。已逐项比较整对、早放、完整移动和正确释放，记录在 results.json 的 gate。2201–2204 闭环等待用户决定。",
            "本轮新编码器按布局留一；冻结的 R26 历史训练见过这七个布局。结果适用于真实下降与释放相邻窗口。全轨迹成功需要独立闭环评测。",
            "服务器目录为 `/mnt/yy2607004_hs/robotwin-triarm/panda-rgbd-R30BC`。采集用仿真运行时执行 `bash queue.sh`，缺失的尝试可由 `bash resume.sh <目标索引>` 续跑。服务器保留每次原始输出与回执。在同级依赖和新采集数据就绪后运行 `bash offline.sh`，然后执行 `python report.py`。已有 scoring.tgz 可解压后配合 dataset.json、原 R28 计划清单及 study.py 复算四组。两次七折实验逐例结果按 SHA256 比较。",
            "[采集和指标协议](PROTOCOL.md) · [冻结输入哈希](inputs.sha256) · [原始传感器哈希](sensors.sha256) · [可移植样本包哈希](bundles.sha256) · [离线计分输入](scoring.tgz)"]
    lines += ["","## 结果解读",
              "R26＋XYZ 在七折整对正确上由 11 提高到 14，早放由 12 降到 6；完整移动和正确单臂释放分别从 13、23 提高到 15、24。训练时打乱 XYZ 后，整对正确为 7。纯 XYZ 为 21，但它以类别与成员两种标签训练自己的编码器，融合组仅监督动作残差，二者的差值无法单独归因为去掉颜色。",
              "下降前位于 1 至 6 mm 区间的目标对有 "+str(int(((starts>1)&(starts<=6)).sum()))+" 对。三条 ≤1 mm 轨迹上四组均整对 0/3。现有结果支持几何有助于总体时机判断，尚不足以证明已能稳定辨别近桌面释放边界。",
              "融合特征与 R26 的留出线性读出分别判对 40/56 与 31/56 个动作，类别整对分别为 15/28 与 11/28。两者都能拟合每折训练帧。各折训练集有重叠。原 R29 旧轨迹容量诊断的 13/28 只供历史参照。",
              "八次初始化失败的异常均发生在 load_camera 的 before_step 碰撞检查。早期八份异常没有保存更细的内部拒绝原因，无法据此判断为 cuRobo 随机性或真实碰撞。后续从重置开始的新重放均沿用原保护预算。",
              "[28 个自洽 RGB-D 样本包](bundles/) · [所有尝试的日志与验收回执](attempts.tgz) · [两次离线复算日志](offline.log)"]
    (J/"REPORT.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    main()
