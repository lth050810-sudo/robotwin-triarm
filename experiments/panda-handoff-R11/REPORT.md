# 蓝块首次进区后的同起点比较

每布局每版本独立启动一次。四轮共用与 R8 原轨迹一致的前缀。完整核验见 comparison.json 和各轮的 input-gate.json、switch.json。

|布局 / 版本|接管事件|区域内最小持物间隙 mm|到达释放几何区间|首次释放获准|蓝块稳定|首次无效动作|终止事件|
|---|---:|---:|---|---|---|---|---:|
|0 / R8|33|22.473|False|[]|False|45 continue_release ValueError: Incompatible simultaneous contact requests|45|
|0 / R10|33|37.874|False|[]|False|36 qpos Support penetration|36|
|16 / R8|40|61.855|False|[]|False|41 continue_release ValueError: Incompatible simultaneous contact requests|41|
|16 / R10|40|22.299|False|[]|False|44 qpos Support penetration|44|

目标区指水平半径 25 mm。最小间隙按实际物理步计算；负值表示相对理想台面轻微压入。稳定为成功开始释放且自由蓝块在区内满足速度、高度门槛至少 100 步。原 256 请求预算与连续五次零步上限从整轮开始计数。

## 2026111716 的释放机会

{'tested': False}

## 复现资料

运行方法见 README.md。weights.before 和 weights.after 给出三个权重文件的起止校验和。首次启动的资源路径错误已修正。2026111716 直接重跑在 event 29 的末端规划后与历史图像分歧；有效对照实际执行相同的归档请求，前缀复用了本次 R8 产生的关节路径，接管时要求新两组现场输入、物理状态与历史一致。相对历史归档的实测差值见 comparison.json 的 gate。

## 接管后首次方向反转与首次无效提交

0 R8 首次出现间隙和水平误差同时增大超过 0.5 mm 的已执行移动为 event 33。
0 R8 首次无效请求为 event 45 continue_release，动作前间隙 37.44 mm，水平偏差 34.36 mm。

0 R10 首次出现间隙和水平误差同时增大超过 0.5 mm 的已执行移动为 event 35。
0 R10 首次无效请求为 event 36 qpos，动作前间隙 45.02 mm，水平偏差 13.38 mm。

16 R8 首次无效请求为 event 41 continue_release，动作前间隙 61.86 mm，水平偏差 8.29 mm。

16 R10 首次出现间隙和水平误差同时增大超过 0.5 mm 的已执行移动为 event 42。
16 R10 首次无效请求为 event 44 qpos，动作前间隙 22.30 mm，水平偏差 10.37 mm。

2026111716 新两支在接管点的物理状态、公开观测、执行历史和采样状态完全一致。相对历史档案，蓝块中心三维差 0.000000 mm，公开观测完全一致为 False。
