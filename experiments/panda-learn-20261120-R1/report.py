"""Render reviewable Chinese comparison directly from completed evidence; never treats pending rows as zero."""
from pathlib import Path
import json
J=Path(__file__).resolve().parent
data=json.loads((J/'stages.json').read_text());fit=json.loads((J/'fit.json').read_text()) if (J/'fit.json').exists() else None
out=['# 三臂 Panda 学习策略能力边界','', '三个布局都是开发/训练布局，不代表对未见布局泛化。混合基线对照复用归档中的原始两轮；纯学习组独立重置。组间保持相同权重（重训组除外）、学得的开局目标、输入、编解码、请求预算和安全预检，纯学习组不启用 release grammar、hold gate 或蓝红绿放置规则。','', '|布局|策略 / 轮|已提交 / 已预测|抓住几块|协调抬起|获加固的臂数|运到目标区 蓝/红/绿|释放完几块|物理堆叠 / 最终三臂回位|终止|','|---|---|---:|---:|---|---:|---|---:|---|---|']
for seed in ('0','16','10'):
 for m,prefix in [('冻结混合','MlmncE-s'),('纯学习','lr1-raw'),('单次训练改动','lr1-trained')]:
    for rep in 'ab':
        v=data.get(prefix+seed+rep)
        if v is None:continue
        err=v['error'] or '';end=err.strip().splitlines()[-1] if err else '成功' if v['passed'] else '未通过'
        out.append('| '+' | '.join(map(str,[v['seed'],m+' '+rep.upper(),str(v['n'])+' / '+str(v['proposed']),len(v['held']),'是' if v['airborne'] is not None else '否',len(v['secure']),'/'.join('是' if x is not None else '否' for x in v['near']),len(v['release_done']),str(v['stack'])+' / '+str(v['home']),end]))+' |')
out+=['','阶段按物理轨迹独立审计：抓取为 HELD 事件；协调抬起定义为三臂同时 HELD 且三块底面同时超过桌面 5 mm（不是三臂高度误差的事后调参）；加固为实际 policy_hold 事件；运到目标区定义为该块仍被持握、水平中心距公共堆叠目标不超过 25 mm。释放完成用 FREE 事件；回位与整栈成功用环境终态。距离只是分阶段诊断，不更改环境验收。若编解码拒绝，预测数可能比提交数多一。','','20 条示范、2270 个正标签。动作头在 20 个正确加固时刻判中 20 个，但加固前在 18 条示范上出现提前判定，加固后在 16 条上出现重复判定。另有 19 条示范中出现 qpos 被判为 begin_release，未在本次一起优化。']
if fit:
 out+=['','训练对照只更新当前时刻的 hold logit 对应的 256 个系数和 1 个偏置；公开输入、其他行及其余模块逐参数保持不变。使用 pre/secure/post/other 分组加权，仅拟合时使用教师阶段标签；推理时不读教师或阶段。种类 softmax 也用于扩散条件，故连续采样轨迹仍可能改变。按示范分五折仅验证新增拟合，父权重已看过全部 20 条，不能算保留集。','', '|量|原始权重|新增拟合按示范五折|全 20 条拟合后回看|','|---|---:|---:|---:|']
 for k in fit['base']:out.append('|'+k+'|'+'|'.join(str(fit[n][k]) for n in ('base','fold_predictions','all20_fit'))+'|')
out+=['','运行复现：同机取新平级目录，校验 hybrid.sha256，解出 hybrid.tar 中的 candidate，复制本次脚本，使用 run.py raw；DP 环境运行 coverage.py，python audit.py；bash finish.sh 完成比较、训练和复测。新目录需使用唯一 socket 名（run.py 中 lr1- 前缀）；不得和活跃任务共用。未运行保留测试 seed 11003。所有成绩按实际环境终止，未接受的接触请求不计为成功。']
(J/'REPORT.md').write_text('\n'.join(out)+'\n',encoding='utf-8')

