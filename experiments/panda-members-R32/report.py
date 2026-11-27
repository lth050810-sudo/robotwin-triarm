"""Tabulate verified paired outcomes and add per-layout denominators."""
from inventory import J,read
def main():
    d=read(J/"scores.json")
    v=read(J/"verification.json")
    t=d["total"]
    cols=[("有效窗口","windows"),("漏报持物臂","move_omission"),("移动错选接触","move_with_wrong_kind"),
          ("二臂持物移动成员正确","dual_hold_move_member_ok"),("三臂持物移动成员正确","triple_hold_move_member_ok"),
          ("多臂释放","multi_release"),("开始释放缺支撑","missing_support"),("其他语法非法","other_syntax"),
          ("语法非法请求（去重）","syntax_invalid"),("成员整组正确","member_exact"),("支撑整组正确","support_exact"),
          ("蓝块首次释放完整正确（28 来源）","begin_exact"),("蓝块游标 100 完整正确","p100_exact"),
          ("蓝块游标 200 完整正确","p200_exact"),("蓝块双续接完整正确","two_continues"),
          ("清空后误续接","false_continue_cleared"),("蓝块提前开始释放","early"),("蓝块完整移动","complete_move"),
          ("蓝块整对正确","pair_correct"),("红块释放完整正确（21 步）","red_release_exact"),
          ("绿块释放完整正确（21 步）","green_release_exact")]
    lines=["# R32 三臂混合基线 · 离线结果","",
           "离线门槛"+("通过" if d["passed"] else "未通过")+"。冻结 R31 动作与连续控制，本轮只比较成员及支撑读出。","",
           "|同批指标|A 原 R31|B 加几何成员|C 加动作与 pending 成员条件|D 加条件化支撑|",
           "|---|---:|---:|---:|---:|"]
    for label,key in cols:
        lines.append("|"+label+"|"+"|".join(str(t[g].get(key,0)) for g in "ABCD")+"|")
    lines+=["","漏报只计教师要求移动且策略仍选移动、成员遗漏的请求。语法错误分项可重叠，去重计数来自部署协议解析器。红绿各 7 个开始和 14 个续接。两臂／三臂持物移动的总数分别为 "+str(t["A"]["dual_hold_move_n"])+"、"+str(t["A"]["triple_hold_move_n"])+"。","",
            "C 和 D 仅游标 200 的 28/28 门槛未达到。在 2026111701 的 blue-10 e46，教师为 arm_0 续接 100 步并声明 table。A、B 错选 arm_1+arm_2；C、D 均选对动作、arm_0 及时长，但漏了 table。续接语法允许省略支撑，该请求通过解析，仍未匹配完整教师标签，未测试物理执行。D 剩余三条非法请求分别为 blue-23 e46、full-2026111707 e51、blue-24 e48，均是开始释放时选择三臂而只为蓝块声明支撑。D 相对 C 唯一改变的解码结果是 full-2026111714 e81 的红块游标 200，补对了支撑。","",
            "## 逐布局","","|留出布局|组|窗口数|漏报持物|多臂释放|缺支撑|非法合计|蓝块双续接／来源|红块完整／21步中本折|绿块完整／21步中本折|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,groups in d["folds"].items():
        for g,r in groups.items():
            lines.append(f"|{seed}|{g}|{r['windows']}|{r['move_omission']}|{r['multi_release']}|{r['missing_support']}|{r['syntax_invalid']}|{r['two_continues']}/{r['blue_pairs']}|{r['red_release_exact']}/{r['red_release_n']}|{r['green_release_exact']}/{r['green_release_n']}|")
    lines+=["","## 重放与验证","",
            f"{len(v['attempts'])} 条来源，{sum(len(a) for a in v['attempts'].values())} 次重放，四组共享 {v['shared_windows']} 个窗口。独立脚本核对各窗口动作分数、时长与 C/D 成员分数的一致性。另按部署语法重计违规，核对每条蓝块来源的两个游标及清空后动作。","",
            "有桌面共同可视区域的相机对，其逐来源 P95 的最大值（毫米）为 "+str(v["max_source_pair_p95_mm"])+"。","",
            "验收条件逐项见 scores.json 中的 gate。旧 28 个来源用于确定门槛，新重放结果在同一实例上做四组配对；冻结上游训练使用过这七个布局。闭环需另行确认。","",
            "[完整实验协议](PROTOCOL.md) · [合计与逐折](scores.json) · [复核与失败记录](verification.json) · [逐窗口字段](heldout.json)"]
    (J/"REPORT.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":
    main()
