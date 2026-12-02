# W62审查与W63规划的证据目录

日期2026-12-03（Asia/Shanghai），审查源`0d796efd9564fd4a23cf747a69b543e09e376116`。

[主审查](../../S1_W62_REVIEW_20261203.md) · [W63计划](../../S1_W63_RESEARCH_PLAN.md) · [启动提示词](../../S1_W63_START_PROMPT.md)

## 阅读入口

- [源码与控制审计](code_audit.md)：Route F实际继承、X力域、D故障/硬界、C执行权限、GPU范围。
- [独立实验审计](experiment_audit.md)：E真实训练/资格/曲线分母，A重算，F逐query/罚分/面积/四格。
- [视频复核](video_review.md)：15部原视频，331帧、26张接触表；每帧PTS/物理时间另见[清单](video_manifest.json)。
- [11篇主要文献的方法与边界](literature_review.md)：[来源与阅读范围](literature_sources.json)。正文下载在临时审查中使用，仓库不复制论文全文。
- [58项核心源码/配置阅读地图](code_source_map.json)、[全快照机械读取清单统计](repository_inventory.json)、[17306条路径清单](repository_paths.jsonl.gz)，[实验读取路径](read_manifest_experiments.json)、[补充读取路径](read_manifest_additional.json)。机械读取不等于对所有字节逐句语义精读。

## 可复算量

[实验总量](experiment_counts.json) · [A](A_recount.json) · [E模式](E_curve_recount.json) · [B/C](B_C_motion_recount.json) · [F全部96行](F_final_96.csv) · [F配对](F_final_paired.json) · [F面积](F_final_area_recount.json) · [F原件精选](selected_F_original_results.json)

[D逐格故障](d_failure_classes.json) · [7矩阵及已有证书核验](w62_qp_witness_verification.json) · [C0六个一秒控制窗口](force_cap_activity_samples.json) · [材料自由恢复代数](reference_recovery_algebra.json)

所有脚本是只读复核，无仿真/训练，不导入项目控制模块。以下输出目录使用仓库外的临时目录：

```bash
python docs/research/20261203-w62-review/recount_experiments.py --repo /absolute/path/to/MCP-RL --out /absolute/path/to/audit-output
python docs/research/20261203-w62-review/recount_additional.py --repo /absolute/path/to/MCP-RL --out /absolute/path/to/audit-output
python docs/research/20261203-w62-review/verify_w62_qp_witnesses.py --output /absolute/path/to/audit-output/qp-verification.json
```

前两个脚本要求绝对仓库路径、拒绝仓库内out。第三个仅使用NumPy/SciPy读取随附原矩阵与已有witness，做摘要/线性代数检验，不调用求解器。使用更新后的仓库时数量可能改变，应先核审查源身份；不要为重现统计去重跑旧物理。

## 原件范围与未覆盖

[原件读取回执](original_retrievals.json)包含历史临时路径、canonical Release URL、原成员、CRC和已核摘要。只随附7组小QP矩阵、精选F原JSON、统计和视频接触表；完整视频/轨迹保留在已发布Release，不做用户电脑二次归档。Range读取成员未重新核整包SHA。C0 cap统计是六个一秒窗口，不能推广全部600s。

本次未取得旧对话的完整逐字导出，没有访问D57现场，没有启动W63物理/训练/新QP求解/实机。所有新工作量是计划值，必须与W62已有结果分开。
