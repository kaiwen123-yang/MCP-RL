# J8 开发批次

**2026-12-28 北京 19:50 续算截点 · P14 06.2**　16547 已恢复，复用 67 条，新增 5 条。J8 训练起点累计 67/96，训练尚未放行。R8 补齐 J8，V8 收尾旧批，N8 进行独立干预对照。M8 因工程错误已停发。旧队列的 running 是重启前快照。

[计算签收与预计时间](../continuation-20261228/README.md) · [假设与修正](../../../../docs/research/20261228-motion/README.md) · [原审查](../../../../docs/research/20261228-review/README.md)

**17:11:50 北京**　新批 J8 正常完成 7/488，已计 195 个物理位置、3 项旧表 GPU 拟合，P04 发布回执 0。 原 27 批正常完成 3183/3,481，实际 82592 个物理位置，已发布 3143 卷，待发布 41。

[首批复核](opening.md) · [回执及状态快照](opening.json) · [冻结源码](https://github.com/kaiwen123-yang/MCP-RL/tree/4dc2c78b937cbd4b5f4929160928b0670ef33a24) · [J8 实验图](../../../../experiments/terrain_memory/p14/j8.json)

[研究假设、实现与反例](../../../../docs/research/20261228-j8/README.md) · [注册表](../../../../experiments/terrain_memory/p14/j8.json) · [条件](../../../../experiments/terrain_memory/p14/j8-protocol.json)

初次登记 488 项，上限 29,728 个物理位置，最多 60 项 GPU 作业。登记与实际执行、已上传、科学通过分开。单一任务前缀 P04-dev-PX14J8-。以冻结提交的 work/p04/P14J8/status.json、latest.json 和 accepted/*.json 核对。P04 发布端逐件上传，保留原始失败和停止原因。本批没有授权清理其他批次、调低磁盘保护或调用实机。

- replay 和 old 只读取 U5 已签收训练轨迹，archive 保留配对预测、种子和折外诊断。模型不能进入本批新起点的训练或实施。
- control-tree 生成物理分叉。先 4 父工程检查，保留在总数中。gate 按全部 96 个训练起点判断是否开放 fit。freeze 需全部种子就绪，或明确记录学习关闭。
- control-base、control-stress、control-probe 共享入场，分别比较计时、传感、压力、试探与恢复反馈。其余闭环和连续路线在冻结后实施。validation 只用于事后评价。
- report-* 汇总同一臂、同一父的全部四个材料指派。summary 核对起点隔离。原始轨迹保留每拍命令、接触和降采样状态，trace.npz 保存两次选择、反馈、监督目标与重复事件。主体评价使用原协议，所有同父分叉不能当作独立起点。

工程起点 16320 和缩短训练的接口验算只用于调试。不能按其成功率评价算法。错误修正记录见每日日志。
