# AMLGraphX 当前进度

## IBM 示例整理

- 保留五个 IBM HI-Small 入口：GFP / XGBoost、图批处理、静态交易实验、状态事件实验、事件邻居采样。原账户和交易批处理合并，JODIE 与 TGN 共用状态事件实验入口，社区和纯 GFP 提取并入 GFP 示例。
- 时间分段采样统一由 `examples/ibm_data.py` 提供。以下历史记录保留当时的示例文件名。

## Rust GFP PPR 重叠社区

- 新增 `ppr_community_membership` 和 `ppr_community_features`。从当前保留的交易构造账户快照，复用 IBM 有向账户对资金权重与 GFP 私有 Rayon 线程池。
- 按资金关联权重选每个账户的前 100 个邻居，取两跳诱导子图，在该子图上计算无向加权 PPR。按种子返回可重叠成员，统计在 Rust 中计算，Python 将各账户的统计关联到交易双方。
- 特征覆盖内部账户角色、交易数、度数、收付金额、净流入和时间统计。金额需要预先换算到统一币种。银行、币种和额外网络拓扑特征未纳入本次实现。
- Rust 24 项测试和 Python 定向 61 项测试通过。另以独立线性方程求解核对了 600 个合成种子社区。IBM 全量 F1 与大图性能未验证。

## 有向账户社区和累计时间切分

- 新增按时间排序、按行数比例切分交易的 `split_transactions_by_time`，分别返回目标和累计上下文。该批量协议允许同一区间的较晚交易参与上下文，不是逐笔因果协议，同时间戳可能跨切分。
- 新增账户有向边聚合、ExSTraQt IBM 权重、可选 Leiden 社区划分，以及社区内部交易的账户角色、度数、金额和时间范围统计。提供账户和交易双方的社区特征关联。
- Leiden、Louvain、LPA 由内部 Rust 实现，移除 igraph 和 leidenalg 运行依赖。节点身份和货币归一化由调用方定义，示例使用合成数据。
- 新增确定性测试覆盖累计上下文、方向、权重、社区及特征映射。Leiden 社区编号仅在单次运行中有效。

## Rust account community detection

- PR #10 fixes: Leiden splits disconnected final groups over positive-weight edges on the original graph. Community amount totals cast to Float64 before aggregation to avoid integer overflow. Both review cases have regression tests.

- Added Rust directed weighted LPA, Louvain, and Leiden kernels and Python account-graph wrappers. Leiden uses seeded shuffled traversal and greedy refinement; exact partition parity with other implementations is not guaranteed.
- GFP exposes community membership and community statistics over the current retained GraphState snapshot. `funding` weights aggregate directed transaction amounts with the ExSTraQt IBM weighting rule. Batch snapshots include all retained rows, including the current batch.
- Development-build synthetic measurements at 5,000 nodes and 25,000 edges took 0.150s for LPA, 0.994s for Louvain and 0.908s for Leiden on this machine, one run per method. These numbers include native input conversion and are not production benchmarks.
- On 100 seeded random directed graphs, Rust Leiden modularity minus reference `leidenalg` quality averaged -0.00281, with largest observed deficit 0.03425; the Rust result was higher in 6 cases. This is a small heuristic comparison, not proof of equivalence.
- Refinement maintains each group's boundary weight incrementally rather than rescanning all of its members for each candidate. On 3,000 seeded random directed multigraphs, its partitions matched the previous implementation exactly.
- Remaining: broader Leiden correctness and scaling validation and full-suite validation in an environment with all optional test dependencies.

## Rust GFP 单笔和单线程优化

- 单笔和单线程批次直接计算特征，避免 Rayon 调度。多线程批次继续使用实例私有线程池。
- Fan 和 Degree 通过活跃边索引定位目标时间，缩小排序和滑窗扫描范围。账户统计只在选中中位数时复制数据，用线性选择求中位数。
- 从本地 IBM HI-Small 和 LI-Small 各取 8,192 笔，预热 512 笔后检查 Fan / Degree、账户统计、全部特征及逐笔模式。两套数据的模式计数完全一致，浮点统计在 `rtol=atol=1e-10` 内一致。
- ARM64 release 的两轮交替测试，每轮取 21 次中位数。逐笔处理 1,536 笔时，HI-Small 从 19.45–19.71 ms 降到 6.93–7.00 ms，LI-Small 从 15.26–19.24 ms 降到 6.95–7.62 ms。四线程全特征批量模式没有观察到稳定提升。
- Rust 检查、格式检查、Clippy 和 11 项 Rust 测试通过。8 项不依赖 SnapML 的 Python GFP 回归通过。

## PR #9 temporal experiment review fixes

- Snapshot 和 event-stream predictor 现支持独立的 train/validation/test target mask，
  同时保留原共享 mask 参数作为兼容 fallback；event prediction 使用 test mask，使
  history-only warm-up batch 只更新状态、不产生风险分数。
- `Experiment` 在同一次 test prediction loader 遍历中收集分数和标签，避免 shuffle
  或随机采样造成二次遍历错配；snapshot 结果收集同时接受 `SnapshotBatch` 和直接的
  PyG `Data`。
- IBM 静态滑动窗口示例将 target mask 精确裁剪到 split 的半开区间，跨边界窗口只保留
  split 外节点作为上下文。JODIE/TGN 教学示例的候选 memory update 进入可微打分路径，
  持久状态仍在 backward 后提交；elapsed time 改为整数纳秒相减后再转换。
- 回归测试覆盖 stage mask、history-only prediction、单遍 prediction collection、直接
  snapshot `Data`、窗口边界、状态更新梯度和纳秒精度。
- JODIE/TGN 在同一 timestamp group 内按账户聚合 source/destination 候选状态，再以
  排序后的账户 ID 一次性提交 memory；同一组事件的输入顺序不再改变状态结果。

更新时间：2026-09-11

## Strict causal link/event-stream sampling

- 新增 `amlgraphx.sampling.causal_event_stream_loader()`：为有状态模型按完整
  timestamp group 产出原生 `TemporalData`，因此同一时刻事件会先共同预测、再共同
  进入后续历史。可选 `history` 会以 `target_event_mask=False` 作为 warm-up 事件；
  validation 可重放 train，test 可重放 train + validation，而不计算 warm-up 的
  loss、metric 或风险分数。`EventStreamBinaryPredictor` 现明确支持这种 history-only
  batch，并保持训练阶段的 backward 后 state update。
- 新增 `causal_event_neighbor_loader()`：为无状态模型复用 PyG
  `LinkNeighborLoader`，以每个 target 的前一纳秒作为 sampling cutoff。返回原生
  `Data`，历史上下文在 `edge_index`/`edge_time`/`edge_attr`，target 在
  `edge_label_index`，并显式提供 `event_y`、`event_time`、`event_msg`、`event_id`
  和 `target_event_mask`，可通过 `BinaryRiskTask` 与 `Experiment` 对齐。equal-time、
  target 自身和未来事件均不能成为 message-passing context。
- 新增 `recent_event_neighbors()`：仅校验并返回 PyG 原生 `LastNeighborLoader`，供
  研究员在自己的 `update_state(batch)` 中按 predict-before-insert 协议维护近期交互；
  不包装或绑定研究员的 TGN/JODIE 模型实现。
- 更新 JODIE/TGN IBM 示例使用 stateful warm-up 语义，新增
  `examples/ibm_event_stream_neighbor_sampling.py` 展示 stateless local-history
  模型与 train/validation/test target masks。三个示例均避免把同一 timestamp 拆到
  不同 split。
- 新增合成测试覆盖 timestamp 原子组、warm-up 不评分、同 timestamp/target/future
  context 排除、原生 recent-neighbor index 与 Experiment score/label 对齐。新的
  stateless IBM 示例已在 HI-Small 1,200 条跨时间段事件、GPU、1 epoch 真实跑通，产生
  216 条冻结 test 风险分数；JODIE stateful warm-up 示例也以相同规模跑通。

更新时间：2026-09-11

## Strict causal time-aware static graph sampling

- 新增 `amlgraphx.sampling.causal_static_node_loader()` 与
  `causal_static_edge_loader()`：full graph 按显式 split mask 选 target；可选
  sliding window 先限制 lookback，再按每个 target 的时间采样局部邻域。两者均使用
  PyG 原生 `Data` batch，不引入模型或自定义 batch 类型。
- 时间不变量为严格过去：采样 cutoff 使用 target timestamp 的前一纳秒，因此同一
  timestamp 与未来节点/交易边均不能成为 context。节点 batch 以
  `target_node_mask` 标记 seed；账户边 batch 以 `edge_label`、
  `edge_label_index` 和 `target_edge_mask` 对齐交易风险标签，能直接交给
  `BinaryRiskTask`、`Experiment` 和 AML ranking metrics。目标边不会进入其自己的
  message-passing context。
- `StaticGraphWindowDataset` 现在保留 full-graph `n_id` 和 `e_id`，使窗口和
  sampled prediction 能追溯至原始图实体；其原有窗口级行为保持不变。
- `examples/ibm_transaction_static_experiment.py` 新增 `sampled-full` 与
  `sampled-windows` 模式；已用 IBM HI-Small 1,200 条样本、1 epoch 实跑
  `sampled-windows`，得到 84 条冻结 test 风险分数和完整 AML metrics。
- 新增合成测试覆盖 future/equal-time 排除、window split 空交集跳过、edge target
  排除与 Experiment score/label 对齐；全量验证 `130 passed`。

更新时间：2026-09-11

## PyG sampling backend

- 新增与项目 `torch 2.13.x + CUDA 13.2` 精确匹配的
  `pyg-lib==0.9.0+pt213cu132`，通过显式 uv flat index 从 PyG 官方 wheel
  仓库解析；同时把 Torch 限制在 `<2.14`，避免二进制 ABI 不匹配。
- 已验证 PyG 的 `NeighborLoader`、带 node time 的 temporal neighbor sampling，
  以及 `LinkNeighborLoader` 的 edge-time sampling 均可执行；完整 Python 测试
  `124 passed`。

更新时间：2026-09-09

## Model-agnostic experiment lifecycle

- 新增 `amlgraphx.experiments.Experiment` 与 `BinaryRiskTask`：研究者先显式完成
  dataset loading、graph construction、temporal split 和 loader；再只提交自己的
  PyTorch model 和 `node`/`edge`/`event` target contract。`Experiment` 在任何
  optimizer step 前从首个训练 batch 生成小型 structural dummy，验证模型输入和每个
  target 的一个 binary logit 输出。
- `Experiment.run()` 固定 `fit(train, validation) -> test -> predict(test) -> AML
  risk metrics` 生命周期；接受任意 named TorchMetrics mapping，默认保留 Lightning
  tqdm progress bar 与 validation metrics，且不隐式写 checkpoint 或 tracking files。
  测试预测按 event batch 对齐，避免 Lightning 对 `TemporalDataLoader` 预测输出的通用
  collection 处理改变 event-score 对应关系。
- `TabularExperiment` 为 sklearn 风格 estimator 提供同一 frozen-test score boundary：
  仅对 train array 调用 `fit`，并从 `predict_proba`、`decision_function` 或 `predict`
  读取一维 risk score；额外 callable metrics 可自由组合。
- 新增 account graph 的 `StaticBinaryEdgePredictor` 和
  `SnapshotBinaryEdgePredictor`；account static/snapshot 交易标签可使用 `edge_y` 和
  edge mask 训练。`SnapshotBinaryNodePredictor` 现在也可读取 `SnapshotBatch.target`。
- 新增三个临时 IBM HI-Small 示例：`ibm_transaction_static_experiment.py` 展示 full
  graph masks 与 causal time windows；`ibm_jodie_experiment.py` 与
  `ibm_tgn_experiment.py` 分别演示 JODIE-style projection/update 与 TGN-style
  memory/message update。两个 temporal 示例是轻量教学实现，不声称 paper-faithful
  benchmark。每个示例使用 `TemporaryDirectory` 并在退出时删除下载数据。
- 新增合成 Experiment/edge/snapshot contract tests；真实 smoke tests 已用 IBM
  HI-Small 1,000--12,000 temporal-band transactions、1 epoch 跑通 static full/window、
  JODIE-style 和 TGN-style path。

更新时间：2026-09-07

## IBM small batching examples

- 新增 `examples/ibm_transaction_batching.py`：使用 IBM HI-Small 的六个时间段组成
  可控样本，演示 transaction-as-node 完整 time-aware static `Data`，以及带
  `lookback`、`target_node_mask` 的滑动窗口 PyG `Batch`。
- 新增 `examples/ibm_account_batching.py`：演示 account-as-node static `Data` 与
  `target_edge_mask` 窗口 batch、五步 context 的 `SnapshotBatch`，以及 PyG
  `TemporalDataLoader` 的连续事件 batch；每个阶段打印类型、shape、字段和少量值。
- 两个示例默认使用 12,000 条跨六个时间段的 HI-Small 交易，`--limit 0` 可选择完整
  数据集；已用真实缓存数据运行通过。示例保持 PyG 标准对象，不实现模型或额外抽象。

更新时间：2026-09-04

## PR #8 event-state autograd fix

- `EventStreamBinaryPredictor` 在训练时不再于 `training_step()` 内修改研究员模型的
  temporal state；当前 batch 会暂存到 Lightning 完成 backward 后，再由
  `on_after_backward()` 调用 `update_state(batch)`。验证、测试和预测阶段仍在当前
  prediction 完成后立即更新状态。
- 新增真实 Lightning 回归测试：模型前向读取可变 state buffer，状态 hook 原地更新
  该 buffer；测试确保 backward 不再触发 autograd version-counter 错误，并验证每个
  event batch 恰好更新一次。
- event loss 日志显式使用 mask 后的事件数作为 `batch_size`，避免 Lightning 递归
  遍历 PyG `TemporalData` 来猜测 batch size。
- `acmart-primary/sigconf.tex` 已同步 transaction-node 因果静态图、account snapshot、
  三类 PyG loader、特征归属和训练状态语义；删除装饰性的独立公式与花体符号，并通过
  LaTeX Workshop 的 Tectonic recipe 生成 7 页 PDF，逐页检查无可见越界或重叠。

更新时间：2026-09-03

## PyG-ready batch loaders for graph representations

- 新增 `amlgraphx.data.StaticGraphWindowDataset` 和
  `static_graph_loader()`。二者把 time-aware static `Data` 切成目标时间不重叠
  的局部稀疏子图，并交给原生 PyG `DataLoader` 合并为 `Batch`。交易图以
  `node_time` 和 `target_node_mask` 为目标；账户图以 `edge_time` 和
  `target_edge_mask` 为目标。`lookback=edge_delta` 可保留因果前驱 context。
- 新增 `event_stream_loader()`，先验证 `TemporalData.t` 单调不减，再直接返回
  PyG `TemporalDataLoader`，因此 event batch 始终是连续交易、不会 shuffle。
- 新增 `SnapshotWindowDataset`、`SnapshotDataLoader`、`SnapshotBatch`。一个样本
  是 `(G[t-k], ..., G[t-1]) -> G[t]`；collate 时同一时间位置的多个 `Data` 用
  `Batch.from_data_list` 合并为不连通图，`context` tuple 保留时间轴，`target`
  保留当前快照的交易边标签。非张量的 snapshot 时间元数据被排除，避免 PyG 对
  `snapshot_index` 的默认 index 偏移规则造成错误。
- `to_pyg_data(TransactionGraph)` 现在额外输出 `node_time`，使交易静态图可以
  直接被 window loader 采样。账户事件流保持 PyG `TemporalData` 的原生字段约束：
  不写入 Python `int` 型 `num_nodes`，以确保 `TemporalDataLoader` 能切片。单元测试
  覆盖三类 loader、因果 lookback、edge/node target mask、PyG index 偏移、事件切片
  和时间逆序拒绝。

更新时间：2026-09-03

## Graph semantics and model-ready feature facade

- 收敛高级图模式语义：`account-as-node` 支持 time-aware static、snapshot 和
  event stream；`transaction-as-node` 的高级 API 只支持 causal time-aware static。
  原有 transaction window helper 作为大图 batching 的低级兼容工具保留，不再描述为
  稳定节点的 snapshot evolution。transaction-node event stream 在明确 node-arrival
  和孤立交易语义之前继续拒绝。
- 新增 `GraphFeatureSpec` 和 `prepare_pyg_graph()`。用户通过一次高级调用声明节点特征、
  边特征和标签：账户图自动生成 account `x`、transaction `edge_attr/edge_y`；交易图
  自动生成 transaction `x/node_y` 和 relation `edge_attr`；账户事件流将交易特征放入
  `msg/y`，并可将账户元数据放入 `x`。
- `prepare_graph()` 现在把 source、target、timestamp、transaction ID 和 account ID
  字段覆盖继续传给底层 builder；`to_pyg_temporal_data()` 支持账户节点特征并显式保留
  `num_nodes`，包括没有事件的账户。
- 合成测试覆盖 transaction 非静态模式拒绝、高级 API 的标签归属、账户 snapshot
  edge targets、event-stream 节点/消息特征和错误的特征选择。
- 完整真实数据验证（`edge_delta=1 hour`）：IBM HI-Small transaction static 为
  `5,078,345 / 2,176,494` 节点/边、account event stream 为
  `515,080 / 5,078,345` 节点/事件；IBM LI-Small 分别为
  `6,924,049 / 3,882,235` 和 `705,903 / 6,924,049`。两者的 PyG 节点、边/消息及
  标签 shape 均与图实体数量一致，下载和解压只使用临时目录。
- 自动化验证：`113 passed`；Ruff lint、`src tests examples docs` format check、
  Sphinx warnings-as-errors 构建、`uv lock --check` 和 `git diff --check` 均通过。

更新时间：2026-09-03

## Static binary node training predictor

- 新增 `amlgraphx.training.StaticBinaryNodePredictor`，基于 PyTorch Lightning
  编排研究员自定义的 PyTorch 模型；模型接收 PyG-style batch，返回每个节点的
  binary logits，默认读取 `node_y` 和 `train_mask`/`validation_mask`/`test_mask`。
- 训练、验证和测试只在对应 mask 上计算 loss；TorchMetrics 在完整 split 上累计，
  `predict_step()` 返回所有节点的 sigmoid risk score；支持 optimizer、scheduler
  factory 与清晰的输出/标签/mask contract errors。
- 新增静态训练 smoke/contract tests；`pytorch-lightning` 改为直接项目依赖。
- 当前限制：只覆盖 time-aware static 图的 binary node classification；sklearn 风格
  facade、统一 checkpoint policy 和 MLflow 尚未实现。

## Snapshot and event-stream training predictors

- 新增 `amlgraphx.training.SnapshotBinaryNodePredictor`：按 snapshot loader 的
  时间顺序处理节点图，使用可选 `target_mask` 排除 lookback/context 节点；可通过
  `snapshot_index` 检查顺序，并在每个 split sequence 开始调用模型的可选
  `reset_state()`。
- 新增 `amlgraphx.training.EventStreamBinaryPredictor`：面向 PyG
  `TemporalData` 风格的 `src`/`dst`/`t`/`msg`/`y`，拒绝批内和批间时间倒退；在
  计算当前事件 logits 与 loss 后调用模型的可选 `update_state(batch)`，保持
  predict-before-update 语义。
- 两类 predictor 复用 static predictor 的 optimizer、scheduler、TorchMetrics 和
  输出 contract；新增 snapshot/event 顺序、mask、state hook、TemporalDataLoader
  及 Lightning smoke tests。当前仍不实现任何具体 GNN、TGN 或 JODIE 模型。

## Graph-native dataset adapters and review fixes

- 新增 `BankSim`、`Elliptic` 和 `EllipticPlusPlus` 数据集适配器；BankSim 保留
  customer→merchant 交易与 raw `step`，Elliptic 系列导入数据集提供的 transaction
  node/edge 文件，不重新推导关系。
- 新增 `logical_timestamp_from_step()`，要求 timezone-aware origin，并以显式
  `step_size` 生成 UTC logical timestamp；新增 `build_precomputed_transaction_graph()`。
- BankSim 兼容公开文件的单引号 CSV；可复用风险指标同时从 `amlgraphx.metrics` 导出，
  evaluation 路径保留兼容导出。LightGBM 在带 `eval_set` 时将默认
  `average_precision` 传给 `fit`；GFP 示例在 raw boundary 先切分，避免 batch 泄漏。
- 删除尚未有实现的实验、训练、采样、tracking、tuning、NN、feature 和 baseline
  scaffold 文件；保留已有真实实现。测试覆盖上述边界和 public metrics import。

## AML/Fraud binary risk-score evaluation

位置：`src/amlgraphx/evaluation/`、`examples/ibm_hi_small_gfp_xgboost.py`

- 新增 NumPy 评估 API：`evaluate_binary_risk_scores()` 将 Average Precision、ROC-AUC、
  可选固定阈值的 Precision/Recall/F1 和调查预算的 Precision@K、Recall@K、F1@K、
  Lift@K 汇总为明确的 dataclass 结果。输入必须是单一评分单位、一个已冻结且有正负类
  标签的 split；不会在 test label 上选择阈值。
- 新增 TSL 风格的 TorchMetrics class 层：`classification.py`、`ranking.py` 和
  `investigation.py` 分别定义独立 metric，可按需实例化并放入训练器的 metric dict；
  所有对象遵循 `update / compute / reset`。文档明确禁止对 batch 级排名指标取平均来
  代替完整 split 指标。
- `evaluation/metrics.md` 现说明各分母、无监督线上无标签的限制、图/时间泄漏要求和
  Average Precision 与梯形 PR-AUC 的术语差异；公开 API 文档已同步。
- 新增确定性 NumPy/Torch 测试，覆盖已知指标值、稳定 tie-break、空告警、无效输入与
  重复预算。新增端到端示例以临时目录下载 IBM HI-Small，保留 tabular 格式、使用 GFP
  丰富特征、训练 XGBoost；示例以独立 Torch Metric class 的 dict 按 batch `update`，
  最后 `compute` 报告指标；退出时删除 HF cache 与解压数据。

## Dataset adapters for logical steps and precomputed transaction graphs

- 新增 `logical_timestamp_from_step()`：以显式 origin 和 `step_size` 将离散 step
  映射为逻辑 datetime，同时保留原 step；PaySim 已改为复用它，BankSim 使用 daily
  logical steps。
- 新增 `build_precomputed_transaction_graph()`，导入 dataset 提供的 transaction
  node 与 directed edge list，不会按账户连续性重新推导边；保留节点/边原始属性，
  并验证 edge endpoint 均存在。
- `Elliptic` 和 `EllipticPlusPlus` 都是 `TransactionGraphDataset`，公开
  `transaction_nodes()`、`transaction_edges()` 和 `transaction_graph()`；后者只用
  transaction-as-node 文件，不加载 Elliptic++ address relations。原始 Elliptic
  无 header feature CSV 由 adapter 兼容，`class=1/2/unknown(or 3)` 变为
  `label=1/0/null`。
- `BankSim` 是普通 `Dataset`，其 `transactions()` 显式映射 customer→merchant、
  amount、fraud，并保留 step 和 logical timestamp。三个 adapter 已注册到
  `load_dataset()`。
- 合成测试覆盖 step、预构建 edge list、未知端点和三个 adapter。真实临时下载 smoke
  test：BankSim `4,162 / 594,643`；Elliptic 与 Elliptic++ 各为
  `203,769 / 234,355`，并成功转换为 PyG `edge_index`。临时数据已删除。

更新时间：2026-08-28

## Git 状态

- 当前开发分支：`feature/tabular`
- 远端同步目标：`origin/feature/tabular`
- 精确提交与工作区状态以 `git log -1`、`git status` 为准，避免本文件记录过期 hash。
- 本阶段不直接向 `main` 推送。

## 已完成的功能

### 数据集基础层

位置：`src/amlgraphx/datasets/`

- `Dataset`：下载型数据集的最小抽象接口。
- `TaskType.TRANSACTION_CLASSIFICATION`：交易级分类任务。
- `LabelLevel.TRANSACTION`：交易级标签。
- `DatasetSource.HUGGING_FACE`：Hugging Face 数据源。
- `DatasetMetadata`：使用 Pydantic 校验数据集名称、任务、标签级别、来源、许可证、仓库 ID 和预期文件。
- `clean_lazy_frame()`：使用 Polars LazyFrame 做基础清洗、缺失值处理和时间字段解析。

### Hugging Face 下载层

位置：`src/amlgraphx/datasets/download.py`

- 使用 `huggingface_hub.snapshot_download()` 或 `hf_hub_download()`。
- 支持匿名访问公开仓库，也保留本地 Hugging Face 登录配置的自动使用能力。
- 不在代码中硬编码 token。
- 支持 revision、allow_patterns、cache_dir、local_dir 和 ZIP 解压。
- 默认缓存目录：`~/.cache/amlgraphx/`。
- 支持安全的 ZIP 路径检查、预期文件校验和 CSV/Parquet 文件发现。
- 会忽略 ZIP 中的 `__MACOSX` 和 `._*` 资源文件，避免误读 macOS 元数据文件。

### 已接入的数据集

#### IBM AML

类：`IBMAML`

仓库：`OsamaMIT/IBM-AML-HI`

这是原始数据集的第三方 Hugging Face 镜像，许可证为 `CDLA-Sharing-1.0`。当前显式支持：

- `hi-small`
- `hi-medium`
- `hi-large`
- `li-small`
- `li-medium`
- `li-large`

每个变体都显式映射交易、账户和模式文件，不动态猜测文件名。可用接口：

```python
dataset = IBMAML("hi-small")
dataset.download()
transactions = dataset.transactions()
accounts = dataset.accounts()
patterns = dataset.patterns()
```

`transactions()`、`accounts()` 和 `patterns()` 返回 Polars LazyFrame；同时提供 `transaction_path()`、`accounts_path()` 和 `patterns_path()`。

#### PaySim

类：`PaySim`

仓库：`LordNR/AMLGraphX-Paysim`

这是第三方 Hugging Face 镜像，README 标示原始数据集许可证为 `CC-BY-SA-4.0`。适配器会：

- 从 ZIP 中发现真实交易 CSV。
- 跳过 macOS 资源文件。
- 保留原始 `step` 字段。
- 将 PaySim 的模拟小时 `step` 映射为锚定 Unix epoch 的逻辑 `timestamp`，以支持事务图构建。

#### SAML-D

类：`SAML`

仓库：`LordNR/AMLGraphX-SAML-D`

这是第三方 Hugging Face 镜像，README 标示原始数据集许可证为 `CC-BY-NC-SA-4.0`。适配器支持动态发现 CSV/Parquet，并解析交易中的来源、目标和时间字段。

以下数据集目前没有在本阶段接入：DGraphFin、Elliptic2、AMLSim 及其他未确认有可靠 Hugging Face 来源的数据集。

### Graph views

位置：`src/amlgraphx/graphs.py`

- `build_account_graph()`：将账户作为节点、交易作为有向边。
- `build_transaction_graph()`：将交易作为节点，按时间窗口和资金流向建立事务关系边。
- 两个 builder 都支持 Polars DataFrame 和 LazyFrame。
- 自动解析常见的来源、目标、交易 ID 和时间字段别名。
- 交易 ID 缺失、为空或重复时生成稳定的唯一 ID。
- 账户元数据 join 前会清理 ID 两侧空白。
- 同时存在 `Date` 和 `Time` 时，优先保留完整时间戳，再组合日期与 time-only 字段。

### Canonical transaction schema

位置：`src/amlgraphx/datasets/schema.py`

- `normalize_transactions()` 为数据集增加统一的 `transaction_id`、`source`、`target`、`timestamp`、`amount` 和 `label` 字段。
- 原始字段保持不变，数据集特有字段继续保留。
- 支持 IBM AML 的 `Account_duplicated_0`、PaySim 的 `nameOrig`/`nameDest`、SAML-D 的 `Sender_account`/`Receiver_account` 等实际字段别名。
- SAML-D 的 `Date` 与 time-only `Time` 会组合为完整时间戳。
- 已添加合成 schema 测试，并完成 IBM AML、PaySim、SAML-D 的真实下载 smoke test；真实数据均使用临时目录并在测试后删除。

## 真实数据验证

所有真实下载都使用 `/tmp` 下独立的 `TemporaryDirectory`，每个数据集验证完成后确认临时目录已删除；没有把真实数据提交到仓库。

验证方式：每个数据集先 lazy loading，再完整构建账户图和事务图。

| 数据集 | 账户图（节点 / 边） | 事务图（节点 / 边） |
|---|---:|---:|
| IBM HI-Small | 515,080 / 5,078,345 | 5,078,345 / 2,176,494 |
| IBM HI-Medium | 2,076,999 / 31,898,238 | 31,898,238 / 45,072,272 |
| IBM HI-Large | 2,099,541 / 179,702,229 | 179,702,229 / 210,485,361 |
| IBM LI-Small | 705,903 / 6,924,049 | 6,924,049 / 3,882,235 |
| IBM LI-Medium | 2,032,061 / 31,251,483 | 31,251,483 / 44,238,663 |
| IBM LI-Large | 2,054,390 / 176,066,557 | 176,066,557 / 207,001,490 |
| PaySim | 9,073,900 / 6,362,620 | 6,362,620 / 56 |
| SAML-D | 855,460 / 9,504,852 | 9,504,852 / 170,886 |

## Review comments 与实际修复

在完成所有真实数据验证后，确认两条 PR review comment 描述的是通用 graph API 的有效边界问题，因此补充了修复和回归测试：

1. 完整 datetime 字符串不能再与 `Date` 字段重复拼接。
2. 账户元数据 ID 必须在 join 前去除两侧空白。

验证时还发现 PaySim 的实际 ZIP 包含 macOS 资源文件，并且 PaySim 原始 schema 没有 timestamp；这两个实际兼容性问题也已修复。

## 自动化验证

- `uv run pytest`：38 passed
- `uv run ruff check .`：通过
- `uv run ruff format --check src tests`：通过
- `git diff --check`：通过

## 后续建议

- 新增数据集时，优先确认原始来源、许可证和可靠 Hugging Face 仓库，再新增一个轻量适配器。
- 复用 `Dataset`、`DatasetMetadata`、`HuggingFaceDownloader` 和 `clean_lazy_frame`，不要为单个数据集重复实现下载与清洗框架。
- 新适配器至少应有 metadata、下载路径、LazyFrame 交易读取和合成小文件测试。
- 如果需要新的图语义，应继续扩展独立 graph builder，而不是把图构建逻辑塞进 dataset adapter。

## Temporal transaction graph data module

位置：`src/amlgraphx/data/`

- canonical transaction schema 的实现已从 `datasets/schema.py` 移至
  `data/schema.py`；`datasets` 继续导出 `normalize_transactions()`，旧模块保留轻量兼容导入。
- `TransactionGraphDataModule` 按“完整事务图 → 时间诱导切分 → split 内滑动窗口”组织数据。
- `split_transaction_graph()` 使用半开时间区间建立 train、validation 和 test
  诱导子图，并删除跨 split 的边。
- `sliding_snapshots()` 支持独立的 `window_size`、`stride` 和
  `drop_last`，窗口使用 `[start_time, end_time)` 语义。
- `GraphSnapshot.edge_index` 使用 PyG 风格的 `[2, E]` 局部节点索引，不构造
  dense adjacency matrix；节点和边属性继续保留为 Polars 表。
- 新增 temporal split、跨区间边隔离、滑动窗口、稀疏边索引和配置校验测试。
- 自动化验证：`42 passed`，Ruff lint 与 `src tests` format check 通过。
- 真实数据验证使用独立临时目录并在完成后删除：PaySim 为
  `6,362,620 / 56`（节点/边），IBM HI-Small 为
  `5,078,345 / 2,176,494`；两个数据集均完成 split 和 snapshot smoke test。

## 双语代码注释与 Polars 说明

位置：`src/amlgraphx/graph/graphs.py`、`src/amlgraphx/data/`

- 为账户图、交易图、schema 统一和 temporal snapshot 流程补充中英文模块说明、
  类/函数 docstring 及关键算法注释。
- 在实际使用位置解释了 `pl.col`、`with_columns`、`filter`、`select`、
  `join`（包括 `semi`/`inner`/`left`）、`unique`、`coalesce`、`concat_str`、
  `collect_schema` 和 `LazyFrame.collect()`，并加入小例子。
- 未改变运行逻辑；验证结果为 `42 passed`，相关 Ruff 检查和
  `git diff --check` 通过。

## Native tabular graph features

位置：`src/amlgraphx/tabular/`、`rust/tabular/`

- 新增 `amlgraphx.tabular.GraphFeaturePreprocessor`，提供 SnapML 风格的
  `fit`、`partial_fit`、`transform`、`fit_transform`、`get_params` 和
  `set_params` 接口；输入为
  `[edge_id, source_id, target_id, timestamp, ...numeric_features]`。
- 图状态是带时间窗和最大边数淘汰策略的有向多重图；重复的 active edge ID
  与 SnapML 一样会被忽略，时间窗下界使用排他语义。
- 支持 fan in/out、degree in/out、scatter-gather、temporal cycle、长度受限
  simple cycle，以及四个端点/方向的 account statistics。Python 层额外提供
  `transform_causal()`：逐行处理已排序事件，避免普通批处理内的未来可见性。
- Rust 后端使用每个实例私有的有界 Rayon 线程池：图插入/淘汰串行，特征行在
  不可变图状态上并行计算；没有全局 worker pool、mutex 或共享可变输出缓冲。
  这保持结果顺序和确定性，并避免锁顺序、死锁和跨实例状态污染。
- 小型确定性 fixture 与随机简单多重图无关的 batch 对齐 SnapML 1.17.2；覆盖
  空 batch schema、时间淘汰、重复 edge ID、严格因果模式、串行/并行一致性和
  两个 Python 线程并发的独立实例。
- Rust `cargo test` 为 5 passed，Python 全套测试为 50 passed；Ruff、Rust fmt
  和 Clippy（warnings-as-errors）均通过。
- 用论文的配置（128 行 batch、scatter-gather 为 6 小时、其余模式为 1 天、
  vertex stats 使用 timestamp 与 amount）对真实 PaySim、IBM HI-Small、
  IBM LI-Small 各执行 512 条、4 个 batch 的 smoke test，三者均返回
  `(512, 182)` 且所有数值有限。真实 ZIP、解压数据和缓存均在 `/tmp` 临时目录
  中使用后删除。

## GFP paper / SnapML compatibility review

位置：`rust/tabular/`、`tests/tabular/test_tabular_graph_features.py`、
`examples/graph_feature_preprocessor_ibm_aml.py`

- 通过 MarkItDown 审阅 GFP 论文、IBM Z AML 参考流水线，以及 venv 中 SnapML
  1.17.2 的 `GraphFeaturePreprocessor` 包装层。确认公共 API、128 行 batch、
  预热 `fit`、动态多重图和“写入串行 / 不可变图并行读取”的总体设计一致。
- 修正了与 SnapML 的三个可复现边界差异：fan/degree 对等时间戳的并发前缀、
  pattern window 按候选事件而非 batch 最大时间戳滑动，以及跨 batch 同时刻事件
  只作为历史图状态而不重复发射模式；账户 ratio 采用 SnapML 的 `degree / fan`。
  新增三个基于 SnapML 的确定性回归测试，tabular 测试现为 11 passed。
- 发布一个端到端的中英双语注释示例：下载 IBM HI-Small、惰性加载 canonical
  transactions、统一账户 ID、GFP history warm-up 和 128-row transform batch；
  严格因果 `transform_causal()` 的速度/泄漏权衡也在示例中说明。
- release 实测（4,000 条高连接度交易、fan+degree）：1 worker 4.0224 s，4 workers
  1.0100 s（3.98x）；每实例 Rayon pool 的 OS 线程数同时增加，验证 native 多线程
  实际生效。最终验证：Rust `cargo test` 5 passed、Clippy `-D warnings` 通过、
  Python 全套 53 passed、Ruff check 通过、`git diff --check` 通过。

## Full graph chronological node masks

位置：`src/amlgraphx/split/temporal.py`、
`examples/paysim_transaction_graph.py`

- 新增 `TemporalNodeMasks` 和 `build_temporal_node_masks()`，在一张完整的
  `TransactionGraph` 上按半开时间区间生成 PyTorch boolean masks，不删除节点或边。
- 保留原有 `TemporalSplit`、`apply_temporal_split()` 和
  `split_transaction_graph()` 的独立诱导子图行为，避免改变已有协议和兼容性。
- example 已从 PaySim 改为 IBM HI-Small，并展示完整图、chronological masks 和
  snapshot；支持传入临时 `cache_dir` 以便可重复验证和清理数据。
- 真实数据验证：IBM HI-Small 为 `5,078,345 / 7,853,196`、IBM LI-Small 为
  `6,924,049 / 14,149,999`（节点/边，`edge_delta=4 hours`）；两个数据集的 mask
  均覆盖全部节点且互不重叠，临时下载目录均已删除。
- 更新后的 HI-Small example 使用临时缓存真实运行成功，数据已删除。
- 最终 Python 验证：`54 passed`；Ruff check、format check 和 `compileall` 均通过。

## Native parallel transaction graph construction

位置：`rust/graph/temporal_edges.rs`、`rust/graph/mod.rs`、
`src/amlgraphx/graph/graphs.py`

- `TransactionGraph.from_transactions()` 保持公共 API 和 Polars schema 不变，
  但 temporal successor matching 与 edge position emission 已改为始终调用私有
  Rust kernel；没有 Python fallback、backend selector 或逐行 PyO3 调用。
- Python/Polars 继续负责字段解析、清洗、时间排序和共享 categorical account code；
  Rust 一次接收 contiguous `u32/u32/i64` 数组，并返回三条 contiguous `i64`
  edge arrays。时间语义保持 `(current_time, current_time + delta]`，同时间交易不连边，
  上界包含，输出顺序确定。
- kernel 使用进程级有界 Rayon pool；输入在释放 GIL 前复制，worker 只读共享索引并写入
  自己的 chunk-local vectors，最后按 chunk 顺序合并。小于 4,096 行时走串行 kernel，
  避免并行调度成本；没有 Mutex、RwLock、channel、atomic、unsafe 或手动线程生命周期。
- 修复测试发现的极大 `delta` 中间加法溢出：使用 `i128::saturating_add` 并截断到
  `i64::MAX`，避免 worker panic；PyO3 边界仍使用 `catch_unwind` 将意外 panic 转成
  `RuntimeError`。
- release benchmark：100 万节点/999,999 边 native kernel，4 workers 中位数
  `0.069249 s`，1 worker `0.163123 s`（约 2.36x）；20 万节点/399,898 边完整
  graph API 为 `0.223968 s`，等价 Python reference 为 `0.975437 s`（4.36x）。
- 全量真实验证（`delta=4h`）：IBM HI-Small 为
  `5,078,345 / 7,853,196`（节点/边，11.109 s），IBM LI-Small 为
  `6,924,049 / 14,149,999`（16.004 s）。两次下载均使用独立 `/tmp`
  `TemporaryDirectory`，退出后断言目录已删除。
- 新增 Rust temporal boundary、overflow、validation、determinism 测试，以及 Python
  native/reference 等价、空 edge schema、错误映射和 4 个 concurrent callers 测试。
  最终验证：Rust 9 tests passed，Clippy `-D warnings` 通过，Python 58 tests passed，
  Ruff lint、相关 format check 和 compileall 通过。

## IBM graph thread-scaling experiment

实验条件：64 logical CPUs、约 753 GiB available memory；四个变体各下载一次，
随后每个线程数在独立 Python 进程中重新扫描同一份数据。`delta=4h`、
`POLARS_MAX_THREADS=64` 固定，`OMP_NUM_THREADS=MKL_NUM_THREADS=1`，只改变
Rust Rayon 的 `RAYON_NUM_THREADS`（1、2、4、8、16、32、64）。每个条件执行一次
完整 `build_transaction_graph()`，所以结果适合扩展性判断，不应当解释为严格统计中位数。

| variant | 1 thread | 2 | 4 | 8 | 16 | 32 | 64 | best speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HI-Small (7,853,196 edges) | 12.450s | 12.102s | 11.661s | 11.284s | 11.253s | 11.074s | 11.156s | 1.12x @32 |
| LI-Small (14,149,999 edges) | 17.717s | 16.756s | 16.509s | 16.726s | 16.435s | 15.648s | 15.843s | 1.13x @32 |
| HI-Medium (168,731,526 edges) | 104.386s | — | 96.199s | 92.170s | 92.073s | 88.973s | 88.980s | 1.17x @32 |
| LI-Medium (164,698,987 edges) | 100.411s | — | 87.502s | 88.023s | 89.717s | 89.646s | 86.074s | 1.17x @64 |

- Medium 构图峰值 RSS 约为 26.4–29.5 GiB；64 线程相对 1 线程约增加
  9–10%，没有出现无界线程或内存失控。所有线程数的节点/边计数完全一致。
- 端到端最佳线程数没有稳定地随 CPU 数量增加而增加：Small 在 32 附近平台，
  HI-Medium 在 32 附近平台，LI-Medium 的单次测试 64 最佳。Rust edge kernel
  的并行收益被 CSV 读取、Polars 清洗、排序、categorical 编码和结果物化部分稀释。
- 实用默认建议为 `RAYON_NUM_THREADS=32`；如果 LI-Medium 类负载更常见且内存余量
  足够，可单独测试 64。设置必须发生在 Python 进程启动前，例如
  `RAYON_NUM_THREADS=32 uv run python examples/paysim_transaction_graph.py`。
- 四个实验均使用临时目录 `/tmp/amlgraphx-thread-small-*` 或
  `/tmp/amlgraphx-thread-medium-*`，实验结束后目录已删除。

## Account temporal representations and PyG interoperability

位置：`src/amlgraphx/graph/temporal/`、`src/amlgraphx/graph/pyg.py`、
`examples/account_graph_representations.py`

- `prepare_graph()` 现在完整支持 account-as-node 的 time-aware static、snapshot
  和 event stream。static/snapshot 每笔交易仍是一条独立有向边，金额、标签、
  时间和数据集特有字段全部保留；snapshot 使用边时间的半开窗口，不聚合平行边。
- `examples/ibm_transaction_graph.py` 现在从同一份 IBM HI-Small canonical
  transactions 展示三种 temporal mode：transaction-node static、transaction-node
  daily snapshots，以及自然 account-level event stream；同时明确 transaction-node
  event stream 仍因 node-arrival 语义未定义而不支持。
- 新增 `AccountEventStream`，按时间稳定排序交易事件并保留完整 Polars 事件表；
  transaction-as-node event stream 因需要额外 node-arrival 语义而继续显式拒绝。
- 检查当前 venv 的 PyG 2.8.0 源码后确认不需要自定义子类：`Data` 原生接收
  `edge_attr`、`time` 和任意 `**kwargs`，`TemporalData` 原生提供
  `src/dst/t/msg`。`to_pyg_data()` 统一转换 `AccountGraph` 与
  `TransactionGraph`，使用标准 `Data.edge_time` 自定义属性；
  `to_pyg_temporal_data()` 返回标准 `TemporalData`。
- PyG 特征列必须由研究员显式选择并为数值类型，避免隐藏的类别编码或归一化；
  Polars `Duration` edge feature 会转换为秒。字符串 ID 与完整原始特征继续留在
  AMLGraphX 的 Polars graph/stream 对象中。
- 合成验证：Python 全套 `64 passed`，包含 account 三种表示、两种 node type 的
  `Data`、event stream 的 `TemporalData`、edge feature/time、PyG Batch 和类别字段
  显式拒绝测试。
- IBM 全量真实 smoke test（`edge_delta=4h`、snapshot `bin_size=stride=1 day`）：
  HI-Small account graph `515,080 / 5,078,345`、首个 account snapshot
  `437,065 / 1,114,921`、transaction graph `5,078,345 / 7,853,196`、首个
  transaction snapshot `1,114,921 / 488,435`；LI-Small 对应为
  `705,903 / 6,924,049`、`599,154 / 1,524,807`、
  `6,924,049 / 14,149,999`、`1,524,807 / 741,009`。两个数据集的 static、
  snapshot、event stream 与 PyG tensor shape 全部通过。
- 真实数据使用 `/tmp/amlgraphx-ibm-small-representations-*` 临时目录；测试结束后
  已确认目录不存在，没有保留下载数据。

## PR #4 review follow-up

- `snapml` 只用于测试中的 parity oracle，已从运行时依赖移动到 `dev` dependency
  group，普通安装不再受其平台 wheel 可用性限制。
- GFP vertex statistics 现在按 `vertex_stats_tw` 截断；重复
  `vertex_stats_feats` 会被显式拒绝；严格因果转换要求输入时间严格递增，且必须晚于
  当前保留历史，避免从未来 state 读取特征。
- 交易图 native kernel 会拒绝无法由 `int64` 纳秒表达的 `time_delta`，而不发生
  overflow/wrap。
- `TransactionGraphDataModule` 的 train/validation/test snapshot 都会保留
  `edge_delta` lookback，并通过局部 `target_mask` 区分历史 context 与预测目标；
  原有 `split_transaction_graph()` 仍保留严格诱导子图协议。

## Research workflow package scaffold

位置：`src/amlgraphx/`

- 新增 AML/Fraud research workflow 的空包结构，覆盖 `baselines`、`features`、
  `metrics`、`evaluation`、`tuning`、`explain`、`tracking`、`training`、
  `experiments`、`sampling` 和 `nn`。
- `baselines` 预留 linear/tree/XGBoost/LightGBM/CatBoost 模块，`explain`
  预留 SHAP，`tuning` 预留 Optuna，`tracking` 预留 MLflow/TensorBoard。
- 本次只建立目录和占位文件，没有加入实现代码、公共导出或新依赖；现有
  `data`、`graph`、`tabular` 和旧的 `model` 目录保持不变。
- 补充类别不平衡研究结构：`sampling/imbalance.py` 预留通用采样和增强，
  `nn/models/imbalanced/` 预留 GraphSMOTE 与 PC-GNN；`baselines` 预留异常检测、
  PU learning 和 learning-to-rank，`training` 预留不平衡损失与 fine-tuning，
  `evaluation/stability.py` 预留 bootstrap 和重复运行稳定性评估。仍未加入实现、
  公共导出或依赖。

## Classical baseline dependencies

- 使用 `uv add` 将 `scikit-learn`、`xgboost`、`lightgbm` 和 `catboost` 加入运行时
  依赖，并同步更新 `uv.lock`。
- 当前环境已验证可导入：scikit-learn 1.9.0、XGBoost 3.4.1、LightGBM 4.7.0、
  CatBoost 1.2.10；XGBoost 已有第一个 baseline wrapper。
- 新增 `baselines.XGBoostBaseline` 作为第一个薄适配器示例：保留原生
  `XGBClassifier` 参数，默认 `eval_metric="aucpr"`，支持 `sample_weight`、
  验证集、概率预测、模型保存，以及显式开启的 `use_shap`/`explain()`；不在
  baseline 内实现采样、切分或指标逻辑。
- 新增 `baselines.CatBoostBaseline` 和 `baselines.LightGBMBaseline`，沿用同一
  契约：原生参数、`sample_weight`、概率预测、模型保存，以及显式开启的 SHAP
  `explain()`；各库的原生训练实现仍由对应第三方包负责。
- 使用 `uv add` 将 `shap` 0.52.0 和 `mlflow` 3.15.2 加入运行时依赖并同步
  `uv.lock`；`explain_tree_model()` 已提供 SHAP TreeExplainer 薄封装，MLflow
  tracking 模块仍等待后续实现。

## Public documentation foundation

位置：`docs/`、`.gitignore`

- 新增面向用户的 Sphinx + MyST + Furo 文档：安装、quickstart、核心图与时间语义、
  数据集契约、研究工作流和公共 Python API 参考。
- 文档只呈现稳定的 Python 用户接口；私有实现与尚未实现的 workflow scaffold 不作为
  可用功能宣传。
- 修复 MyST Markdown parser 配置、Google-style docstring 解析、toctree 完整性和
  API 重导出重复索引；`docs/` 源文件已取消忽略，只有生成的 `_build/` 保持忽略。
- 验证：`uv run sphinx-build -W -b html docs docs/_build/html`、
  `uv run ruff check docs/conf.py` 和 `uv run ruff format --check docs/conf.py`
  均通过；构建产物已移至系统回收站。
