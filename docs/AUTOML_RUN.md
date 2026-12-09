# 预算约束 AutoML 使用说明

第一版支持 SpeechBrain ECAPA：预训练直接评估、部分微调、全量微调、从头训练。外层编排选择数据/训练方案、局部 HPO、复验或停止；内层 HPO 在一个冻结方案内调整 lr、margin、weight_decay、batch_size，继续使用已有 Trial/Study/Campaign 框架。部分冻结默认只解冻 `fc`，可选模块见 `agent/models/adaptation.py`。

## 先运行无 GPU 验收

从仓库根目录执行，已安装项目依赖的 Python 环境即可：

```bash
python scripts/experiments/run_automl_benchmark.py \
  --simulate --seeds 11 \
  --output-dir experiment_results/automl_smoke

python scripts/experiments/run_automl_benchmark.py \
  --simulate --seeds 11 --resume \
  --output-dir experiment_results/automl_smoke
```

模拟入口生成小型多说话人/会话音频，使用真实数据发布、清单校验、预算、LangGraph 编排、子进程隔离和确认路径；模型与 LLM 响应由确定性模拟器替代，所有结果标记 `synthetic=true`。模拟 EER/minDCF **不能用于论文性能结论**。五组模拟默认关闭局部 HPO以缩短耗时；该路径另由 `test_automl_simulation.py` 的真实 HPO 调度/模拟训练集成测试覆盖。

## 准备真实实验

1. 将本地 ECAPA 权重放在版本库之外，目录至少包含 `embedding_model.ckpt`。使用有全局状态的归一化时，还需要对应 `normalizer.ckpt`。验证 YAML 的网络、特征和归一化应与权重一致。导出程序在 CPU 上实例化模型并严格加载权重，不训练、不下载权重：

```bash
python scripts/tools/export_model_artifact.py \
  --verification-config configs/verification_ecapa_vox1.yaml \
  --checkpoint /absolute/path/to/ecapa_checkpoint \
  --source "本地预训练模型及其训练数据说明" \
  --overlap-check unknown \
  --output local_models/ecapa/model_artifact.json
```

`unknown` 表示尚未完成预训练数据与验证/测试身份的重叠审查，不表示已证明独立。完成审查后再声明 `disjoint`；已知重叠 `overlap` 会被 AutoML 比较入口拒绝。特征表示、权重字节与归一化状态均进入产物契约。

2. 复制并修改 `configs/experiments/automl_ecapa.json`。示例预算是配置上限，不是测得的推荐最优预算，先用少量更新验证完整流程，再扩大。关键字段：

| 字段 | 含义 |
| --- | --- |
| `data_folder` / `preparation` | 原始语音和固定划分设置；目录可为 `speaker/session/*.wav` 或 `wav/speaker/session/*.wav`，自定义标签使用 `labels_csv` |
| `prepared_data`（可选） | 已发布的 `prepared_protocol.json` 所在目录；会验证原始划分与清单，不再重新分割 |
| `augmentation_folder`（可选） | 含 `noise/` 与 `rir/` 的原始目录，默认 `data_folder`；共享 CSV 在本次运行目录生成并复用 |
| `modes` / `data_policies` | 固定候选菜单；半量按整段录音总时长近似选择，报告与目标的差额及覆盖不可行原因 |
| `training.optimizer_updates` / `epochs` | 实际优化器更新目标与 epoch 上限；上限必须足以达到目标，否则明确失败 |
| `training.parameters.step_size` | 各数据方案共用的学习率周期，单位是优化器更新；示例 4000 次更新、半周期 2000 |
| `stage_limits` | 单次训练、验证的硬超时；估算准入额度按上限预留，按实际阶段成本结算 |
| `limits` | 一次系统运行的训练次数、验证次数、动作数、GPU 小时、墙钟时间总上限 |
| `confirmation` | 固定 top_k、独立种子和是否最终测试；CLI 按运行种子 s 派生确认种子 s+10000、s+20000 |
| `confirmation_reserve`（可选） | 可增大确认/测试预留，不能小于按上述硬超时算出的必要额度 |
| `decision_settings.enable_hpo` | 对成功方案提供固定搜索器的局部数值搜索；固定编排在一次方案探测后优先执行该局部搜索 |

新数据的完整划分由数据智能体自动生成，无需先手写 pairs TXT。若需固定官方测试集或已有人工划分，先通过 [新数据集接入说明](NEW_SPEAKER_DATASET.md) 提供完整 split 标签并发布数据；不要把自动划分的结果当成官方 VoxCeleb 测试协议。

3. 示例配置采用三卡、全局 batch_size=72。在服务器上运行（调整显卡、配置路径与预算）：

```bash
CUDA_VISIBLE_DEVICES=2,3,4 PYTHONUNBUFFERED=1 python -u \
  scripts/experiments/run_automl_benchmark.py \
  --config configs/experiments/automl_ecapa.json \
  --seeds 11 \
  --output-dir experiment_results/automl_ecapa
```

单卡：将 JSON `runtime_options` 设为 `{"device":"cuda:0","precision":"fp32","eval_precision":"fp32"}` 并调整全局 batch_size；CPU 使用 `device=cpu`。GPU 小时按训练占用的卡数乘以阶段时长累计，评估按单卡计。总墙钟限制包含准备、LLM、停机和恢复之间的时间。

真实 LLM 组使用现有 `.env` 配置；固定组不调用 LLM。LLM 未连接、超时或格式错误时回退为确定性决策，结果中的 `llm_fallbacks` 会显示。大量回退不能作为“LLM 优化有效”的证据。

## 对照与结果

五组分别为 `pretrained`、`expert_fixed`（全量数据/全量微调）、`expanded_fixed`（扩展菜单/固定调度与局部搜索）、`expanded_agent`、`expanded_agent_no_diagnosis`。后三组允许相同方案与资源，总预算相同；固定基线遵循预定顺序，LLM 可重新选择下一动作。专家与预训练组有意限制能力范围。使用 `--groups` 可选择子集，`--seeds` 指定配对运行种子。

入口为每个计划运行保留 `results.csv`/`results.json` 行，未执行与失败不会当作零分。主要观察确认 EER、确认 minDCF、有效交付率、首次达到验证目标的 GPU 小时、总资源消耗、验证重放成功数及 LLM 回退数。人工干预次数和“节省了多少训练 GPU 小时”尚未自动可靠测量，字段为 null，不推断为零。后者需要故障注入与同预算反事实对照。

每个 `runs/<group>_seed_<seed>/automl/` 包含：

| 文件/目录 | 用途 |
| --- | --- |
| `run.json` / `comparison_protocol.json` | 冻结输入、目标、单位（EER `[0,1]`、minDCF `×100`）、资源与确认约定 |
| `data_result.json` / `shared_assets/` | 数据智能体发布结果、训练/验证/测试清单、共享增强资产引用 |
| `plans/plans.json` / `plans/manifests/` | 训练前候选方案、实际选择清单和指纹、不可行方案原因 |
| `workflow.json` | 按 action_id 保存决策、来源、假设、实际运行和失败证据 |
| `actions/<id>/training_raw.json` / `training.json` | 原始训练结果及可恢复的模型产物；不依赖最终评估成功 |
| `actions/<id>/evaluation_raw.json` / `result.json` | 验证结果、有效配置、费用；局部 HPO 还包含独立 `hpo/` 子记录 |
| `budget.json` | 系统总账，按事件结算；子 HPO 是费用明细，不能再与总账重复相加 |
| `confirmation.json` / `delivery.json` | 独立种子确认与锁定产物；确认不足不生成交付锁 |
| `result.json` | 汇总、搜索曲线、确认/测试状态与资源；最终测试不进入智能体反馈 |

恢复使用原配置、原输出目录与 `--resume`。成功动作不重跑；有训练 checkpoint 的验证失败可以重放验证。worker 已落盘而控制器未提交的训练结果可重建产物引用。费用已落盘则按实际数值恢复；未能证明实际消耗的中断预留按上限保守计费并标记。硬预算已耗尽时不能通过恢复获得新额度。

内层 Campaign 仍有自己的恢复文件。外层中断若未形成可恢复的动作产物，会保守记录失败，避免自动重做昂贵训练；不要手工删除账本来重启原动作。需要增大预算或变更已冻结方案时创建新运行。

## 服务器待验收

- 真实本地 ECAPA 初始化与 scratch/全量/部分微调各运行少量更新，核对参数变化、类别头、BN 与归一化状态。
- 单卡与三卡/八卡 DDP：核对每卡实际批量、优化器更新数、冻结层、checkpoint、GPU 小时与超时终止。
- 使用真实噪声/RIR、S-Norm 与不同音频长度核对准备缓存、显存峰值和验证结果。
- 在训练结束/验证前、进程落盘/总账提交之间注入中断，核对产物重用与费用；长时 GPU 中断和内层 Campaign 的完整训练状态恢复需单独验收。
- 真实 LLM 严格结构回复、故障回退、有效行动比例；同空间同预算多种子实验检验收益，不能用模拟通过代替优化有效性。

后续重点是学习动作成本与收益的不确定性、依据分组错误生成更有区分力的受控实验，并增加故障诊断的反事实评估。第一版使用有限可执行菜单，尚未让 LLM 任意生成新模型架构或修改训练代码。
