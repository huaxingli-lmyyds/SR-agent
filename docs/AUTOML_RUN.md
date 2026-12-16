# 预算约束 AutoML 使用说明

当前支持 SpeechBrain ECAPA 的预训练直接评估、部分微调、全量微调和从头训练。编排器选择数据方案、训练配方、局部 HPO、独立种子复验或停止。局部 HPO 在冻结方案内调整数值参数。部分微调默认只解冻 `fc`，可选模块见 `agent/models/adaptation.py`。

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

模拟入口生成小型多说话人、多会话音频，运行真实数据发布、清单校验、预算、LangGraph、子进程和确认路径。训练及 LLM 回复使用确定性模拟器，所有结果标记 `synthetic=true`。默认允许局部 HPO，示例配置把筛选和完整更新数缩为 1 和 2。只检查智能体组可加 `--groups expanded_agent --matched`。只检查外层可加 `--no-local-hpo`。模拟分数不能用于性能结论。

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

`unknown` 表示尚未完成预训练数据与验证、测试身份的重叠审查。完成审查后再声明 `disjoint`，已知重叠 `overlap` 会被入口拒绝。验证 YAML 已显式对齐训练侧的 Fbank 上下文和差分设置。若旧清单特征签名不一致，用同一份权重和当前验证 YAML 导出新清单，更新 JSON 的 `initialization_manifest` 并新建运行目录。保留旧文件用于历史实验复现。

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
| `decision_settings.enable_hpo` | 仅对已成功训练并通过验证的方案开放局部 HPO，编排器可选择先比较其他方案 |
| `decision_settings.enable_replication` | 可用搜索种子加 30000 复验普通训练方案，也可设置独立的 `replication_seed`。同一方案按不同搜索种子的验证均值排序，重放不重复计数 |
| `decision_settings.specialists` / `max_advice_rounds` | 数据、训练两个角色分别给出可执行建议，默认最多咨询三轮。编排器可不采纳 |
| `training.hpo.controller_mode` | 默认 `inherit`。智能体组继承 `llm`，也可显式用 `rule` 或 `fixed`。固定对照组始终禁用内部 LLM |
| `training.hpo.rung_updates` | 正整数严格递增，最后一项必须等于完整更新目标。相同数据清单，每次晋级独立从头启动同一适配方案 |
| `training.hpo.max_studies` / `initial_trial_count` / `candidate_batch_size` | 每个局部 Campaign 的 Study 上限、每个 Study 的初始候选数和每批生成数 |
| `training.hpo.sampler` / `sampler_config` | 起始搜索器及其配置。默认 TPE 的启动样本数为 2，换其他搜索器时应移除 TPE 专用配置 |

新数据的完整划分由数据智能体自动生成，无需先手写 pairs TXT。若需固定官方测试集或已有人工划分，先通过 [新数据集接入说明](NEW_SPEAKER_DATASET.md) 提供完整 split 标签并发布数据；不要把自动划分的结果当成官方 VoxCeleb 测试协议。

3. 示例配置采用三卡、全局 batch_size=72。在服务器上运行（调整显卡、配置路径与预算）：

```bash
CUDA_VISIBLE_DEVICES=2,3,4 PYTHONUNBUFFERED=1 python -u \
  scripts/experiments/run_automl_benchmark.py \
  --config configs/experiments/automl_ecapa.json \
  --seeds 11 \
  --output-dir experiment_results/automl_ecapa
```

## GPU 数量与并发

`--gpus N` 使用前 N 张可见卡，`--gpus visible` 使用所有可见卡。省略时使用 JSON 中的卡号。示例三卡训练 YAML 的批量和训练步数由 AutoML 参数控制。八卡分为两个四卡 Trial 的命令如下。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -u scripts/experiments/run_automl_benchmark.py \
  --config configs/experiments/automl_ecapa.json \
  --data-folder datasets/new_speakers --gpus 8 --hpo-gpus-per-trial 4 \
  --groups expanded_fixed expanded_agent --matched --seeds 11 \
  --output-dir experiment_results/automl_8gpu
```

只在局部 HPO 期间拆分卡池，并发数受可见卡数、每 Trial 卡数和候选批次共同限制。普通训练与独立确认使用全部选中卡。全局批量 72 在八卡时每卡 9，四卡 Trial 时每卡 18。若搜索批量，使用显式分类选项，每个值都要能被两种卡数整除。批量可整除仍需实测显存和收敛情况。单卡可用 `--gpus 1`，不传分池参数。

训练按实际卡数累计 GPU 小时，评估按单卡计。更改卡数时单次训练时限取原时限与按卡数反比换算时限的较小值。示例从三卡 7200 秒改成八卡是 2700 秒，分池后的 Trial 也遵守这一时限。先用专家组校准，避免校准不足导致超时。总墙钟时间包含准备、LLM、停机和恢复等待。

自动选卡先通过 `--prepared-data` 固定发布目录，对不同卡数分别跑 `--groups expert_fixed --seeds 11`。随后用以下选项替换固定卡数，运行目录必须另选。

```bash
--gpus agent --gpu-goal gpu_hours --prepared-data /data/published \
  --gpu-profiles /runs/calibration_3/runs/expert_fixed_seed_11/automl \
                 /runs/calibration_8/runs/expert_fixed_seed_11/automl
```

`--gpu-goal seconds` 优先缩短耗时。`--gpus rule` 直接按目标选取。校准检查数据协议、权重文件、训练配置、种子、硬件型号和时间余量。缺少可用测量时拒绝猜测。模型回复无效时退回规则。全组只选择一次，选择依据在 `gpu_selection.json`，恢复时复用原选择。需要完全无 LLM 的对照时请指定固定卡数或 `rule`。

真实 LLM 组使用现有 `.env` 配置；固定组不调用 LLM。LLM 未连接、超时或格式错误时回退为确定性决策，结果中的 `llm_fallbacks` 会显示。大量回退不能作为“LLM 优化有效”的证据。

## 一次搜索怎样执行

1. 数据智能体发布独立划分。全量、随机半量、覆盖优先半量和短录音优先半量共享划分。后两种轮流覆盖说话人及会话，`short_half` 在会话内先取较短录音。示例要求这两种方案覆盖全部训练说话人和至少 90% 会话，未达标的方案记录原因后跳过。
2. 示例从预训练评估和全量数据部分微调开始。数据智能体在同一适配方式和配方下比较清单，训练智能体在相同清单下选择改变适配方式、单项配方或数值搜索。两者接收验证指标、短语音错误、实际成本、历史建议结果和可用预算。建议可弃权。
3. 编排器在可执行动作中选择。优先重放已生成 checkpoint 的失败验证。最近三次成功验证都没有超过此前最佳值时，诊断模块标记停滞供决策参考。重复故障保护和总预算独立生效。
4. 选中局部 HPO 时，可按剩余额度选一轮或最多可负担的完整 Study。示例每轮 4 个候选分两批，先各训练 1000 次更新，再选 1 个独立训练 4000 次更新。第二批可使用第一批反馈。最多两轮，共 8 个初始候选和 2 次晋级。最后一档结果才进入跨方案比较。目标达成、策略停止或余量不足会减少实际执行数。旧配置 `hpo_trials` 保留单轮单阶段语义，使用新配置时删除旧字段。
5. 搜索上限外预留独立确认和最终测试所需额度，这些额度仍计入总预算。最后只对锁定产物执行测试。测试结果不会交给决策智能体。

## 对照与结果

五组分别为 `pretrained`、`expert_fixed`（全量数据/全量微调）、`expanded_fixed`（扩展菜单/固定调度与局部搜索）、`expanded_agent`、`expanded_agent_no_diagnosis`。后三组允许相同方案与资源，总预算相同；固定基线遵循预定顺序，LLM 可重新选择下一动作。专家与预训练组有意限制能力范围。使用 `--groups` 可选择子集，`--seeds` 指定配对运行种子。

可选 `balanced_rule` 先比较适配方式再比较数据，`uniform_random` 按种子从可执行动作中抽样。`agent_coordinator` 仅开启编排 LLM，`agent_data` 再加数据建议，`agent_training` 再加训练建议及 HPO 控制。后两组分别相对编排组增加一个角色。`--matched` 统一扩展组的初始观测，去掉目标阈值和外层自愿停止选项，仍保留资源边界和内部 Campaign 决策。相同上限不保证实际支出相等。比较达到目标的时间时应保留目标，省略 `--matched`。

`results.csv` 和 `results.json` 保留每个计划运行。关注确认 EER、minDCF、交付率、GPU 小时、墙钟时间、验证重放及 LLM 回退。另看 `hpo_studies`、`hpo_failures` 和 `hpo_llm_boundary_decisions`。系统可能在局部 HPO 失败后仍用已有模型成功交付。提案数、采纳数与 `proposal_outcomes` 分开记录，`improvement` 为正表示验证表现改善。HPO 可能花费更多计算，单条差值不能证明因果收益。人工干预和避免的训练小时仍需单独测量。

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

若局部 Campaign 已建立阶段账本，恢复时沿用相同的外层授权、原始截止时间和内层实验记录。若无法唯一识别原 Campaign，则拒绝重新发起训练。无法核实成本的中断可能按预留上限计费。改变预算、冻结方案或验证 YAML 时请创建新运行。

## 服务器待验收

- 真实本地 ECAPA 初始化与 scratch/全量/部分微调各运行少量更新，核对参数变化、类别头、BN 与归一化状态。
- 单卡与三卡/八卡 DDP：核对每卡实际批量、优化器更新数、冻结层、checkpoint、GPU 小时与超时终止。
- 使用真实噪声/RIR、S-Norm 与不同音频长度核对准备缓存、显存峰值和验证结果。
- 在训练结束/验证前、进程落盘/总账提交之间注入中断，核对产物重用与费用；长时 GPU 中断和内层 Campaign 的完整训练状态恢复需单独验收。
- 真实 LLM 严格结构回复、故障回退、有效行动比例；同空间同预算多种子实验检验收益，不能用模拟通过代替优化有效性。

后续重点是学习动作成本与收益的不确定性、依据分组错误生成更有区分力的受控实验，并增加故障诊断的反事实评估。第一版使用有限可执行菜单，尚未让 LLM 任意生成新模型架构或修改训练代码。
