# HPO optimization status

## Continuous optimization audit (2026-11-24)

1. Check the dataset handoff and frozen validation protocol before any training.
2. Verify recovery across Study boundaries, including an already-created successor,
   cumulative resource accounting and reuse of the saved decision.
3. Verify that promotion, search and orchestration decisions change execution
   through the normal public entry points. Exercise failures with local fixtures.
4. Check the equal-budget comparison entry points and document remaining hardware evidence.

### 2026-11-25 联调记录

**最终回归。** 在项目环境中运行全部单元与集成测试，834 项通过，1 项 POSIX 共享锁测试在 Windows 跳过。另行执行的双进程 CPU Gloo 测试通过，合计 835 项通过。五组实验预览得到 15 个运行，三控制器对照得到 9 个，逐项决策消融得到 12 个。真实 GPU 小时、VoxCeleb 验证性能和付费模型开销均待实际实验测量。

| 验收项 | 决策入口与执行边界 | 可核对的证据 |
| --- | --- | --- |
| 数据准备与交接 | 数据智能体基于音频清单和质量报告选择注册操作。执行器校验影响范围、验证与测试隔离及产物版本，再发布 `data_handoff`。 | `tests/unit/test_audio_preparation.py` 和 `tests/integration/test_prepared_data_system.py` 覆盖错误标签、重复音频、缓存损坏、重放和下游实际使用的目录。 |
| 低预算晋级 | HPO 在晋级前用同一 rung 的可比结果提出配对假设。调度器核验候选、证据和预留席位，把选中的父 Trial 写入子 Trial 谱系。 | `tests/unit/test_cross_stage.py` 核对实际子 Trial、失败对照、部分提交恢复以及后续聚焦的证据门槛。 |
| 批次间搜索 | 在剩余候选容量内采用限批搜索域，额度用完后恢复。TPE 使用当前预算、协议和范围允许的已完成观测。 | `study.json` 中的 `search_phases` 和 Trial 的 `provenance` 可以核对建议实际影响的候选。 |
| Study 间预算 | Campaign 从可行计划中选择继续、缩减或停止。执行器冻结确认协议，扣除确认额度并检查 GPU 小时和墙钟上限。 | `tests/integration/test_hpo_campaign_control.py` 覆盖缩减、停止、控制器隔离和重放。`tests/integration/test_managed_execution.py` 核对确认种子、实际训练次数、记账及锁定模型。 |
| 编排与故障处理 | LangGraph 按依赖选择任务。只有存在多种合法执行顺序时，协调器才咨询模型；改变顺序需要提供依据并包含所有原任务。校验失败时按原顺序派发。 | `extensions.orchestration.advice` 记录计划处置，`task_results` 记录实际派发。默认的数据准备 → HPO 流程只有一种顺序。`tests/unit/test_version_plan11.py` 和 `tests/integration/test_complete_system.py` 覆盖依赖、非法计划、调用成本与上游失败。 |

在仓库根目录执行下面的小规模验证可复查数据交接、晋级、跨 Study 恢复与成本记录。它使用本地小样本、FakeRunner 和模拟模型。

```bash
python -m pytest -q tests/integration/test_prepared_data_system.py tests/integration/test_hpo_campaign_control.py tests/integration/test_managed_execution.py
```

**从数据到训练。** 数据处理智能体发布 `data_handoff`。HPO 校验上游质量结论、消费路径与准备产物的身份。直接向 HPO 提供已准备目录也会自动绑定该目录的验证配对和训练排除文件。启动时校验四份 CSV、三份配对/排除文件、音频哈希、说话人隔离和配对角色。每个 Trial 使用相同的冻结协议。普通原始数据路径仍须提供验证配置、验证配对及覆盖验证和最终测试说话人的训练排除文件。

**从 Study 到 Campaign。** 新建的多 Study Campaign 保存初始搜索预算、随机种子和每个 Study 已采用的启动计划。编排器恢复时从实验记录读取数据集和主指标，并保留后续节点需要的其他依赖。HPO 在同一个资源账本锁内定位已创建的后继 Study，恢复未执行完的训练和评估，读取上一个边界决策，并继续使用剩余额度。最终确认预留耗尽搜索额度时直接结束搜索。单 Study 恢复仍可独立使用。旧多 Study 记录若缺少冻结的搜索请求，可以恢复已有 Study，无法可靠还原后续搜索设置。

从仓库根目录恢复（LLM 控制的 Campaign 同时传入 `--enable-llm-advisor`，模型、实现和 runner 应与原实验一致）：

```bash
python main.py --output-dir "$RUN_ROOT" --hpo-experiments-dir "$RUN_ROOT/hpo" \
  --resume-experiment-id "$SEARCH_EXPERIMENT_ID" --resume-campaign
```

**最终确认。** 只从达到冻结最终预算的配置中选择候选。候选不足时按实际数量确认。确认阶段使用配对的新种子，各配置在相同种子上重复；已有确认记录若绑定了会覆盖独立种子的旧运行参数，恢复时会拒绝将其用于排名。搜索最佳观测、最终确认均值和导出模型单次指标分别记录。

**效果验证。** `configs/experiments/controller_comparison_vox1.json` 提供 fixed、rule、llm 三组和三个配对种子。三个控制器从相同的 TPE + Successive Halving 出发，共用验证协议、候选空间、分阶段额度与最终确认规则。LLM 组启用跨阶段验证；该设计估计整套决策机制的作用。单个决策的贡献仍需分别关闭晋级干预、批次聚焦和跨 Study 调整后验证。

```bash
python scripts/experiments/run_hpo_optimization_comparison.py \
  --request configs/experiments/controller_comparison_vox1.json \
  --output experiment_results/controller_comparison
```

默认仅预览。正式实验先复制 JSON，绑定实际数据目录、可运行的训练/验证 YAML 和排除文件，并填写获准的每组 `max_gpu_hours` 与 `max_wall_seconds`，再使用同一命令加 `--execute` 并选择新的输出目录。两个时长配置默认留空。每个种子和控制器有独立目录；9 个运行各自可用最多 39 次搜索训练与 6 次确认训练。最终按相同种子对比 `comparison.json` 的 `confirmed_mean`、GPU 小时和墙钟时间；确认未完成时保留缺失值。资源账本记录各阶段实际用时、失败及重试，也记录 HPO 模型请求、提供方返回的 token 数和缺失使用量。货币成本需结合实际账单核对。任何验证结果都不得作为最终测试反馈继续搜索。

**已验证的执行行为。** FakeRunner 覆盖原始音频准备 → 两级 SHA 晋级 → minDCF 选优 → 从首个实验 ID 恢复 Campaign。模拟 LLM 的缩减决策将后继 Study 从 4 次训练降到 2 次，重复恢复没有增加请求或训练。进程级假执行器用检查点中的种子验证了 2 次搜索和 6 次配对确认。以上使用小样本，真实 VoxCeleb 的验证性能及达到目标所需 GPU 小时仍待等预算实验。

**数据并发。** 复现了同一输出位置的两个筛选任务互相覆盖预览清单，先执行的任务报告 2 个样本，实际只发布 1 个。现在每次预览有独立清单，执行前核对筛选条件和选中音频的大小、修改时间，发布前校验实际文件数。同名派生输出使用独立路径，完成写入后才对下游可见。同一个 LangGraph 数据工作流实例可并发处理不同数据集，节点从本次运行状态读取所属数据与方案。

**本轮回归。** 单元和集成测试合计一次运行 799 项通过、1 项 POSIX 锁测试在 Windows 跳过。双进程 CPU Gloo 通信测试在沙箱外单独通过。后续数据并发改动的相关测试 83 项通过。模拟三组控制器的比较命令也完成了一次实际执行，只有 LLM 组记录了请求，格式错误的回复进入回退，token 计数与模拟提供方一致。

**原始音频缓存。** 数据处理智能体按源目录、音频字节、相对路径、说话人、会话、准备参数和处理库版本定位 `_prepared_cache` 条目。相同条目的写入串行，发布前仅生成私有目录。重复任务验证已发布的音频和协议后复用。中断发生在产物就绪和索引发布之间时可重建索引；发现损坏时另建一代，已有实验的引用路径保持可追踪。测试覆盖并发准备、保持文件长度和时间戳的内容变更、参数变更及中断。命中仍需读取源文件和产物进行完整性校验，真实网络盘的耗时待测。

直接把既有 VoxCeleb 目录交给原生 SpeechBrain 配方时，应使用不可变的语料目录。该配方的 CSV 缓存按目录、协议内容与准备参数定位；原地替换 WAV 的内容无法获得和已发布数据版本相同的检测保证。更新语料请使用新版本目录。需由系统核验音频字节时，使用数据智能体的准备与发布入口。

**共享实验索引。** 独立控制器曾在同秒创建同一个实验 ID，覆盖记录。现在每个实验根目录单独锁定 ID 分配、主记录合并和索引发布。下一次访问会修复中断的索引更新。多进程测试核对各自的实验记录、配置快照、历史索引和并发更新的字段。

**批次搜索。** 普通运行时复盘改变搜索空间时，关联的采样器、参数和候选队列仅用于下一批。每批至多生成 `candidate_batch_size` 个新候选，未配置时上限为 1。之后恢复之前的策略和未消费候选。范围为空时立即恢复并重新生成。可从 `study.json` 的 `search_phases` 检查额度、`region_end_reason` 和恢复阶段，从 Trial 的 `provenance.decision_id` 检查实际影响。旧 Study 未记录回退域的历史决策无法据此追溯恢复。

**决策消融。** 在相同的 3 个种子、TPE、晋级额度、数据和最终确认协议下，依次比较常规晋级、加入配对晋级、再加入临时聚焦、再加入跨 Study 预算选择。运行以下命令只预览 12 组计划。

```bash
python scripts/experiments/run_hpo_optimization_comparison.py \
  --request configs/experiments/controller_comparison_vox1.json --ablations \
  --output experiment_results/controller_ablations
```

配置真实协议和获准预算后，使用新目录并传入 `--execute`。相邻两组估计新增决策在已有机制上的增量作用。临时聚焦依赖配对晋级获得的跨阶段证据。报告每组实际触发、采纳及执行次数；若没有触发机会，该次运行不能证明该决策有效或无效。

**全流程时限与调用成本。** 编排开始时确定绝对截止时刻，数据准备、模型请求和 HPO 共用剩余时间。新建 Campaign 将截止时刻写入资源账本，恢复后沿用。数据处理中在扫描、哈希、缓存锁和逐条音频处理处检查时限；单个底层 I/O 调用或自定义同步插件可能在返回后才能检测超时。编排器保留超时任务已经生成的产物并阻断后续任务。启用模型时，本次编排目录的 `advisor_costs.json` 记录协调和数据处理的实际请求与 token；独立数据任务将该文件写入本次数据实验目录。HPO 请求与训练、评估、重试保存在 Campaign 账本。管理记录中的任务起止时间、总时长和子账本路径可用于复盘，避免重复累计墙钟时间。真实金额需核对提供方账单。

**验证协议。** VoxCeleb1 对照和消融配置在顶层声明 `heldout_test_pairs`。执行前核对训练排除文件同时覆盖验证与最终测试说话人，拒绝验证/测试说话人重叠。配对文件只在启动器中核对隔离范围和哈希，HPO 评估只接收验证协议。自定义原始数据未声明最终测试名单时，只能验证已提供名单的覆盖性。

普通 HPO 使用 `generate_hpo_validation.py` 生成的协议时，将 `hpo_validation_manifest.json` 与 `hpo_validation.txt` 保存在同一目录，训练排除文件使用 `training_exclusions.txt`。启动器接受经过校验的完整排除文件或覆盖同一说话人范围的扩展文件。旧版清单缺少排除文件哈希时，会校验原最终配对文件的哈希与成员。各入口对 Windows 路径分隔符的处理一致。直接对已有 HPO 运行做最终测试时，工具读取锁定赢家实际参加验证的 checkpoint，并验证测试说话人隔离；结果保存在 `metrics.test` 与 `extensions.heldout_evaluation`，保留搜索的协议、状态和最佳参数。

启用 Z/T/S-Norm 的声纹 HPO 使用已准备版本的训练 CSV，或按完整排除文件和固定划分种子生成 cohort。外部 cohort 需要有 `spk_id` 列，并与排除说话人集合不相交。自定义 cohort CSV 的哈希进入 Study 协议，旧归一化实验缺少该协议时需要新建 Study。关闭归一化后，验证只准备注册与测试 CSV。测试覆盖仅验证的输入、最终测试说话人被误放进 cohort、同名旧 CSV 更新和更改自定义 cohort 后的恢复。

**数据实验重放。** 同一实验 ID 的写入按目录加锁。已经发布的版本绑定了处理输入签名，相同请求在校验产物后返回原交接记录；同 ID 改变划分种子会被拒绝。新输入使用新实验 ID，跨 ID 的音频准备仍可命中共享缓存。旧发布记录缺少输入签名，或未准备的源目录只有不完整哈希时，需要新建数据实验。三个有状态智能体均拒绝对同一实例同时发起两次运行，并行控制器可使用独立实例。

**确认成本与实验读数。** 跨 Study 决策使用已完成同预算 Trial 的训练和评估开销。存在完整的最终阶段重训成本时，预算筛选会同时估算剩余确认次数的 GPU 小时与阶段时长。固定控制器亦能在下一完整计划挤占确认资源时结束搜索。估计不能保证新配置的实际耗时；缺少可比成本时，记录估计不完整并继续执行硬资源上限。最终赢家按 Study 主指标的配对种子均值确定，`comparison.json` 的 `confirmed_metric_means` 同时报告所有确认种子均有记录的 EER 和 minDCF。

**训练启动与复现。** 真实 SpeechBrain HPO 在首次训练前检查待评分配对同时含正负例，且标签与说话人目录一致。训练排除文件只用于提取成员，可以只含一类。全量 VoxCeleb1 训练 YAML 将数据划分种子显式固定为 0，各实验仍采用各自的模型训练种子。对噪声与 RIR 清单，所有 DDP rank 进入同一屏障，主 rank 在锁内复查并发布；双进程 CPU Gloo 测试特意延迟第二个 rank 到 CSV 发布之后，两个 rank 均完成后续训练控制。GPU 数据吞吐、多卡 NCCL 和真实作业被终止后的清理仍需在目标机器验证。

**真实实验验收。** 同预算比较使用相同的训练、验证、确认种子和额度。成本到目标实验另外在三个控制器的共享配置中预先写入同一 `context.target_value`（EER 使用 0–1 比例）；当前目标停止点在 Study 边界。用最终确认均值判定是否达标，对达标组比较含确认的总 GPU 小时和墙钟时间，同时报告未达标及资源耗尽的组。确认均值缺失时不能计作达标。尚待真实数据、GPU 和模型提供方账单验证这些收益。

对照运行中，某一组独立耗尽预算会写入 `comparison.json` 的 `budget_exhausted`，之后继续运行其他组。系统性故障会中止本次启动。命令退出码非零表示存在失败或未完成组；统计时保留这些行。五组基线可用下面的命令预检，实验组与消融使用独立输出目录。

```bash
python scripts/experiments/run_hpo_benchmark.py --dry-run \
  --config configs/experiments/five_group_ecapa_vox1_cross_stage.json \
  --data-folder datasets/voxceleb1 --validation-pairs result_v1/hpo_validation.txt \
  --test-pairs result_v1/veri_test2.txt --output-dir experiment_results/five_group_cross_stage
```

Existing P0 and pre-existing Campaign/cross-stage changes are retained. New protocols
remain opt-in. This document distinguishes implemented paths from acceptance evidence;
the complete hardware acceptance plan is **not yet complete**.

## Connected implementation

- Controller-owned tool preparation and result normalization surround immutable stage
  requests. Spawned workers execute raw runner calls and write isolated attempt/checkpoint
  artifacts and atomic stage results. Synchronous tools use the same execution logic.
- Trial batches execute through a bounded process pool; physical GPU assignments are
  disjoint, training may use DDP and evaluation uses one device. Results enter the scheduler
  in frozen candidate order. Stage IDs support replay and ledger settlement is idempotent.
- The resource ledger lock serializes controllers. Recovery verifies process creation time,
  terminates owned workers/descendants, then settles stages. Uncertain ownership blocks
  recovery. Completed durable results retain measured cost; unknown consumption is marked
  estimated and charged conservatively. A worker watchdog observes controller death.
- SpeechBrain saves per-rank recoverables, optimizer/scheduler, scaler, epoch, counters and
  Python/NumPy/Torch RNG at epoch boundaries. Continuation checks parameters, actual CSV
  digests, precision, world size and configuration. Incompatible startup restarts with a
  reason; errors after restoration begins fail the attempt. Persistent DataLoader workers
  currently disable continuation because their RNG state is not captured.
- Compatible continuation retains earlier evaluated checkpoint candidates. Validation top-k
  still requires every candidate to succeed before producing a comparable Trial result.
- Campaign confirmation reserves runs within the original training cap, uses independent
  fixed-configuration Studies and paired persisted fresh seeds, and reuses frozen training
  manifests. It does not feed search sampling. Reports distinguish search and confirmation
  results; incomplete confirmation has no ranking. A winning configuration is ranked by
  mean; its best observed seed provides the exported checkpoint.

## Configuration and preview

Context fragments (merge with existing runtime data/device options):

- `configs/experiments/hpo_p0_options.json`
- `configs/experiments/hpo_resume_options.json`
- `configs/experiments/hpo_parallel_options.json`
- `configs/experiments/hpo_full_options.json`

These are AgentTaskRequest context fragments, not a new CLI config-file format. GPU examples
use devices 0 and 1; adapt to the host. Do not combine gpu_pool with ddp_devices.

`main.py --dry-run` accepts the usual plan flags plus `--managed-execution`,
`--max-concurrent-trials`, `--gpu-pool`, `--gpus-per-trial`, `--promotion-training`,
`--confirmation-enabled`, `--confirmation-top-k`, and `--confirmation-seeds`.
It reports search/confirmation quotas, promotions, checkpoint evaluation cap and resources.
Effective protocol options persist; incompatible resume overrides are rejected.

## Comparison entry point

`scripts/experiments/run_hpo_optimization_comparison.py --request request.json --output results`
prints three plans without training. Add `--execute` to run isolated legacy, P0 and full
arms. Input contains `config_path`, `context`, `budget`, and optionally
`full_execution_options` and `enable_llm_advisor`. All arms receive the same budget.
Execution requires explicit `budget.max_gpu_hours`, existing data, verification config and
validation pairs. Config/pair hashes are frozen, and each arm has separate experiments and
memory. Output includes plans and structured workflow results with resource ledger links.
Do not interpret equal allowances as equal actual expenditure; check recorded costs before
comparing quality. No quality improvement or real benchmark result is claimed.

## Acceptance evidence

Tests use the project-local `.venv-hpo` environment. The existing global CUDA stack was
not modified. SpeechBrain 1.0.3 and test dependencies were added locally; Windows required
sentencepiece 0.2.0 for import compatibility.

- Real spawned-process end-to-end test: two search runs plus six confirmation runs;
  resume creates no duplicate training or confirmation and costs have 16 stage entries.
- Actual PyTorch/SpeechBrain checkpoint hooks: tiny deterministic CPU model, continuous
  versus segmented training, exact model parameter and learning-rate equality, restored
  epoch/update counters and RNG state. This is a state-continuity test, not a full recipe
  training smoke test.
- Real OS process tests: PID reuse protection, termination before recovery settlement,
  refusal on uncertain ownership, durable-result accounting and duplicate settlement.
- Full regression: **733 passed, 1 skipped** (POSIX-only file-lock test on Windows).
- Existing legacy, P0, checkpoint recovery, Campaign and CLI regression tests are retained.

Remaining acceptance work: full SpeechBrain training recipe continuation on real data,
GPU Trial isolation, single-Trial DDP restoration and DDP child failure cleanup, forced
Controller crash during active multi-GPU batches, and the fixed-data GPU-budget comparison.
One RTX 3060 Laptop GPU is visible and a CUDA tensor operation passed; multiple GPUs are not available. Fake-runner tests do not stand in for
these hardware checks. The plan is not marked fully accepted until they are completed.


## 2026-11-06: authoritative cost feedback and recoverable consultations

- New Campaigns create a ledger even without a numeric GPU/time ceiling. Resuming a
  legacy Campaign without a ledger retains legacy behavior; unknown historic cost is
  never reconstructed as a complete journal.
- HPOService loads a read-only, experiment/Trial-scoped projection of the ledger. Feedback,
  cross-budget evidence, Campaign cost estimates and decision effect reports share this
  source. Failed/retried stages and all checkpoint evaluations are included. GPU seconds
  sum allocated device time; summed stage durations are explicitly not parallel wall time.
- Missing/corrupt ledger reads and estimated/active stages retain incompleteness indicators.
  Legacy Trial durations remain readable with an explicit legacy source/completeness flag.
- Runtime strategy, cross-budget and Campaign-boundary consultations now persist bounded
  request attempts, errors and responses. Each consultation allows at most three application-
  level attempts (transport/SDK retries are separate). Saved responses are replayed without
  another advisor call. Interrupted unanswered requests may retry within the saved limit.
- Runtime proposal IDs deduplicate policy submission. The consultation's applied/rejected
  status is saved with the Study review and policy state. Exhaustion keeps deterministic
  fallback behavior and an explicit failure record. Old consumed records remain terminal.

Decision flow: frozen Study plan -> bounded candidate batch -> train/evaluate -> controller
commit + ledger settlement -> feedback analysis -> opportunity/evidence checks -> durable
advisor response -> deterministic approval -> future candidates -> measured decision effects.
Runtime changes may affect candidate sampler/configuration, search space, bounded proposals
and hypotheses. Active Study budgets, pruner, promotion quotas and reduction factor stay
frozen. Dedicated cross-budget actions use their reserved quotas. Campaign boundary choices
come from the deterministic feasible-plan menu and retain original total budget limits.

Validation for the 2026-11-06 change: **738 passed, 1 skipped** across tests/unit and
 tests/integration (Windows skips the POSIX shared-lock case). Added coverage verifies
ledger/feedback equality in process-based search and confirmation, failed/retried and
multi-checkpoint stage aggregation, Study isolation, unavailable ledger reporting,
transport retry, interrupted request recovery, saved-response replay and duplicate
proposal submission. Existing cross-stage/Campaign interruption tests now assert bounded
retry rather than permanent consumption. No real multi-GPU training claim is added.
