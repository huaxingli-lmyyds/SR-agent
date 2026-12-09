# 接入新的声纹数据集

数据处理智能体与独立准备命令共用 `agent/data_processing/preparation.py`。当前接入对象为带说话人标签的音频数据集，训练端继续使用 SpeechBrain 的声纹模型接口。

## 输入组织

支持 `speaker/session/audio.wav` 目录。存在 `wav/` 时默认使用该子目录，也可通过 `audio_subdir` 指定音频根目录。目录以 train、dev 或 test 开头时，需要清单明确说明说话人和划分。

任意文件布局可用 CSV 导入。以下列名可通过配置映射。

```csv
path,speaker_id,session_id,split
person001/visit1/a.wav,person001,visit1,train
person001/visit2/b.wav,person001,visit2,dev
person101/visit1/a.wav,person101,visit1,validation
person201/visit1/a.wav,person201,visit1,test
```

上表仅说明格式。实际验证集和测试集各需要至少两位说话人，每位至少两段去重后的有效录音，训练集至少两位说话人。

- `path` 相对于音频根目录。`labels_csv` 相对路径相对于数据集目录。
- 没有 `split` 列时，按固定种子分配互不重叠的训练、HPO 验证和最终测试说话人。只有一段录音的说话人保留在训练池。
- 有 `split` 列时，每行必须指定 train、dev、validation 或 test。也接受 hpo_validation、final_test。必须提供训练、HPO 验证和最终测试三个集合。已有成员划分会保留，比例配置仅用于自动划分。
- 未指定 dev 时，从训练说话人的会话中生成内部验证集。已有 dev 时使用清单指定的成员，dev 的说话人必须出现在 train 中。
- 默认按会话隔离 train/dev。缺少会话标签时将会话记为未知。确实需要按录音划分时显式设置 `dev_split_unit` 为 `utterance`，发布记录会保存这一选择。
- `cross_session_positive_pairs=true` 要求验证与测试说话人各有至少两个会话，并只生成跨会话正样本对。

## 配置与命令

把以下内容保存为 `new_dataset_options.json`。示例假定音频位于数据集的 `speech/` 子目录，标签文件位于数据集根目录。

```json
{
  "seed": 2025,
  "audio_subdir": "speech",
  "labels_csv": "labels.csv",
  "path_column": "path",
  "speaker_column": "speaker_id",
  "session_column": "session_id",
  "split_column": "split",
  "validation_fraction": 0.2,
  "test_fraction": 0.2,
  "dev_fraction": 0.2,
  "dev_split_unit": "session",
  "cross_session_positive_pairs": true,
  "sample_rate": 16000
}
```

先从项目根目录检查路径、标签和划分可行性。

```bash
python scripts/tools/prepare_speaker_dataset.py --data-folder datasets/new_corpus --options new_dataset_options.json --inspect-only
```

检查结果包含各集合的录音、说话人和会话数量，以及未知会话录音数。此阶段尚未解码音频，时长显示 null，实际准备仍会检查损坏、重复和过短音频。

随后生成独立的准备目录。

```bash
python scripts/tools/prepare_speaker_dataset.py --data-folder datasets/new_corpus --options new_dataset_options.json --output-dir datasets/new_corpus_prepared
```

输出目录必须位于原始目录之外，且尚不存在。准备在临时目录完成，验证通过后整体发布。解码或去重导致划分失效时，命令返回失败。

若需要数据处理智能体完成准备，把同一配置对象传入 `AgentTaskRequest.context.data_processing.prepare`，或通过 `main.py --data-preparation-json` 提供 JSON 字符串。智能体读取划分检查结果参与诊断，确定性代码执行并核验划分。LLM 建议受冻结协议约束。

## 训练和评估交接

| 文件 | 用途 |
| --- | --- |
| train.csv | 分类训练清单 |
| dev.csv | 训练期间的分类验证清单 |
| hpo_validation.csv、validation_pairs.txt | HPO 每次候选的独立声纹验证 |
| final_test.csv、final_test_pairs.txt | 锁定模型后的最终测试 |
| training_exclusion_pairs.txt | 合并验证和测试说话人的训练排除协议 |
| prepared_protocol.json | 配置、成员、原始标签、文件指纹、剔除原因、集合时长和配对计数 |

配对文件由当前准备器生成。导入已有成员划分后，使用的是本次生成的配对协议，评估结果应标明该协议。配对数量随保留录音数量增长，并在发布记录中提供实际正负对数。

训练时将 `--data-folder` 指向准备目录，并提供适配所选模型的 `--config-path` 和 `--verification-config`。系统通过 `prepared_data` 自动使用 train/dev 清单、实际训练说话人数和验证排除文件。HPO 启动与恢复会核验冻结数据，准备目录可以复用。

对同一原始输入，数据处理智能体通过内容指纹复用准备缓存。更改标签或划分会产生新的缓存版本。继续同一数据处理实验时，更改标签文件内容会被拒绝，需创建新实验。旧版本仍供已有实验引用。

接入新数据集后还应按实际训练规模配置 batch size、学习率调度和训练预算。当前改动已覆盖音频导入到 HPO 交接的测试，完整 GPU 训练效果需要在目标数据和设备上验证。
