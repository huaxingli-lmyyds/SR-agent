# version_plan1.1 历史设计与实验预览

2026-11-20 合并后，源码、配置和回归测试统一维护在仓库根目录。已删除重复的 `project/` 副本，避免两套实现发生偏差。

原始交付副本与历史测试证据可在 Git 提交 `72c4b27252b40dd615daa582a5aab4e8a6fffb92` 中查看。`SOURCE_MANIFEST.json`、`validation/`、`implementation.patch` 和其他设计文档描述当时的交付；不代表当前源码指纹，也不要向当前项目重复应用历史补丁。

当前入口：

- 架构和模块接口：仓库根目录 `README.md`、`docs/AGENT_EXTENSIONS.md`。
- 当前训练、恢复与并行执行状态：根目录 `HPO_OPTIMIZATION_STATUS.md`。
- 历史设计与验收：`TASKS.md`、`PROGRESS.md`、`VALIDATION.md`。
- 实验矩阵：`experiments/matrix.json`；预览直接调用主项目实现，不训练、不调用外部模型。

在仓库根目录、conda `agent` 环境下验证：

```bash
python -m pytest -q tests
python -m pytest -q version_plan1.1/experiments/test_preview.py
python version_plan1.1/experiments/preview.py
```

PowerShell 可使用 `./version_plan1.1/validate.ps1 -Python python -Focused`。生成的预览和验证文件仍位于本目录的输出子目录；完整实验须另行提供真实数据协议和 GPU 预算。
