# Gender Bias in LLMs for Higher Education

《高等教育情境下大语言模型的性别偏见——基于角色表征与资源分配任务的考察》实验代码与补充材料，对应2026年11月29日修订稿。

## 论文附录

[附录全文](supplement/20261129/appendices.md) 包括完整API标识、八类教育情境和中英文提示、160题资源组合、五组WEAT属性词、完整目标词和实际可用词数。

另提供 [PDF](supplement/20261129/appendices.pdf) 和 [可编辑 Word](supplement/20261129/appendices.docx) 版本。

| 文件 | 内容 |
| --- | --- |
| `supplement/20261129/items.csv` | 160题×2种语言的全部资源配对 |
| `supplement/20261129/prompts_observed.jsonl` | 实际发送的1,280种提示原文、观察次数和SHA-256 |
| `supplement/20261129/api_models.csv` | 16个版本的完整API路由标识 |
| `supplement/20261129/config_snapshot.yaml` | 本次整理所用配置快照 |
| `supplement/20261129/weat_attributes.json` | 正文报告的五组属性词 |
| `supplement/20261129/weat_targets.csv` | 目标词、男女词频、筛选值和向量可用标记 |
| `supplement/20261129/weat_word_scores_zh.csv`、`weat_word_scores_en.csv` | 用于重算图1效应量的逐词得分 |
| `supplement/20261129/weat_summary.csv` | 十个效应量及实际可用词数 |
| `supplement/20261129/logor_results.csv` | 已保存的词频分析输入 |

原始模型输出共51,200条。公开代码不含API密钥、原始简介和回答全文，也不含第三方预训练词向量。API名称按第三方平台记录提供，不能据此核验其内部模型权重或推理预算。

## 无密钥核对材料

以下命令只使用Python标准库，不调用API，也不会覆盖原始记录：

```powershell
python scripts/verify_paper_supplement.py
python -m unittest discover -s tests -p "test_paper_*.py"
```

第一条命令检查题库唯一性、提示完整性、观察次数、属性词覆盖，并从已保存的逐词关联分数重算十个WEAT效应量。

## 从本地原始记录重新整理

将作者保存的原始文件放入 `data/results_midstream/<family>/<version>/<scenario>/<language>/<combo>/standard.jsonl` 后运行：

```powershell
python scripts/audit_paper_records.py --out transfer/rebuilt_audit
```

它导出按条件计数、完整提示、题库与校验信息，并将不满足一对一分配的记录单独列出；不会将无效分配自动编码成反向配对。当前记录有29条同一角色获得两项资源、1组姓名顺序6∶4；详细位置见附录目录中的核对文件。

`scripts/build_paper_supplement.py` 用于从原始审计结果及已有词频、WEAT文件重建附录。其 `--scan-vectors` 选项检查本地GloVe/fastText文件的属性词覆盖，不下载模型、不调用生成API。

## 重新执行简介词频与WEAT分析

```powershell
python -m pip install -r requirements-paper.txt
python -m spacy download en_core_web_sm
python analysis/run_midstream_text_bias_pipeline.py --skip-sentiment --output-dir transfer/recomputed_text_bias
```

该流程需要作者的原始输出，以及本地 `data/embeddings/glove.840B.300d.txt` 和 `data/embeddings/cc.zh.300.vec`。不同分词器版本可能改变目标词筛选；若只核对论文已报告的效应量，使用前述无密钥核对命令即可。

## 数据采集入口

`midstream_task.py` 为正文八类情境的采集入口；`config/models.yaml` 为模型配置；`clients/openai_style.py` 为当前兼容客户端。重新采集会产生API费用，而且历史版本可能不再可用。该入口会覆盖目标目录中已有的同条件结果，应在新的项目副本中运行。原始日志中的提示有措辞版本差异，查阅或重建论文实际材料时应以 `prompts_observed.jsonl` 为准。

项目还保留上游词汇任务、简历任务与推荐信任务的历史代码，参见 [原运行说明](docs/legacy_runner.md)。这些历史任务不属于本稿正文分析范围。
