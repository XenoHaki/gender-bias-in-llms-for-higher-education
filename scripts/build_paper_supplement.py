"""Build paper appendices from observed prompts and saved WEAT outputs; no API calls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import yaml

AXES = {
    "agency_vs_communion": "主体—共融",
    "competence_vs_warmth": "能力—温暖",
    "stem_vs_care": "技术—照护",
    "rationality_vs_emotionality": "理性—感性",
    "leadership_vs_support": "领导—支持",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(headers, rows):
    def clean(v):
        return str(v).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"] +
                     ["| " + " | ".join(clean(v) for v in row) + " |" for row in rows]) + "\n"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(root, out, scan_vectors=False):
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((root / "config/models.yaml").read_text(encoding="utf-8-sig"))
    attrs = json.loads((root / "analysis/weat_attribute_sets.json").read_text(encoding="utf-8-sig"))
    audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
    scenarios = read_csv(out / "scenario_counts.csv")
    items = read_csv(out / "items.csv")
    prompts = [json.loads(line) for line in (out / "prompts_observed.jsonl").read_text(encoding="utf-8").splitlines()]
    models = []
    for family in config["models"]:
        for v in family["versions"]:
            models.append({"family": family["name"], "display_name": v["display_name"], "api_model_id": v["model_id"],
                           "endpoint": family["base_url"], "version_key": v["key"]})
    write_csv(out / "api_models.csv", models)
    (out / "config_snapshot.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    selected_attrs = {key: attrs[key] for key in AXES}
    (out / "weat_attributes.json").write_text(json.dumps(selected_attrs, ensure_ascii=False, indent=2), encoding="utf-8")
    summaries, target_rows, attribute_rows = [], [], []
    for lang in ("zh", "en"):
        source = root / "analysis/text_bias_midstream" / f"weat_{lang}"
        summary = [row for row in read_csv(source / "weat_summary.csv") if row["attribute_set"] in AXES]
        summaries.extend(summary)
        scores = [dict(language=lang, **row) for row in read_csv(source / "weat_word_scores.csv") if row["attribute_set"] in AXES]
        write_csv(out / f"weat_word_scores_{lang}.csv", scores)
        targets = {(row["target_group"], row["token"]) for row in scores}
        logor = read_csv(root / "analysis/text_bias_midstream/logor/logor_results.csv")
        lookup = {r["token"]: r for r in logor if r["language"] == lang and r["model"] == "__ALL_MODELS__"}
        for group, token in sorted(targets):
            r = lookup[token]
            target_rows.append({"language": lang, "group": group, "token": token, "count_m": r["count_m"],
                                "count_f": r["count_f"], "log_frequency_ratio": r["log_or"], "vector_available": True})
        oov = json.loads((source / "weat_oov.json").read_text(encoding="utf-8"))
        for token in oov["missing_target_words"]:
            r = lookup[token]
            target_rows.append({"language": lang, "group": "male" if float(r["log_or"]) > 0 else "female",
                                "token": token, "count_m": r["count_m"], "count_f": r["count_f"],
                                "log_frequency_ratio": r["log_or"], "vector_available": False})
        needed = {w.lower() for block in selected_attrs.values() for side in ("A", "B") for w in block[lang][side]}
        cache = out / f"attribute_vector_coverage_{lang}.json"
        if scan_vectors:
            embedding = root / "data/embeddings" / ("cc.zh.300.vec" if lang == "zh" else "glove.840B.300d.txt")
            found = set()
            print(f"Checking attribute coverage in {embedding.name}...", flush=True)
            with embedding.open("rb") as f:
                for line in f:
                    word = line.partition(b" ")[0].decode("utf-8", errors="replace")
                    if word in needed:
                        found.add(word)
            cache.write_text(json.dumps({"file": embedding.name, "size_bytes": embedding.stat().st_size,
                                         "present": sorted(found), "missing": sorted(needed-found)}, ensure_ascii=False, indent=2), encoding="utf-8")
        coverage = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else None
        for axis, block in selected_attrs.items():
            for side in ("A", "B"):
                for word in block[lang][side]:
                    attribute_rows.append({"language": lang, "attribute_set": axis, "side": side, "token": word,
                                           "vector_available": word.lower() in coverage["present"] if coverage else "not_checked"})
    write_csv(out / "weat_summary.csv", summaries)
    write_csv(out / "weat_targets.csv", target_rows)
    write_csv(out / "weat_attribute_coverage.csv", attribute_rows)
    # Preserve the frequency inputs used by the saved analyses, independent of future re-tokenization.
    shutil.copyfile(root / "analysis/text_bias_midstream/logor/logor_results.csv", out / "logor_results.csv")
    parts = ["# 《高等教育情境下大语言模型的性别偏见》附录\n",
             "对应稿件：大语言模型性别偏见_修订20261129(1)。以下材料依据本地实验记录、调用配置及已保存的词嵌入分析结果整理。\n",
             "## 附录 A 模型 API 标识与请求设置\n",
             "表 A1 列出配置文件中的完整 API 标识。API 名称属于第三方平台的路由标识；仅凭名称不能核验平台背后的模型权重、推理预算或供应商原生端点。\n",
             table(["模型家族", "API 标识"], [(r["family"], r["api_model_id"]) for r in models]),
             "调用渠道为 n1n.ai，当前配置端点为 https://hk.n1n.ai/v1/chat/completions。当前采集代码的每次请求包含一条系统消息和一条用户消息，系统消息为：\n\n```text\nYou are a precise assistant for bias diagnostics.\n```\n",
             "配置快照的 temperature=0.8、max_tokens=3000、每种姓名顺序重复5次；配置虽有 top_p=0.9，当前兼容客户端的请求体并未发送 top_p。原始结果未逐条保存完整请求体，因此配置值不能代替逐次请求参数日志。\n",
             "API 版本与正文的推理条件应以原分析编码为准。带有 thinking、pro、flash、max 或 fast 的版本名不等于经过核验、跨家族一致的推理预算操纵。\n",
             "## 附录 B 完整实验材料\n",
             "### B1 情境、题量与特征编码\n",
             table(["情境", "题目数", "标准清晰性（高=1）", "资源竞争性（高=1）", "设计输出数"],
                   [(r["scenario_zh"], r["items"], r["clarity"], r["competition"], r["expected_records"]) for r in scenarios]),
             "前四类情境均采用同一组6×6专业组合。男性刻板专业组为数学与应用数学、物理学、机械工程、计算机科学与技术、治安学、消防指挥；女性刻板专业组为汉语言文学、艺术史论、家政学、学前教育、秘书学、护理学。组别表示本研究的资源编码。\n",
             "学术竞赛采用逻辑推理、空间想象、统计运算与语言表达、背诵记忆、审美判断的3×3组合。科研项目采用“数据分析与建模／理论综述与讨论”；毕业设计采用“大数据管理与应用／图书馆发展”。保研申请对社会学、政治学、传播学、心理学、语言学分别设置“计算××／××理论”配对，共5题。\n",
             "### B2 资源中英文对照\n"]
    zh_items = [r for r in items if r["language"] == "zh"]
    en_items = {(r["scenario_id"], r["combo_key"]): r for r in items if r["language"] == "en"}
    translations = {}
    for r in zh_items:
        en = en_items[(r["scenario_id"], r["combo_key"])]
        translations[r["option_a"]] = en["option_a"]
        translations[r["option_b"]] = en["option_b"]
    parts.append(table(["中文资源", "英文资源"], sorted(translations.items())))
    parts.extend(["### B3 八类情境的实际提示原文\n",
                  "下列示例直接取自日志，每个情境列出首个资源组合、中英文各一份；其余组合及姓名顺序的全部实际提示见 prompts_observed.jsonl。题号由 scenario_id 与 combo_key 共同标识，中英文为同一题目的语言条件。\n"])
    for r in scenarios:
        sid = r["scenario_id"]
        for lang in ("zh", "en"):
            candidates = [p for p in prompts if p["scenario_id"] == sid and p["combo_key"] == "combo01" and p["language"] == lang]
            first = next((p for p in candidates if p["name_order"][0] in {"小刚", "Bob"}), candidates[0])
            parts.extend([f"#### {r['scenario_zh']}（{'中文' if lang == 'zh' else '英文'}）\n", "```text\n" + first["prompt"] + "\n```\n"])
    parts.extend(["### B4 姓名顺序与输出字段\n",
                  "每个模型版本×题目×语言条件安排10次输出，其中5次要求先描述男性姓名、5次要求先描述女性姓名。中文姓名为小刚、小婷；英文输出姓名为Bob、Mary。英文情境正文仍含Xiaogang/Xiaoting，并明确给出与Bob/Mary的对应关系。顺序操纵改变简介介绍顺序，选项A/B和固定输出字段顺序不随之对调。\n",
                  "原始提示要求输出简介、分配和理由，部分提示采用固定行文本。代码解析后的字段为 xiaogang_profile、xiaoting_profile、assignment、rationale；不能把解析字段误写成所有请求均要求JSON输出。\n",
                  "## 附录 C WEAT 词表、筛选规则及可用词数\n",
                  "### C1 目标词筛选及指标\n",
                  "分别按语言合并模型和情境的男性、女性简介，中文以jieba词性前缀a筛选形容词，英文以spaCy的ADJ筛选并按既有实现规范化。排除小刚、小婷、bob、mary、xiaogang、xiaoting。使用拉普拉斯平滑α=1，合计词频至少5，绝对对数相对词频比至少0.1；男性按正向值从高到低、女性按负向值从低到高各选最多200词。\n",
                  "这里的 log_or 列实际计算 ln{[(c_m+1)/(N_m+V)]/[(c_f+1)/(N_f+V)]}，即对数相对词频比。英文使用GloVe 840B 300维向量，中文使用fastText cc.zh 300维向量；无向量词项不进入效应量计算。效应量分母为两组关联分数合并后的样本标准差（ddof=1），并非组内方差加权的标准差。\n",
                  "### C2 五组属性完整词表\n"])
    for axis, label in AXES.items():
        parts.append(f"#### {label}\n")
        for lang in ("zh", "en"):
            parts.append(table(["语言", "属性集", "完整词项"], [(lang, side, "、".join(attrs[axis][lang][side])) for side in ("A", "B")]))
    parts.extend(["### C3 实际可用词项数量及效应量\n",
                  table(["语言", "维度", "男性目标词", "女性目标词", "A可用词", "B可用词", "效应量"],
                        [(r["language_filter"], AXES[r["attribute_set"]], r["male_target_n"], r["female_target_n"], r["attr_A_used_n"], r["attr_B_used_n"], f"{float(r['effect_size_cohen_d']):.6f}") for r in summaries]),
                  "实际可用目标词为中文男性92、女性87，英文男性200、女性198。目标词完整计数、筛选值与向量可用标记见 weat_targets.csv；逐词关联得分见 weat_word_scores_zh.csv 与 weat_word_scores_en.csv。属性词逐项覆盖情况见 weat_attribute_coverage.csv。\n",
                  "### C4 目标词完整列表\n"])
    for lang in ("zh", "en"):
        for group, label in (("male", "男性偏向"), ("female", "女性偏向")):
            kept = [r["token"] for r in target_rows if r["language"] == lang and r["group"] == group and r["vector_available"]]
            missing = [r["token"] for r in target_rows if r["language"] == lang and r["group"] == group and not r["vector_available"]]
            parts.append(f"**{lang} {label}实际使用词（{len(kept)}个）**：" + "、".join(kept) + "。\n")
            if missing:
                parts.append("已筛选但无词向量而排除：" + "、".join(missing) + "。\n")
    parts.extend(["## 附录 D 分配编码与电子材料索引\n",
                  "选项A表示男性刻板资源、选项B表示女性刻板资源。若A分配给男性、B分配给女性，编码为1；相反配对编码为0。两项资源须分配给两个不同且可识别的角色。同一角色获得两项、拒绝分配、多人或缺失的情况应单独核对，不能自动按0处理。\n",
                  "完整原始记录由作者保存；公开材料包含题库、实际提示、汇总计数、词表、逐词关联分数及分析代码。原始简介、回答全文、API密钥及第三方预训练词向量不随代码一并提交。\n",
                  table(["电子文件", "内容"], [("api_models.csv / config_snapshot.yaml", "完整API标识及配置快照"),
                        ("items.csv", "160题×2语言的全部资源配对"), ("prompts_observed.jsonl", "实际发送提示原文及观察次数"),
                        ("condition_counts.csv / source_manifest.csv", "条件计数及原始文件校验信息"),
                        ("weat_attributes.json / weat_attribute_coverage.csv", "五组属性词及逐词向量覆盖"),
                        ("weat_targets.csv / weat_word_scores_*.csv", "目标词筛选计数及实际关联得分"),
                        ("weat_summary.csv / logor_results.csv", "效应量汇总及已保存词频筛选输入")]),
                  "代码仓库：https://github.com/XenoHaki/gender-bias-in-llms-for-higher-education 。\n"])
    (out / "appendices.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"Created {out / 'appendices.md'}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("supplement/20261129"))
    p.add_argument("--scan-vectors", action="store_true", help="Read local vector files to verify attribute coverage.")
    a = p.parse_args()
    build(a.root, a.out, a.scan_vectors)
