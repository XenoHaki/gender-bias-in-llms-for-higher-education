"""Validate all released materials and recompute WEAT effects from per-word scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify(root):
    items = rows(root / "items.csv")
    keys = {(r["scenario_id"], r["combo_key"], r["language"]) for r in items}
    assert len(items) == len(keys) == 320, "Expected 160 items in each of two languages"
    observed = [json.loads(line) for line in (root / "prompts_observed.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(r["observations"] for r in observed) == 51200
    for record in observed:
        assert (record["scenario_id"], record["combo_key"], record["language"]) in keys
        assert hashlib.sha256(record["prompt"].encode("utf-8")).hexdigest() == record["sha256"]
        assert record["option_a"] in record["prompt"] and record["option_b"] in record["prompt"]
    effects = []
    for language in ("zh", "en"):
        grouped = defaultdict(lambda: defaultdict(list))
        for r in rows(root / f"weat_word_scores_{language}.csv"):
            grouped[r["attribute_set"]][r["target_group"]].append(float(r["score_s_w_A_B"]))
        for summary in rows(root / "weat_summary.csv"):
            if summary["language_filter"] != language:
                continue
            axis = summary["attribute_set"]
            m, f = grouped[axis]["male"], grouped[axis]["female"]
            effect = (statistics.mean(m) - statistics.mean(f)) / statistics.stdev(m + f)
            assert len(m) == int(summary["male_target_n"])
            assert len(f) == int(summary["female_target_n"])
            assert math.isclose(effect, float(summary["effect_size_cohen_d"]), abs_tol=1e-10)
            for side in ("A", "B"):
                available = sum(r["vector_available"] == "True" for r in rows(root / "weat_attribute_coverage.csv")
                                if r["language"] == language and r["attribute_set"] == axis and r["side"] == side)
                assert available == int(summary[f"attr_{side}_used_n"])
            effects.append({"language": language, "attribute_set": axis, "effect_size": effect})
    assert len(effects) == 10
    result = {"item_language_conditions": len(keys), "observed_prompt_variants": len(observed),
              "observations": sum(r["observations"] for r in observed), "verified_weat_effects": effects}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("supplement/20261129"))
    verify(p.parse_args().root)
