"""Classify historical ordering changes against explicit human preference tiers."""

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_member_b_annotations import audit_labels
from scripts.cross_validate_member_b_quality import write_csv
from scripts.evaluate_member_b_quality import TOLERANCE, inventory, write_json


def pair_direction(scores, a, b):
    diff = scores[a] - scores[b]
    return 0 if abs(diff) <= TOLERANCE else (1 if diff > 0 else -1)


def grade(direction, human):
    if human == 0:
        return float(direction == 0)
    return 0.5 if direction == 0 else float(direction == human)


def run(dataset, cv, advanced, output):
    labels, reasons, metadata = audit_labels(dataset, inventory(dataset)["train"])
    if metadata["issues"]:
        raise ValueError(f"Cannot interpret unresolved annotations: {metadata['issues']}")
    summary, pairs, tops = {}, [], []
    output.mkdir(parents=True, exist_ok=False)

    def predictions(path):
        data = json.loads(path.read_text(encoding="utf-8"))
        result = {row["group_id"]: row for row in data["predictions"]}
        if set(result) != set(labels):
            raise ValueError("Historical scores and current annotations name different groups")
        return result

    source = json.loads((cv / "annotation_audit.json").read_text(encoding="utf-8"))
    if source["sha256"] != metadata["sha256"]:
        raise ValueError("Annotations changed after the original cross-validation")
    strong = predictions(advanced / "E06_fusion_strong_out_of_fold.json")
    references = {name: predictions(cv / f"{name}_out_of_fold.json")
                  for name in ("E00", "E01", "E03", "E04")}
    references["E06"] = predictions(advanced / "E06_fusion_out_of_fold.json")
    for name, reference in references.items():
        counts = Counter()
        for group, (tiers, rejects) in labels.items():
            before, after = reference[group], strong[group]
            a, b = before["ranked_scores"], after["ranked_scores"]
            if a.keys() != b.keys():
                raise ValueError(f"{name} candidate set changed for {group}")
            ranks = {item: index for index, tier in enumerate(tiers) for item in tier}
            for x, y in combinations(sorted(a), 2):
                if x in rejects or y in rejects:
                    kind, human = "reject", None
                else:
                    kind = "human_tie" if ranks[x] == ranks[y] else "strict"
                    human = 0 if kind == "human_tie" else (1 if ranks[x] < ranks[y] else -1)
                old, new = pair_direction(a, x, y), pair_direction(b, x, y)
                counts[kind + "_pairs"] += 1
                if old == new:
                    continue
                old_grade = grade(old, human) if human is not None else None
                new_grade = grade(new, human) if human is not None else None
                outcome = ("unjudged_reject" if human is None else "improved" if new_grade > old_grade
                           else "regressed" if new_grade < old_grade else "unchanged_agreement")
                counts[f"{kind}_{outcome}"] += 1
                pairs.append(dict(reference=name, group_id=group, a=x, b=y, comparison=kind,
                                  human_direction=human, old_direction=old, strong_direction=new,
                                  old_agreement=old_grade, strong_agreement=new_grade, outcome=outcome))
            if before["prediction"] != after["prediction"]:
                outcome = ("improved" if after["hit"] and not before["hit"]
                           else "regressed" if before["hit"] and not after["hit"] else "unchanged_hit_status")
                counts[f"top1_{outcome}"] += 1
                tops.append(dict(reference=name, group_id=group, previous=before["prediction"],
                                 strong=after["prediction"], human_top=tiers[0], old_hit=before["hit"],
                                 strong_hit=after["hit"], outcome=outcome,
                                 previous_rejected=before["reject_selected"], strong_rejected=after["reject_selected"],
                                 annotation_reason=reasons[group]))
        summary[name] = dict(counts)
    write_json(output / "change_counts.json", summary)
    if pairs:
        write_csv(output / "pair_changes.csv", pairs)
    if tops:
        write_csv(output / "top1_changes.csv", tops)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("cv", type=Path)
    parser.add_argument("advanced", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(run(args.dataset, args.cv, args.advanced, args.output))
