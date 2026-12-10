"""Summary of a v2 precompute (jsonl rows of trainium_rl.tasks.v2_precompute): baseline coverage by family and split,
template vs AWS-expert time, failures by class, and per-task grading seconds (median / p95).
python -m trainium_rl.tasks.precompute_report <rows.jsonl> ..."""

import collections
import json
import sys

from trainium_rl.tasks import v2


def main(paths: list[str]) -> None:
    rows: dict[str, dict] = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            rows.setdefault(r["id"], {}).update(r)
    tasks = {t["id"]: t for t in v2.all_tasks()}
    fam = collections.defaultdict(lambda: collections.Counter())
    fail = collections.Counter()
    secs, ratios = [], []
    for tid, t in tasks.items():
        r = rows.get(tid)
        f = fam[t["family"]]
        f["tasks"] += 1
        if r is None:
            fail["no row"] += 1; f["missing"] += 1; continue
        secs.append(r.get("sec") or 0.0)
        if r.get("error"):
            fail["error: " + r["error"].strip().splitlines()[-1][:90]] += 1; f["error"] += 1; continue
        if not r.get("template_ok"):
            fail["template incorrect (simulator)"] += 1; f["template_wrong"] += 1; continue
        if r.get("template_undefined"):
            fail["template undefined: " + ",".join(r["template_undefined"])] += 1; f["template_ub"] += 1; continue
        if r.get("template_chip_mismatch"):
            fail["template wrong on its compiled program"] += 1; f["template_mismatch"] += 1; continue
        if not r.get("template_ns"):
            fail["template untimed: " + str(r.get("template_alarm") or r.get("template_compile_error"))[:90]] += 1
            f["untimed"] += 1; continue
        f["baseline"] += 1; f[t["split"]] += 1
        if r.get("expert_ns") and not r.get("expert_alarm") and not r.get("expert_undefined"):
            f["expert"] += 1; ratios.append(r["template_ns"] / r["expert_ns"])
    print("family  tasks baseline (train/eval/dev) expert | failures")
    for k in sorted(fam):
        c = fam[k]
        bad = {x: c[x] for x in ("missing", "error", "template_wrong", "template_ub", "template_mismatch", "untimed") if c[x]}
        print(f"{k:6s} {c['tasks']:5d} {c['baseline']:8d} ({c['train']}/{c['eval']}/{c['dev']}) {c['expert']:6d} | {bad or ''}")
    tot = collections.Counter()
    for c in fam.values():
        tot.update(c)
    print(f"TOTAL  {tot['tasks']} tasks, {tot['baseline']} with a baseline (train {tot['train']} / eval {tot['eval']} / dev {tot['dev']}), "
          f"{tot['expert']} with a timed AWS kernel")
    for k, v in fail.most_common():
        print(f"  {v:3d}  {k}")
    if ratios:
        ratios.sort()
        print(f"template / AWS-expert time: median {ratios[len(ratios) // 2]:.2f}x, range {ratios[0]:.2f}-{ratios[-1]:.2f}x "
              f"(headroom a policy can reach by matching AWS)")
    if secs:
        secs.sort()
        print(f"grading seconds per task (template sim cases + compile + chip, + expert compile + chip): median "
              f"{secs[len(secs) // 2]:.1f}, p95 {secs[int(0.95 * (len(secs) - 1))]:.1f}, max {secs[-1]:.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])
