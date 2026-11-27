"""Curated task knowledge and traceable, recorded evidence (no model execution)."""

import copy, hashlib, json, math, statistics
from importlib.resources import files


def load(name):
    return json.loads(
        files("microduck_lab").joinpath("data", name + ".json").read_text()
    )


def task(ident):
    for item in load("tasks"):
        if item["id"] == ident:
            return item
    raise ValueError("Unknown task")


def cases(task_id):
    task(task_id)
    return [c for c in load("cases") if c["task_id"] == task_id]


def analyze(case_id):
    c = next((c for c in load("cases") if c["id"] == case_id), None)
    if not c:
        raise ValueError("Unknown evidence case")
    result = copy.deepcopy(c)
    result["computed_now"] = True
    result["new_robot_evaluation"] = False
    if c["kind"] != "paired_success_rates":
        return result
    models = ["parent", "C", "P"]
    primary = [b for b in c["batches"] if not b["repeat"]]
    repeats = [b for b in c["batches"] if b["repeat"]]
    totals, variability, diffs = {}, {}, {}
    for m in models:
        rows = [b for b in primary if b["model"] == m]
        s, n, w = (sum(b[k] for b in rows) for k in ["successes", "trials", "switches"])
        totals[m] = dict(
            successes=s,
            trials=n,
            switches=w,
            success_percent=100 * s / n,
            conditional_success_percent=100 * s / w if w else None,
        )
        r = next(b for b in repeats if b["model"] == m)
        original = next(b for b in rows if b["seed"] == r["seed"])
        variability[m] = dict(
            seed=r["seed"],
            first=original["successes"],
            repeat=r["successes"],
            trials=r["trials"],
            change_pp=100 * (r["successes"] - original["successes"]) / r["trials"],
        )
    for a, b in [("P", "C"), ("P", "parent")]:
        delta = []
        for seed in c["seed_blocks"]:
            x = next(r for r in primary if r["seed"] == seed and r["model"] == a)
            y = next(r for r in primary if r["seed"] == seed and r["model"] == b)
            delta.append(
                100 * (x["successes"] / x["trials"] - y["successes"] / y["trials"])
            )
        # This fixture has exactly four predeclared paired seed blocks, df=3.
        if len(delta) != 4:
            raise ValueError("This archived analysis requires exactly four seed blocks")
        mean = statistics.mean(delta)
        half = 3.182446305284263 * statistics.stdev(delta) / math.sqrt(4)
        diffs[a + "-" + b] = dict(
            mean_pp=mean,
            paired_seed_differences_pp=delta,
            ci95_pp=[mean - half, mean + half],
            method="paired seed-block t interval; df=3",
        )
    result.update(
        totals=totals,
        repeats=variability,
        comparisons=diffs,
        conclusion="扩库组在这批主评测中较原库续训高7.42个百分点；配对种子区间跨0，重复批次排序改变，稳定收益尚未确证。",
    )
    return result


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def basketball_record():
    """Read the packaged historical record; never execute a model or GPU job."""
    return load("basketball_run")
