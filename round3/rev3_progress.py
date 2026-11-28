#!/usr/bin/env python3
"""Estimate progress of rev3_queue.sh from its queue log (weighted by expected run time)."""
import os, re, glob, datetime as dt

LOG = os.path.expanduser("~/thesis/rev3_logs")
# expected hours per step (rough, from earlier runs); used only for the weighted percentage
W = {"01_patch": .01, "02_sarhan_a5_RF": .05, "03_sarhan_a5_MLP": 2, "04_prep_unsw": .01,
     "05_lint_clean_2017i": .01, "05_lint_clean_2018": .03, "05_lint_clean_iot": .01, "05_lint_clean_unsw": .01,
     "06_lint_raw": .1, "07_lint_inject": .2, "08_xenv_check": .01, "09_xenv": 8.3, "10_unsw_loao": 10.4,
     "11_iot_resample": .1, "12_iot_b_loao": .2, "13_p4_seeds": .3, "15_perturb": 1.5}
for d, f in [("cic2017", 1.0), ("cic2017i", 1.0), ("cic2018", 1.3)]:
    for e, h in [("conflict", .7), ("cascade", .25), ("shortcut", .3), ("nontree", 6), ("gaweight", 1)]:
        W[f"14_{e}_{d}"] = h * f
    W[f"16_ga_{d}"] = 6 * f
    W[f"17_ksweep_ga_{d}"] = 1.3 * f

q = open(os.path.join(LOG, "queue.log")).read()
done = set(re.findall(r"^\[done\]\s+(\S+)", q, re.M))
started = re.findall(r"^\[start\]\s+(\S+)\s+(\S+ \S+)", q, re.M)
failed = re.findall(r"FAILED.*", q)
cur = None
if started and started[-1][0] not in done:
    cur = started[-1]

total = sum(W.values())
got = sum(W[s] for s in W if s in done)
print(f"steps done: {len([s for s in W if s in done])} of {len(W)}")
if cur:
    name, t0 = cur
    el = (dt.datetime.now() - dt.datetime.strptime(t0, "%Y-%m-%d %H:%M:%S")).total_seconds() / 3600
    part = min(el / W.get(name, 1), 0.95) * W.get(name, 1)
    got += part
    print(f"running:    {name} (for {el:.1f} h)")
    lg = os.path.join(LOG, f"{name}.log")
    if os.path.exists(lg):
        last = [l for l in open(lg, errors="replace").read().splitlines() if l.strip()][-1:]
        print(f"last line:  {last[0][:100] if last else ''}")
pct = 100 * got / total
left = total - got
print(f"progress:   about {pct:.0f}% (weighted by expected run time)")
print(f"remaining:  about {left:.0f} h, finish around {(dt.datetime.now() + dt.timedelta(hours=left)).strftime('%a %H:%M')}")
if failed:
    print("FAILED steps:", *failed, sep="\n  ")
if "REV3_QUEUE_DONE" in q:
    print("QUEUE FINISHED")
