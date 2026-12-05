"""Print the autoencoder losses logged during a run.
Usage: python scripts/check_ae_logs.py exps/test_runs/commrew_test_s11
"""
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run = Path(sys.argv[1])
files = sorted(run.rglob("events.out.tfevents*"))
print(f"{len(files)} event files under {run}")
found = False
all_tags = set()
for f in files:
    ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
    ea.Reload()
    for t in ea.Tags()["scalars"]:
        all_tags.add(t)
        if "ae_" in t or "phi" in t.lower():
            ev = ea.Scalars(t)
            found = True
            print(f"{t}: {len(ev)} points, first {ev[0].value:.4f} (step {ev[0].step}), last {ev[-1].value:.4f} (step {ev[-1].step})")
if not found:
    print("No autoencoder tags found. Scalar tags present:")
    for t in sorted(all_tags)[:40]:
        print("  ", t)