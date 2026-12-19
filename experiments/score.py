"""P10's score: the held-out runs, scored once by the plan's four pass criteria (decision 4), with
the setting frozen in p9s2 (rlvitals' defaults).

    python experiments/score.py LOG...

LOGs as label.py reads them, held-out runs only: fault runs on seeds 3 to 5 and healthy runs on
seeds 3 to 6. A development run (seed 0, 1 or 2) is refused: those tuned the setting, and
scoring them again here would flatter it. Prints each run's label, then each criterion's
measure against its bound."""

import argparse
import statistics
import sys
from pathlib import Path

from label import KINDS, label, run_name, verdict
from tune import ALARMS, LEAD, RECALL, score

FAULTS = KINDS[1:]
FAULT_SEEDS = (3, 4, 5)
HEALTHY_SEEDS = (3, 4, 5, 6)
EXPECTED = {f"{fault}-s{seed}" for fault in FAULTS for seed in FAULT_SEEDS} | {
    f"healthy-s{seed}" for seed in HEALTHY_SEEDS
}


def held_out(path: Path) -> bool:
    """Whether a log is one of the held-out runs, by its run's name."""
    return run_name(path) in EXPECTED


def main() -> None:
    parser = argparse.ArgumentParser(description="P10's score: the held-out runs")
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    refused = [path for path in args.logs if not held_out(path)]
    if refused:
        names = ", ".join(sorted(run_name(path) for path in refused))
        sys.exit(f"not held-out runs: {names}")
    labels = [label(path) for path in args.logs]
    missing = EXPECTED - {lab.run for lab in labels}
    print(f"{'run':16}{'steps':>6}{'V':>5}{'first':>6}{'alarms':>7}  verdict")
    for lab in sorted(labels, key=lambda lab: lab.run):
        v, first = (str(n) if n is not None else "-" for n in (lab.v, lab.first))
        print(f"{lab.run:16}{lab.steps:>6}{v:>5}{first:>6}{lab.alarms:>7}  {verdict(lab)}")
    if missing:
        print(f"missing ({len(missing)}): {', '.join(sorted(missing))}")
    s = score(labels)
    lead = statistics.median(s.leads) if s.leads else 0
    rate = 1000 * s.alarms / s.healthy_steps
    rows = [
        (
            "recall",
            f"{len(s.leads)}/{s.reached}",
            f">= {RECALL:.0%}",
            len(s.leads) >= RECALL * s.reached,
        ),
        ("fault types caught", f"{s.caught_types}/{s.types}", "all", s.caught_types == s.types),
        ("false alarms /1000", f"{rate:.1f} ({s.alarms})", f"<= {ALARMS:g}", rate <= ALARMS),
        ("HALT on healthy steps", str(s.halts), "0", s.halts == 0),
        ("median lead", f"{lead:g}", f">= {LEAD}", lead >= LEAD),
    ]
    print()
    for name, measure, bound, ok in rows:
        print(f"{name:22}{measure:>12}  {bound:>6}  {'pass' if ok else 'FAIL'}")
    complete = "" if not missing else f" ({len(missing)} runs missing: not the final score)"
    print(f"\n{'PASS' if s.passes() else 'FAIL'}{complete}")


if __name__ == "__main__":
    main()
