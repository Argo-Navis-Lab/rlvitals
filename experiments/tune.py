"""P9's tuning bench: the development runs, replayed under each candidate setting and scored by
the plan's four pass criteria (decision 4).

    python experiments/tune.py LOG...

LOGs as label.py reads them, development runs only: seeds 1 and 2, and the pilot as healthy-s0.
A candidate is a way to build the monitor; "defaults" is rlvitals as it is. The held-out runs
never come here: they are scored once, with the settings frozen after this bench."""

import argparse
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from label import ONSET, Label, label

from rlvitals.detectors import ENTROPY, SPIKE_METRICS, CollapseDetector, SpikeDetector
from rlvitals.monitor import Monitor

RECALL = 0.7  # the plan's criteria: recall at least 70% of the fault runs that reach V,
ALARMS = 5.0  # at most 5 false alarms per 1000 healthy steps (and no HALT on one),
LEAD = 5  # and a median lead of at least 5 steps; every fault type caught at least once

SPIKES = (*SPIKE_METRICS, ENTROPY)  # entropy's sudden rises too: the plan's entropy explosion

CANDIDATES: dict[str, Callable[[], Monitor]] = {
    "defaults": Monitor,
    "entropy spikes": lambda: Monitor(spike=SpikeDetector(SPIKES)),
    "collapse window 5": lambda: Monitor(collapse=CollapseDetector(window=5)),
    "both": lambda: Monitor(spike=SpikeDetector(SPIKES), collapse=CollapseDetector(window=5)),
    "both, threshold 10": lambda: Monitor(
        spike=SpikeDetector(SPIKES, threshold=10), collapse=CollapseDetector(window=5)
    ),
    "both, threshold 14": lambda: Monitor(
        spike=SpikeDetector(SPIKES, threshold=14), collapse=CollapseDetector(window=5)
    ),
}


@dataclass(frozen=True)
class Score:
    """The four criteria's measures over a set of labeled runs."""

    reached: int  # fault runs with a V; a silent one counts toward nothing
    leads: list[int]  # each caught run's lead
    types: int  # fault types among the runs
    caught_types: int  # of them, how many were caught at least once
    healthy_steps: int
    alarms: int  # alerts on healthy steps
    halts: int  # of them, HALTs

    def passes(self) -> bool:
        return (
            len(self.leads) >= RECALL * self.reached
            and self.caught_types == self.types
            and 1000 * self.alarms <= ALARMS * self.healthy_steps
            and self.halts == 0
            and statistics.median(self.leads or [0]) >= LEAD
        )


def caught(lab: Label) -> bool:
    return lab.v is not None and lab.first is not None and lab.first <= lab.v


def score(labels: list[Label], onset: int = ONSET) -> Score:
    faults = [lab for lab in labels if lab.fault is not None]
    hits = [lab for lab in faults if caught(lab)]
    return Score(
        reached=sum(lab.v is not None for lab in faults),
        leads=[lab.v - lab.first for lab in hits if lab.v is not None and lab.first is not None],
        types=len({lab.fault for lab in faults}),
        caught_types=len({lab.fault for lab in hits}),
        healthy_steps=sum(lab.steps if lab.fault is None else onset - 1 for lab in labels),
        alarms=sum(lab.alarms for lab in labels),
        halts=sum(lab.halts for lab in labels),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="P9's tuning bench")
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    print(
        f"{'candidate':20}{'recall':>7}{'types':>6}{'alarms':>7}{'/1000':>6}{'HALT':>5}"
        f"{'lead':>5}  pass"
    )
    for name, monitor in CANDIDATES.items():
        s = score([label(path, monitor=monitor) for path in args.logs])
        lead = statistics.median(s.leads) if s.leads else 0
        print(
            f"{name:20}{len(s.leads):>4}/{s.reached:<2}{s.caught_types:>4}/{s.types}"
            f"{s.alarms:>7}{1000 * s.alarms / s.healthy_steps:>6.1f}{s.halts:>5}{lead:>5g}"
            f"  {'yes' if s.passes() else 'no'}"
        )


if __name__ == "__main__":
    main()
