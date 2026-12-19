"""P9's tuning bench: the development runs, replayed under each candidate setting and scored by
the plan's four pass criteria (decision 4).

    python experiments/tune.py LOG...

LOGs as label.py reads them, development runs only: seeds 1 and 2, and the pilot as healthy-s0.
A candidate is a way to build the monitor; "ScaleLab" is rlvitals as it was before P9. The
held-out runs never come here: they are scored once, with the setting frozen after this bench.

p9s2 froze FROZEN: it is rlvitals' defaults since, so label.py scores the held-out runs with it,
and the bench checks that the defaults still score as it does."""

import argparse
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from label import ONSET, Label, label

from rlvitals.detectors import ENTROPY, GRAD_NORM, KL, LOSS, CollapseDetector, SpikeDetector
from rlvitals.monitor import Monitor

RECALL = 0.7  # the plan's criteria: recall at least 70% of the fault runs that reach V,
ALARMS = 5.0  # at most 5 false alarms per 1000 healthy steps (and no HALT on one),
LEAD = 5  # and a median lead of at least 5 steps; every fault type caught at least once

# ScaleLab's numbers, rlvitals' defaults until p9s2
SCALELAB_SPIKES = (LOSS, GRAD_NORM, KL)
SCALELAB_THRESHOLD = 6.0
SCALELAB_WINDOW = 20  # the collapse detector's
SPIKES = (*SCALELAB_SPIKES, ENTROPY)  # entropy's sudden rises too: the plan's entropy explosion


def candidate(spikes: tuple[str, ...], threshold: float, window: int) -> Callable[[], Monitor]:
    return lambda: Monitor(
        spike=SpikeDetector(spikes, threshold=threshold), collapse=CollapseDetector(window=window)
    )


CANDIDATES: dict[str, Callable[[], Monitor]] = {
    "ScaleLab": candidate(SCALELAB_SPIKES, SCALELAB_THRESHOLD, SCALELAB_WINDOW),
    "entropy spikes": candidate(SPIKES, SCALELAB_THRESHOLD, SCALELAB_WINDOW),
    "collapse window 5": candidate(SCALELAB_SPIKES, SCALELAB_THRESHOLD, 5),
    "both": candidate(SPIKES, SCALELAB_THRESHOLD, 5),
    "both, threshold 10": candidate(SPIKES, 10.0, 5),
    "both, threshold 14": candidate(SPIKES, 14.0, 5),
}
# p9s2's pick, among those that pass: entropy spikes and the 5-step window, each needed by a
# fault type, and threshold 10, which keeps every early catch (the median lead stays 6) and
# leaves one false alarm of three: every one was a healthy run's kl, which strays up to 13
# standard deviations. Not 14: it is the least that silences that one value, and it costs
# unclipped-s2 five steps of lead. See experiments/README.md.
FROZEN = "both, threshold 10"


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
    scores = {
        name: score([label(path, monitor=monitor) for path in args.logs])
        for name, monitor in CANDIDATES.items()
    }
    for name, s in scores.items():
        lead = statistics.median(s.leads) if s.leads else 0
        print(
            f"{name:20}{len(s.leads):>4}/{s.reached:<2}{s.caught_types:>4}/{s.types}"
            f"{s.alarms:>7}{1000 * s.alarms / s.healthy_steps:>6.1f}{s.halts:>5}{lead:>5g}"
            f"  {'yes' if s.passes() else 'no'}"
        )
    defaults = score([label(path) for path in args.logs])
    same = "the same" if defaults == scores[FROZEN] else "NOT the same: the defaults have moved"
    print(f"frozen: {FROZEN}; rlvitals' defaults score {same}")


if __name__ == "__main__":
    main()
