"""P8's labels: each run's visible failure step V, and whether rlvitals caught the fault first.

    python experiments/label.py LOG...

A LOG is a run's metrics.jsonl or its printed output (the .txt beside it); its run's name,
FAULT-sSEED or healthy-sSEED, is the .txt's name or the metrics.jsonl's folder. Each log is
replayed through rlvitals with TRL's names and its defaults, frozen in p9s2. The rules are the
plan's (decision 4): V is the first step from the onset on where loss or grad_norm is NaN or
infinite, or where the reward's 10-step trailing mean falls below half its mean over the 20
steps that end at the onset (41 to 60). A fault is caught when the first alert from the onset on
falls at V or before; its lead is V minus that step. A fault run with no V is silent. Every step
of a healthy run, and every step of a fault run before the onset, is healthy: any alert there is
a false alarm."""

import argparse
import ast
import math
import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rlvitals.monitor import Event, Monitor
from rlvitals.replay import Record, read_log, replay
from rlvitals.watch import TRL_NAMES, Watch

ONSET = 60  # faults.py's; not imported, since faults.py needs torch and this runs anywhere
KINDS = ("healthy", "lr", "unclipped", "reward", "temperature", "fp16")  # and its FAULTS
TRAILING = 10  # steps in the reward's trailing mean
BASELINE = 20  # steps ending at the onset that the reward is compared with (the plan: 41-60)


@dataclass(frozen=True)
class Label:
    run: str
    fault: str | None  # None for a healthy run
    steps: int
    v: int | None  # the visible failure step; None: never (silent, or healthy)
    first: int | None  # the first alert from the onset on
    alarms: int  # alerts on healthy steps
    halts: int  # HALTs on healthy steps


def run_name(path: Path) -> str:
    return path.stem if path.suffix == ".txt" else path.parent.name


def printed(path: Path) -> list[Record]:
    """The steps of a run's printed output: TRL prints each step's log as a dict, one a step."""
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", path.read_text())  # progress bars' colors
    logs = [ast.literal_eval(log) for log in re.findall(r"\{'loss'[^{}]*\}", text)]
    return [
        (step, {key: None if value is None else float(value) for key, value in log.items()})
        for step, log in enumerate(logs, start=1)
    ]


def broken(value: Any) -> bool:
    return isinstance(value, float) and not math.isfinite(value)


def failure_step(records: list[Record], onset: int) -> int | None:
    """V: the first step from the onset on where the run visibly fails."""
    rewards = {step: float(values["reward"]) for step, values in records if "reward" in values}
    first = onset - BASELINE + 1
    before = [rewards[step] for step in range(first, onset + 1) if step in rewards]
    if len(before) < BASELINE:
        raise ValueError(f"no reward at some step from {first} to {onset}")
    cut = statistics.mean(before) / 2
    for step, values in records:
        if step < onset:
            continue
        if broken(values.get("loss")) or broken(values.get("grad_norm")):
            return step
        trailing = [rewards[s] for s in range(step - TRAILING + 1, step + 1) if s in rewards]
        if len(trailing) == TRAILING and statistics.mean(trailing) < cut:
            return step
    return None


def label(path: Path, onset: int = ONSET, monitor: Callable[[], Monitor] = Monitor) -> Label:
    run = run_name(path)
    kind = run.rsplit("-s", 1)[0]
    if kind not in KINDS:
        raise ValueError(f"{path}: run {run!r} is not FAULT-sSEED or healthy-sSEED")
    fault = None if kind == "healthy" else kind
    records = printed(path) if path.suffix == ".txt" else read_log(path)
    events = replay(records, Watch(TRL_NAMES, hooks=(), monitor=monitor()))
    healthy: list[Event] = [e for e in events if fault is None or e.step < onset]
    after = [e.step for e in events if fault is not None and e.step >= onset]
    return Label(
        run=run,
        fault=fault,
        steps=len(records),
        v=failure_step(records, onset) if fault else None,
        first=min(after, default=None),
        alarms=len(healthy),
        halts=sum(e.severity == "HALT" for e in healthy),
    )


def verdict(lab: Label) -> str:
    if lab.fault is None:
        return "healthy"
    if lab.v is None:
        return "silent"
    if lab.first is not None and lab.first <= lab.v:
        return f"caught, lead {lab.v - lab.first}"
    return "missed"


def main() -> None:
    parser = argparse.ArgumentParser(description="P8's labels")
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--onset", type=int, default=ONSET)
    args = parser.parse_args()
    labels = [label(path, args.onset) for path in args.logs]
    print(f"{'run':16}{'steps':>6}{'V':>5}{'first':>6}{'alarms':>7}  verdict")
    for lab in labels:
        v, first = (str(n) if n is not None else "-" for n in (lab.v, lab.first))
        print(f"{lab.run:16}{lab.steps:>6}{v:>5}{first:>6}{lab.alarms:>7}  {verdict(lab)}")
    healthy_steps = sum(lab.steps if lab.fault is None else args.onset - 1 for lab in labels)
    alarms = sum(lab.alarms for lab in labels)
    halts = sum(lab.halts for lab in labels)
    print(
        f"healthy steps {healthy_steps}: {alarms} false alarms"
        f" ({1000 * alarms / healthy_steps:.1f} per 1000), {halts} HALT"
    )


if __name__ == "__main__":
    main()
