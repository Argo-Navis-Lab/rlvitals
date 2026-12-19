# rlvitals

Run-health checks for reinforcement learning on language models: loss and gradient spikes,
divergence, entropy collapse and explosion, and groups that have stopped learning, caught while
the run is still going.

rlvitals reads the metrics your trainer already logs, one step at a time, and says when the run
looks wrong, with a severity that advises what to do:

| Severity | Meaning | Raised for |
|---|---|---|
| `WARN` | look at the run | a spike in loss, grad_norm, kl or entropy; a collapse in entropy or flat groups |
| `SNAPSHOT` | keep a checkpoint now, while the weights are sound | grad_norm growing steadily |
| `HALT` | stop: the run is ruined | a NaN or an infinity in loss or grad_norm |

It only advises: unless you ask it to, it never touches the run. The core is pure Python with no
dependencies; importing `rlvitals` never imports torch.

## Install

    pip install rlvitals                  # the monitor, the hooks and the rlvitals command
    pip install "rlvitals[transformers]"  # and the Hugging Face / TRL callback

Python 3.10 or newer.

## With TRL (or any Hugging Face Trainer)

```python
from rlvitals.callback import RLVitalsCallback
from trl import GRPOConfig, GRPOTrainer

trainer = GRPOTrainer(
    ...,
    args=GRPOConfig(..., beta=0.04, logging_steps=1),
    callbacks=[RLVitalsCallback()],
)
trainer.train()
```

Each event is printed to standard error where it starts:

    rlvitals: step 64: WARN, collapse in flat_groups (mean 1, limit 0.9)

The callback reads TRL's GRPOTrainer names out of the box (`frac_reward_zero_std` as flat
groups; loss, grad_norm, kl and entropy as they are). Two settings matter:

- `beta` above 0, or TRL logs no kl to watch;
- `logging_steps=1` if you can: the detectors count logged steps, and the defaults were tuned on
  one log a step. With TRL's default of 10, each window spans ten times as many training steps.

`RLVitalsCallback(stop_on_halt=True)` stops training at a HALT, and `save_on_snapshot=True`
saves a checkpoint at a SNAPSHOT. `callback.events` holds every event found.

## Alerts that reach you

A hook is a function of an event. Webhooks post each event as JSON, with the standard library
only:

```python
from rlvitals.hooks import only, slack_body, webhook
from rlvitals.watch import print_event

hooks = (print_event, only({"HALT", "SNAPSHOT"}, webhook(SLACK_URL, body=slack_body)))
RLVitalsCallback(hooks=hooks)
```

`discord_body` fits a Discord webhook; the default body carries every field of the event, for
ntfy or a server of your own. A failing hook becomes a warning, never the run's end.

## Any other trainer

A `Watch` takes one step's metrics under your trainer's names, mapped onto rlvitals' five:
`loss`, `grad_norm` (before clipping), `kl`, `entropy` (nats per token) and `flat_groups` (the
share of groups whose samples all got the same reward). Metrics you don't have are skipped.

```python
from rlvitals.watch import Watch

watch = Watch(names={"actor/pg_loss": "loss", "actor/grad_norm": "grad_norm"})
for step, metrics in training_loop():
    for event in watch.step(step, metrics):
        if event.severity == "HALT":
            break
```

`Monitor` is the same without the names and the hooks, and `monitor.state()` /
`load_state()` carry it across a resumed run.

## A finished run

    rlvitals replay output/checkpoint-200/trainer_state.json --trl
    rlvitals replay metrics.jsonl --name pg_loss=loss --step-key iteration

replays a saved log (a `trainer_state.json`, or JSON Lines with one step a line) as if it were
live: each event on standard error, then a summary.

## How the defaults were chosen

The detectors' settings were tuned on fault-injection runs, then frozen before any held-out run
was scored. Each run is Qwen2.5-0.5B-Instruct trained with TRL's GRPO on GSM8K for 200 steps; in
a fault run, one of five faults switches on at step 60: a learning rate 100 times too high,
clipping off with a learning rate 10 times too high, a reward function that returns 0, sampling
at temperature 1.5 while training at 1, and an activation that grows until float16 overflows.
A fault is caught when rlvitals' first event comes at or before the step where the run visibly
fails (a NaN, or the reward falling to half).

The pass criteria were set in advance: at least 70% of faults caught, every fault type caught at
least once, at most 5 false alarms per 1000 healthy steps and no HALT on one, and a median lead
of at least 5 steps.

| Runs | Caught | Fault types | False alarms / 1000 | HALT | Median lead |
|---|---|---|---|---|---|
| development (seeds 1, 2; tuned on) | 10/10 | 5/5 | 0.8 | 0 | 6 steps |
| held-out (seeds 3 to 6) | pending | | | | |

[experiments/](experiments/) holds the runs' scripts, the tuning bench and the scorer.

What this does not show: one model size, one task, one trainer, and faults that were injected,
not found in the wild. A run unlike these may need other thresholds: every detector takes its
own (`SpikeDetector(threshold=...)`, `CollapseDetector(window=...)`), and `Monitor` takes the
detectors.

## License

Apache-2.0. See [LICENSE](LICENSE).
