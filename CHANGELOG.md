# Changelog

## 0.1.0 (unreleased)

The first release.

- Spike, divergence and collapse detectors, and a monitor that turns what they find into WARN,
  SNAPSHOT and HALT events, with a state that survives a resumed run.
- A watch that reads a trainer's own metric names, and alert hooks: print, webhooks (Slack,
  Discord, any JSON endpoint), and a severity filter.
- A Hugging Face Trainer callback that reads TRL's GRPOTrainer names, and can stop at a HALT or
  save at a SNAPSHOT.
- `rlvitals replay`, for a saved trainer_state.json or JSON Lines log.
- Defaults tuned on fault-injection runs and frozen before the held-out runs (p9s2): spikes in
  entropy too, a spike threshold of 10 standard deviations, and a 5-step collapse window.
