# Experiments

The runs behind rlvitals' evaluation. They are not part of the package: they need Python 3.11+,
a GPU, and `trl==1.18.2` on top of `rlvitals[transformers]`.

## The pilot (pilot.py)

One healthy GRPO run: Qwen2.5-0.5B-Instruct on GSM8K's training problems, 200 steps of 4
prompts x 8 completions, learning rate 1e-6 (constant), KL coefficient 0.04, completions up to
256 tokens, float16 autocast on a T4. It measures the step time and what TRL logs, so the
fault runs can be priced and the pass thresholds proposed.

On Kaggle (a phone-verified account; Settings: Accelerator GPU T4 x2, Internet on), in a new
notebook, one cell each:

    !git clone https://github.com/Argo-Navis-Lab/rlvitals
    %cd rlvitals
    !git checkout COMMIT
    !pip install -q trl==1.18.2 -e ".[transformers]"
    !CUDA_VISIBLE_DEVICES=0 python experiments/pilot.py --out /kaggle/working/pilot
    !rlvitals replay /kaggle/working/pilot/metrics.jsonl --trl

COMMIT is the full hash of the commit to run. `CUDA_VISIBLE_DEVICES=0` keeps the run on one
T4: with two visible, the Trainer splits every batch across both. Run it with Save Version ->
Save & Run All (Commit), which keeps going with the browser closed; /kaggle/working/pilot is
then in the version's output.

On a Mac or any CPU, a tiny model checks that the script runs (about a minute):

    uv run --no-project --python 3.12 --with trl==1.18.2 --with-editable ".[transformers]" python experiments/pilot.py --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 --out /tmp/pilot-try --steps 4 --problems 16 --completion-tokens 32


## The fault runs (faults.py)

The same run with `--fault NAME`: from step 60 (`--onset`) to the end, one fault is on.

| Fault | What changes from step 60 |
|---|---|
| lr | the learning rate is 100 times higher (1e-4) |
| unclipped | gradient clipping is off and the learning rate is 10 times higher (1e-5) |
| reward | the reward function returns 0 for every completion |
| temperature | generation samples at temperature 1.5 (the training pass keeps 1) |
| fp16 | a middle layer's MLP input grows 1.1 times a step in the training pass, until float16 overflows |

The strengths are guesses until the development runs; they are fixed before any held-out run.
Temperature started at 0.1: on seed 1 the reward rose instead of falling, so it is 1.5 (p8s3).
Development runs use seeds 1 and 2, held-out runs seeds 3 to 5 (healthy ones 3 to 6).

Kaggle's T4 x2 runs two at once, one on each GPU. In place of the pilot's run cell:

    !CUDA_VISIBLE_DEVICES=0 python experiments/pilot.py --fault lr --seed 1 --out /kaggle/working/lr-s1 > /kaggle/working/lr-s1.txt 2>&1 & CUDA_VISIBLE_DEVICES=1 python experiments/pilot.py --fault fp16 --seed 1 --out /kaggle/working/fp16-s1 > /kaggle/working/fp16-s1.txt 2>&1; wait

Each run's printed output goes to its own .txt file beside its folder.


## The labels (label.py)

Each run's visible failure step V and whether rlvitals caught the fault first, by the plan's
rules. It needs only rlvitals, so it runs on the Mac, on a run's metrics.jsonl or its printed
.txt (named FAULT-sSEED.txt or healthy-sSEED.txt):

    uv run python experiments/label.py ~/Downloads/lr-s1.txt ~/Downloads/fp16-s1.txt

## The bench (tune.py)

P9 tunes the detectors on the development runs only: seeds 1 and 2, and the pilot as healthy-s0
(not held-out; it ran the same healthy settings). The bench replays them under each candidate
setting and checks the plan's four pass criteria. The setting it picks is frozen before any
held-out run is scored:

    uv run python experiments/tune.py ~/Downloads/rlvitals-p8/*.txt