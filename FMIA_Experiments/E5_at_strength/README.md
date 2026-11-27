# E5 — Robustness–privacy trade-off: adversarial-training strength and method

**Question.** This is the paper's central claim as a dose–response curve. As adversarial training gets stronger and evasion gets harder:
- Does membership leakage through fluctuation grow?
- Does confidence-based leakage shrink?
- Does CF-MIA stay the strongest attack along the whole curve?

## v2 re-run: ε sweep, CF-MIA v2, stronger evasion

**New models (36):** N-FGSM at ε = 1, 6, 12 /255 (8 models each) and TRADES at ε = 2, 4 /255
(6 models each; TRADES costs ~37 min per model and is trained after N-FGSM).  The report draws the full
N-FGSM curve (ε = 0, 1, 2, 4, 6, 8, 12, 16) and a TRADES curve (ε = 0, 2, 4, 8).
**Expected time:** two sessions.

**How to re-run (same Kaggle account as the first run):**

1. The updated code must be on GitHub (the notebook clones `main`), or upload this folder as a Kaggle Dataset.
2. Open this experiment's notebook.  **Add Input → Your Work → Notebooks →** this notebook, and pick the
   version whose output says **COMPLETE** (the full run, not the smoke test).  The run copies that output
   (`results_E5_at_strength`) and reuses every trained model and cached signal in it.
3. Keep `SMOKE = False` and `PARTIAL = False`, then **Save Version → Save & Run All (Commit)**.
4. If `STATUS.md` says *NOT FINISHED*, attach the newest version's output the same way and Save Version again.
5. When `STATUS.md` says **COMPLETE**, download the output.  New in `summary/`: `REPORT.md` §4 (CF-MIA
   against every existing attack, per target), §5 (ε sweeps, with figures `sweep_*.png`), `sweep.csv`,
   `evasion.csv` (per-model evasion, fit and member/non-member numbers).

What every v2 run does on top of the first run: (a) adds stronger and black-box evasion to every model
(PGD-50 with 2 restarts, FGSM, transfer PGD-10 from standard surrogates; a few minutes per model), and
(b) re-scores every attack with the v2 suite: CF-MIA v2 (calibrated confidence, population-ratio and
fluctuation features, gradient-boosted combiner), its ablations (`cfmia_conf_*` = without fluctuation,
`cfmia_fl_*` = fluctuation only) and three equal-query-budget baselines (LiRA offline and RMIA
online/offline over the same 18 augmented queries).

## Design

CIFAR-10, ResNet-18, 50 epochs, last-epoch models:

| Family | Training | Models |
|---|---|---|
| `std` | standard (2 of them are the transfer sources) | 10 |
| `nfgsm2`, `nfgsm4`, `nfgsm8`, `nfgsm16` | N-FGSM at ε = 2, 4, 8, 16 /255 | 8 each |
| `pgd8` | PGD-5 adversarial training, ε = 8/255 | 6 (trained last) |
| `trades8` | TRADES β = 6, 5 steps, ε = 8/255 | 6 (trained last) |

Transfer probes always come from **standard** surrogates, so the attacker never needs to know the defence.

Per family (3 targets each):
- `GB_F`: references trained like the victim.
- `GB_F_recipeX`: standard references only, defence unknown.
- `WB_F`: white-box.

## What to look at

- **§4 trade-off figure.** x = test accuracy under PGD (robustness); y = TPR@1% of Shokri, LiRA, RMIA, Song'19, the paper's attack and CF-MIA. The paper's story needs the CF-MIA − LiRA gap to grow to the right.
- **Section 1:** member − non-member robust gap vs ε. This is the mechanism (robust overfitting).
- **Evasion table:** FGSM/PGD success per family. This is the evasion half of the trade-off.
- **TRADES:** it explicitly trains output stability on the training set, so it is the best case for fluctuation.

## Cost

54 models. PGD/TRADES cost about 3× N-FGSM per model. Expect about 2–3 sessions; the N-FGSM curve is ready after the first.

## Running on Kaggle (this account only)

1. **Account set-up:** phone-verify the account (GPU and internet need it).
2. **Code**, either way:
   - **Git:** the notebook clones `NCRL-IIITB/Evasion_MIA`. For a private repository, add a Kaggle secret `GITHUB_TOKEN` (Add-ons → Secrets).
   - **Dataset:** upload this folder (`FMIA_Experiments/E5_at_strength`) as a private Kaggle Dataset and add it as an input. The notebook finds it.
3. **Create the notebook:** File → Import Notebook → `kaggle_notebook.ipynb` from this folder. Then set:
   - Accelerator: **GPU T4 x2**
   - Internet: **On**
4. **Smoke test:** set `SMOKE = True` → **Save Version → Save & Run All (Commit)**. Check `results_E5_at_strength_smoke/STATUS.md` = COMPLETE (20–40 min).
5. **Full run:** set `SMOKE = False` → **Save & Run All (Commit)**. The run stops by itself after 11 h.
6. **Resume:** if `results_E5_at_strength/STATUS.md` says *NOT FINISHED*: **Add Input → Your Work → Notebooks →** this notebook (latest version) → **Save Version** again. It restores the attached output and continues. Training resumes from the last epoch.
7. **Early look:** `PARTIAL = True` attacks with the models finished so far. Results are recomputed when more references arrive.

Lab GPU instead: `python run.py` in this folder (one worker per visible GPU).

## Output (`results_E5_at_strength/`)

| Path | Content |
|---|---|
| `summary/REPORT.md` | models, evasion, **headline CF-MIA vs strongest existing attack**, every attack per setting, ROC figures |
| `summary/leaderboard.csv` | mean ± std per (setting, attack) |
| `summary/attack_results.csv` | one row per (setting, target, attack), including single-statistic rows |
| `attacks/<setting>__<target>.json` | raw metrics, chosen probes, RMIA *a*, references used |
| `models/<id>/` | weights (fp16), `meta.json` (recipe, history, train/test metric), `keep.npy` (membership) |
| `signals/<id>.npz` | cached per-record statistics (re-run attacks without a GPU: `python run.py --partial`) |
| `evasion/<id>.json` | clean / FGSM / PGD test metric, member vs non-member clean and robust correctness |
| `STATUS.md`, `logs/` | progress, one log per task |

Do not change `config.py` between sessions of one run. Model seeds and membership masks derive from the model names, but probes and settings must stay identical across sessions.
