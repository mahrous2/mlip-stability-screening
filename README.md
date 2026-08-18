# Rapid Stability Screening Platform

Batched, GPU-accelerated stability screening for atomic and molecular
configurations (e.g. candidate battery/solar-cell materials), built on
[NVIDIA ALCHEMI Toolkit](https://github.com/NVIDIA/nvalchemi-toolkit).

Upload `.xyz` / `.cif` structures, relax them in a single batched GPU pass
with a MACE machine-learned interatomic potential and the FIRE2 optimizer,
and get back convergence status, energetics, and an epistemic-uncertainty
flag telling you which results are worth double-checking with DFT before you
trust them.

**What this is:** a working reference pipeline for MLIP-based batched
screening, built on a toolkit designed for exactly this use case.
**What this isn't (yet):** a decomposition predictor or a calibrated
uncertainty model — see [Known gaps](#known-gaps--next-steps) below. Both are
called out explicitly rather than glossed over.

## Architecture

```
.xyz/.cif files ──► ase.io.read ──► AtomicData / Batch (GPU) ──► MACE
                                                                    │
                                                                    ▼
                                        FIRE2 optimizer + ConvergenceHook
                                        (batched, force-norm < fmax)
                                                                    │
                                                                    ▼
                                relaxed structures ──► (optional) committee
                                re-scoring for uncertainty ──► Streamlit UI
```

## Features

- Batched geometry relaxation — many structures optimized in one GPU pass,
  not a loop.
- MACE-MP-0 foundation model (`MACEWrapper`) — swappable for a fine-tuned
  checkpoint.
- Force-norm convergence via `ConvergenceHook.from_fmax()`.
- Query-by-committee uncertainty: re-scores relaxed structures with a second
  checkpoint and flags high-disagreement results.
- Streamlit UI: upload, configure, run, inspect, export CSV.

## Install

```bash
uv venv --seed --python 3.12
uv pip install "nvalchemi-toolkit[mace,cu13]"   # use cu12 if your driver needs it
uv pip install streamlit pandas ase
```

## Run CLI

```bash
python screening_engine.py structure1.xyz structure2.cif
```

## Run UI

```bash
streamlit run app_streamlit.py
```

## Uncertainty quantification (query-by-committee)

`run_screening(..., ensemble=[...])` re-scores every relaxed structure with
one or more additional MLIP checkpoints and reports the disagreement:

- `energy_std_per_atom_eV` — std of per-structure energy across the committee,
  normalized by atom count.
- `max_force_disagreement_eV_per_A` — worst-case per-atom force-vector std
  across the committee.
- `high_uncertainty` — thresholded flag on the above two.

This is a **relative ranking signal**, not a calibrated Bayesian error bar —
high disagreement means "the primary model is likely extrapolating, verify
with DFT," not "the true error is exactly X eV." Calibrating it into real
error bars needs a labeled reference set (DFT energies/forces for structures
similar to what you're screening) to fit against — a natural next step if
you want to bring GP regression in properly (e.g. GP on `compute_embeddings`
output, calibrated against that reference set), rather than the current
same-architecture MACE-checkpoint committee, which will underestimate true
epistemic uncertainty since both members share correlated failure modes.
Mixing in `AIMNet2Wrapper` as a cross-architecture committee member is a
cheap way to get a more informative disagreement signal.

## Known gaps / next steps

- **Decomposition prediction is not implemented.** `run_screening` gives you a
  relaxed structure, final energy, and convergence status — a stability
  *diagnostic*, not a decomposition *verdict*. To predict decomposition you
  need reference energies (e.g. Materials Project formation energies / convex
  hull) or explicit candidate decomposition-product structures to relax and
  compare energetics against.
- **Per-structure step counts** aren't exposed by the default `opt.run()` call —
  add a lightweight `Hook` at `AFTER_STEP` that increments a counter per
  active (non-converged) system if you need this for reporting.
- **TensorNet** is not a current `nvalchemi.models` wrapper (MatGL integration
  is a separate, in-progress effort on NVIDIA's side) — MACE is the supported
  path today.
- **Variable-cell relaxation**: if you're screening bulk crystals without
  known lattice parameters (e.g. candidate cathode/anode phases), swap `FIRE2`
  for `nvalchemi.dynamics.optimizers.fire.FIREVariableCell` and request
  `stress` in the model's `active_outputs`.
- **Batching by size**: for large upload batches, bucket structures by atom
  count before calling `Batch.from_data_list` to avoid slow stragglers
  dominating wall-clock time.

## Requirements

GPU-only — CUDA 12+, NVIDIA GPU with compute capability >= 7.0 (RTX 20-series
or newer). No CPU fallback is provided; nvalchemi's kernels are Warp/CUDA-based
and batched inference loses its purpose without a GPU.

## License

MIT — see [LICENSE](LICENSE).
