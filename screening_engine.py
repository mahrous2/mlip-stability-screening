"""
Rapid Stability Screening Platform — core compute engine.

Pipeline: file(s) -> ase.Atoms -> AtomicData/Batch -> MACE forward pass
-> batched FIRE2 relaxation with ConvergenceHook -> results.

Requires: nvalchemi-toolkit (with the `mace` + `cu12`/`cu13` extra), ase, torch.
    uv pip install nvalchemi-toolkit
    uv pip install "nvalchemi-toolkit[mace,cu13]"   # or cu12, depending on driver
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from ase import Atoms
from ase.io import read as ase_read

from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import ConvergenceHook
from nvalchemi.dynamics.optimizers import FIRE2
from nvalchemi.models.mace import MACEWrapper


# --------------------------------------------------------------------------
# 1. Ingest: file paths (.xyz / .cif / anything ASE reads) -> Batch
# --------------------------------------------------------------------------

def load_structures(paths: list[str | Path], device: str = "cuda") -> tuple[Batch, list[str]]:
    """Read a list of structure files and build a single GPU-resident Batch.

    Returns the Batch plus the source filenames (same order), so results
    can be mapped back to the uploaded files.
    """
    atomic_data_list: list[AtomicData] = []
    names: list[str] = []

    for p in paths:
        p = Path(p)
        # ase.io.read handles both single-structure files (most .cif) and
        # multi-frame .xyz; take all frames it finds and tag each with the
        # source filename so results are traceable.
        parsed = ase_read(str(p), index=":")
        if isinstance(parsed, Atoms):
            parsed = [parsed]
        for i, atoms in enumerate(parsed):
            data = AtomicData.from_atoms(atoms, device=device)
            atomic_data_list.append(data)
            suffix = f"#{i}" if len(parsed) > 1 else ""
            names.append(f"{p.name}{suffix}")

    if not atomic_data_list:
        raise ValueError("No structures parsed from the given files.")

    batch = Batch.from_data_list(atomic_data_list)
    return batch, names


# --------------------------------------------------------------------------
# 2. Compute engine: model + FIRE2 relaxation
# --------------------------------------------------------------------------

def build_model(
    checkpoint: str = "small-0b",
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    enable_cueq: bool = False,
) -> MACEWrapper:
    """Load a MACE-MP foundation model wrapped for nvalchemi dynamics.

    `checkpoint`: any MACE-MP checkpoint tag ("small-0b", "medium-0b", ...).
    Swap for a fine-tuned checkpoint path once you have domain-specific data
    (e.g. battery electrolyte interfaces, perovskite decomposition).
    """
    return MACEWrapper.from_checkpoint(
        checkpoint,
        device=torch.device(device),
        dtype=dtype,
        enable_cueq=enable_cueq,
    )


@dataclass
class ScreeningResult:
    name: str
    converged: bool
    n_steps_used: int
    final_energy_eV: float
    final_energy_per_atom_eV: float
    max_force_eV_per_A: float
    relaxed_atoms: Atoms
    # Ensemble (query-by-committee) uncertainty — None if no ensemble was supplied.
    energy_std_per_atom_eV: float | None = None
    max_force_disagreement_eV_per_A: float | None = None
    high_uncertainty: bool | None = None


def run_screening(
    batch: Batch,
    names: list[str],
    model: MACEWrapper,
    fmax: float = 0.05,
    dt: float = 0.1,
    n_steps: int = 500,
    ensemble: list[MACEWrapper] | None = None,
    uncertainty_energy_threshold_eV: float = 0.01,
    uncertainty_force_threshold_eV_per_A: float = 0.10,
) -> list[ScreeningResult]:
    """Batched FIRE2 geometry optimization with a force-norm convergence hook.

    Every structure in `batch` is relaxed simultaneously in one GPU pass.
    Stops per-structure once max force component < fmax (eV/A), or after
    n_steps for stragglers.

    If `ensemble` is given (a list of additional wrapped MLIP models, e.g.
    a different MACE checkpoint size), each relaxed structure is re-scored
    by every ensemble member and the disagreement across members is reported
    as an epistemic uncertainty signal (query-by-committee). This flags
    structures the primary model is confidently wrong about — usually
    because they're far from what the MLIP was trained on — as needing a
    DFT check rather than being trusted at face value.
    """
    with FIRE2(
        model=model,
        dt=dt,
        n_steps=n_steps,
        hooks=[ConvergenceHook.from_fmax(fmax)],
    ) as opt:
        relaxed_batch = opt.run(batch)

    uncertainty = None
    if ensemble:
        uncertainty = compute_ensemble_uncertainty(relaxed_batch, [model, *ensemble])

    results: list[ScreeningResult] = []
    for i, (name, data) in enumerate(zip(names, relaxed_batch.to_data_list())):
        energy = float(data.energy.squeeze())
        n_atoms = data.num_nodes
        forces = data.forces
        max_force = float(forces.norm(dim=-1).max()) if forces is not None else float("nan")

        energy_std = uncertainty[i]["energy_std_per_atom_eV"] if uncertainty else None
        force_disagreement = uncertainty[i]["max_force_disagreement_eV_per_A"] if uncertainty else None
        high_unc = None
        if uncertainty is not None:
            high_unc = (
                energy_std > uncertainty_energy_threshold_eV
                or force_disagreement > uncertainty_force_threshold_eV_per_A
            )

        results.append(
            ScreeningResult(
                name=name,
                converged=max_force < fmax,
                n_steps_used=n_steps,  # per-structure step counts require a StepCountHook; see note below
                final_energy_eV=energy,
                final_energy_per_atom_eV=energy / n_atoms,
                max_force_eV_per_A=max_force,
                relaxed_atoms=_data_to_atoms(data),
                energy_std_per_atom_eV=energy_std,
                max_force_disagreement_eV_per_A=force_disagreement,
                high_uncertainty=high_unc,
            )
        )
    return results


# --------------------------------------------------------------------------
# 2b. Uncertainty quantification — ensemble / query-by-committee
# --------------------------------------------------------------------------

def build_ensemble(
    checkpoints: tuple[str, ...] = ("medium-0b",),
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> list[MACEWrapper]:
    """Load additional MACE checkpoints to serve as committee members.

    These are evaluated *in addition to* the primary model used for
    relaxation (see `run_screening`'s `ensemble` argument) — the primary
    model is always committee member zero.

    Cross-architecture diversity (e.g. adding an AIMNet2Wrapper alongside
    MACE) gives a more informative disagreement signal than same-architecture
    checkpoints of different sizes, since correlated errors between MACE
    checkpoints trained the same way will underestimate true uncertainty.
    Left as a follow-up — wire in `nvalchemi.models.aimnet2.AIMNet2Wrapper`
    the same way if you want that.
    """
    return [
        MACEWrapper.from_checkpoint(ckpt, device=torch.device(device), dtype=dtype)
        for ckpt in checkpoints
    ]


def _detach_positions(batch: Batch) -> Batch:
    """Return a Batch with fresh, detached position tensors.

    Relaxed positions coming out of FIRE2 carry autograd history from the
    optimization; re-scoring with other models needs a clean leaf tensor.
    """
    data_list = batch.to_data_list()
    for d in data_list:
        d.positions = d.positions.detach().clone()
    return Batch.from_data_list(data_list)


def compute_ensemble_uncertainty(
    relaxed_batch: Batch,
    committee: list[MACEWrapper],
) -> list[dict[str, float]]:
    """Score a relaxed batch with every committee member and measure disagreement.

    Returns one dict per structure (same order as `relaxed_batch.to_data_list()`):
      - energy_std_per_atom_eV: std of per-structure energy across the committee,
        normalized by atom count (so it's comparable across structure sizes).
      - max_force_disagreement_eV_per_A: worst-case per-atom force-vector std
        across the committee (max over atoms of ||std_m(F_m)||).

    This is standard query-by-committee epistemic uncertainty, not a
    calibrated Bayesian posterior — treat it as a relative ranking signal
    ("relax this one further / verify with DFT") rather than an absolute
    error bar. Calibrating it into real error bars would need a labeled
    reference set (DFT energies/forces for structures similar to what you're
    screening) — a natural next step given a GP background, but out of scope
    for a first pass.
    """
    eval_batch = _detach_positions(relaxed_batch)
    num_nodes_list = eval_batch.num_nodes_list
    n_graphs = eval_batch.num_graphs

    energies: list[torch.Tensor] = []
    forces_per_member: list[tuple[torch.Tensor, ...]] = []

    for model in committee:
        model.model_config.active_outputs = {"energy", "forces"}
        out = model(eval_batch)
        energies.append(out["energy"].detach().squeeze(-1))  # [n_graphs]
        forces_per_member.append(torch.split(out["forces"].detach(), num_nodes_list))

    energies_stacked = torch.stack(energies, dim=0)  # [n_members, n_graphs]
    energy_std = energies_stacked.std(dim=0)  # [n_graphs]

    results: list[dict[str, float]] = []
    for i in range(n_graphs):
        n_atoms = num_nodes_list[i]
        member_forces = torch.stack(
            [forces_per_member[m][i] for m in range(len(committee))], dim=0
        )  # [n_members, n_atoms, 3]
        force_disagreement = float(member_forces.std(dim=0).norm(dim=-1).max())
        results.append(
            {
                "energy_std_per_atom_eV": float(energy_std[i]) / n_atoms,
                "max_force_disagreement_eV_per_A": force_disagreement,
            }
        )
    return results


def _data_to_atoms(data: AtomicData) -> Atoms:
    """Minimal AtomicData -> ase.Atoms round-trip for visualization/export."""
    return Atoms(
        numbers=data.atomic_numbers.cpu().numpy(),
        positions=data.positions.cpu().numpy(),
        cell=data.cell.squeeze(0).cpu().numpy() if data.cell is not None else None,
        pbc=data.pbc.squeeze(0).cpu().numpy() if data.pbc is not None else None,
    )


# --------------------------------------------------------------------------
# 3. End-to-end convenience wrapper
# --------------------------------------------------------------------------

def screen_files(
    paths: list[str | Path],
    checkpoint: str = "small-0b",
    fmax: float = 0.05,
    n_steps: int = 500,
    device: str = "cuda",
    ensemble_checkpoints: tuple[str, ...] | None = ("medium-0b",),
) -> list[ScreeningResult]:
    """End-to-end: files -> relaxation -> (optional) ensemble uncertainty.

    Pass `ensemble_checkpoints=None` to skip UQ entirely (faster, one model).
    """
    batch, names = load_structures(paths, device=device)
    model = build_model(checkpoint=checkpoint, device=device)
    ensemble = build_ensemble(ensemble_checkpoints, device=device) if ensemble_checkpoints else None
    return run_screening(batch, names, model, fmax=fmax, n_steps=n_steps, ensemble=ensemble)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python screening_engine.py structure1.xyz structure2.cif ...")
        sys.exit(1)

    results = screen_files(sys.argv[1:])
    for r in results:
        status = "CONVERGED" if r.converged else "NOT CONVERGED"
        line = (
            f"{r.name:30s} {status:15s} "
            f"E = {r.final_energy_eV:10.4f} eV  "
            f"E/atom = {r.final_energy_per_atom_eV:8.4f} eV  "
            f"max|F| = {r.max_force_eV_per_A:.4f} eV/A"
        )
        if r.energy_std_per_atom_eV is not None:
            flag = "  [HIGH UNCERTAINTY — verify with DFT]" if r.high_uncertainty else ""
            line += (
                f"  | committee: E_std/atom = {r.energy_std_per_atom_eV:.4f} eV, "
                f"max F_disagreement = {r.max_force_disagreement_eV_per_A:.4f} eV/A{flag}"
            )
        print(line)
