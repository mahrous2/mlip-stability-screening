"""
Rapid Stability Screening Platform — Streamlit front end.

Run with:  streamlit run app_streamlit.py

This is a groundwork scaffold: file upload -> temp dir -> screening_engine
-> results table + plots. Model loading is cached across reruns so the
MACE checkpoint isn't reloaded to GPU on every button click.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from screening_engine import build_ensemble, build_model, load_structures, run_screening

st.set_page_config(page_title="Rapid Stability Screening", layout="wide")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner="Loading MLIP checkpoint onto GPU...")
def get_model(checkpoint: str, device: str):
    return build_model(checkpoint=checkpoint, device=device)


@st.cache_resource(show_spinner="Loading committee models for uncertainty scoring...")
def get_ensemble(checkpoints: tuple[str, ...], device: str):
    return build_ensemble(checkpoints, device=device)


def main() -> None:
    st.title("Rapid Stability Screening Platform")
    st.caption(
        "Batched geometry optimization for atomic/molecular stability screening, "
        "powered by NVIDIA ALCHEMI Toolkit."
    )

    if DEVICE == "cpu":
        st.warning(
            "No CUDA device detected — nvalchemi is GPU-first and this will be slow. "
            "Run on a CUDA-capable machine for real throughput."
        )

    with st.sidebar:
        st.header("Run configuration")
        checkpoint = st.selectbox("MACE checkpoint", ["small-0b", "medium-0b"], index=0)
        fmax = st.number_input(
            "Convergence threshold — max |force| (eV/A)",
            min_value=0.001, max_value=1.0, value=0.05, step=0.01, format="%.3f",
        )
        n_steps = st.number_input("Max FIRE2 steps", min_value=10, max_value=5000, value=500, step=10)
        dt = st.number_input("Initial timestep (fs)", min_value=0.01, max_value=2.0, value=0.1, step=0.01)

        st.divider()
        st.subheader("Uncertainty quantification")
        enable_uq = st.checkbox("Score with committee (query-by-committee UQ)", value=True)
        st.caption(
            "Re-scores each relaxed structure with a second MACE checkpoint and "
            "reports disagreement as an epistemic uncertainty signal — flags "
            "structures worth verifying with DFT rather than trusting outright."
        )
        force_unc_threshold = st.number_input(
            "Force disagreement flag threshold (eV/A)",
            min_value=0.01, max_value=1.0, value=0.10, step=0.01, format="%.2f",
            disabled=not enable_uq,
        )

    uploaded = st.file_uploader(
        "Upload structure files (.xyz, .cif)",
        type=["xyz", "cif"],
        accept_multiple_files=True,
    )

    run_clicked = st.button("Run stability screening", type="primary", disabled=not uploaded)

    if run_clicked and uploaded:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = []
            for f in uploaded:
                p = Path(tmpdir) / f.name
                p.write_bytes(f.getvalue())
                paths.append(p)

            with st.spinner(f"Relaxing {len(paths)} structure(s) on {DEVICE}..."):
                batch, names = load_structures(paths, device=DEVICE)
                model = get_model(checkpoint, DEVICE)
                ensemble = get_ensemble(("medium-0b",), DEVICE) if enable_uq else None
                results = run_screening(
                    batch, names, model, fmax=fmax, dt=dt, n_steps=n_steps,
                    ensemble=ensemble,
                    uncertainty_force_threshold_eV_per_A=force_unc_threshold,
                )

            st.session_state["results"] = results

    results = st.session_state.get("results")
    if not results:
        st.info("Upload structures and click Run to screen them.")
        return

    has_uq = results[0].energy_std_per_atom_eV is not None

    rows = [
        {
            "structure": r.name,
            "converged": r.converged,
            "final energy (eV)": r.final_energy_eV,
            "energy/atom (eV)": r.final_energy_per_atom_eV,
            "max |force| (eV/A)": r.max_force_eV_per_A,
        }
        for r in results
    ]
    if has_uq:
        for row, r in zip(rows, results):
            row["committee E_std/atom (eV)"] = r.energy_std_per_atom_eV
            row["committee max F_disagreement (eV/A)"] = r.max_force_disagreement_eV_per_A
            row["high uncertainty"] = r.high_uncertainty

    df = pd.DataFrame(rows)

    st.subheader("Results")
    if has_uq:
        st.dataframe(
            df.style.apply(
                lambda row: ["background-color: #4a1f1f" if row.get("high uncertainty") else "" for _ in row],
                axis=1,
            ),
            use_container_width=True,
        )
    else:
        st.dataframe(df, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.bar_chart(df.set_index("structure")["energy/atom (eV)"])
    with col2:
        st.bar_chart(df.set_index("structure")["max |force| (eV/A)"])

    m1, m2 = st.columns(2)
    n_conv = int(df["converged"].sum())
    m1.metric("Converged / total", f"{n_conv} / {len(df)}")
    if has_uq:
        n_flagged = int(df["high uncertainty"].sum())
        m2.metric("Flagged (high uncertainty)", f"{n_flagged} / {len(df)}")
        st.caption(
            "Query-by-committee disagreement — a relative ranking signal, not a "
            "calibrated error bar. Flagged structures are candidates for a DFT "
            "single-point check before trusting the relaxation result."
        )

    st.download_button(
        "Download results as CSV",
        data=df.to_csv(index=False).encode(),
        file_name="stability_screening_results.csv",
        mime="text/csv",
    )

    st.caption(
        "Note: convergence + energy/atom indicate a relaxed local minimum, "
        "not a decomposition verdict. Decomposition-pathway analysis "
        "(comparing against candidate decomposition products / a reference "
        "convex hull) is a planned extension, not implemented here yet."
    )


if __name__ == "__main__":
    main()
