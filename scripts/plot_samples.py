"""
Plot MassSpecGym samples side by side: MS/MS spectrum on the left, annotated molecule on the right.

Usage:
    python scripts/plot_samples.py                          # 4 random spectra -> samples.pdf
    python scripts/plot_samples.py --n_samples 6 --fold test --out test_samples.pdf
    python scripts/plot_samples.py --identifiers MassSpecGymID0000001 MassSpecGymID0000002
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from rdkit import Chem
from rdkit.Chem import Draw


def plot_spectrum(ax, mzs, intensities, precursor_mz, n_labels=5):
    ints = intensities / intensities.max() * 100
    ax.vlines(mzs, 0, ints, color="tab:blue", linewidth=1.2)
    ax.axvline(precursor_mz, color="tab:red", linestyle="--", linewidth=1, label=f"precursor {precursor_mz:.4f}")

    # Label the most intense peaks with their m/z, skipping ones that would overlap an existing label
    xmax = max(mzs.max(), precursor_mz) * 1.08
    labeled = []
    for i in np.argsort(ints)[::-1]:
        if len(labeled) == n_labels or ints[i] < 2:
            break
        if all(abs(mzs[i] - m) > 0.04 * xmax or abs(ints[i] - h) > 8 for m, h in labeled):
            ax.text(mzs[i], ints[i] + 2, f"{mzs[i]:.2f}", ha="center", va="bottom", fontsize=7)
            labeled.append((mzs[i], ints[i]))

    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 115)
    ax.set_xlabel("m/z")
    ax.set_ylabel("Intensity [%]")
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)


def plot_molecule(ax, smiles):
    ax.imshow(Draw.MolToImage(Chem.MolFromSmiles(smiles), size=(500, 400)))
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth", type=str, default=None, help="Local .tsv file (default: download from HF)")
    parser.add_argument("--n_samples", type=int, default=4, help="Number of random spectra to plot")
    parser.add_argument("--identifiers", nargs="+", default=None, help="Plot these spectrum identifiers instead")
    parser.add_argument("--fold", type=str, default=None, help="Sample only from this fold (train/val/test)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="samples.pdf")
    args = parser.parse_args()

    pth = args.pth or hf_hub_download(
        repo_id="roman-bushuiev/MassSpecGym", filename="data/MassSpecGym1.5.tsv", repo_type="dataset"
    )
    df = pd.read_csv(pth, sep="\t")

    if args.identifiers:
        rows = df.set_index("identifier").loc[args.identifiers].reset_index()
    else:
        if args.fold:
            df = df[df["fold"] == args.fold]
        rows = df.sample(args.n_samples, random_state=args.seed)

    fig, axes = plt.subplots(
        len(rows), 2, figsize=(13, 3.6 * len(rows)), gridspec_kw={"width_ratios": [1.7, 1]}, squeeze=False
    )
    for (ax_spec, ax_mol), (_, row) in zip(axes, rows.iterrows()):
        mzs = np.array(row["mzs"].split(","), dtype=float)
        intensities = np.array(row["intensities"].split(","), dtype=float)
        plot_spectrum(ax_spec, mzs, intensities, row["precursor_mz"])
        ax_spec.set_title(
            f"{row['identifier']}  |  {row['adduct']}  |  {row['instrument_type']}  |  "
            f"CE {row['collision_energy']:.1f}  |  fold: {row['fold']}",
            fontsize=9, loc="left",
        )
        plot_molecule(ax_mol, row["smiles"])
        ax_mol.set_title(f"{row['formula']}  |  {row['inchikey']}", fontsize=9)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved {len(rows)} samples to {args.out}")


if __name__ == "__main__":
    main()
