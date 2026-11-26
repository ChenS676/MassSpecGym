"""
Quick tour of the MassSpecGym dataset: table layout, metadata distributions, and a few raw samples.

Usage:
    python scripts/explore_dataset.py                    # downloads MassSpecGym1.5.tsv from HuggingFace
    python scripts/explore_dataset.py --pth path/to.tsv  # use a local copy
"""
import argparse

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download


def section(title: str):
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth", type=str, default=None, help="Local .tsv file (default: download from HF)")
    parser.add_argument("--n_samples", type=int, default=3, help="Number of example spectra to print")
    args = parser.parse_args()

    pth = args.pth or hf_hub_download(
        repo_id="roman-bushuiev/MassSpecGym", filename="data/MassSpecGym1.5.tsv", repo_type="dataset"
    )
    df = pd.read_csv(pth, sep="\t")
    
    # 1. Table layout: one row = one MS/MS spectrum + its annotated molecule
    section("1. Table layout")
    print(f"File: {pth}")
    print(f"Rows (spectra): {len(df):,}   Columns: {len(df.columns)}")
    print(df.dtypes.to_string())

    # 2. Splits. Folds are split by molecular structure (MCES), so test molecules are dissimilar to train
    section("2. Folds")
    folds = df.groupby("fold").agg(spectra=("identifier", "size"), unique_mols=("inchikey", "nunique"))
    print(folds.to_string())
    print(f"\nUnique molecules overall (2D InChIKey): {df['inchikey'].nunique():,}")
    print(f"Spectra per molecule: mean {len(df) / df['inchikey'].nunique():.1f}, "
          f"max {df['inchikey'].value_counts().max()}")

    # 3. Acquisition metadata
    section("3. Metadata distributions")
    for col in ["adduct", "instrument_type", "simulation_challenge"]:
        if col in df.columns:
            print(f"\n{col}:\n{df[col].value_counts(dropna=False).to_string()}")
    for col in ["precursor_mz", "parent_mass", "collision_energy"]:
        if col in df.columns:
            print(f"\n{col}:\n{df[col].describe().round(2).to_string()}")

    # 4. Peaks are stored as comma-separated strings; parse to arrays
    section("4. Peak statistics")
    df["mzs"] = df["mzs"].apply(lambda s: np.array(s.split(","), dtype=float))
    df["intensities"] = df["intensities"].apply(lambda s: np.array(s.split(","), dtype=float))
    n_peaks = df["mzs"].apply(len)
    print(f"Peaks per spectrum:\n{n_peaks.describe().round(1).to_string()}")
    max_int = df["intensities"].apply(np.max)
    print(f"\nMax intensity per spectrum (1.0 => normalized): min {max_int.min():.3f}, max {max_int.max():.3f}")

    # 5. Raw examples
    
    section(f"5. {args.n_samples} example samples")
    meta_cols = [c for c in df.columns if c not in ("mzs", "intensities")]
    for _, row in df.sample(args.n_samples, random_state=0).iterrows():
        print("-" * 80)
        for c in meta_cols:
            print(f"{c:>22}: {row[c]}")
        top = np.argsort(row["intensities"])[::-1][:10]
        print(f"{'peaks':>22}: {len(row['mzs'])} total; top-10 by intensity (m/z, int):")
        for i in sorted(top, key=lambda i: row["mzs"][i]):
            print(f"{'':>24}{row['mzs'][i]:10.4f}  {row['intensities'][i]:.3f}")

    # 6. What a model actually receives (optional; needs the massspecgym package installed)
    section("6. Model-ready sample via MassSpecDataset")
    try:
        from massspecgym.data import MassSpecDataset
        from massspecgym.data.transforms import SpecTokenizer, MolFingerprinter

        dataset = MassSpecDataset(
            spec_transform=SpecTokenizer(n_peaks=60),
            mol_transform=MolFingerprinter(),
            pth=pth,
        )
        item = dataset[0]
        for k, v in item.items():
            desc = f"tensor{tuple(v.shape)} {v.dtype}" if hasattr(v, "shape") else repr(v)
            print(f"{k:>14}: {desc}")
        print(f"\nspec[:5] (m/z, intensity rows):\n{item['spec'][:5]}")
        print(f"mol fingerprint bits set: {int(item['mol'].sum())} / {item['mol'].numel()}")
    except ImportError as e:
        print(f"Skipped ({e}). Install with `pip install -e .` to see transformed samples.")


if __name__ == "__main__":
    main()
