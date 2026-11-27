"""Patch targets/seq_sequence_hamming_acc in merged seqlearning HDF5 files.

The generator at speed/downstream_targets.py:hbn_seqlearning_targets shipped
broken — it read user_answer / correct_answer from the learningBlock_N event
row (always n/a) instead of the dot_noK_OFF rows that follow (where the user
actually submits an answer). All preprocessed seqlearning6 / seqlearning8
buckets therefore have seq_sequence_hamming_acc = NaN for every window, which
crashes any benchmark trained against the column with NaN MSE loss.

This script repairs the column in place using the now-fixed generator, so we
don't have to re-run the (~6h) preprocessing/merge pipeline.

Usage:
    python scripts/patch_seq_hamming.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from speed.downstream_targets import hbn_seqlearning_targets

MERGED = Path("/scratch/agjma/HBN_SPEED_downstream_merged")
HBN_RAW = Path("/dtu-compute/EEG_at_scale/HBN_EEG/hbn_eeg_original")
EVENT_TMIN = -0.1   # matches both hbn_seqlearning6.yaml and hbn_seqlearning8.yaml


_STEM_INDEX: dict[str, Path] | None = None


def _build_stem_index() -> dict[str, Path]:
    """One-shot scan of HBN_RAW. Slow on NFS but amortised across all patches."""
    print(f"[indexing {HBN_RAW} ...]", flush=True)
    idx: dict[str, Path] = {}
    for set_path in HBN_RAW.glob("ds*/sub-*/eeg/*.set"):
        idx[set_path.stem] = set_path
    print(f"[indexed {len(idx):,} .set files]", flush=True)
    return idx


def resolve_set_path(stem: str) -> Path | None:
    """O(1) lookup against a pre-built stem → path index."""
    global _STEM_INDEX
    if _STEM_INDEX is None:
        _STEM_INDEX = _build_stem_index()
    return _STEM_INDEX.get(stem)


def patch_one(h5_path: Path, n_targets: int) -> tuple[int, int, int]:
    """Recompute hamming column in place. Returns (n_windows, n_finite, n_unresolved_files)."""
    with h5py.File(h5_path, "r+") as f:
        files = [s.decode() if isinstance(s, bytes) else s for s in f["files"][:]]
        file_idxs = f["file_idxs"][:]
        time_slices = f["time_slices"][:]
        N = file_idxs.shape[0]
        out = np.full(N, np.nan, dtype=np.float32)

        n_unresolved = 0
        for fi, stem in enumerate(files):
            mask = (file_idxs == fi)
            if not mask.any():
                continue
            set_path = resolve_set_path(stem)
            if set_path is None:
                n_unresolved += 1
                continue
            window_onsets = time_slices[mask, 0] - EVENT_TMIN
            try:
                targets = hbn_seqlearning_targets(
                    set_path, window_onsets, n_targets=n_targets
                )
            except Exception as e:
                print(f"  [skip] {stem}: {e}", file=sys.stderr)
                continue
            out[mask] = targets["seq_sequence_hamming_acc"]

        del f["targets/seq_sequence_hamming_acc"]
        f.create_dataset("targets/seq_sequence_hamming_acc",
                          data=out, dtype=np.float32)
        return N, int(np.isfinite(out).sum()), n_unresolved


def main() -> int:
    grand_total_n, grand_total_ok, grand_unresolved = 0, 0, 0
    for bucket, n in [("seqlearning6", 6), ("seqlearning8", 8)]:
        files = sorted((MERGED / bucket).glob("combined_*.hdf5"))
        if not files:
            print(f"{bucket}: no combined_*.hdf5 files found")
            continue
        bucket_n, bucket_ok, bucket_unres = 0, 0, 0
        print(f"\n=== {bucket} ({len(files)} files, n_targets={n}) ===")
        for fp in files:
            N, ok, unres = patch_one(fp, n)
            bucket_n += N; bucket_ok += ok; bucket_unres += unres
            print(f"  {fp.name}: {ok:>5,}/{N:>5,} finite ({100*ok/N:5.1f}%)"
                  + (f"  [{unres} src files unresolved]" if unres else ""))
        pct = 100 * bucket_ok / bucket_n if bucket_n else 0.0
        print(f"  {bucket} TOTAL: {bucket_ok:,}/{bucket_n:,} finite ({pct:.2f}%)")
        grand_total_n += bucket_n; grand_total_ok += bucket_ok
        grand_unresolved += bucket_unres
    pct = 100 * grand_total_ok / grand_total_n if grand_total_n else 0.0
    print(f"\nDone. {grand_total_ok:,}/{grand_total_n:,} windows finite ({pct:.2f}%) "
          f"across both buckets. {grand_unresolved} unresolved source files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
