"""LAION-fMRI single-trial betas reduced to HCP-MMP1 (Glasser) parcel averages, in the NSD layout.

LAION-fMRI (Hebart lab; laion-fmri.hebartlab.com) used the same continuous
recognition task as NSD ("Have you seen this image before?", old/new answer per
trial; 5 participants x 30 sessions x ~1,050 image trials; images shown 4 or 12
times, at least twice within one session). Its GLMsingle betas (TYPED,
FITHRF_GLMDENOISE_RR) are on each participant's T1w volume grid, so for every
participant and session this script

  1. downloads the session's betas (laion_fmri package, public S3 bucket),
  2. projects them onto fsaverage (164k vertices per hemisphere) with the
     package's own volume -> fsnative -> fsaverage route (Subject.to_template),
  3. z-scores every vertex across the session's trials (as for NSD),
  4. averages the vertices of each HCP-MMP1 parcel (the fsaverage annotation
     used for NSD, so the 180 parcels and their order are identical),
  5. saves a trials x parcels array per hemisphere plus the session's trial
     table, and deletes the downloaded betas (unless --keep).

Output (--out-dir, default data/laion), mirroring data/nsd so xgb_fmri.py can read it:
  subjXX/sessionYY_{lh,rh}.npy     float32, trials x 180, rows in the betas' trial order
  subjXX/sessionYY_trials.tsv      the session's trial table (get_trial_info), same row order
  parcels.txt                      parcel names (copied from --annot-dir / NSD)
Then build_laion_responses.py writes subjXX_responses.tsv from the trial tables.
Participant numbers: sub-01 -> subj01, sub-03 -> subj03, ... (BIDS numbers kept).

Requires: python -m pip install "laion-fmri[template] @ git+https://github.com/ViCCo-Group/LAION-fMRI.git@main"
(pulls numpy, h5py, nibabel, pandas, awscli; the [template] extra adds nilearn,
nitransforms and templateflow, needed for the fsaverage projection). The FreeSurfer reconstruction of
each participant is downloaded once (needed for the surface projection).
Sessions already extracted are skipped, so the script can be restarted.
Disk: one session's betas at a time (a few GB); memory: ~4-5 GB (the session's betas are read once).

Example:
  python "laion fmri/extract_laion_parcel_betas.py" --laion-dir /data/laion_fmri --subjects sub-01 sub-03
"""

import argparse
import shutil
import time
from pathlib import Path

import nibabel.freesurfer as fs
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SUBJECTS = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]


def parcel_index(annot: Path):
    """fsaverage vertex -> parcel column (-1 outside the atlas), parcel names ('L_V1_ROI' -> 'V1')."""
    labels, _, names = fs.read_annot(annot)
    names = [n.decode() for n in names]
    keep = [i for i, n in enumerate(names) if n != "???"]
    column = np.full(len(names) + 1, -1)
    column[keep] = np.arange(len(keep))
    return column[labels], [names[i][2:-4] for i in keep]


def parcel_means(vertex_values: np.ndarray, vertex_parcel: np.ndarray, n_parcels: int) -> np.ndarray:
    """trials x vertices -> trials x parcels, mean over each parcel's finite vertices."""
    out = np.full((vertex_values.shape[0], n_parcels), np.nan, np.float32)
    for p in range(n_parcels):
        v = vertex_values[:, vertex_parcel == p]
        with np.errstate(all="ignore"):
            out[:, p] = np.nanmean(v, axis=1)
    return out


def zscore_vertices(x: np.ndarray) -> np.ndarray:
    """z-score every vertex across the session's trials; constant or empty vertices -> NaN."""
    mean = np.nanmean(x, axis=0, keepdims=True)
    std = np.nanstd(x, axis=0, keepdims=True)
    std[~(std > 0)] = np.nan
    return ((x - mean) / std).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--laion-dir", type=Path, required=True, help="local LAION-fMRI data directory (download target)")
    ap.add_argument("--out-dir", type=Path, default=REPO / "data" / "laion")
    ap.add_argument("--annot-dir", type=Path, default=REPO / "data" / "nsd",
                    help="folder with lh/rh.HCP-MMP1.annot on fsaverage (as used for NSD)")
    ap.add_argument("--subjects", nargs="+", default=SUBJECTS)
    ap.add_argument("--sessions", nargs="+", help="e.g. ses-01 ses-02 (default: all main sessions)")
    ap.add_argument("--chunk", type=int, default=256,
                    help="trials projected to the surface per call (larger = fewer calls, more memory)")
    ap.add_argument("--n-jobs", type=int, default=4, help="parallel S3 transfers")
    ap.add_argument("--keep", action="store_true", help="keep the downloaded betas")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from laion_fmri.config import dataset_initialize
    from laion_fmri.download import download
    from laion_fmri.subject import load_subject

    args.laion_dir.mkdir(parents=True, exist_ok=True)
    dataset_initialize(str(args.laion_dir))

    index = {h: parcel_index(args.annot_dir / f"{h}.HCP-MMP1.annot") for h in ("lh", "rh")}
    assert index["lh"][1] == index["rh"][1]
    parcels = index["lh"][1]
    (args.out_dir / "parcels.txt").write_text("\n".join(parcels) + "\n")

    for subject in args.subjects:
        number = int(subject.split("-")[1])
        sub_dir = args.out_dir / f"subj{number:02d}"
        sub_dir.mkdir(exist_ok=True)
        sessions = args.sessions or [f"ses-{s:02d}" for s in range(1, 31)]
        todo = [s for s in sessions if not all((sub_dir / f"session{int(s[4:]):02d}_{h}.npy").exists()
                                              for h in ("lh", "rh"))]
        print(f"{subject}: {len(todo)} of {len(sessions)} sessions to extract", flush=True)
        if not todo:
            continue
        # anatomy + FreeSurfer recon once (needed for the volume -> surface projection)
        download(subject=subject, ses=todo[0], include_anatomical=True, include_freesurfer=True, n_jobs=args.n_jobs)
        for ses in todo:
            t0 = time.time()
            download(subject=subject, ses=ses, n_jobs=args.n_jobs)
            t_dl = time.time()
            sub = load_subject(subject)
            if not sub.has_freesurfer():
                raise SystemExit(f"{subject}: FreeSurfer recon missing; download(subject, include_freesurfer=True)")
            trials = sub.get_trial_info(session=ses)
            betas = np.asarray(sub.get_betas(session=ses), dtype=np.float32)   # whole session, read once
            n = betas.shape[0]
            assert len(trials) == n, (subject, ses, len(trials), n)
            t_read = time.time()
            parts = {"lh": [], "rh": []}
            for start in range(0, n, args.chunk):                   # both hemispheres per call
                chunk = betas[start:start + args.chunk]
                proj = sub.to_template(chunk, "fsaverage", fsaverage_density="fsaverage")
                if not isinstance(proj, dict):                     # one hemisphere per call instead
                    proj = {hemi: sub.to_template(chunk, "fsaverage", hemi=hemi, fsaverage_density="fsaverage")
                            for hemi in ("L", "R")}
                for hemi, h in (("L", "lh"), ("R", "rh")):
                    parts[h].append(np.asarray(proj[hemi], dtype=np.float32))
                print(f"    projected trials {start + 1}-{min(start + args.chunk, n)} of {n} "
                      f"({time.time() - t_read:.0f} s)", flush=True)
            del betas
            t_proj = time.time()
            surf = {}
            for h in ("lh", "rh"):
                vert = np.concatenate(parts[h], axis=0)                     # trials x 163842
                assert vert.shape[1] == len(index[h][0]), (vert.shape, len(index[h][0]))
                surf[h] = parcel_means(zscore_vertices(vert), index[h][0], len(parcels))
                del vert
            del parts
            number_ses = int(ses[4:])
            for h in ("lh", "rh"):
                tmp = sub_dir / f"session{number_ses:02d}_{h}.tmp.npy"
                np.save(tmp, surf[h])
                tmp.replace(sub_dir / f"session{number_ses:02d}_{h}.npy")
            trials.to_csv(sub_dir / f"session{number_ses:02d}_trials.tsv", sep="\t", index=False)
            if not args.keep:                                            # free the disk for the next session
                ses_dir = args.laion_dir / "derivatives" / "glmsingle-tedana" / subject / ses
                if ses_dir.exists():
                    shutil.rmtree(ses_dir)
            print(f"{subject} {ses}: {n} trials, {time.time() - t0:.0f} s (download {t_dl - t0:.0f}, "
                  f"read {t_read - t_dl:.0f}, projection {t_proj - t_read:.0f}, parcels {time.time() - t_proj:.0f})",
                  flush=True)


if __name__ == "__main__":
    main()
