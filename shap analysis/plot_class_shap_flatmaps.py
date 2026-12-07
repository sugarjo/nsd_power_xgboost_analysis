"""Three flatmaps: SHAP for the true class on correct new, recent and consolidated trials.

For each trial type k (correct test-set trials of that type only) the SHAP
value of class k's output, i.e. how much each region pushed the model towards
the correct answer k (> 0 towards k, < 0 away from k). With --versus-rest:
SHAP(k) minus the mean SHAP of the other two classes, which is what changes the
predicted probability (softmax ignores a shift shared by all three outputs);
for new trials this equals the new-vs-seen contrast. Per trial summed over
the region's features (all bands and seconds, or --bands; parcels of a merged
region summed, missing features left out), averaged over the participant's
trials of that type, then across participants with the region. One shared
colour scale (the largest |value| of the three maps); the --n-labels largest
regions of each map are named.

Works for the sEEG model (features "<parcel> | <band><second>", merge table
with --merged) and the fMRI model from xgb_fmri.py ("<parcel> | BOLD1"; with
--hemispheres separate the L_/R_ features are shown for --hemisphere).

Examples:
  python plot_class_shap_flatmaps.py --pkl real_data_bipolar_xgboost_3w.pkl \\
      --merged "../electrode coverages/figures/merged_regions_min4_staged.csv"
  python plot_class_shap_flatmaps.py --pkl ../data/nsd/xgb/nsd_fmri_xgboost.pkl --tag fmri

Written to --out-dir: class_shap_flatmaps[_<tag>].{svg,pdf,png,csv}
"""

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from plot_new_vs_repeated import (ASEG_LABELS, DIVERGING, INK, INK_MUTED, draw_region_map, load_flatmap,  # noqa: E402
                                  merge_regions)
from signed_shap import feature_columns  # noqa: E402

plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})
CLASSES = [(1, 0, "New"), (2, 1, "Recent"), (3, 2, "Consolidated")]   # image_category, SHAP class, name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkl", type=Path, default=REPO / "random_data_bipolar_xgboost_3w.pkl")
    ap.add_argument("--merged", type=Path, help="merge table (sEEG), e.g. merged_regions_min4_staged.csv")
    ap.add_argument("--bands", nargs="+", help="only these bands (sEEG), e.g. GammaL GammaH Ripple")
    ap.add_argument("--hemisphere", choices=["L", "R"], default="L", help="fMRI with separate hemispheres")
    ap.add_argument("--min-subjects", type=int, default=3)
    ap.add_argument("--n-labels", type=int, default=5)
    ap.add_argument("--cache", type=Path, default=REPO / "data" / "fsaverage")
    ap.add_argument("--versus-rest", action="store_true",
                    help="true class minus the mean of the other two classes, instead of the true class alone")
    ap.add_argument("--predicted-correctly", action="store_true",
                    help="only trials the model also predicted as their true type")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-dir", type=Path, default=HERE / "figures")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_pickle(args.pkl)
    m = data["models"]
    shap = np.asarray(m["test_shap_values"])                       # trials x features x classes
    test = m.get("test_shap_data", m["test_data"])                # subsample explained (--shap-max-trials)
    names = list(m["xgboost"].feature_names_in_)
    cols = feature_columns(names)
    missing = data["features"].loc[test, names].isna().to_numpy()
    category = np.abs(test.get_level_values("image_category").to_numpy()).astype(int)
    predicted_ok = np.ones(len(test), bool)
    if args.predicted_correctly:                 # the model's prediction for each test trial
        pred = m["xgboost"].predict_proba(data["features"].loc[test, names]).argmax(1)
        predicted_ok = pred == category - 1
        print("correctly predicted:", ", ".join(f"{n} {predicted_ok[category == c].mean():.0%}" for c, _, n in CLASSES))

    regions = None
    maps, rows = {}, []
    for cat, k, name in CLASSES:
        sel = (category == cat) & predicted_ok
        val = shap[sel, :, k]
        if args.versus_rest:                   # true class vs the average of the other two
            others = [j for j in range(3) if j != k]
            val = val - shap[sel][:, :, others].mean(-1)
        v = pd.DataFrame(np.where(missing[sel], np.nan, val), index=test[sel], columns=cols)
        miss = pd.DataFrame(missing[sel], index=test[sel], columns=cols)
        if args.bands:
            keep = v.columns.get_level_values("band").isin(args.bands)
            v, miss = v.loc[:, keep], miss.loc[:, keep]
        region = v.columns.get_level_values("region")
        if region.str[:2].isin(["L_", "R_"]).all():               # fMRI, separate hemispheres
            keep = region.str.startswith(args.hemisphere + "_")
            v, miss = v.loc[:, keep], miss.loc[:, keep]
            v.columns = pd.MultiIndex.from_arrays([v.columns.get_level_values(0).str[2:],
                                                   v.columns.get_level_values(1), v.columns.get_level_values(2)],
                                                  names=v.columns.names)
            miss.columns = v.columns
        if args.merged:
            v, miss, regions = merge_regions(v, miss, args.merged)
        per_trial = v.T.groupby(level="region").sum(min_count=1).T          # NaN if the trial has no feature there
        subj = per_trial.groupby(level="subject").mean()
        n = subj.notna().sum()
        mean = subj.mean()[n >= args.min_subjects]
        maps[name] = mean
        rows.append(pd.DataFrame({"trial_type": name, "mean": subj.mean(), "sem": subj.sem(), "n_subjects": n}))
        print(f"\n{name} ({sel.sum()} trials, {len(subj)} subjects): largest |SHAP|\n"
              + mean.reindex(mean.abs().sort_values(ascending=False).index).head(8).round(4).to_string())

    vmax = max(float(s[~s.index.isin(list(ASEG_LABELS))].abs().max()) for s in maps.values())
    norm = TwoSlopeNorm(0, -vmax, vmax)
    geo = load_flatmap(args.cache)
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.6), facecolor="white", gridspec_kw=dict(wspace=0.04))
    for ax, (name, s) in zip(axes, maps.items()):
        draw_region_map(ax, geo, s, norm, n_labels=args.n_labels, cmap=DIVERGING, regions=regions,
                        rank_outside=True)
        ax.set_title(f"Correct {name.lower()} trials{', predicted ' + name.lower() if args.predicted_correctly else ''}:"
                     f"\nSHAP for “{name.lower()}”"
                     + (" vs the other two" if args.versus_rest else ""), fontsize=11, color=INK, loc="left")
    cax = axes[2].inset_axes([0.45, -0.06, 0.5, 0.03])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING), cax=cax, orientation="horizontal",
                      extend="both")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=INK_MUTED, length=0)
    cb.set_label(("SHAP(true class) − mean SHAP(other classes)" if args.versus_rest else "SHAP for the true class")
                 + " (log-odds); > 0 pushes towards the correct label", fontsize=7.5, color=INK)
    from matplotlib.collections import PolyCollection
    for coll in fig.findobj(PolyCollection):
        if len(coll.get_paths()) > 1000:
            coll.set_rasterized(True)
    fig.text(0.02, -0.02, textwrap.fill(
        "Correct test-set trials of each type"
        + (" that the model also predicted as that type" if args.predicted_correctly else "") + "; "
        + ("SHAP of the true class's output minus the mean SHAP of the other two classes" if args.versus_rest else
           "SHAP value of the true class's output")
        + " per feature, summed within a "
        "region per trial" + (f" over the bands {', '.join(args.bands)}" if args.bands else " over all features")
        + (f" (parcels merged as in {args.merged.name})" if args.merged else "")
        + ", averaged within subject, then across subjects with the region (at least "
        f"{args.min_subjects}). Shared colour scale ±{vmax:.3f} (largest cortical |value|); "
        f"the {args.n_labels} largest regions per map are named.", 220), fontsize=7.5, color=INK_MUTED, va="top")
    stem = args.out_dir / (f"class_shap_flatmaps{'_versus_rest' if args.versus_rest else ''}"
                           f"{'_predicted' if args.predicted_correctly else ''}"
                           f"{'_' + args.tag if args.tag else ''}")
    pd.concat(rows).rename_axis("region").to_csv(stem.with_suffix(".csv"))
    for ext in ("svg", "pdf", "png"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=300 if ext == "png" else 600, bbox_inches="tight")
    print("wrote", stem.with_suffix(".svg"))


if __name__ == "__main__":
    main()
