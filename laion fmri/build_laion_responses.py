"""Behaviour files for LAION-fMRI in the NSD layout (subjXX_responses.tsv), from the extracted trial tables.

Reads subjXX/sessionYY_trials.tsv written by extract_laion_parcel_betas.py (the
package's get_trial_info, one row per single-trial beta, in beta order) and
writes subjXX_responses.tsv with the NSD columns that xgb_fmri.py uses:

  SUBJECT, SESSION, RUN, TRIAL   presentation order (RUN = 1, TRIAL = row in the session)
  73KID                          image identifier (integer code of the image name)
  TIME                           days; see below
  ISOLD                          0 on an image's first showing, 1 afterwards
  ISCORRECT                      1 / 0, NaN without an old/new answer
  BUTTON                         the raw response value
  RT                             reaction time if the trial table has one

The column names of the LAION trial table are not yet documented, so they are
detected (image: label / image_name / stim_idx; response: response / resp /
button / key) and can be set explicitly. Run once with
--show-columns to see what the table holds, then set --response-column and
--response-map if the detection is wrong. The documentation states: top button =
new, second button = old.

TIME: sessions took place on different days, and every repeat within a session
lies < 2 h after the previous showing, so the recent (<= 3 h) / consolidated
(> 3 h) split only needs within- vs between-session lags. Without real dates,
TIME = session number (one day per session) + the trial's approximate time
within the session (row order x --trial-seconds), which gets that split right but not the real number of days between
sessions; so --max-lag-days in xgb_fmri.py is not meaningful for LAION unless
--session-dates gives the real dates (csv: subject,session,date, e.g.
sub-01,ses-01,2024-11-05).

Example:
  python "laion fmri/build_laion_responses.py" --show-columns
  python "laion fmri/build_laion_responses.py" --response-column response --response-map new=new old=old
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
IMAGE_COLS = ["label", "image_name", "stim_idx", "stim_file", "stimulus", "image"]
RESPONSE_COLS = ["response", "resp", "button", "key", "key_resp", "answer", "response_button"]
RT_COLS = ["response_time", "rt", "reaction_time", "resp_rt"]


def pick(cols, wanted, override):
    if override:
        if override not in cols:
            raise SystemExit(f"column {override!r} not in {list(cols)}")
        return override
    low = {c.lower(): c for c in cols}
    return next((low[w] for w in wanted if w in low), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=REPO / "data" / "laion")
    ap.add_argument("--show-columns", action="store_true", help="print the trial-table columns and stop")
    ap.add_argument("--image-column")
    ap.add_argument("--response-column")
    ap.add_argument("--rt-column")
    ap.add_argument("--response-map", nargs="+", default=[],
                    help="raw value=old/new, e.g. 1=new 2=old (default: values already 'old'/'new')")
    ap.add_argument("--session-dates", type=Path, help="csv subject,session,date for real between-session lags")
    ap.add_argument("--trial-seconds", type=float, default=3.4,
                    help="approximate seconds per image trial (3 s trials + blanks), for the time within a session")
    args = ap.parse_args()

    files = sorted(args.data_dir.glob("subj*/session*_trials.tsv"))
    if not files:
        raise SystemExit(f"no trial tables in {args.data_dir}; run extract_laion_parcel_betas.py first")
    if args.show_columns:
        t = pd.read_csv(files[0], sep="\t")
        print(files[0], "\n", t.head(8).to_string(), "\n")
        for c in t.columns:
            if t[c].nunique() <= 12:
                print(c, dict(t[c].value_counts(dropna=False)))
        return

    mapping = dict(kv.split("=") for kv in args.response_map)
    dates = None
    if args.session_dates:
        d = pd.read_csv(args.session_dates)
        dates = {(r.subject, r.session): pd.Timestamp(r.date) for r in d.itertuples()}

    for sub_dir in sorted(p for p in args.data_dir.glob("subj*") if p.is_dir()):
        number = int(sub_dir.name[4:])
        rows = []
        for f in sorted(sub_dir.glob("session*_trials.tsv")):
            ses = int(re.findall(r"\d+", f.name)[0])
            t = pd.read_csv(f, sep="\t")
            img = pick(t.columns, IMAGE_COLS, args.image_column)
            resp = pick(t.columns, RESPONSE_COLS, args.response_column)
            rt = pick(t.columns, RT_COLS, args.rt_column)
            if img is None or resp is None:
                raise SystemExit(f"{f}: image or response column not found in {list(t.columns)}; "
                                 "use --image-column / --response-column (see --show-columns)")
            # rows are in presentation (beta) order; onsets may restart every run, so use the row order
            seconds = np.arange(len(t)) * args.trial_seconds
            if dates is not None:
                day0 = dates[(f"sub-{number:02d}", f"ses-{ses:02d}")]
                day = (day0 - pd.Timestamp("2024-01-01")).total_seconds() / 86400
            else:
                day = float(ses)                                          # one day per session (see above)
            answer = t[resp].map(lambda v: mapping.get(str(v), v) if pd.notna(v) else np.nan)
            answer = answer.where(answer.isin(["old", "new"]))
            rows.append(pd.DataFrame({
                "SUBJECT": number, "SESSION": ses, "RUN": 1, "TRIAL": np.arange(1, len(t) + 1),
                "IMAGE": t[img].astype(str).to_numpy(), "TIME": day + seconds / 86400,
                "ANSWER": answer.to_numpy(), "BUTTON": t[resp].to_numpy(),
                "RT": t[rt].to_numpy() if rt else np.nan}))
        b = pd.concat(rows, ignore_index=True)
        b["73KID"] = pd.factorize(b["IMAGE"])[0] + 1
        first = b.sort_values("TIME").groupby("73KID").cumcount().reindex(b.index)
        b["ISOLD"] = (first > 0).astype(int)
        said_old = b["ANSWER"].map({"old": 1, "new": 0})
        b["ISCORRECT"] = np.where(said_old.isna(), np.nan, (said_old == b["ISOLD"]).astype(float))
        out = args.data_dir / f"subj{number:02d}_responses.tsv"
        b.drop(columns="ANSWER").to_csv(out, sep="\t", index=False)
        answered = said_old.notna()
        print(f"{sub_dir.name}: {len(b)} trials, {b.SESSION.nunique()} sessions, answered {answered.mean():.0%}, "
              f"correct {b.ISCORRECT[answered].mean():.0%} -> {out.name}")


if __name__ == "__main__":
    main()
