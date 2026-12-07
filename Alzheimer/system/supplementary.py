"""Supplementary analyses added after the results had been seen (exploratory; report Sections 7.9–7.12).

  S11 audit       how many visits change scan or scan series when same-day 1.5T/3T scans are chosen only from
                  scans up to the visit; test-set M3 − M2 with final models refitted under that rule
  population      participants kept for the paired M3 comparison vs those excluded (train and test), and the same
                  comparison at the level of prediction visits
  calibration     calibration slope by method (10/5 groups, clipping, dropping groups without events, IPCW
                  logistic) and the individual-level recalibration slope, for cross-validation and the test set

Needs data/train, data/test and the outputs of train.py, validation.py (runs/cv/main_oof.csv.gz) and evaluate.py.
Writes aggregated results only to runs/supplementary/.

Usage:  python supplementary.py [test_folder]          (default test folder: data/test)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import evaluate
import train
from mci_risk.config import CV_DIR, DATA_DIR, HORIZONS, MODELS, PRIMARY, RUNS_DIR, TRAIN_DIR
from mci_risk.cv import PAIRS, pair_label, paired_deltas
from mci_risk.data import Sources, apply_params, labelled_raw
from mci_risk.files import load_json, save_json
from mci_risk.metrics import grouped_slope, logistic_slope, recalibration_slope, turnbull_risk
from mci_risk.model import linear_predictor, predict

OUT = RUNS_DIR / 'supplementary'
PAIR = pair_label('M3', 'M2')
TURNBULL_BOOT = 300
RECAL_BOOT = 300


# =========================================================================== S11
def _labelled(root, prep, scan_rule):
    src = Sources(root, scan_rule=scan_rule)
    raw = labelled_raw(src)
    return src, raw, apply_params(raw, prep)


def _series_key(s):
    return None if not isinstance(s, tuple) else (tuple(np.round(s[0], 6)), tuple(np.round(s[1], 3)))


def _same(x, y):
    return (x == y) | (x.isna() & y.isna())


def s11_audit(root, prep):
    """Visits whose MRI inputs differ between the 'history' and 'asof' scan rules."""
    _, a, da = _labelled(root, prep, 'history')
    b_src, b, db = _labelled(root, prep, 'asof')
    image = ~_same(a.mri_uid, b.mri_uid)
    series = pd.Series([_series_key(x) != _series_key(y) for x, y in zip(a.ser_mri, b.ser_mri, strict=True)],
                       index=a.index)
    changed = image | series | ~_same(a.hippo, b.hippo)
    conflict = b_src.visit_scans.loc[b_src.visit_scans.two_fields == 1, ['RID', 'day']].drop_duplicates()
    before = pd.Series([bool(((conflict.RID == r) & (conflict.day <= t)).any())
                        for r, t in zip(a.RID, a.t0, strict=True)], index=a.index)
    ka, kb = set(da.dropna(subset=MODELS['M3']).index), set(db.dropna(subset=MODELS['M3']).index)
    both = sorted(ka & kb)
    return dict(conflict_days=len(conflict), conflict_participants=int(conflict.RID.nunique()),
                labelled_visits=len(a), visits_with_conflict_before=int(before.sum()),
                visits_scan_changed=int(image.sum()), visits_series_changed=int(series.sum()),
                visits_any_mri_change=int(changed.sum()), participants_any_mri_change=int(a.RID[changed].nunique()),
                paired_visits_history=len(ka), paired_visits_asof=len(kb),
                paired_participants_history=int(da.loc[sorted(ka)].RID.nunique()),
                paired_participants_asof=int(db.loc[sorted(kb)].RID.nunique()),
                paired_visits_changed=int(changed.loc[both].sum()),
                paired_participants_changed=int(a.loc[both][changed.loc[both]].RID.nunique()))


def s11_test(testdir):
    """Final paired models refitted on the training data under the 'asof' rule, scored on the test set."""
    src = Sources(TRAIN_DIR, scan_rule='asof')
    all_rids = set(src.vis.RID)
    prep = src.fit_params(all_rids)
    raw = labelled_raw(src)
    models, _, lam = train.fit_paired(src, raw, apply_params(raw, prep), prep, all_rids)
    shared = apply_params(labelled_raw(Sources(testdir, scan_rule='asof')), prep)
    shared = shared.dropna(subset=MODELS['M3']).reset_index(drop=True)
    long = evaluate.score(shared, models, 20, np.random.default_rng(2026))
    deltas = paired_deltas(long, PAIRS)
    return deltas[deltas.comparison == PAIR].assign(lambda_M0=lam['M0'], lambda_M1=lam['M1'],
                                                    lambda_M2=lam['M2'], lambda_M3=lam['M3'])


# =========================================================================== population
def _smd(a, b, binary=False):
    a, b = a.dropna(), b.dropna()
    if binary:
        s = np.sqrt((a.mean() * (1 - a.mean()) + b.mean() * (1 - b.mean())) / 2)
        return (a.mean() - b.mean()) / s if s > 0 else 0.0
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)


def _median_iqr(x, scale=1.0):
    return [float(x.median() * scale), float(x.quantile(.25) * scale), float(x.quantile(.75) * scale)]


def kept_vs_excluded(root, prep, m0, rng):
    """Participants with a complete-M0 visit: kept (some visit has complete M3 inputs) vs excluded, compared at
    each participant's first complete-M0 visit."""
    src = Sources(root)
    df = apply_params(labelled_raw(src), prep)
    kept_rids = set(df.dropna(subset=MODELS['M3']).RID)
    base = df.dropna(subset=MODELS['M0']).sort_values('t0').drop_duplicates('RID').copy()
    base['kept'] = base.RID.isin(kept_rids)
    last = src.vis.groupby('RID').day.max()
    base['followup_years'] = [(last[r] - t).days / 365.25 for r, t in zip(base.RID, base.t0, strict=True)]
    base['event'] = np.isfinite(base.R).astype(int)
    base['female'] = (base.sex == 2).astype(int)
    base['risk2y_M0'] = predict(m0, base, PRIMARY)

    g = df[df.RID.isin(base.RID)]
    has_mri = g.groupby('RID').hippo.apply(lambda s: s.notna().any())
    has_series = g.groupby('RID').hippo_slope.apply(lambda s: s.notna().any())
    has_cog = g.assign(c=g.adas13_slope.notna() & g.faq_slope.notna()).groupby('RID').c.any()
    excl = base.loc[~base.kept, 'RID']
    reasons = dict(no_mri_within_365_days=int((~has_mri[excl]).sum()),
                   mri_without_300_day_series=int((has_mri[excl] & ~has_series[excl]).sum()),
                   series_but_no_complete_visit=int(has_series[excl].sum()),
                   of_which_no_cognitive_trend=int((has_series[excl] & ~has_cog[excl]).sum()))

    A, B = base[base.kept], base[~base.kept]
    rows = []
    for col in ['age', 'education', 'mmse', 'adas13', 'faq', 'ravlt_delay', 'tau', 'followup_years', 'risk2y_M0']:
        p = stats.mannwhitneyu(A[col].dropna(), B[col].dropna()).pvalue
        rows.append(dict(variable=col, kind='median_iqr', kept=_median_iqr(A[col]), excluded=_median_iqr(B[col]),
                         smd=float(_smd(A[col], B[col])), p=float(p)))
    for col in ['female', 'event']:
        table = [[A[col].sum(), len(A) - A[col].sum()], [B[col].sum(), len(B) - B[col].sum()]]
        rows.append(dict(variable=col, kind='n_pct', kept=[int(A[col].sum()), float(A[col].mean())],
                         excluded=[int(B[col].sum()), float(B[col].mean())], smd=float(_smd(A[col], B[col], True)),
                         p=float(stats.chi2_contingency(table)[1])))
    for h in HORIZONS:
        est = {}
        for name, G in (('kept', A), ('excluded', B)):
            L, R = G.L.to_numpy(), G.R.to_numpy()
            boot = []
            for _ in range(TURNBULL_BOOT):
                i = rng.integers(len(G), size=len(G))
                boot.append(turnbull_risk(L[i], R[i], h)[2])
            est[name] = (turnbull_risk(L, R, h)[2], np.array(boot))
        diff = est['kept'][1] - est['excluded'][1]
        rows.append(dict(variable=f'turnbull_{h}', kind='risk_ci',
                         **{k: [float(v[0]), *map(float, np.quantile(v[1], [.025, .975]))] for k, v in est.items()},
                         smd=None, p=float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))))
    return dict(kept=len(A), excluded=len(B), reasons=reasons, rows=rows)


def visit_level(prep, draws=20):
    """Prediction visits with complete M3 inputs vs visits with complete M0 inputs only (training data)."""
    df = apply_params(labelled_raw(Sources(TRAIN_DIR)), prep)
    m0 = df.dropna(subset=MODELS['M0'])
    groups = {'complete_M3': m0.dropna(subset=MODELS['M3'])}
    groups['M0_only'] = m0.drop(groups['complete_M3'].index)
    out = {}
    for name, G in groups.items():
        vals = []
        for rep in range(draws):
            one = G.sample(frac=1, random_state=rep).drop_duplicates('RID')
            vals.append([turnbull_risk(one.L.to_numpy(), one.R.to_numpy(), h)[2] for h in HORIZONS]
                        + [one.tau.median(), one.adas13.median()])
        v = np.mean(vals, axis=0)
        out[name] = dict(visits=len(G), participants=int(G.RID.nunique()), tau_median=float(v[-2]),
                         adas13_median=float(v[-1]),
                         **{f'turnbull_{h}': float(x) for h, x in zip(HORIZONS, v[:len(HORIZONS)], strict=True)})
    return out


# =========================================================================== calibration
def slope_table(long, tier):
    rows = []
    x = long[(long.scope == 'random') & long.model.isin(['M2', 'M3'])]
    for (h, m), g in x.groupby(['h', 'model']):
        per = []
        for _, r in g.groupby('repeat'):
            args = (r.L.to_numpy(), r.R.to_numpy(), r.p.to_numpy(), h)
            base, zero = grouped_slope(*args)
            per.append([base, grouped_slope(*args, drop_zero=True)[0], grouped_slope(*args, groups=5)[0],
                        grouped_slope(*args, clip=0.001)[0],
                        logistic_slope(r.y.to_numpy(), r.w.to_numpy(), r.p.to_numpy()), zero])
        v = np.mean(per, axis=0)
        rows.append(dict(tier=tier, h=h, model=m, groups_10_clip_01=v[0], groups_10_drop_zero=v[1],
                         groups_5_clip_01=v[2], groups_10_clip_001=v[3], logistic_ipcw=v[4], zero_groups=v[5]))
    return rows


def recalibration(testdir, oof, rng):
    """Individual-level recalibration slope: test (frozen models, all visits, person bootstrap) and CV (per fold,
    from the out-of-fold 2-year predictions)."""
    prep, models = load_json(RUNS_DIR / 'preprocessing.json'), load_json(RUNS_DIR / 'models.json')
    shared = apply_params(labelled_raw(Sources(testdir)), prep).dropna(subset=MODELS['M3']).reset_index(drop=True)
    rids = shared.RID.unique()
    rows_of = {r: shared.index[shared.RID == r] for r in rids}
    out = {}
    for n in MODELS:
        f = shared.assign(eta=linear_predictor(models[n], shared))
        boot = []
        for _ in range(RECAL_BOOT):
            pick = rng.choice(rids, len(rids))
            g = f.loc[np.concatenate([rows_of[r] for r in pick])].copy()
            g['RID'] = np.repeat(np.arange(len(pick)), [len(rows_of[r]) for r in pick])   # copies weigh 1 each
            boot.append(recalibration_slope(g, g.eta))
        x = oof[(oof.h == PRIMARY) & (oof.model == n)]
        per_fold = [recalibration_slope(g, np.log(-np.log1p(-np.clip(g.p.to_numpy(), 1e-9, 1 - 1e-9))))
                    for _, g in x.groupby(['repeat', 'fold'])]
        out[n] = dict(test=[recalibration_slope(f, f.eta), *map(float, np.quantile(boot, [.025, .975]))],
                      cv_folds=[float(np.median(per_fold)), *map(float, np.quantile(per_fold, [.25, .75]))])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('test_directory', type=Path, nargs='?', default=DATA_DIR / 'test')
    testdir = parser.parse_args().test_directory
    oof_path = CV_DIR / 'main_oof.csv.gz'
    if not oof_path.exists():
        raise SystemExit(f'{oof_path} is missing: run `python validation.py --only main` first.')
    OUT.mkdir(parents=True, exist_ok=True)
    prep = load_json(RUNS_DIR / 'preprocessing.json')

    print('S11: scan rule audit and test evaluation ...', flush=True)
    save_json(dict(train=s11_audit(TRAIN_DIR, prep), test=s11_audit(testdir, prep)), OUT / 's11_audit.json')
    s11_test(testdir).to_csv(OUT / 's11_test_deltas.csv', index=False)

    print('Population: kept vs excluded ...', flush=True)
    m0 = load_json(RUNS_DIR / 'secondary_models.json')['M0']
    rng = np.random.default_rng(11)
    save_json(dict(train=kept_vs_excluded(TRAIN_DIR, prep, m0, rng), test=kept_vs_excluded(testdir, prep, m0, rng),
                   visit_level=visit_level(prep)), OUT / 'population.json')

    print('Calibration slopes ...', flush=True)
    oof = pd.read_csv(oof_path)
    models = load_json(RUNS_DIR / 'models.json')
    shared = apply_params(labelled_raw(Sources(testdir)), prep).dropna(subset=MODELS['M3']).reset_index(drop=True)
    test_long = evaluate.score(shared, models, 20, np.random.default_rng(2026), modes=('ref', 'L', 'mid', 'R', 'M3'))
    pd.DataFrame(slope_table(oof.assign(scope='random'), 'CV') + slope_table(test_long, 'Test')).to_csv(
        OUT / 'calibration_slopes.csv', index=False)
    save_json(recalibration(testdir, oof, np.random.default_rng(3)), OUT / 'recalibration.json')
    print(json.dumps(load_json(OUT / 's11_audit.json'), indent=1))
    print(f'Written to {OUT}')


if __name__ == '__main__':
    main()
