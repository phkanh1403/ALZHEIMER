"""Additions of v10: default model, scan rule 'asof', calibration slope variants, label-draw differences."""
import numpy as np
import pandas as pd
import pytest

from mci_risk.config import TRAIN_DIR
from mci_risk.cv import draw_deltas
from mci_risk.data import Sources
from mci_risk.metrics import grouped_slope, logistic_slope, recalibration_slope
from mci_risk.risk import default_model
from tests.conftest import needs_data


def test_default_model_uses_m2_instead_of_m3():
    assert default_model(['M0', 'M1', 'M2', 'M3']) == 'M2'
    assert default_model(['M0', 'M1']) == 'M1'
    assert default_model([]) is None


def _calibrated(n, slope, seed=0):
    """Interval data with exponential onset times whose log hazard is slope × eta."""
    rng = np.random.default_rng(seed)
    eta = rng.normal(0, 1, n)
    t = rng.exponential(1 / (np.exp(slope * eta) * 0.5)) * 365
    visit = np.ceil(t / 180) * 180
    event = visit <= 1500
    L = np.where(event, visit - 180, 1500)
    R = np.where(event, visit, np.inf)
    return pd.DataFrame(dict(RID=np.arange(n), L=L, R=R)), eta


def test_recalibration_slope_recovers_the_true_slope():
    frame, eta = _calibrated(3000, 1.5)
    assert recalibration_slope(frame, eta) == pytest.approx(1.5, abs=0.15)


def test_grouped_and_logistic_slopes_are_one_for_well_calibrated_risks():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.9, 4000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    assert logistic_slope(y, np.ones_like(p), p) == pytest.approx(1, abs=0.15)
    L = np.where(y == 1, 0.0, 800.0)
    R = np.where(y == 1, 500.0, np.inf)
    slope, zero = grouped_slope(L, R, p, 730)
    assert slope == pytest.approx(1, abs=0.2) and zero == 0


def test_draw_deltas_are_zero_for_identical_models():
    rng = np.random.default_rng(2)
    rows = []
    for draw in range(3):
        for rep in range(2):
            n = 200
            p = rng.uniform(0, 1, n)
            y = (rng.uniform(size=n) < p).astype(float)
            for m in ('M2', 'M3'):
                rows.append(pd.DataFrame(dict(scope=f'draw_{draw}', repeat=rep, RID=np.arange(n), h=730, model=m,
                                              y=y, w=1.0, p=p, p_null=0.5)))
    out, spread = draw_deltas(pd.concat(rows), B=50)
    assert out.d_auc.abs().max() < 1e-12 and out.conclusion.iloc[0] == 'Equivalent'
    assert spread.draws.iloc[0] == 3 and spread.auc_a_min.iloc[0] <= spread.auc_a_max.iloc[0]


@needs_data
def test_asof_scan_rule_uses_only_scans_up_to_the_visit(src):
    b = Sources(TRAIN_DIR, scan_rule='asof')
    assert len(b.conflicts) == len(src.conflicts)          # conflicts are logged once, as in the 'history' rule
    two = b.visit_scans[b.visit_scans.two_fields == 1]
    assert two.groupby(['RID', 'day']).field3t.nunique().eq(2).all()
    for rid, day in two[['RID', 'day']].drop_duplicates().head(20).itertuples(index=False):
        seen = b._field_by[rid]
        seen = seen[seen.day <= day]
        assert b.mri_at(rid, day)['field3t'] == int(seen.field3t.mean() >= 0.5)
    with pytest.raises(ValueError):
        Sources(TRAIN_DIR, scan_rule='latest')
