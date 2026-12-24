import numpy as np
import pytest
from scripts.tcn_metrics import Stats


def test_motion_both_directions_and_hold():
    y = np.zeros((21, 20))
    y[:, 0] = np.arange(21)*2
    y[:, 2] = -y[:, 0]
    stats = Stats()
    stats.events('A', y, y/2)
    r = stats.result()
    for k in ('extension','flexion'):
        assert r['A/'+k+'/amplitude_ratio']['mean'] == .5
        assert r['A/'+k+'/peak_ratio']['mean'] == .5
        assert r['A/'+k+'/delay_ms']['mean'] == 20
    assert r['A/hold/path_deg']['mean'] == 0


def test_oracle_and_direction_are_per_frame():
    q = np.zeros((3, 20))
    raw = q + np.array([2,7,35])[:,None]
    aux = q + np.array([4,3,1])[:,None]
    s = Stats()
    s.complement('C', q, raw, aux, {'all':np.ones(3,bool)})
    r = s.correlations()
    assert r['C/all/oracle_mae']['mean'] == 2
    assert r['C/all/direction']['mean'] == pytest.approx(2/3)
    assert r['C/gt30/oracle_gain']['mean'] == 34
    assert r['C/all/pearson']['mean'] < 0
