"""Fast checks of the core models. Run from the repository root:  pytest -q"""
import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from robotml import ur5, arm2link, stats, planning


def test_fk_batch_is_homogeneous():
    T = ur5.fk_batch(np.zeros((3, 6)))
    assert T.shape == (3, 4, 4)
    assert np.allclose(T[:, 3], [0, 0, 0, 1])
    R = T[:, :3, :3]
    assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-12)


def test_dls_ik_converges_from_nearby_seed():
    rng = np.random.default_rng(0)
    ok = 0
    for _ in range(20):
        q = rng.uniform(ur5.LO, ur5.HI)
        Td = ur5.fk_batch(q[None])[0]
        _, _, ep, eo, success = ur5.dls_ik(Td, q + 0.05 * rng.standard_normal(6))
        ok += success and ep < 1e-4
    assert ok >= 18


def test_mass_matrix_symmetric_positive_definite():
    P = arm2link.plant_params(4, np.array([0.0, 1.0, 2.0, 3.0]))
    q = np.random.default_rng(1).uniform(-np.pi, np.pi, (4, 2))
    M, h = arm2link.dyn(q, np.zeros((4, 2)), P)
    assert np.allclose(M, M.transpose(0, 2, 1))
    assert np.all(np.linalg.eigvalsh(M) > 0)


def test_short_ctc_simulation_is_finite():
    P = arm2link.plant_params(2, np.array([1.0, 2.0]))
    ctc = arm2link.make_ctc(arm2link.nominal_params(2), Kp=900.0, Kv=60.0)
    r = arm2link.simulate(ctc, 2, P, T=1.5, speed=1.0, seed=1)
    assert np.isfinite(r["rmse"]).all() and r["rmse"].shape == (2, 2) or r["rmse"].shape == (2,)


def test_cliffs_delta_extremes():
    assert stats.cliffs([1, 2, 3], [4, 5, 6]) == -1.0
    assert stats.cliffs([4, 5, 6], [1, 2, 3]) == 1.0
    assert stats.cliffs([1, 2], [1, 2]) == 0.0


def test_planning_environment_and_collision():
    obs = planning.make_env(np.random.default_rng(3))
    assert obs.shape == (5, 3)
    hit = planning.in_collision(np.array([[0.0, 0.0], [1.0, 0.5]]), obs)
    assert hit.shape == (2,) and hit.dtype == bool
