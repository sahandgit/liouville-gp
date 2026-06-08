from pathlib import Path

from quartic_density_pipeline.config import SimulationConfig


ROOT = Path(__file__).resolve().parents[1]


def test_realistic_subset_config_loads():
    cfg = SimulationConfig.from_yaml(str(ROOT / "configs" / "realistic_subset_test.yaml"))
    assert cfg.gp_backend == "subset_exact_gp"
    assert cfg.nsteps >= 10
    assert cfg.n_particles >= 500
    assert cfg.save_array_stride == 1
    assert cfg.plot_stride > 0
    assert cfg.clip_negative_predictions is False


def test_realistic_svgp_config_loads():
    cfg = SimulationConfig.from_yaml(str(ROOT / "configs" / "realistic_svgp_test.yaml"))
    assert cfg.gp_backend == "sparse_variational_gp"
    assert cfg.n_inducing >= 20
    assert cfg.nsteps >= 10
    assert cfg.n_particles >= 500
    assert cfg.save_array_stride == 1
    assert cfg.plot_stride > 0
    assert cfg.clip_negative_predictions is False


def test_publication_stress_config_loads():
    cfg = SimulationConfig.from_yaml(str(ROOT / "configs" / "publication_stress.yaml"))
    assert cfg.gp_backend == "sparse_variational_gp"
    assert cfg.nsteps >= 50
    assert cfg.n_particles >= 1000
    assert cfg.plot_stride >= 5
    assert cfg.save_array_stride >= 1
