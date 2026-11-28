"""Contract tests for analyzer.settings."""

import analyzer.settings as settings_mod
from analyzer.settings import DataSettings, Settings


def test_dead_settings_are_removed():
    assert not hasattr(settings_mod, "AnalysisSettings")
    assert "analysis" not in Settings.model_fields
    assert "cache_enabled" not in DataSettings.model_fields


def test_settings_toml_lookup_is_safe_from_any_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings_mod, "_REPO_ROOT", tmp_path / "missing_repo")
    monkeypatch.delenv("DATA__DATA_DIR", raising=False)
    monkeypatch.delenv("DATA__PARALLEL_WORKERS", raising=False)

    s = Settings()
    assert s.data.data_dir == "data"
    assert s.data.parallel_workers == 0

    (tmp_path / "config.toml").write_text('[data]\ndata_dir = "custom_dir"\nparallel_workers = 4\n')
    from_toml = Settings()
    assert from_toml.data.data_dir == "custom_dir"
    assert from_toml.data.parallel_workers == 4

    monkeypatch.setenv("DATA__DATA_DIR", "env_dir")
    from_env = Settings()
    assert from_env.data.data_dir == "env_dir"
    assert from_env.data.parallel_workers == 4
