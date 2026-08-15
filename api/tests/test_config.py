"""Tests for settings loading."""

import api.src.core.config as config_module
from api.src.core.config import _PROJECT_ROOT, Settings, unrecognized_env_file_keys

# keys removed from Settings, plus ones that were never fields, that a real .env may still carry
STALE_KEYS = [
    "OUTPUT_DIR",
    "OUTPUT_DIR_SIZE_LIMIT_MB",
    "SAMPLE_RATE",
    "API_LOG_LEVEL",
    "DOWNLOAD_MODEL",
]


def test_unknown_env_file_keys_do_not_block_startup(tmp_path):
    """An upgraded install keeps its old .env, so a dropped key must not stop the server booting."""
    env_file = tmp_path / "dotenv"
    env_file.write_text(
        "\n".join(f"{k}=x" for k in STALE_KEYS) + "\nPORT=9001\n", encoding="utf-8"
    )

    settings = Settings(_env_file=str(env_file))

    assert settings.port == 9001  # real keys still load
    for key in STALE_KEYS:
        assert not hasattr(settings, key.lower())


def test_unrecognized_keys_are_reported(tmp_path, monkeypatch):
    """Ignoring a key silently would turn a typo'd setting into a wrong default with no signal."""
    env_file = tmp_path / "dotenv"
    env_file.write_text("DEFAULT_VOCE=af_bella\nPORT=9001\n", encoding="utf-8")
    monkeypatch.setitem(Settings.model_config, "env_file", str(env_file))

    assert unrecognized_env_file_keys() == ["DEFAULT_VOCE"]


def test_no_env_file_reports_nothing(tmp_path, monkeypatch):
    monkeypatch.setitem(Settings.model_config, "env_file", str(tmp_path / "absent"))
    assert unrecognized_env_file_keys() == []


def test_relative_temp_dir_anchors_to_project_root():
    """Relative to the cwd meant web downloads landed in api/api/temp_files when
    started from api/ -- paths.py reads this setting verbatim."""
    settings = Settings(temp_file_dir="api/temp_files")
    assert settings.temp_file_dir == str(_PROJECT_ROOT / "api/temp_files")


def test_absolute_temp_dir_is_left_alone(tmp_path):
    settings = Settings(temp_file_dir=str(tmp_path))
    assert settings.temp_file_dir == str(tmp_path)


def test_device_autodetect_prefers_xpu_over_cpu(monkeypatch):
    monkeypatch.setattr(config_module.torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(config_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(config_module, "xpu_available", lambda: True)

    assert Settings(use_gpu=True).get_device() == "xpu"


def test_xpu_not_used_when_gpu_disabled(monkeypatch):
    monkeypatch.setattr(config_module, "xpu_available", lambda: True)

    assert Settings(use_gpu=False).get_device() == "cpu"


def test_cuda_still_wins_over_xpu(monkeypatch):
    monkeypatch.setattr(config_module.torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(config_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(config_module, "xpu_available", lambda: True)

    assert Settings(use_gpu=True).get_device() == "cuda"


def test_torch_compile_is_off_by_default():
    """Enabling it costs ~95s at startup; that has to be a deliberate choice."""
    assert Settings().use_torch_compile is False
