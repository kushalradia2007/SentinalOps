"""The Oracle deployment kit: unit files, setup script syntax, preflight and monitor."""

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1] / "deploy" / "oracle"


def load(name):
    spec = importlib.util.spec_from_file_location(name, KIT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("unit", ["sentinalops-live.service", "sentinalops-heal.service"])
def test_unit_files_restart_and_start_at_boot(unit):
    text = (KIT / unit).read_text(encoding="utf-8")
    assert "Restart=always" in text and "WantedBy=multi-user.target" in text
    assert "EnvironmentFile=/etc/sentinalops.env" in text and "WorkingDirectory=" in text


def test_heal_unit_caps_threads_and_runs_niced():
    text = (KIT / "sentinalops-heal.service").read_text(encoding="utf-8")
    for var in ("OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1"):
        assert var in text
    assert "Nice=10" in text and "--role heal" in text


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
@pytest.mark.parametrize("script", ["setup.sh", "monitor.sh"])
def test_shell_scripts_parse(script):
    r = subprocess.run(["bash", "-n", script], cwd=KIT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_setup_runs_preflight_with_venv_python_before_installing_units():
    text = (KIT / "setup.sh").read_text(encoding="utf-8")
    pre = text.index('"$VENV/bin/python" "$REPO/deploy/oracle/preflight.py"')
    assert text.index("python3 -m venv") < pre < text.index("systemctl enable")


def test_preflight_parses_args_and_counts():
    pf = load("preflight")
    args = pf.parse(["--seconds", "3"])
    assert args.seconds == 3 and "binance" in args.base_url
    assert pf.verdict({"depth5": 2, "aggTrade": 0}) is False
    assert pf.verdict({"depth5": 2, "aggTrade": 1}) is True


def test_monitor_renders_without_services(tmp_path):
    mon = load("monitor")
    text = mon.render(data_dir=tmp_path, models_dir=tmp_path, journal=lambda unit: "")
    for section in ("SERVICES", "LIVE PIPELINE", "HEAL", "LEDGER", "DISK AND MEMORY"):
        assert section in text


def test_setup_installs_only_aiokafka_not_the_stream_extra():
    text = (KIT / "setup.sh").read_text(encoding="utf-8")
    assert "[stream]" not in text  # faust-streaming is unused and a needless install risk on ARM
    assert 'pip" install -q -e "$REPO[anomaly,explain,drift]" aiokafka' in text


@pytest.mark.parametrize("name", ["setup.sh", "monitor.sh", "sentinalops-live.service",
                                  "sentinalops-heal.service", "redpanda-compose.yml"])
def test_linux_files_have_unix_line_endings(name):
    assert b"\r" not in (KIT / name).read_bytes(), f"{name} has CRLF line endings"


def test_mlflow_unit_is_local_only_and_restarts():
    text = (KIT / "sentinalops-mlflow.service").read_text(encoding="utf-8")
    assert "Restart=always" in text and "--host 127.0.0.1" in text and "--port 5000" in text
    assert "sqlite:////var/lib/sentinalops/mlflow/mlflow.db" in text
    assert b"\r" not in (KIT / "sentinalops-mlflow.service").read_bytes()


def test_setup_mlflow_option_installs_and_points_services_at_it():
    text = (KIT / "setup.sh").read_text(encoding="utf-8")
    assert "--mlflow) MLFLOW=1" in text
    assert "MLFLOW_TRACKING_URI=$MLFLOW_URI" in text and "http://127.0.0.1:5000" in text
    assert "sentinalops-mlflow" in text and '"mlflow>=3.10,<4"' in text


def test_monitor_shows_mlflow_service():
    assert "sentinalops-mlflow" in load("monitor").UNITS


def test_compose_mlflow_is_bound_to_localhost():
    compose = (KIT.parents[1] / "docker-compose.yml").read_text(encoding="utf-8")
    assert '"127.0.0.1:5000:5000"' in compose


def test_anomaly_extra_uses_cpu_only_torch_in_ci_and_setup():
    import tomllib

    root = KIT.parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    assert {d.split(">")[0] for d in extras["anomaly"]} == {"pyod", "river", "torch"}
    cpu = "--extra-index-url https://download.pytorch.org/whl/cpu"
    assert cpu in (KIT / "setup.sh").read_text(encoding="utf-8")
    ci = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert '.[dev,anomaly,explain,drift,featurestore,loadtest]' in ci and cpu in ci


def test_drift_extra_holds_pandas_below_3_and_telemetry_is_off():
    import tomllib

    root = KIT.parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    assert "pandas<3" in extras["drift"] and any(d.startswith("evidently") for d in extras["drift"])
    assert not any(d.startswith("evidently") for d in extras["mlops"])
    setup = (KIT / "setup.sh").read_text(encoding="utf-8")
    assert "ITERATIVE_DO_NOT_TRACK=1" in setup and "DO_NOT_TRACK=1" in setup


def test_setup_feast_option_runs_a_local_cache_only_redis():
    text = (KIT / "setup.sh").read_text(encoding="utf-8")
    assert "--feast) FEAST=1" in text and '"$REPO[featurestore]"' in text
    wanted = ("bind 127.0.0.1", "maxmemory 64mb", "maxmemory-policy allkeys-lru", 'save ""', "appendonly no")
    for line in wanted:
        assert line in text
    assert "FEAST_ONLINE=$FEAST_ONLINE" in text and "FEAST_USAGE=False" in text
    assert "redis-server" in load("monitor").UNITS


def test_featurestore_extra_matches_mlops_and_compose_redis_is_local():
    import tomllib

    root = KIT.parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    feast = [d for d in extras["featurestore"] if d.startswith("feast")]
    assert feast and feast == [d for d in extras["mlops"] if d.startswith("feast")]
    assert "pandas<3" in extras["featurestore"]
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    assert '"127.0.0.1:6379:6379"' in compose and "FEAST_ONLINE: redis" in compose
    assert 'FEAST_USAGE: "False"' in compose
