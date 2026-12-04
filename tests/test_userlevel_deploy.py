"""The user-level deploy kit (no sudo): script syntax, the restart loop, stop, and the monitor."""

import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1] / "deploy" / "userlevel"
SCRIPTS = ["setup.sh", "run.sh", "start.sh", "stop.sh", "status.sh", "lib.sh"]
BASH = shutil.which("bash")  # full path: on Windows a bare "bash" can resolve to WSL instead
needs_bash = pytest.mark.skipif(BASH is None, reason="bash not available")


def load_monitor():
    spec = importlib.util.spec_from_file_location("userlevel_monitor", KIT / "monitor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_bash
@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_parse(script):
    r = subprocess.run([BASH, "-n", script], cwd=KIT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_have_unix_line_endings(name):
    assert b"\r" not in (KIT / name).read_bytes(), f"{name} has CRLF line endings"


def test_setup_needs_no_sudo_and_keeps_services_local():
    setup = (KIT / "setup.sh").read_text(encoding="utf-8")
    start = (KIT / "start.sh").read_text(encoding="utf-8")
    assert "sudo" not in setup.replace("no sudo", "").replace("need sudo", "")
    assert "sudo" not in start and "docker" not in start.lower()
    assert start.count("--host 127.0.0.1") == 2  # API and MLflow never listen beyond this machine
    assert "FEAST_ONLINE=sqlite" in setup


def test_setup_runs_preflight_before_writing_config_or_crontab():
    text = (KIT / "setup.sh").read_text(encoding="utf-8")
    pre = text.index("preflight.py")
    assert text.index("-m venv") < pre < text.index("sentinalops.env\" <<EOF") < text.index("crontab -")


def test_setup_installs_cpu_torch_before_the_extras():
    text = (KIT / "setup.sh").read_text(encoding="utf-8")
    cpu_torch = text.index("torch --index-url https://download.pytorch.org/whl/cpu")
    assert cpu_torch < text.index("[anomaly,explain,drift,featurestore]")


def test_setup_adds_the_boot_line_only_once():
    text = (KIT / "setup.sh").read_text(encoding="utf-8")
    assert 'grep -qF "$REPO/deploy/userlevel/start.sh"' in text
    assert "(crontab -l 2>/dev/null; echo \"$LINE\") | crontab -" in text  # keeps existing lines


@needs_bash
def test_run_loop_logs_records_the_pid_and_stops_on_the_stop_file(tmp_path):
    (tmp_path / "STOP").touch()  # one pass, then exit instead of restarting
    env = {**os.environ, "SENTINALOPS_HOME": tmp_path.as_posix()}
    r = subprocess.run([BASH, (KIT / "run.sh").as_posix(), "demo", "echo", "hello from demo"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    log = (tmp_path / "logs" / "demo.log").read_text(encoding="utf-8")
    assert "hello from demo" in log
    assert '"msg": "wrapper: starting"' in log and '"code": 0' in log
    assert not (tmp_path / "run" / "demo.pid").exists()  # removed once the child exits


@needs_bash
def test_run_loop_sources_the_env_file(tmp_path):
    (tmp_path / "STOP").touch()
    (tmp_path / "sentinalops.env").write_text("DEMO_VALUE=from-env-file\n", encoding="utf-8")
    env = {**os.environ, "SENTINALOPS_HOME": tmp_path.as_posix()}
    subprocess.run([BASH, (KIT / "run.sh").as_posix(), "demo", "bash", "-c", "echo $DEMO_VALUE"],
                   env=env, capture_output=True, text=True, timeout=60, check=True)
    assert "from-env-file" in (tmp_path / "logs" / "demo.log").read_text(encoding="utf-8")


def test_process_state_reads_pid_files(tmp_path):
    mon = load_monitor()
    assert mon.process_state(tmp_path, "live") == "not running"
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "live.pid").write_text(str(os.getpid()))
    assert mon.process_state(tmp_path, "live").startswith("running")
    (tmp_path / "STOP").touch()
    (tmp_path / "run" / "live.pid").unlink()
    assert mon.process_state(tmp_path, "live") == "stopped"


def test_monitor_renders_from_log_files(tmp_path):
    mon = load_monitor()
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "live.log").write_text(
        '{"ts": "2026-12-04T00:00:00Z", "msg": "live health", "ticks": 42, "predictions": 40}\n',
        encoding="utf-8")
    text = mon.render(base=tmp_path, port=1)  # nothing listens on port 1
    for section in ("SERVICES", "LIVE PIPELINE", "HEAL", "LEDGER", "DISK AND MEMORY", "API"):
        assert section in text
    assert "ticks       : 42" in text
    for name in ("mlflow", "live", "heal", "api"):
        assert f"{name:<18}: not running" in text
    assert "health      : unreachable" in text
    assert "idle-reclamation" not in text  # that warning is about Oracle's Always Free VMs


def test_live_and_heal_serve_metrics_on_the_scraped_ports():
    start = (KIT / "start.sh").read_text(encoding="utf-8")
    setup = (KIT / "setup.sh").read_text(encoding="utf-8")
    assert "--metrics-port ${PIPELINE_METRICS_PORT:-9110}" in start
    assert "--metrics-port ${HEAL_METRICS_PORT:-9111}" in start
    for port_var in ("API_PORT", "PIPELINE_METRICS_PORT", "HEAL_METRICS_PORT"):
        assert f'targets: ["127.0.0.1:${port_var}"]' in setup  # Prometheus scrapes what start.sh serves


def test_monitoring_downloads_are_pinned_and_verified_before_unpacking():
    setup = (KIT / "setup.sh").read_text(encoding="utf-8")
    assert 'PROMETHEUS_VERSION="${PROMETHEUS_VERSION:-3.16.0}"' in setup
    assert 'GRAFANA_VERSION="${GRAFANA_VERSION:-13.3.2}"' in setup
    body = setup[setup.index("fetch() {"):setup.index("PDIR=")]
    assert body.index("sha256sum -c") < body.index("tar -xzf")
    assert "sha256sums.txt" in setup and ".sha256" in setup
    assert "promtool\" check config" in setup


def test_monitoring_binds_to_localhost_and_keeps_the_grafana_password_private():
    start = (KIT / "start.sh").read_text(encoding="utf-8")
    setup = (KIT / "setup.sh").read_text(encoding="utf-8")
    assert "--web.listen-address=127.0.0.1:" in start and "GF_SERVER_HTTP_ADDR=127.0.0.1" in start
    assert "GF_PATHS_PROVISIONING=" in start and "infra/grafana/provisioning" in start
    assert "secrets.token_urlsafe" in setup and 'chmod 600 "$BASE/sentinalops.env"' in setup
    assert "GF_SECURITY_ADMIN_PASSWORD=admin" not in setup


def test_monitor_lists_the_monitoring_processes():
    assert {"prometheus", "grafana"} <= set(load_monitor().NAMES)


@needs_bash
@pytest.mark.parametrize("sums, expected", [
    ("aaa  other.tar.gz\nbbb  grafana.tar.gz\n", "bbb"),        # a sums list (Prometheus)
    ("ccc *grafana.tar.gz\n", "ccc"),                            # binary-mode marker
    ("ddd\n", "ddd"),                                            # a bare .sha256 file (Grafana)
    ("eee  other.tar.gz\n", ""),                                 # not listed: nothing, and no failure
])
def test_pick_sum_reads_both_checksum_formats_without_failing(sums, expected):
    lib = (KIT / "lib.sh").as_posix()
    script = f'set -euo pipefail; . "{lib}"; printf "%s" "$1" | pick_sum grafana.tar.gz'
    r = subprocess.run([BASH, "-c", script, "x", sums], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == expected


def test_setup_uses_the_tested_checksum_helper():
    setup = (KIT / "setup.sh").read_text(encoding="utf-8")
    assert '/lib.sh"' in setup and '| pick_sum "$name"' in setup and "grep -F" not in setup
