import os
import re
import subprocess

import pytest
import yaml

from trollradar.live.config import ROOT

DEPLOY = ROOT / "deploy"
SCRIPTS = ["setup-vps.sh", "deploy.sh", "teardown.sh"]


@pytest.fixture(scope="module")
def services():
    return yaml.safe_load((ROOT / "docker-compose.prod.yml").read_text())["services"]


def test_prod_compose_defines_the_whole_stack(services):
    assert set(services) == {
        "redpanda",
        "redis",
        "postgres",
        "ingestor",
        "scorer",
        "checker",
        "web",
        "caddy",
        "prometheus",
        "grafana",
    }


def test_only_caddy_and_monitoring_publish_ports(services):
    publishing = {name for name, service in services.items() if service.get("ports")}

    assert publishing == {"caddy", "prometheus", "grafana"}


@pytest.mark.parametrize("name", ["prometheus", "grafana"])
def test_monitoring_ports_bind_to_loopback_only(services, name):
    ports = services[name]["ports"]

    assert ports
    assert all(port.startswith("127.0.0.1:") for port in ports)


@pytest.mark.parametrize(
    ("service", "variable", "required"),
    [
        ("postgres", "POSTGRES_PASSWORD", "${TROLLRADAR_POSTGRES_PASSWORD:?"),
        ("grafana", "GF_SECURITY_ADMIN_PASSWORD", "${TROLLRADAR_GRAFANA_ADMIN_PASSWORD:?"),
        ("ingestor", "TROLLRADAR_POSTGRES_DSN", "${TROLLRADAR_POSTGRES_PASSWORD:?"),
        ("scorer", "TROLLRADAR_POSTGRES_DSN", "${TROLLRADAR_POSTGRES_PASSWORD:?"),
        ("checker", "TROLLRADAR_POSTGRES_DSN", "${TROLLRADAR_POSTGRES_PASSWORD:?"),
        ("web", "TROLLRADAR_POSTGRES_DSN", "${TROLLRADAR_POSTGRES_PASSWORD:?"),
    ],
)
def test_passwords_come_from_required_env_vars(services, service, variable, required):
    assert required in services[service]["environment"][variable]


def test_grafana_has_no_anonymous_access(services):
    assert services["grafana"]["environment"]["GF_AUTH_ANONYMOUS_ENABLED"] == "false"


def test_scorer_reads_the_model_from_its_read_only_mount(services):
    scorer = services["scorer"]

    assert "./data/model.json:/app/data/model.json:ro" in scorer["volumes"]
    assert scorer["environment"]["TROLLRADAR_MODEL_PATH"] == "/app/data/model.json"


def test_prod_prometheus_scrapes_every_container_by_service_name():
    text = (ROOT / "monitoring" / "prometheus.prod.yml").read_text()
    config = yaml.safe_load(text)

    targets = {
        target
        for job in config["scrape_configs"]
        for static in job["static_configs"]
        for target in static["targets"]
    }

    assert targets == {
        "redpanda:9644",
        "ingestor:9101",
        "scorer:9102",
        "checker:9103",
        "web:8000",
    }
    assert "host.docker.internal" not in text


def test_caddy_blocks_metrics_and_proxies_to_web():
    caddyfile = (DEPLOY / "Caddyfile").read_text()

    assert re.search(r"^\s*respond /metrics\* 403\s*$", caddyfile, re.MULTILINE)
    assert re.search(r"^\s*reverse_proxy web:8000\s*$", caddyfile, re.MULTILINE)


def test_dockerignore_keeps_secrets_and_data_out_of_the_image():
    ignored = set((ROOT / ".dockerignore").read_text().split())

    assert {".env", "data/", ".git", ".venv"} <= ignored


def test_dockerfile_installs_openmp_skips_dev_deps_and_drops_root():
    dockerfile = (ROOT / "Dockerfile").read_text()
    users = re.findall(r"^USER\s+(\S+)", dockerfile, re.MULTILINE)

    assert "libgomp1" in dockerfile
    assert "uv sync --frozen --no-dev" in dockerfile
    assert users
    assert users[-1] not in ("root", "0")


@pytest.mark.parametrize("script", SCRIPTS)
def test_deploy_script_is_executable_valid_bash(script):
    path = DEPLOY / script

    result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    assert os.access(path, os.X_OK)
