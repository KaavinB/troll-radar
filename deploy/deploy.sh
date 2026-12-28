#!/usr/bin/env bash
# Ships Troll Radar to a VM prepared by deploy/setup-vps.sh and starts the production stack.
#
# Run it from the repo on your own machine:
#
#   ./deploy/deploy.sh <user@host> [domain]
#
#   ./deploy/deploy.sh ubuntu@203.0.113.7                        plain HTTP on the IP
#   ./deploy/deploy.sh ubuntu@203.0.113.7 203.0.113.7.sslip.io   HTTPS, free hostname
#   ./deploy/deploy.sh ubuntu@203.0.113.7 radar.example.com      HTTPS, your own domain
#
# It copies the code and data/model.json to /opt/troll-radar (training data, .venv and your
# local .env stay behind), writes a .env with fresh random passwords on the VM the first
# time only, builds the image on the VM and waits for every service to report healthy.
# Running it again redeploys the current code and keeps the data and passwords.
set -euo pipefail

usage() {
  echo "usage: $0 <user@host> [domain]" >&2
  exit 2
}

[[ $# -ge 1 && $# -le 2 ]] || usage
target=$1
domain=${2:-}
remote_dir=${TROLLRADAR_REMOTE_DIR:-/opt/troll-radar}
compose="docker compose -f docker-compose.prod.yml"

if [[ -n ${domain} && ! ${domain} =~ ^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$ ]]; then
  echo "domain must be a bare hostname such as 203.0.113.7.sslip.io, got: ${domain}" >&2
  exit 2
fi

cd "$(dirname "$0")/.."

if [[ ! -s data/model.json ]]; then
  echo "data/model.json is missing. Train it first (see README), then deploy." >&2
  exit 1
fi
for tool in rsync ssh curl; do
  command -v "${tool}" >/dev/null 2>&1 || { echo "${tool} is required on this machine" >&2; exit 1; }
done

echo "==> Checking ${target}"
if ! ssh "${target}" "docker compose version >/dev/null && test -w '${remote_dir}'"; then
  echo "Docker Compose or a writable ${remote_dir} is missing on ${target}." >&2
  echo "Run deploy/setup-vps.sh on the VM first, then open a new SSH session." >&2
  exit 1
fi

echo "==> Copying the code and model to ${target}:${remote_dir}"
# Excluded paths are neither sent nor deleted, so the VM keeps its own .env and the live
# facts exported there.
rsync -az --delete \
  --exclude='/.git/' \
  --exclude='/.venv/' \
  --include='/.env.example' \
  --exclude='/.env*' \
  --exclude='/facts/m4-live.json' \
  --exclude='.pytest_cache/' \
  --exclude='.ruff_cache/' \
  --exclude='__pycache__/' \
  --exclude='/.terraform/' \
  --exclude='*.tfstate*' \
  --include='/data/' \
  --include='/data/model.json' \
  --exclude='/data/*' \
  ./ "${target}:${remote_dir}/"

echo "==> Starting the stack (the first build on ARM takes a few minutes)"
ssh "${target}" bash -s -- "${remote_dir}" "${domain}" <<'REMOTE'
set -euo pipefail
remote_dir=$1
domain=$2
cd "${remote_dir}"

umask 077
if [[ ! -f .env ]]; then
  {
    echo "TROLLRADAR_POSTGRES_PASSWORD=$(openssl rand -hex 24)"
    echo "TROLLRADAR_GRAFANA_ADMIN_PASSWORD=$(openssl rand -hex 24)"
  } > .env
  echo "Wrote a new .env with random passwords."
fi
if [[ -n ${domain} ]]; then
  sed -i '/^TROLLRADAR_SITE_ADDRESS=/d' .env
  echo "TROLLRADAR_SITE_ADDRESS=${domain}" >> .env
fi
chmod 600 .env

docker compose -f docker-compose.prod.yml up -d --build --remove-orphans --wait --wait-timeout 600 </dev/null
docker compose -f docker-compose.prod.yml exec -T web \
  python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5).read().decode())" </dev/null
REMOTE

if [[ -n ${domain} ]]; then
  base_url="https://${domain}"
else
  base_url="http://${target#*@}"
fi

echo "==> Checking ${base_url}/api/health from here"
# Caddy may still be fetching its certificate for a new hostname, so allow a minute.
healthy=false
for _ in $(seq 1 12); do
  if curl -fsS --max-time 10 "${base_url}/api/health"; then
    healthy=true
    echo
    break
  fi
  sleep 5
done
if [[ ${healthy} != true ]]; then
  echo "${base_url}/api/health did not answer. The stack is up on the VM, so check the VCN" >&2
  echo "Security List allows TCP 80 and 443, and that the domain points at the VM." >&2
  echo "Logs: ssh ${target} 'cd ${remote_dir} && ${compose} logs caddy web'" >&2
  exit 1
fi

metrics_status=$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "${base_url}/metrics" || true)
if [[ ${metrics_status} != "403" ]]; then
  echo "Warning: ${base_url}/metrics returned ${metrics_status}, expected 403." >&2
fi

cat <<EOF

Troll Radar is live at ${base_url}

Grafana (private): ssh -N -L 3000:127.0.0.1:3000 ${target}
                   then open http://localhost:3000 (user admin)
Grafana password:  ssh ${target} "grep GRAFANA ${remote_dir}/.env"
Logs:              ssh ${target} 'cd ${remote_dir} && ${compose} logs -f --tail 100'
EOF
