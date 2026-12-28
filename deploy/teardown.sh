#!/usr/bin/env bash
# Stops the production stack on the VM and deletes its data volumes.
#
# Run it on the VM, in /opt/troll-radar:
#
#   ./deploy/teardown.sh [--export-facts] [--yes]
#
# or from your own machine:
#
#   ssh -t ubuntu@<public-ip> 'cd /opt/troll-radar && ./deploy/teardown.sh --export-facts'
#
#   --export-facts  first run trollradar.live.report_live, which writes facts/m4-live.json
#                   from the live database (the stack must still be running)
#   --yes           skip the confirmation prompt
#
# `down -v` deletes PostgreSQL, Redis, Redpanda, Prometheus and Grafana data for good,
# so export the facts and copy them off the VM first.
set -euo pipefail

usage() {
  echo "usage: $0 [--export-facts] [--yes]" >&2
  exit 2
}

export_facts=false
assume_yes=false
for arg in "$@"; do
  case ${arg} in
    --export-facts) export_facts=true ;;
    --yes) assume_yes=true ;;
    -h | --help) usage ;;
    *) echo "unknown option: ${arg}" >&2; usage ;;
  esac
done

cd "$(dirname "$0")/.."
compose=(docker compose -f docker-compose.prod.yml)
facts_file=facts/m4-live.json

if [[ ${export_facts} == true ]]; then
  echo "==> Writing ${facts_file} from the live database"
  # The web service mounts facts/ read-only. This one-off container gets a writable mount
  # instead, and runs as you so the file on the VM is yours.
  override=$(mktemp)
  trap 'rm -f "${override}"' EXIT
  cat > "${override}" <<EOF
services:
  web:
    volumes:
      - "${PWD}/facts:/app/facts:rw"
EOF
  "${compose[@]}" -f "${override}" run --rm --no-deps -T --user "$(id -u):$(id -g)" web \
    python -m trollradar.live.report_live
  if [[ ! -s ${facts_file} ]]; then
    echo "report_live finished but ${facts_file} is missing; stopping before deleting data." >&2
    exit 1
  fi
  echo "Saved ${PWD}/${facts_file}"
  echo "Copy it home with: scp ${USER}@<public-ip>:${PWD}/${facts_file} facts/"
elif [[ ! -f ${facts_file} ]]; then
  echo "Note: ${facts_file} does not exist. Rerun with --export-facts to keep the live results."
fi

if [[ ${assume_yes} != true ]]; then
  if [[ ! -t 0 ]]; then
    echo "Refusing to delete data without a terminal to confirm. Pass --yes or use ssh -t." >&2
    exit 1
  fi
  read -r -p "Delete all Troll Radar containers and data volumes on this VM? Type yes: " answer
  if [[ ${answer} != "yes" ]]; then
    echo "Nothing deleted."
    exit 0
  fi
fi

echo "==> Stopping the stack and deleting its volumes"
"${compose[@]}" down -v --remove-orphans

cat <<'EOF'

The stack is gone. To stop using the VM as well (nothing here is billed on Always Free,
but this frees the capacity):

  1. Oracle Cloud Console > Compute > Instances > select the instance.
  2. More actions > Terminate.
  3. Tick "Permanently delete the attached boot volume", then Terminate instance.
  4. Networking > Reserved public IPs: delete any IP you reserved for it.
  5. Check Billing & Cost Management > Cost analysis shows $0.00.
EOF
