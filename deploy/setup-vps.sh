#!/usr/bin/env bash
# Prepares a fresh Ubuntu 24.04 VM (Oracle Cloud Always Free, ARM64) to run Troll Radar.
#
# Run it once on the VM as the normal login user (ubuntu), not as root:
#
#   scp deploy/setup-vps.sh ubuntu@<public-ip>:~ && ssh ubuntu@<public-ip> bash setup-vps.sh
#
# It installs Docker Engine and the Compose plugin from Docker's apt repository, adds you
# to the docker group, opens TCP 80 and 443 in the VM's own firewall (Oracle's iptables
# rules, and ufw if it is active), and creates /opt/troll-radar for deploy/deploy.sh.
# Running it again is safe.
set -euo pipefail

APP_DIR=/opt/troll-radar
PORTS=(80 443)

if [[ ${EUID} -eq 0 ]]; then
  echo "Run this as your normal user (for example ubuntu), not as root. It uses sudo." >&2
  exit 1
fi

if [[ ! -r /etc/os-release ]] || ! grep -q '^ID=ubuntu' /etc/os-release; then
  echo "This script expects Ubuntu (24.04 recommended)." >&2
  exit 1
fi

arch=$(dpkg --print-architecture)
if [[ ${arch} != "arm64" ]]; then
  echo "Note: this VM is ${arch}, not arm64. The stack still works; continuing."
fi

echo "==> Opening TCP ${PORTS[*]} in the VM firewall"
# Oracle's Ubuntu images ship iptables rules that end INPUT with a REJECT, so ACCEPT rules
# must go above it. The saved rules file is edited directly instead of saving the live
# tables, so Docker's own rules never end up in it.
rules_file=/etc/iptables/rules.v4
if sudo iptables -L INPUT -n >/dev/null 2>&1; then
  for port in "${PORTS[@]}"; do
    if ! sudo iptables -C INPUT -p tcp -m state --state NEW --dport "${port}" -j ACCEPT 2>/dev/null; then
      reject_at=$(sudo iptables -L INPUT -n --line-numbers | awk '$2 == "REJECT" && !found { print $1; found = 1 }')
      sudo iptables -I INPUT "${reject_at:-1}" -p tcp -m state --state NEW --dport "${port}" -j ACCEPT
    fi
    if sudo test -f "${rules_file}" \
      && ! sudo grep -q -- "--dport ${port} -j ACCEPT" "${rules_file}" \
      && sudo grep -q '^-A INPUT -j REJECT' "${rules_file}"; then
      sudo sed -i \
        "0,/^-A INPUT -j REJECT/s//-A INPUT -p tcp -m state --state NEW -m tcp --dport ${port} -j ACCEPT\\n&/" \
        "${rules_file}"
    fi
  done
else
  echo "iptables is not available; skipping it."
fi

if command -v ufw >/dev/null 2>&1 && sudo ufw status | grep -q '^Status: active'; then
  for port in "${PORTS[@]}"; do
    sudo ufw allow "${port}/tcp"
  done
fi

echo "==> Installing Docker Engine and the Compose plugin"
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update
sudo apt-get install -y ca-certificates curl openssl rsync
if ! command -v docker >/dev/null 2>&1 || ! docker compose version >/dev/null 2>&1; then
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
  codename=$(. /etc/os-release && echo "${UBUNTU_CODENAME:-${VERSION_CODENAME}}")
  echo "deb [arch=${arch} signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${codename} stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
sudo systemctl enable --now docker

echo "==> Letting ${USER} run docker without sudo"
sudo usermod -aG docker "${USER}"

echo "==> Creating ${APP_DIR}"
sudo install -d -o "${USER}" -g "$(id -gn)" "${APP_DIR}"

cat <<EOF

Done. $(sudo docker --version)
       $(sudo docker compose version)

Next:
  1. Log out and back in (or open a new SSH session) so the docker group applies.
  2. From your own machine, in the troll-radar folder:
       ./deploy/deploy.sh ${USER}@<public-ip> <public-ip>.sslip.io
EOF
