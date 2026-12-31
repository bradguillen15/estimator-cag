#!/usr/bin/env bash
# One-time setup of the server (Ubuntu 24.04, 4 GB of RAM, 30 GB of disk). Safe to run twice.
#
#   ssh ubuntu@<host> 'bash -s' < deploy/bootstrap.sh
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/estimator}"
APP_USER="${APP_USER:-$(id -un)}"
log() { printf '\n[bootstrap] %s\n' "$1"; }

log "Updating the system"
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
sudo -E apt-get upgrade -y -qq
sudo -E apt-get install -y -qq ca-certificates curl git ufw unattended-upgrades

# From Docker's own repository: Ubuntu's package has no `docker compose` plugin.
if ! command -v docker >/dev/null 2>&1; then
  log "Installing Docker"
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
  # shellcheck disable=SC1091
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update -qq
  sudo -E apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
sudo usermod -aG docker "$APP_USER"

# 4 GB runs the stack; the swap absorbs the peak of an HNSW index build.
if [ ! -f /swapfile ]; then
  log "Creating 2 GB of swap"
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

# Protects the host's own ports. Ports published by Docker bypass ufw: those are closed by the security group and by
# docker-compose.prod.yml, where only Caddy publishes any.
log "Configuring the firewall"
sudo ufw default deny incoming >/dev/null
sudo ufw default allow outgoing >/dev/null
for port in 22 80 443; do sudo ufw allow "$port/tcp" >/dev/null; done
sudo ufw --force enable >/dev/null
sudo systemctl enable --now unattended-upgrades

sudo mkdir -p "$APP_DIR"
sudo chown "$APP_USER:" "$APP_DIR"

if [ -f "$APP_DIR/deploy/estimator.service" ]; then
  log "Installing the systemd unit"
  sudo cp "$APP_DIR/deploy/estimator.service" /etc/systemd/system/
  sudo systemctl daemon-reload
  sudo systemctl enable estimator
  log "Done. Next: docs/deploy-ec2.md, step 3."
else
  log "Done. Log in again (docker group), clone the repository into $APP_DIR and run this script once more."
fi
