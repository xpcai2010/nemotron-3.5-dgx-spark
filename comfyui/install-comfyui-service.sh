#!/usr/bin/env bash
# Install ComfyUI as a systemd service so it starts automatically at boot.
#
# Run as your normal user (NOT with sudo); it will ask for your sudo password:
#   bash install-comfyui-service.sh
#
# Assumes ComfyUI is installed in ~/ComfyUI with a Python venv in ~/ComfyUI/venv.
set -euo pipefail

COMFY_DIR="${COMFY_DIR:-$HOME/ComfyUI}"
RUN_USER="$(id -un)"
PORT="${PORT:-8188}"

if [ "$(id -u)" -eq 0 ]; then
  echo "Please run this as your normal user, not with sudo." >&2
  exit 1
fi
if [ ! -x "$COMFY_DIR/venv/bin/python" ] || [ ! -f "$COMFY_DIR/main.py" ]; then
  echo "ComfyUI not found in $COMFY_DIR (expected main.py and venv/)." >&2
  exit 1
fi

echo ">>> Writing /etc/systemd/system/comfyui.service"
sudo tee /etc/systemd/system/comfyui.service >/dev/null <<EOF
[Unit]
Description=ComfyUI image generation server
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$RUN_USER
WorkingDirectory=$COMFY_DIR
ExecStart=$COMFY_DIR/venv/bin/python main.py --listen 127.0.0.1 --port $PORT
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

echo ">>> Stopping any ComfyUI already running by hand on port $PORT"
pkill -u "$RUN_USER" -f "main.py --listen 127.0.0.1 --port $PORT" || true
sleep 2

echo ">>> Enabling and starting the service"
sudo systemctl daemon-reload
sudo systemctl enable --now comfyui.service

echo ">>> Waiting for ComfyUI to answer on http://127.0.0.1:$PORT"
for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:$PORT/system_stats" >/dev/null; then
    echo "OK: ComfyUI is running and will start automatically at boot."
    systemctl --no-pager --lines=0 status comfyui.service
    exit 0
  fi
  sleep 2
done
echo "ComfyUI did not respond in time. Check: journalctl -u comfyui -n 50" >&2
exit 1
