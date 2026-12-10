#!/bin/sh
# Copy the runtime to a field computer over SSH and run its checks there.
#
# Usage:  sh deploy/deploy_to_device.sh user@host [REMOTE_DIR]
# Uses your SSH keys. config.json on the device is left as it is.
set -e
HOST="${1:?usage: deploy_to_device.sh user@host [REMOTE_DIR]}"
DIR="${2:-crop-planning-agent}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
TGZ="$(mktemp -t cpa.XXXXXX).tgz"

cd "$HERE"
tar -czf "$TGZ" --exclude '__pycache__' --exclude '*.pyc' \
    season_agent params data demo tests README.md config.example.json deploy
ssh "$HOST" "mkdir -p $DIR"
scp "$TGZ" "$HOST:$DIR/app.tgz"
ssh "$HOST" "cd $DIR && tar -xzf app.tgz && rm app.tgz && mkdir -p state &&
  python3 -m unittest discover -s tests 2>&1 | tail -3 && python3 -m season_agent selftest | tail -1"
rm -f "$TGZ"
echo "deployed to $HOST:$DIR"
