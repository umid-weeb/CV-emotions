#!/bin/bash
set -eu
cd "$(dirname "$0")"
url=http://127.0.0.1:8765
if /usr/bin/curl -fsS --max-time 1 "$url/api/status" >/dev/null 2>&1; then
  /usr/bin/open "$url"
  exit 0
fi
python=/opt/homebrew/bin/python3.12
if [ -x .venv/bin/python ]; then python=.venv/bin/python; fi
(
  for attempt in {1..30}; do
    if /usr/bin/curl -fsS --max-time 1 "$url/api/status" >/dev/null 2>&1; then
      /usr/bin/open "$url"
      exit 0
    fi
    sleep 0.4
  done
) &
exec "$python" camera_app.py
