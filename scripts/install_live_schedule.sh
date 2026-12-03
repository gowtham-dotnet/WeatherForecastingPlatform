#!/usr/bin/env bash
# Run the live forecast + verification cycle every hour (at :05).
#
#   scripts/install_live_schedule.sh            install / update
#   scripts/install_live_schedule.sh --remove   uninstall
#
# macOS: a launchd user agent. Linux: a crontab entry.
# Windows: see README ("Scheduling the live evaluation").
# Output is appended to logs/live_cycle.log.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="$ROOT/.venv/bin/python"
LOG_DIR="$ROOT/logs"
LABEL="ie.weatherforecasting.livecycle"
CRON_MARKER="# weather-forecasting-live-cycle"

remove=false
[[ "${1:-}" == "--remove" ]] && remove=true

if [[ ! -x "$PYTHON" && "$remove" == false ]]; then
  echo "Virtual environment not found at $ROOT/.venv - create it first." >&2
  exit 1
fi
mkdir -p "$LOG_DIR"

if [[ "$(uname)" == "Darwin" ]]; then
  PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"
  if $remove; then echo "Removed $LABEL"; exit 0; fi

  mkdir -p "$(dirname "$PLIST")"
  cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$PYTHON</string><string>-m</string><string>src.evaluation.live_cycle</string>
  </array>
  <key>WorkingDirectory</key><string>$ROOT</string>
  <key>StartCalendarInterval</key><dict><key>Minute</key><integer>5</integer></dict>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$LOG_DIR/live_cycle.log</string>
  <key>StandardErrorPath</key><string>$LOG_DIR/live_cycle.log</string>
</dict>
</plist>
EOF
  launchctl bootstrap "gui/$(id -u)" "$PLIST"
  echo "Installed launchd agent $LABEL (hourly at :05). Log: $LOG_DIR/live_cycle.log"
else
  current="$(crontab -l 2>/dev/null | grep -v "$CRON_MARKER" || true)"
  if $remove; then
    printf '%s\n' "$current" | crontab -
    echo "Removed cron entry"; exit 0
  fi
  entry="5 * * * * cd '$ROOT' && '$PYTHON' -m src.evaluation.live_cycle >> '$LOG_DIR/live_cycle.log' 2>&1 $CRON_MARKER"
  printf '%s\n%s\n' "$current" "$entry" | sed '/^$/d' | crontab -
  echo "Installed cron entry (hourly at :05). Log: $LOG_DIR/live_cycle.log"
fi
