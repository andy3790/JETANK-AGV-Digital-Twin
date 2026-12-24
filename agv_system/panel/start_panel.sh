#!/bin/sh
# Use the existing Qt environment and Designer module, never import the legacy publisher.
set -eu
controller="${JETANK_CONTROLLER_ROOT:-$HOME/controller}"
cd "$controller/panel9b"
export PYTHONPATH="$controller"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-wayland}"
export PYTHONDONTWRITEBYTECODE=1
python="${JETANK_PANEL_PYTHON:-$controller/.venv-pi/bin/python}"
if [ "${1:-}" = stop ]; then
    pid=$(cat panel.pid)
    case "$pid" in *[!0-9]*|"") exit 1 ;; esac
    grep -aq start_panel.sh "/proc/$pid/cmdline" || exit 1
    kill -TERM "$pid"
    exit
fi
edge=${1:?Provide the AGV address}
if [ -n "${JETANK_FIELD_SESSION:-}" ]; then
    test "${JETANK_UI2:-1}" = 1
    test "${2:-}" = --onsite-spotter
fi
exec 9>panel.lock
flock -n 9 || exit 1
echo $$ >panel.pid
init=""
store="${JETANK_STORE:-state}"
if [ ! -e "$store/rpi" ]; then init=--init-store; fi
cloud=""
if [ "${JETANK_FIRESTORE:-0}" = 1 ]; then
    test -r "${JETANK_FIREBASE_KEY:?Set the local Firebase service-account file}"
    cloud=--firestore
fi
cap=.4
if [ "${JETANK_UI2:-1}" = 1 ]; then cap=1.0; fi
"$python" -B -u -m agv_system.console --mqtt --store "$store" $init \
    --broker-host "${JETANK_BROKER:-127.0.0.1}" --broker-port "${JETANK_BROKER_PORT:-1883}" \
    --port "${JETANK_PORT:-8074}" --video "$edge:${JETANK_VIDEO_PORT:-8089}" --stream-video --max-pwm "$cap" $cloud >console.log 2>&1 &
backend=$!
gui=""
cleanup() {
    if [ -n "$gui" ]; then kill -TERM "$gui" 2>/dev/null || true; wait "$gui" || true; fi
    kill -TERM "$backend" 2>/dev/null || true
    wait "$backend" || true
}
trap cleanup EXIT
trap 'exit 0' INT TERM
sleep 1
kill -0 "$backend"
"$python" -B -u -m agv_system.panel >gui.log 2>&1 &
gui=$!
wait "$gui"
gui=""
