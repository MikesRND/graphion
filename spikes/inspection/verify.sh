#!/usr/bin/env bash
# Full check of the spike. Run from the repository root:
#
#   bash spikes/inspection/verify.sh
#
# Layer checks in Python; the page's own transforms against NumPy; frame freshness and
# probe rebinding; the client's attachment cursor; the scope component alone; then the
# page in headless Chrome against each live model, a recording with no model, a model
# that cannot run, and the BER sweep as a host-driven model.
set -uo pipefail

PORT=${PORT:-8791}
UI=spikes/maxgraph
SHOTS=$UI/screenshots
mkdir -p "$SHOTS"
status=0
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

start_server() {
  uv run --locked python -m "$@" >/dev/null 2>&1 &
  server=$!
  for _ in $(seq 1 40); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/api/document" && return 0
    sleep 0.25
  done
  echo "server did not start: $*"
  return 1
}

serve() {
  start_server spikes.inspection.server --port "$PORT" "$@"
}

stop() {
  kill "$server" 2>/dev/null
  wait "$server" 2>/dev/null
}

echo "== build"
npm --prefix "$UI" run build 2>&1 | grep -E "error|Done" || status=1

echo "== layer checks (Python, no browser)"
uv run --locked python -m spikes.inspection.check | grep -E "FAIL|passed" || status=1

echo "== the page's transforms against NumPy (Node, no browser)"
uv run --locked python -m spikes.inspection.dsp_fixture > "$work/dsp.json" || status=1
node "$UI/dsp.check.mjs" "$work/dsp.json" | grep -E "FAIL|passed" || status=1

echo "== freshness and probe rebinding shared by the diagram and pop-out (Node, no browser)"
node "$UI/frames.check.mjs" | grep -E "FAIL|passed" || status=1

echo "== the client's attachment cursor (Node, no browser)"
node "$UI/client.check.mjs" | grep -E "FAIL|passed" || status=1

echo "== scope component alone, synthetic signals"
node "$UI/scope.check.mjs" | grep -E "FAIL|INFO|passed" || status=1

recording=""
for model in ber ddc; do
  echo "== live $model"
  serve --model "$model" || { status=1; continue; }
  output=$(cd "$UI" && node check.mjs "http://127.0.0.1:$PORT/" screenshots) || status=1
  echo "$output" | grep -E "FAIL|INFO|SKIP|passed"
  recording=$(echo "$output" | sed -n 's/^RECORDING //p')
  stop
done

echo "== replay of the $model recording, no model loaded"
if [ -n "$recording" ] && serve --replay "$recording"; then
  (cd "$UI" && node check.mjs "http://127.0.0.1:$PORT/" screenshots replay) | grep -E "FAIL|passed" || status=1
  stop
else
  echo "no recording to replay"
  status=1
fi

echo "== a model with an unbound input"
if serve --model unbound; then
  (cd "$UI" && node check.mjs "http://127.0.0.1:$PORT/" screenshots unbound) | grep -E "FAIL|passed" || status=1
  stop
else
  status=1
fi

echo "== one-axis vector slice"
if serve --model spikes.inspection.fixtures:selections; then
  node "$UI/vector.check.mjs" "http://127.0.0.1:$PORT/" || status=1
  stop
else
  status=1
fi

echo "== feature scores, live and then script-owned"
if serve --model spikes.inspection.feature_scores:build; then
  node "$UI/classifier.check.mjs" "http://127.0.0.1:$PORT/" live "$work/classifier-bookmark" || status=1
  stop
else
  status=1
fi
if start_server spikes.inspection.feature_scores --port "$PORT"; then
  node "$UI/classifier.check.mjs" "http://127.0.0.1:$PORT/" host "$work/classifier-bookmark" || status=1
  stop
else
  status=1
fi

if start_server spikes.inspection.feature_scores --port "$PORT" --observe-calls; then
  node "$UI/classifier.check.mjs" "http://127.0.0.1:$PORT/" observed-host "$work/classifier-bookmark" || status=1
  stop
else
  status=1
fi

# This check starts the server itself: one case restarts it under the open page.
echo "== the BER sweep, host-driven and read-only"
node "$UI/sweep.check.mjs" "$PORT" "$SHOTS" | grep -E "FAIL|passed" || status=1
exit $status
