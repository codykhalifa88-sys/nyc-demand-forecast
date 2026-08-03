#!/usr/bin/env bash
# The full stack, locally, for free: moto -> terraform apply -> publish model ->
# materialise features -> serve -> predict.
#
# This is the rehearsal of the AWS path, and it is genuine rather than a
# parallel toy: the same Terraform files apply (with one tfvars difference), the
# same registry code publishes, the same compiled feature SQL materialises, and
# the same handler serves. The only thing it does NOT rehearse is Lambda's
# execution environment, because moto cannot run Lambda code without Docker
# (its no-Docker backend echoes the request body rather than executing) --
# see docs/evidence/02. The handler is invoked directly instead.
#
# Ctrl-C stops everything.
set -euo pipefail
cd "$(dirname "$0")/.."

MOTO_PORT="${MOTO_PORT:-5000}"
API_PORT="${API_PORT:-8000}"
HORIZON="${HORIZON:-1}"

export AWS_ENDPOINT_URL="http://127.0.0.1:${MOTO_PORT}"
export AWS_ACCESS_KEY_ID=test
export AWS_SECRET_ACCESS_KEY=test
export AWS_REGION=us-east-1
export PYTHONPATH=.

pids=()
cleanup() {
  echo ""
  echo "stopping..."
  for pid in "${pids[@]:-}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

step() { echo ""; echo "=== $* ==="; }

step "1/5  moto server on :${MOTO_PORT}"
python3 -m moto.server -p "${MOTO_PORT}" -H 127.0.0.1 > /tmp/nyc-moto.log 2>&1 &
pids+=("$!")
for _ in $(seq 1 20); do
  curl -sf -o /dev/null "http://127.0.0.1:${MOTO_PORT}/moto-api/" && break
  sleep 0.5
done
curl -sf -o /dev/null "http://127.0.0.1:${MOTO_PORT}/moto-api/" \
  && echo "moto ready" || { echo "moto failed to start"; exit 1; }

step "2/5  terraform apply (moto)"
( cd infra && ../bin/terraform init -input=false -no-color >/dev/null \
  && ../bin/terraform apply -auto-approve -no-color \
       -var-file=environments/moto.tfvars | tail -8 )

step "3/5  train + publish + promote model"
python3 scripts/publish_model.py "${HORIZON}"

step "4/5  materialise features to DynamoDB"
python3 -m features.materialize "${HORIZON}"

step "5/5  serve on :${API_PORT}"
python3 -m uvicorn serving.local_server:app --host 127.0.0.1 --port "${API_PORT}" \
  --ws none --log-level warning > /tmp/nyc-api.log 2>&1 &
pids+=("$!")
sleep 3

echo ""
echo "--- health ---"
curl -s "http://127.0.0.1:${API_PORT}/health" | python3 -m json.tool || true
echo ""
echo "--- forecast, zone 161 (Midtown Center) ---"
curl -s "http://127.0.0.1:${API_PORT}/forecast?zone_id=161&horizon=${HORIZON}" \
  | python3 -m json.tool || true
echo ""
echo "endpoint: http://127.0.0.1:${API_PORT}/forecast?zone_id=161&horizon=${HORIZON}"
echo "logs:     /tmp/nyc-moto.log  /tmp/nyc-api.log"
echo "Ctrl-C to stop."
wait
