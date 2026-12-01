#!/usr/bin/env bash
set -euo pipefail

candidate=${1#https://}
production=${2#https://}
api=https://api.vercel.com
scope="teamId=$VERCEL_ORG_ID"

vercel_api() {
  curl --fail-with-body --silent --show-error --retry 2 --max-time 20 \
    -H "Authorization: Bearer $VERCEL_TOKEN" "$@"
}

deployment_id=$(vercel_api "$api/v13/deployments/${candidate%/}?$scope" |
  jq -er --arg project "$VERCEL_PROJECT_ID" '
    if .projectId == $project and .readyState == "READY" then .id
    else error("Candidate is not ready or belongs to a different project") end
  ')

# The project-scoped token can promote without a call to the account-level user API.
vercel_api --json '{}' "$api/v10/projects/$VERCEL_PROJECT_ID/promote/$deployment_id?$scope"

for attempt in {1..10}; do
  if vercel_api "$api/v13/deployments/${production%/}?$scope" |
      jq -e --arg wanted "$deployment_id" '.id == $wanted and .readyState == "READY"' >/dev/null; then
    echo "Production now points to $deployment_id"
    exit 0
  fi
  sleep 3
done

echo "::error::Vercel did not point $production to $deployment_id in time."
exit 1
