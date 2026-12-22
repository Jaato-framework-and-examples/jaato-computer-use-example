#!/usr/bin/env bash
# How the app's copy of the repository controller (engine/app/agent) differs from controller/
# (which stays untouched). Copied from controller/ at commit 382e45f.
# Not copied: run_controller.py (web/agent_session.py replaces it), a11y/console.py (the page),
# a11y/device_session.py (a11y/local_session.py: the in-app channel), a11y/framing.py (no
# screenshots: the model reads text), a11y/stepdump.py, tools/.
# New: a11y/local_session.py, a11y/approval_overlay.py (approvals asked on the device).
set -uo pipefail
cd "$(dirname "$0")/../../.."
diff -ru controller/a11y engine/app/agent/a11y -x __pycache__ -x console.py -x device_session.py \
  -x framing.py -x stepdump.py -x local_session.py -x approval_overlay.py
diff -u controller/a11y-bridge.yaml engine/app/agent/a11y-bridge.yaml
diff -u controller/.jaato/agents/a11y-operator.md engine/app/web/jaato_ws/.jaato/agents/a11y-operator.md
exit 0
