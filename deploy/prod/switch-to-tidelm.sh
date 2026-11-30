#!/usr/bin/env bash
# deploy/prod/switch-to-tidelm.sh: TensorFold -> tideLM on the prod port, with automatic rollback.
#   1. refuse if ~/gpu.lock is held (a bench window owns the GPU)
#   2. stop glm53-tensorfold.service, wait for the memory to come back
#   3. start glm53-tidelm.service (Conflicts= keeps the two apart), wait for /health
#   4. deploy/prod/check.sh: health, models, chat, thinking budget
#   5. deploy/prod/hermes.sh apply: Hermes' glm context_length -> GLM_MAX_SEQ, hermes-agent restarted
#   6. boot default: glm53-tidelm enabled, glm53-tensorfold disabled (the rollback reverses both)
#   any failure -> deploy/prod/rollback-to-tensorfold.sh (TensorFold + Hermes restored), exit 1
# Log: ~/tidelm-prod-switch.log. TIDELM_SWITCH_LOCK_OWNER=NAME lets a window that holds ~/gpu.lock
# as `owner NAME` run it (the bench windows' rule otherwise: no switch under someone's lock).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
log=$HOME/tidelm-prod-switch.log
say() { echo "$(date '+%F %T %Z') $*" | tee -a "$log"; }
cfg=$HOME/.config/tidelm-prod/glm53-tidelm.env
[[ -f $cfg ]] || { say "no $cfg: run deploy/prod/install.sh"; exit 1; }
port=$(sed -nE 's/^PORT=([0-9]+).*/\1/p' "$cfg" | tail -1); port=${port:-8083}
model=$(sed -nE 's/^SERVED_MODEL_NAME=(.*)/\1/p' "$cfg" | tail -1); model=${model:-GLM-5.3-Flash}
if [[ -e $HOME/gpu.lock ]] && ! { [[ -n ${TIDELM_SWITCH_LOCK_OWNER:-} ]] && grep -qx "owner $TIDELM_SWITCH_LOCK_OWNER" "$HOME/gpu.lock"; }; then say "~/gpu.lock is held: $(head -1 "$HOME/gpu.lock"); not switching"; exit 1; fi
systemctl --user cat glm53-tidelm.service >/dev/null 2>&1 || { say "glm53-tidelm.service not installed: deploy/prod/install.sh"; exit 1; }
fail() { say "FAILED: $*; rolling back"; "$here/rollback-to-tensorfold.sh"; exit 1; }
say "switch: stopping glm53-tensorfold.service"
systemctl --user stop glm53-tensorfold.service
for i in $(seq 60); do a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [[ $a -ge 100 ]] && break; sleep 3; done
say "MemAvailable ${a} GiB; starting glm53-tidelm.service"
systemctl --user start glm53-tidelm.service || fail "systemctl start"
ok=0
for i in $(seq 120); do   # up to 20 min: first boot seeds the routing state
    systemctl --user is-active -q glm53-tidelm.service || fail "unit not active ($(journalctl --user -u glm53-tidelm.service -n 3 --no-pager | tail -2 | tr '\n' ' '))"
    curl -sf -m 3 "http://127.0.0.1:$port/health" >/dev/null && { ok=1; break; }
    sleep 10
done
[[ $ok == 1 ]] || fail "no /health on :$port after 20 min"
"$here/check.sh" "$port" "$model" 2>&1 | tee -a "$log"; [[ ${PIPESTATUS[0]} == 0 ]] || fail "check.sh"
"$here/hermes.sh" apply 2>&1 | tee -a "$log"; [[ ${PIPESTATUS[0]} == 0 ]] || fail "hermes.sh apply"
sleep 20; "$here/hermes.sh" ping 2>&1 | tee -a "$log"; [[ ${PIPESTATUS[0]} == 0 ]] || fail "Hermes request"
systemctl --user enable glm53-tidelm.service 2>&1 | tee -a "$log"
systemctl --user disable glm53-tensorfold.service 2>&1 | tee -a "$log"
say "boot default: glm53-tidelm enabled, glm53-tensorfold disabled"
say "switch OK: tideLM serves :$port ($(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo) GiB available)"
