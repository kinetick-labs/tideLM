#!/usr/bin/env bash
# deploy/prod/rollback-to-tensorfold.sh: tideLM -> TensorFold (glm53-tensorfold.service, unchanged).
# The default 4.5 GiB reserve first; if TensorFold does not come up, once more with a transient
# EXTRA_ENV=TENSORFOLD_MEMORY_RESERVE_GIB=4.3 (unset right after: serve.sh is never edited).
set -uo pipefail
log=$HOME/tidelm-prod-switch.log
say() { echo "$(date '+%F %T %Z') $*" | tee -a "$log"; }
say "rollback: stopping glm53-tidelm.service"
systemctl --user stop glm53-tidelm.service 2>/dev/null
docker rm -f tidelm-rank0 >/dev/null 2>&1
for i in $(seq 60); do a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [[ $a -ge 110 ]] && break; sleep 3; done
up() { for i in $(seq 60); do sleep 5; systemctl --user is-active -q glm53-tensorfold.service || return 1
       curl -sf -m 3 http://127.0.0.1:8083/health >/dev/null && return 0; done; return 1; }
systemctl --user start glm53-tensorfold.service; sleep 10
if up; then say "TensorFold up (default reserve)"; else
    say "default boot failed; retry with transient reserve 4.3"
    systemctl --user stop glm53-tensorfold.service; sleep 15
    systemctl --user set-environment EXTRA_ENV=TENSORFOLD_MEMORY_RESERVE_GIB=4.3
    systemctl --user start glm53-tensorfold.service; sleep 10
    systemctl --user unset-environment EXTRA_ENV
    up && say "TensorFold up (reserve 4.3)" || { say "TENSORFOLD DID NOT COME UP"; exit 1; }
fi
h=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8083/health)
m=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8083/v1/models)
say "rollback done: health $h models $m"
[[ $h == 200 && $m == 200 ]]
