#!/usr/bin/env bash
set -uo pipefail
LOG=/mnt/nas1/disk06/bowenguo/codes/medrl/env_install.log
REQ=/mnt/nas1/disk06/bowenguo/codes/medrl/requirements_medrl.txt
: > "$LOG"
run(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

run "START env install into medrl (filtered: no av/decord)"
run "=== step1: filtered requirements (--prefer-binary) ==="
conda run -n medrl python -m pip install --prefer-binary -r "$REQ" >>"$LOG" 2>&1
run "step1 rc=$?"

run "=== step2: qwen-vl-utils ==="
conda run -n medrl python -m pip install --prefer-binary qwen-vl-utils >>"$LOG" 2>&1
run "step2 rc=$?"

run "=== step3: math_verify (optional) ==="
conda run -n medrl python -m pip install --prefer-binary math_verify latex2sympy2_extended >>"$LOG" 2>&1
run "step3 rc=$?"

run "=== verify core imports (BEFORE flash-attn) ==="
conda run -n medrl python - >>"$LOG" 2>&1 <<'PY'
import importlib, torch
print("TORCH", torch.__version__, "cuda_avail", torch.cuda.is_available(), "ndev", torch.cuda.device_count())
for m in ["transformers","trl","deepspeed","liger_kernel","accelerate","datasets","qwen_vl_utils","peft"]:
    try:
        mm=importlib.import_module(m); print("OK", m, getattr(mm,"__version__","?"))
    except Exception as e:
        print("FAIL", m, repr(e)[:160])
PY
run "core-imports rc=$?"

run "=== step4: flash-attn (optional; may fail -> SDPA fallback) ==="
timeout 2400 conda run -n medrl python -m pip install flash-attn --no-build-isolation >>"$LOG" 2>&1
run "flash-attn rc=$?"
conda run -n medrl python -c "import flash_attn;print('FLASH_ATTN_OK',flash_attn.__version__)" >>"$LOG" 2>&1 || run "flash-attn NOT importable -> will use sdpa"

run "INSTALL_DONE"
