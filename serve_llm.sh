set -euo pipefail

what="${1:-}"; [ $# -gt 0 ] && shift
size="${SIZE:-medium}"
flags=()

pick() {  # small medium large
  case "$size" in
    small) echo "$1" ;; medium) echo "$2" ;; large) echo "$3" ;;
    *) echo "SIZE must be small, medium or large" >&2; exit 2 ;;
  esac
}

case "$what" in
  gemma)
    name=gemma; port=8001
    model="${MODEL:-$(pick google/gemma-4-12B-it-qat-w4a16-ct google/gemma-4-31B-it-qat-w4a16-ct google/gemma-4-31B-it)}"
    # 1120 = the most image detail Gemma 4 supports; small print needs it (default is 280)
    flags+=(--mm-processor-kwargs '{"max_soft_tokens": 1120}' --reasoning-parser gemma4)
    ;;
  nemotron)
    name=nemotron; port=8002
    model="${MODEL:-$(pick nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-NVFP4-QAD nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4 nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4)}"
    flags+=(--trust-remote-code)     # NVIDIA's model code from the Hub runs on this machine
    # RTX Pro cards: add  --moe-backend triton  at the end of the command (known vLLM issue)
    ;;
  nemotron_parse)
    name=nemotron-parse; port=8003
    model="${MODEL:-nvidia/Nemotron-3.5-Parse}"
    flags+=(--trust-remote-code)
    ;;
  *) sed -n '2,/^set /{/^#/p}' "$0"; exit 2 ;;
esac

if [ "$what" != nemotron_parse ]; then
  # the critic compares up to 6 pictures in one question
  flags+=(--limit-mm-per-prompt '{"image": 8}' --max-model-len "${MAX_LEN:-32768}")
  gpu="${GPU_MEM:-0.90}"
else
  [ -n "${MAX_LEN:-}" ] && flags+=(--max-model-len "$MAX_LEN")
  gpu="${GPU_MEM:-0.15}"             # 0.6B parameters: leaves room for the big model
fi

command -v vllm >/dev/null || { echo "vllm not found: activate the environment it is installed in" >&2; exit 1; }
echo "Serving $model as '$name' on port ${PORT:-$port}"
# 127.0.0.1: reachable from this machine only. For another machine use an SSH
# tunnel, or HOST=0.0.0.0 together with VLLM_API_KEY.
exec vllm serve "$model" --served-model-name "$name" --host "${HOST:-127.0.0.1}" --port "${PORT:-$port}" \
  --gpu-memory-utilization "$gpu" --tensor-parallel-size "${TP:-1}" "${flags[@]}" "$@"
