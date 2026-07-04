#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

image="${STRATUM_IMAGE:-stratum:latest}"
gpu="${STRATUM_GPU:-all}"
cuda_visible_devices="${STRATUM_CUDA_VISIBLE_DEVICES:-}"
docker_memory="${STRATUM_DOCKER_MEMORY:-88g}"
docker_memory_swap="${STRATUM_DOCKER_MEMORY_SWAP:-88g}"
cache_dir="${STRATUM_CACHE_DIR:-$repo_root/cache}"
out_dir="${STRATUM_OUT_DIR:-$repo_root/out}"
data_dir="${STRATUM_DATA_DIR:-$repo_root/data}"
mlflow_port="${STRATUM_MLFLOW_PORT:-}"

mkdir -p \
  "$cache_dir/home" \
  "$cache_dir/xdg" \
  "$cache_dir/huggingface/hub" \
  "$cache_dir/huggingface/transformers" \
  "$cache_dir/datasets" \
  "$cache_dir/torch" \
  "$cache_dir/torch_extensions" \
  "$cache_dir/triton" \
  "$cache_dir/cuda" \
  "$cache_dir/nf4" \
  "$out_dir"

cmd=("$@")
if [ "${#cmd[@]}" -eq 0 ]; then
  cmd=(bash)
fi

docker_args=(
  run --rm
  --gpus "$gpu"
  --ipc=host
  --memory "$docker_memory"
  --memory-swap "$docker_memory_swap"
  --ulimit memlock=-1:-1
  --cap-add IPC_LOCK
  -v "$repo_root:/workspace/stratum"
  -v "$cache_dir:/workspace/cache"
  -v "$out_dir:/workspace/out"
  -e HOME=/workspace/cache/home
  -e XDG_CACHE_HOME=/workspace/cache/xdg
  -e STRATUM_CACHE=/workspace/cache
  -e HF_HOME=/workspace/cache/huggingface
  -e HUGGINGFACE_HUB_CACHE=/workspace/cache/huggingface/hub
  -e TRANSFORMERS_CACHE=/workspace/cache/huggingface/transformers
  -e HF_DATASETS_CACHE=/workspace/cache/datasets
  -e TORCH_HOME=/workspace/cache/torch
  -e TORCH_EXTENSIONS_DIR=/workspace/cache/torch_extensions
  -e TRITON_CACHE_DIR=/workspace/cache/triton
  -e CUDA_CACHE_PATH=/workspace/cache/cuda
  -e CUDA_CACHE_MAXSIZE=2147483648
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID
  -e PYTHONPATH=/workspace/stratum
  -w /workspace/stratum
)

if [ -n "$cuda_visible_devices" ]; then
  docker_args+=(-e CUDA_VISIBLE_DEVICES="$cuda_visible_devices")
fi

mlflow_container=""
if [ -n "$mlflow_port" ]; then
  mlflow_container="stratum-mlflow-${mlflow_port}"
  docker rm -f "$mlflow_container" 2>/dev/null || true
  docker run -d --rm \
    --name "$mlflow_container" \
    -p "${mlflow_port}:5000" \
    -v "$out_dir:/workspace/out" \
    "$image" \
    mlflow ui --host 0.0.0.0 --port 5000 --backend-store-uri "sqlite:////workspace/out/mlflow.db" \
    >/dev/null
fi

if [ -d "$data_dir" ]; then
  docker_args+=(-v "$data_dir:/workspace/data:ro")
fi
qz_fable="/home/harri/qz-fable"
if [ -d "$qz_fable" ]; then
  docker_args+=(-v "$qz_fable:/home/harri/qz-fable:ro")
fi
claude_projects="/home/harri/.claude/projects"
if [ -d "$claude_projects" ]; then
  docker_args+=(-v "$claude_projects:/home/harri/.claude/projects:ro")
fi

echo "image:     $image"
echo "gpu:       $gpu"
echo "cuda vis:  ${cuda_visible_devices:-container default}"
echo "memory:    $docker_memory swap=$docker_memory_swap"
echo "repo:      $repo_root -> /workspace/stratum"
echo "cache:     $cache_dir -> /workspace/cache"
echo "out:       $out_dir -> /workspace/out"
if [ -d "$data_dir" ]; then
  echo "data:      $data_dir -> /workspace/data:ro"
else
  echo "data:      $data_dir not mounted (directory missing)"
fi
if [ -n "$mlflow_port" ]; then
  _ml_ip=$(python3 -c "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.connect(('8.8.8.8',80)); print(s.getsockname()[0]); s.close()" 2>/dev/null || hostname -I | awk '{print $1}')
  echo "mlflow: http://${_ml_ip}:${mlflow_port}"
fi
echo

exec docker "${docker_args[@]}" "$image" "${cmd[@]}"
