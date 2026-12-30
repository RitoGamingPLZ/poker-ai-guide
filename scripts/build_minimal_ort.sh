#!/usr/bin/env bash
# Reproducible Docker build for the custom minimal ONNX Runtime Web v1.21.0 WASM runtime.
# Uses scripts/yolo11n-ort.config (18 standard ai.onnx ops across opsets 11-14, zero contrib ops)
# and compiles ort-wasm-simd-threaded.{mjs,wasm} into vendor/ort/min-v1/.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/repo}"
WORK_DIR="${WORK_DIR:-/work}"
OPS_CONFIG="${REPO_DIR}/scripts/yolo11n-ort.config"
OUT_DIR="${REPO_DIR}/vendor/ort/min-v1"
PARALLEL="${ORT_BUILD_PARALLEL:-12}"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y --no-install-recommends \
  ca-certificates git python3 python3-pip python3-venv cmake ninja-build \
  build-essential curl xz-utils bzip2 nodejs brotli

if [ ! -x "${WORK_DIR}/pyvenv/bin/python" ]; then
  python3 -m venv "${WORK_DIR}/pyvenv"
fi
if ! "${WORK_DIR}/pyvenv/bin/python" -c "import flatbuffers, numpy, packaging" >/dev/null 2>&1; then
  "${WORK_DIR}/pyvenv/bin/pip" install --upgrade pip -q
  "${WORK_DIR}/pyvenv/bin/pip" install -q flatbuffers numpy packaging
fi

if [ ! -d "${WORK_DIR}/onnxruntime/.git" ]; then
  git clone --depth 1 --branch v1.21.0 https://github.com/microsoft/onnxruntime.git "${WORK_DIR}/onnxruntime"
fi
cd "${WORK_DIR}/onnxruntime"
git submodule update --init --depth 1 cmake/external/emsdk cmake/external/onnx

# GitLab regenerated zip headers for eigen-1d8b82b0...; fetch exact commit via git instead.
if [ ! -f "${WORK_DIR}/eigen/CMakeLists.txt" ]; then
  rm -rf "${WORK_DIR}/eigen"
  git init "${WORK_DIR}/eigen"
  git -C "${WORK_DIR}/eigen" fetch --depth 1 https://gitlab.com/libeigen/eigen.git 1d8b82b0740839c0de7f1242a3585e3390ff5f33
  git -C "${WORK_DIR}/eigen" checkout FETCH_HEAD
fi
rm -rf "${WORK_DIR}/build/MinSizeRel/_deps/eigen-subbuild" "${WORK_DIR}/build/MinSizeRel/_deps/eigen-src" "${WORK_DIR}/build/MinSizeRel/_deps/eigen-build"

cp -f "${OPS_CONFIG}" "${WORK_DIR}/yolo11n-ort.config"
sed -i 's/\r$//' "${WORK_DIR}/yolo11n-ort.config"

export PATH="${WORK_DIR}/pyvenv/bin:$PATH"
"${WORK_DIR}/pyvenv/bin/python" tools/ci_build/build.py \
  --build_dir "${WORK_DIR}/build" \
  --config MinSizeRel \
  --build_wasm \
  --emsdk_version 4.0.3 \
  --enable_wasm_simd \
  --enable_wasm_threads \
  --minimal_build \
  --include_ops_by_config "${WORK_DIR}/yolo11n-ort.config" \
  --enable_reduced_operator_type_support \
  --disable_contrib_ops \
  --disable_ml_ops \
  --disable_rtti \
  --disable_wasm_exception_catching \
  --disable_types float8 optional sparsetensor \
  --skip_submodule_sync \
  --skip_tests \
  --cmake_extra_defines "FETCHCONTENT_SOURCE_DIR_EIGEN=${WORK_DIR}/eigen" \
  --parallel "${PARALLEL}" \
  --cmake_generator Ninja \
  --allow_running_as_root

mkdir -p "${OUT_DIR}"
cp -f "${WORK_DIR}/build/MinSizeRel/ort-wasm-simd-threaded.wasm" "${OUT_DIR}/ort-wasm-simd-threaded.wasm"
cp -f "${WORK_DIR}/build/MinSizeRel/ort-wasm-simd-threaded.mjs" "${OUT_DIR}/ort-wasm-simd-threaded.mjs"

for f in "${OUT_DIR}/ort-wasm-simd-threaded.wasm" "${OUT_DIR}/ort-wasm-simd-threaded.mjs"; do
  raw=$(stat -c%s "$f")
  br=$(brotli -q 11 -c "$f" | wc -c)
  printf "  %-32s raw=%9d (%.2f MiB)  br11=%8d (%.2f MiB)\n" "$(basename "$f")" "$raw" "$(awk "BEGIN{print $raw/1048576}")" "$br" "$(awk "BEGIN{print $br/1048576}")"
done
