#!/usr/bin/env bash
# One-command latency rerun for part B on Apple Silicon (PyTorch MPS backend).
# See mps-rerun-b/README.md for details.
#
# Usage (from anywhere inside the repository):
#   bash mps-rerun-b/run_on_m4pro.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

ENV_NAME="denoising-b-mps"
WEIGHTS_URL="https://github.com/swz30/Restormer/releases/download/v1.0/gaussian_gray_denoising_blind.pth"
WEIGHTS_PATH="pretrained_models/gaussian_gray_denoising_blind.pth"
WEIGHTS_SHA256="4d3ab68b4e0e205c37c8cd3d8bb049d951baa6461e3b4dde6bb02b7f1f34deeb"
DNCNN_REV="e93b27812d3ff523a3a79d19e5e50d233d7a8d0a"
RUN_LOG="bsd68-run/mps_rerun_b.log"
SUFFIX="mps"

step() {
    printf '\n==> [%s/6] %s\n' "$1" "$2"
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

find_conda() {
    if command -v conda >/dev/null 2>&1; then
        command -v conda
        return 0
    fi
    for candidate in \
        "${HOME}/miniconda3/bin/conda" \
        "${HOME}/anaconda3/bin/conda" \
        "${HOME}/miniforge3/bin/conda" \
        "${HOME}/mambaforge/bin/conda" \
        "/opt/miniconda3/bin/conda" \
        "/opt/anaconda3/bin/conda" \
        "/opt/homebrew/Caskroom/miniconda/base/bin/conda" \
        "/opt/homebrew/Caskroom/miniforge/base/bin/conda" \
        "/usr/local/Caskroom/miniconda/base/bin/conda"; do
        if [ -x "${candidate}" ]; then
            echo "${candidate}"
            return 0
        fi
    done
    return 1
}

# ---------------------------------------------------------------- 1/6
step 1 "checking platform (macOS + Apple Silicon required)"
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
echo "uname -s = ${OS_NAME}, uname -m = ${ARCH_NAME}"
if [ "${OS_NAME}" != "Darwin" ] || [ "${ARCH_NAME}" != "arm64" ]; then
    echo "WARNING: this package is only for macOS on Apple Silicon (Darwin/arm64)." >&2
    echo "         Detected ${OS_NAME}/${ARCH_NAME}; stopping without changing anything." >&2
    exit 1
fi
echo "platform OK: macOS on Apple Silicon"

mkdir -p bsd68-run
exec > >(tee "${RUN_LOG}") 2>&1
echo "repository: ${REPO_ROOT}"
echo "run log   : ${REPO_ROOT}/${RUN_LOG}"
echo "platform  : ${OS_NAME}/${ARCH_NAME} (macOS on Apple Silicon)"
echo "started   : $(date -u '+%Y-%m-%d %H:%M:%S UTC')"

# ---------------------------------------------------------------- 2/6
step 2 "preparing Python 3.10 environment '${ENV_NAME}' and installing dependencies"
if CONDA_BIN="$(find_conda)"; then
    CONDA_BASE="$("${CONDA_BIN}" info --base)"
    # shellcheck disable=SC1091
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        echo "reusing existing conda environment: ${ENV_NAME}"
    else
        echo "creating conda environment: ${ENV_NAME} (python=3.10)"
        conda create -y -n "${ENV_NAME}" python=3.10
    fi
    conda activate "${ENV_NAME}"
else
    echo "conda not found; falling back to a python3.10 venv at bsd68-run/.venv-mps-b"
    PYTHON310="$(command -v python3.10 || true)"
    if [ -z "${PYTHON310}" ]; then
        echo "ERROR: neither conda nor python3.10 was found." >&2
        echo "       Install Miniconda (recommended) or Python 3.10 and rerun the script." >&2
        exit 1
    fi
    VENV_DIR="bsd68-run/.venv-mps-b"
    if [ ! -x "${VENV_DIR}/bin/python" ]; then
        "${PYTHON310}" -m venv "${VENV_DIR}"
    fi
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
fi
echo "python: $(command -v python) ($(python --version 2>&1))"

python -m pip install -r requirements.txt
python -m pip install torch torchvision einops pyyaml tqdm
python - <<'PY'
import sys
import torch
print("python", sys.version.split()[0], "| torch", torch.__version__)
if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
    sys.exit("ERROR: PyTorch MPS backend is not available on this machine")
print("torch.backends.mps.is_available() = True")
PY

# ---------------------------------------------------------------- 3/6
step 3 "checking pretrained weights (${WEIGHTS_PATH})"
mkdir -p pretrained_models
if [ ! -f "${WEIGHTS_PATH}" ]; then
    echo "weights not found; downloading from ${WEIGHTS_URL}"
    curl -fL --retry 3 -o "${WEIGHTS_PATH}.part" "${WEIGHTS_URL}"
    mv "${WEIGHTS_PATH}.part" "${WEIGHTS_PATH}"
else
    echo "weights already present: ${WEIGHTS_PATH}"
fi
ACTUAL_SHA256="$(sha256_of "${WEIGHTS_PATH}")"
echo "weights SHA-256: ${ACTUAL_SHA256}"
if [ "${ACTUAL_SHA256}" != "${WEIGHTS_SHA256}" ]; then
    echo "ERROR: weights SHA-256 mismatch; expected ${WEIGHTS_SHA256}." >&2
    echo "       Delete ${WEIGHTS_PATH} and rerun the script." >&2
    exit 1
fi
echo "weights SHA-256 matches the expected value"

# ---------------------------------------------------------------- 4/6
step 4 "checking shared BSD68 inputs (bsd68-run/manifest.csv)"
if [ -f "bsd68-run/manifest.csv" ]; then
    echo "found bsd68-run/manifest.csv; skipping baseline generation"
else
    echo "bsd68-run/manifest.csv missing; generating the fixed inputs from DnCNN revision ${DNCNN_REV}"
    SCRATCH="$(mktemp -d)"
    trap 'rm -rf "${SCRATCH}"' EXIT
    curl -fL --retry 3 -o "${SCRATCH}/source.zip" "https://codeload.github.com/cszn/DnCNN/zip/${DNCNN_REV}"
    unzip -q "${SCRATCH}/source.zip" '*/testsets/BSD68/*.png' -d "${SCRATCH}"
    python prepare_baselines.py --source "${SCRATCH}/DnCNN-${DNCNN_REV}/testsets/BSD68" --out "${SCRATCH}/bsd68-run"
    diff -u data/baseline_summary.csv "${SCRATCH}/bsd68-run/baseline_summary.csv"
    echo "baseline_summary.csv matches data/baseline_summary.csv (diff is empty)"
    cp -a "${SCRATCH}/bsd68-run/." bsd68-run/
    rm -rf "${SCRATCH}"
    trap - EXIT
    echo "generated bsd68-run inputs: $(find bsd68-run/noisy/sigma15 -name '*.npy' | wc -l | tr -d ' ') inputs at sigma=15"
fi

# ---------------------------------------------------------------- 5/6
step 5 "running Restormer inference + latency measurement on MPS (float32, batch size 1)"
python run_restormer_b.py --device mps --out-suffix "${SUFFIX}"

# ---------------------------------------------------------------- 6/6
step 6 "outputs"
echo "--- result CSV files ---"
ls -la "bsd68-run/predictions_b_${SUFFIX}.csv" "bsd68-run/latency_per_image_${SUFFIX}.csv" "bsd68-run/latency_summary_${SUFFIX}.csv"
echo "--- prediction directories ---"
echo "restormer_single_${SUFFIX}: $(find "bsd68-run/restormer_single_${SUFFIX}" -name '*.npy' | wc -l | tr -d ' ') npy files"
echo "restormer_flip_${SUFFIX}:   $(find "bsd68-run/restormer_flip_${SUFFIX}" -name '*.npy' | wc -l | tr -d ' ') npy files"
echo "--- latency_summary_${SUFFIX}.csv ---"
cat "bsd68-run/latency_summary_${SUFFIX}.csv"
echo
echo "Next steps (copy the MPS latency results into the repository and commit them):"
echo "  cp bsd68-run/latency_per_image_${SUFFIX}.csv data/latency_per_image_${SUFFIX}.csv"
echo "  cp bsd68-run/latency_summary_${SUFFIX}.csv data/latency_summary_${SUFFIX}.csv"
echo "  cp bsd68-run/mps_rerun_b.log mps-rerun-b/rerun_mps.log"
echo "  git add data/latency_per_image_${SUFFIX}.csv data/latency_summary_${SUFFIX}.csv mps-rerun-b/rerun_mps.log"
echo "  git commit -m \"Add Apple M4 Pro MPS latency measurements for task B\""
echo "  git push origin main"
echo "Existing CPU results in data/ and bsd68-run/ were not modified."
