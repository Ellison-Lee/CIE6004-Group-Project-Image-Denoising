Part B on Apple M4 Pro: MPS latency rerun package
=================================================

Purpose
-------
The team latency protocol (report/sections_a.tex) measures inference latency on the
same Apple M4 Pro system with the PyTorch MPS backend, float32 precision and batch
size 1. Member B produced the predictions and measured latency on a Windows CPU
machine. This package lets a lab mate with an Apple Silicon Mac rerun ONLY the
latency measurement under the protocol, without modifying any existing result.

Quality results do NOT need to be recomputed
--------------------------------------------
The PSNR/SSIM quality numbers were already computed by B from the CPU predictions
and can be used directly; there is no need to rerun inference for quality.
data/predictions_b.csv lists every prediction (204 inputs x 2 methods) with
image_id, sigma, method, pred_path and SHA-256. Predictions do not depend on the
timing device, so the M4 Pro run is only needed for latency. It writes to separate
*_mps.csv files and separate directories and never overwrites the existing files
in data/ or bsd68-run/.

Requirements
------------
- macOS on Apple Silicon (M-series; target machine is an M4 Pro)
- Conda (Miniconda or Anaconda) recommended; if conda is not found the script falls
  back to a python3.10 venv at bsd68-run/.venv-mps-b (inside the git-ignored
  bsd68-run/ directory)
- git, curl, unzip (all shipped with macOS)
- About 2 GB of free disk space and an internet connection for the first run
  (dependencies, optional BSD68 download and optional 100 MB weights)

One-command run
---------------
From the repository root:

  bash mps-rerun-b/run_on_m4pro.sh

or from this directory:

  cd mps-rerun-b
  bash run_on_m4pro.sh

What the script does
--------------------
  1. Checks uname -s == Darwin and uname -m == arm64; warns and exits otherwise.
  2. Creates or reuses the conda environment denoising-b-mps (python=3.10), then
     installs requirements.txt plus torch, torchvision, einops, pyyaml, tqdm
     (on macOS arm64 the default PyPI wheels include the MPS backend) and verifies
     torch.backends.mps.is_available().
  3. Checks pretrained_models/gaussian_gray_denoising_blind.pth; if missing,
     downloads it from the official Restormer v1.0 GitHub release and verifies
     SHA-256 4d3ab68b4e0e205c37c8cd3d8bb049d951baa6461e3b4dde6bb02b7f1f34deeb.
  4. If bsd68-run/manifest.csv is missing, downloads the fixed DnCNN revision
     e93b27812d3ff523a3a79d19e5e50d233d7a8d0a, extracts the 68 BSD68 PNGs, runs
     prepare_baselines.py and checks that the generated baseline_summary.csv is
     identical to data/baseline_summary.csv (diff must be empty).
  5. Runs: python run_restormer_b.py --device mps --out-suffix mps
     (float32, batch size 1, warm-up before timing, torch.mps.synchronize()
     before and after each timed region).
  6. Prints the generated files and the contents of latency_summary_mps.csv.
  The whole run is logged to bsd68-run/mps_rerun_b.log.

Outputs
-------
Written under bsd68-run/ (all names carry the _mps suffix, existing results kept):

  predictions_b_mps.csv                        prediction index for this run
  latency_per_image_mps.csv                    per image / sigma / method latency
  latency_summary_mps.csv                      per sigma / method mean and total latency + device info
  restormer_single_mps/sigma{15,25,50}/*.npy   float32 predictions (single pass)
  restormer_flip_mps/sigma{15,25,50}/*.npy     float32 predictions (flip ensemble)
  mps_rerun_b.log                              full run log

The existing files in data/ (predictions_b.csv, latency_per_image_b.csv,
latency_summary_b.csv) and the CPU prediction directories are not modified.

Please commit back
------------------
Copy the two MPS latency CSVs and the run log into the repository and commit them:

  cp bsd68-run/latency_per_image_mps.csv data/latency_per_image_mps.csv
  cp bsd68-run/latency_summary_mps.csv data/latency_summary_mps.csv
  cp bsd68-run/mps_rerun_b.log mps-rerun-b/rerun_mps.log
  git add data/latency_per_image_mps.csv data/latency_summary_mps.csv mps-rerun-b/rerun_mps.log
  git commit -m "Add Apple M4 Pro MPS latency measurements for task B"
  git push origin main

Do not commit .npy, .pth or .zip files; they are ignored by .gitignore and should be
shared through cloud storage, not through the repository.

Troubleshooting
---------------
- "PyTorch MPS backend is not available": make sure the environment is native arm64
  (python -c "import platform; print(platform.machine())" must print arm64) and that
  torch is the default macOS arm64 wheel installed by pip on Apple Silicon.
- Conda is not on PATH in a non-interactive shell: the script also looks in
  ~/miniconda3, ~/anaconda3, ~/miniforge3, /opt/miniconda3, /opt/anaconda3 and the
  Homebrew Caskroom locations. Running "conda init bash" and opening a new terminal
  also fixes this.
- Interrupted download: just rerun the script; the weights download is retried and
  the SHA-256 check rejects truncated or corrupted files.
