CIE6004: BSD68 图像去噪
======================

这是小组项目 A 部分：固定测试输入、带噪原图和高斯滤波基线、英文 LaTeX 章节。
Restormer 单次推理与水平翻转集成属于后续模块，仓库当前没有实现或正式结果。

仓库内容
--------
prepare_baselines.py       生成带噪输入并评估两组基线
data/protocol.json        噪声、滤波、指标和依赖版本
data/manifest.csv         68 张参考图及 204 个输入的路径、尺寸和校验值
data/baseline_*.csv       逐图及汇总结果，PSNR 使用 dB
report/                   可合入总报告的 LaTeX 章节、表格、参考文献和 PDF 预览

复现
----
以下命令从仓库根目录运行。使用 Python 3.10；已有 ai 环境时可替换第一行。

  conda create -n denoising-a python=3.10
  conda activate denoising-a
  python -m pip install -r requirements.txt

从 DnCNN 上游获取固定版本的 BSD68 干净图，再生成完整输入和结果。

  rev=e93b27812d3ff523a3a79d19e5e50d233d7a8d0a
  scratch="$(mktemp -d)"
  curl -fL "https://codeload.github.com/cszn/DnCNN/zip/$rev" -o "$scratch/source.zip"
  unzip -q "$scratch/source.zip" '*/testsets/BSD68/*.png' -d "$scratch"
  python prepare_baselines.py --source "$scratch/DnCNN-$rev/testsets/BSD68" --out bsd68-run
  diff data/baseline_summary.csv bsd68-run/baseline_summary.csv

给组员
------
模型用 manifest.csv 的 input_path 对应的 float32 H×W .npy。
评测用 clean_path 对应的 PNG（像素除以 255）。按 image_id 和 sigma 对齐，
遵循 protocol.json 的裁剪与指标设置。不要使用预览图作为模型输入。
报告预览可在 report/ 下运行 latexmk -pdf preview_a.tex 复编译。

数据来源：https://github.com/cszn/DnCNN/tree/e93b27812d3ff523a3a79d19e5e50d233d7a8d0a/testsets/BSD68
CVPR 模板：https://github.com/cvpr-org/author-kit


Part B：Restormer 单次与水平翻转集成推理
========================================

本部分使用官方灰度盲去噪 Restormer 权重，在 A 固定的带噪输入上比较两种推理方式：
restormer_single（单次前向）与 restormer_flip（原图与水平翻转图各推理一次后平均），
并记录推理延迟。本部分只新增文件，不修改 A 的输入、基线和报告内容。

B 部分做了什么
--------------
- 输入：读取 bsd68-run/manifest.csv 的 input_path 对应的 float32 二维 .npy（未裁剪、
  未转 uint8），不重新加噪；运行前核对每个输入的 input_sha256。
- 模型：models/restormer_arch.py 为独立的 Restormer 网络定义（取自 swz30/Restormer，
  不依赖完整 basicsr）。灰度盲去噪配置：inp_channels=1、out_channels=1、dim=48、
  num_blocks=[4,6,6,8]、num_refinement_blocks=4、heads=[1,2,4,8]、
  ffn_expansion_factor=2.66、bias=False、LayerNorm_type=BiasFree。
- 权重：官方 gaussian_gray_denoising_blind.pth，SHA-256 为
  4d3ab68b4e0e205c37c8cd3d8bb049d951baa6461e3b4dde6bb02b7f1f34deeb
  （权重不提交到仓库，需放在 pretrained_models/ 下）。
- restormer_single：对输入做 reflect padding 使高、宽为 8 的倍数，前向推理后裁剪回
  原始尺寸 (H, W)，再 clip 到 [0,1]。
- restormer_flip：对原图和水平翻转后的图分别做单次推理（各自 pad、前向、去 pad），
  把翻转图的结果水平翻回后与原图结果求平均，再 clip 到 [0,1]。
- 输出：每个预测保存为 float32 (H, W) 的 .npy（不量化、不取整），204 个输入 × 2 种
  方法共 408 个文件。

仓库内容（B 部分）
------------------
models/restormer_arch.py       独立 Restormer 网络定义（含 build_restormer_gray_blind）
models/__init__.py             导出 Restormer、build_restormer_gray_blind
run_restormer_b.py             读取 manifest、执行两种推理、计时并写出 CSV
data/predictions_b.csv         408 条预测记录（image_id、sigma、method、pred_path、pred_sha256 等）
data/latency_per_image_b.csv   逐图延迟（B 在 Windows CPU 上实测）
data/latency_summary_b.csv     按 sigma 与方法汇总的延迟（B 在 Windows CPU 上实测）
mps-rerun-b/                   给 Apple M4 Pro 同学的一键延迟重测包（用法见 mps-rerun-b/README.md）

复现
----
Windows/CPU（B 的实测环境：Intel Core Ultra 9 185H，Python 3.10，PyTorch 2.14.1+cpu，
float32，batch size=1，warm-up 2 次，计时前后同步设备）：

  conda create -n denoising-b python=3.10
  conda activate denoising-b
  python -m pip install -r requirements.txt
  python -m pip install torch torchvision einops pyyaml tqdm
  python run_restormer_b.py --device auto

macOS/MPS（Apple M4 Pro，团队延迟协议要求的设备；需 conda 或 python3.10，脚本会自动
创建 denoising-b-mps 环境、检查或下载权重、按需生成 BSD68 输入并运行）：

  bash mps-rerun-b/run_on_m4pro.sh

run_restormer_b.py 常用参数：--device auto|mps|cuda|cpu、--limit N（只跑 manifest 前 N 行，
用于小规模测试）、--warmup N、--out-dir、--out-suffix <tag>（输出目录与 CSV 名追加
_<tag>，如 --out-suffix mps 生成 predictions_b_mps.csv、latency_per_image_mps.csv、
latency_summary_mps.csv 及 restormer_single_mps/、restormer_flip_mps/，不覆盖已有结果）。

延迟说明
--------
仓库内 data/latency_per_image_b.csv 与 data/latency_summary_b.csv 是 B 在 Windows CPU 上
的实测结果，仅作 CPU 参考。团队协议的 Apple M4 Pro（PyTorch MPS，float32，batch=1）
延迟由 mps-rerun-b/ 重测；负责同学把 bsd68-run/latency_per_image_mps.csv、
bsd68-run/latency_summary_mps.csv 复制到 data/ 并连同运行日志提交回仓库即可。预测的
PSNR/SSIM 已由 B 在 CPU 预测上算出，无需在 M4 Pro 上重跑质量评测。

给组员 C
--------
预测结果按 data/predictions_b.csv 的 image_id 与 sigma 对齐，pred_path 相对于
bsd68-run/。408 个预测 .npy（约 242 MB）不在仓库中，本地的 bsd68-run/restormer_single/
与 bsd68-run/restormer_flip/ 由 B 通过网盘交付；可用 predictions_b.csv 中的 pred_sha256
核对文件。评测遵循 data/protocol.json：预测已 clip 到 [0,1]，不取整、不裁边，逐图计算
PSNR 与 SSIM（SSIM 用 7×7 均匀窗、样本协方差、data_range=1），再按 sigma 对 68 张图取
算术平均；配对增益为逐图差值的平均。
