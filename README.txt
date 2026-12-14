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
