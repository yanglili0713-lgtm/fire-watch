# Fire Watch · 火情检测与预警

基于 YOLO11n 的火焰与烟雾检测系统，支持图像检测、视频分析、实时监控和告警复核。Vue 界面由 FastAPI 提供，后端使用 ONNX Runtime 推理、WebSocket 推送视频任务进度，并将记录存入 SQLite。

## 本地启动

在 Python 环境中安装 `requirements.txt`，或使用 `environment.yml` 创建环境。运行网站需要本地准备以下部署资产。

|用途|默认路径|
|---|---|
|检测 ONNX 与封存部署配置|在 `03_experiments/home640/frozen_home/` 下放置 `model.onnx` 和对应的 `deployment.json`|
|场景分类 ONNX| `03_experiments/cls_pilot/export/model.onnx` |

启动后访问 [监测页面](http://127.0.0.1:8765/) 或 [API 文档](http://127.0.0.1:8765/docs)。SQLite 数据库由服务自动创建在 `04_outputs/service/records.sqlite3`。

```powershell
python 05_serve.py
```

数据集和模型权重需要在本地准备。数据来源、划分、许可和哈希校验说明见 [DATASET.md](docs/DATASET.md)。训练与部署分别使用独立的入口，可通过 [配置](02_configs/inference.yaml) 指定部署模型。

## Home-fire 基线与消融

原版 YOLO11n 基线与 A、B、AB 单种子实验均使用 640×640、100 轮、patience 20、seed 42，在同一 3,162 张训练图、1,093 张验证图上比较。验证集 mAP50–95 分别为 61.26%、61.09%、62.88%、62.21%。这些数值采用各实验封存的最佳权重。实验命令见 [P3 实验文档](docs/P3_EXPERIMENT.md)。

## 本地和服务器同步清单

在原项目根目录按同名路径覆盖，新增文件也放到对应位置。按二进制方式传输，保持文件内容和换行不变。无需压缩项目。

|位置|覆盖|新增或核对|
|---|---|---|
|根目录|`01_prepare.py`、`02_train.py`、`03_evaluate.py`、`04_export.py`、`07_baseline.py`、`09_split_v11.py`、`10_validate.py`、`11_analyze.py`、`12_freeze.py`、`README.md`|`requirements-gpu.txt`|
|`firewatch/`|`app.py`、`audit.py`、`breakdown.py`、`common.py`、`diagnostics.py`、`inference.py`、`integrity.py`、`protocol.py`|`home.py`|
|`02_configs/`|`inference.yaml`|`home.yaml`、`frozen_home.json`|
|`01_dataset/`|保留原始压缩包|`train.zip`、`val.zip`、`test.zip`|
|`models/`|同一文件无需重传|`yolo11n.pt`|
|`tests/`|`check_resume.py`、`test_system.py`、`test_v11.py`| |
|`docs/`|`DATASET.md`、`BASELINE.md`、`ERROR_ANALYSIS.md`、`EXPERIMENTS.md`、`TEST_REPORT.md`| |

保留未修改的源文件。无需上传 Windows 的 .venv、缓存、04_outputs 和历史实验目录。01_dataset/home 由同一套代码重建，校验通过后才会使用。若两端结果也需同步，训练后将整个 03_experiments/home640 按原路径传回本地，保留服务器上的原件。请使用持久磁盘或及时备份临时目录中的实验。

本地 01_dataset 下只保留三个 ZIP 和 home。服务器端如有旧数据，核对来源后只清理该目录里的 D-Fire、dev、full、v11、diagnostics 及旧的 audit.log、dev.log、dev_verify.log、full.log、full_verify.log、reaudit_v11.log、v11_split.log、verified.jsonl、verified_v11.jsonl。保留历史实验及权重。

## GPU 服务器

从已有项目根目录执行。使用已装匹配 CUDA 的 PyTorch 和 torchvision 的 Python 3.10 或 3.11 环境。

```bash
conda activate paper_gpu
nvidia-smi
python -m pip install -r requirements-gpu.txt
python -m pip check
python 07_baseline.py --check --device 0
python 07_baseline.py --name home640 --device 0
```

预检应显示可用 CUDA、GPU 型号、空闲显存、4,255 张训练加验证图和 640 配置。若预检失败先修复环境。最后一行才会启动正式训练。可以在 tmux 会话内启动以避免 SSH 断线中断。

## Windows 本机

```powershell
Set-Location D:\study_work\fire-watch
.\.venv\Scripts\python.exe 07_baseline.py --device cpu --check
.\.venv\Scripts\python.exe 07_baseline.py --device cpu --name home640
```

CPU 很慢，两端选一处正式训练。完整流程会生成验证报告、失败样本、ONNX 与封存目录，不会自动进行测试集评估。部署前需要取回 frozen_home 中的 model.onnx 和 deployment.json。旧分类器仍独立工作。

[数据复核](docs/DATASET.md) · [指标](docs/BASELINE.md) · [错误分析](docs/ERROR_ANALYSIS.md) · [恢复和部署](docs/EXPERIMENTS.md) · [测试范围](docs/TEST_REPORT.md)

仅用于研究和工程验证。数据来源、许可及泛化限制见数据复核。
