# Fire Watch · 火情检测与预警

Fire Watch 在图片、视频和实时视频流中识别火焰与烟雾。网页显示检测框、置信度和任务进度，并支持查询历史检测及复核告警。

![Fire Watch 视频分析页面，左侧为原视频，右侧为带检测框的实时画面，下方显示检测进度和火情告警](docs/assets/video-analysis.png)

*视频分析界面。选取本地视频后，可在同一页查看原视频、火焰和烟雾检测框，以及触发的火情告警。*

[功能与技术](#功能与技术) · [本地运行](#本地运行) · [实验结果](#实验结果) · [训练与文档](#训练与文档)

## 功能与技术

| 功能 | 操作与反馈 |
| --- | --- |
| 图像检测 | 上传单张或多张图片，查看火焰和烟雾检测框、类别和置信度，可按日期和类别查询结果。 |
| 视频分析 | 上传本地视频，查看检测画面、进度和告警状态。任务结束后可下载结果视频。 |
| 实时监控 | 接入 USB 摄像头或 RTSP 流，实时查看检测画面，支持单帧告警和多帧确认。 |
| 告警复核 | 按时间、类别和复核状态查找事件，打开告警截图，确认火情或标记误报。 |

前端为 Vue 网页，FastAPI 提供同源页面和 REST API，WebSocket 推送视频任务进度。模型通过 ONNX Runtime 推理，检测记录、视频任务与告警保存在 SQLite。

## 本地运行

### 1. 安装依赖

在仓库根目录执行。已有项目虚拟环境时，先激活它。

```powershell
python -m pip install -r requirements.txt
```

也可使用 [Conda 环境定义](environment.yml)。

### 2. 准备部署文件

本仓库提交代码和文档。数据集、模型权重、历史实验和运行时数据库保存在本地。

| 用途 | 默认位置 |
| --- | --- |
| 火焰与烟雾检测 | 将同一次封存生成的 `model.onnx` 与 `deployment.json` 放入 `03_experiments/home640/frozen_home/` |
| 场景分类 | 将分类模型放入 `03_experiments/cls_pilot/export/model.onnx` |

部署模型位置可在 [inference.yaml](02_configs/inference.yaml) 中配置。权重准备、训练和导出流程见 [实验说明](docs/EXPERIMENTS.md)。

### 3. 启动服务

```powershell
python 05_serve.py
```

访问 [监测页面](http://127.0.0.1:8765/) 或 [API 文档](http://127.0.0.1:8765/docs)。SQLite 数据库会自动创建在 `04_outputs/service/records.sqlite3`。在 Windows 上也可运行 [start.cmd](start.cmd)。用 HBuilderX 编辑页面时，打开 [05_frontend](05_frontend/) 目录，保存后通过 FastAPI 地址刷新页面。

## 实验结果

四组模型均使用 Home-fire 冻结划分中的 **3,162 张训练图、1,093 张验证图**。输入为 640 × 640，训练 100 轮，seed 42。表中指标来自封存权重在验证集上的评估。

| 模型 | mAP50 | mAP50–95 | 1% 类别误报预算下小火焰召回 | 1% 类别误报预算下小烟雾召回 |
| --- | ---: | ---: | ---: | ---: |
| YOLO11n | 91.86% | 61.26% | 83.46% | 69.05% |
| YOLO11n + A（细节） | 92.40% | 61.09% | 79.27% | 75.00% |
| YOLO11n + B（上下文） | **92.77%** | **62.88%** | 83.73% | 77.38% |
| YOLO11n + AB | 92.68% | 62.21% | **87.40%** | **80.95%** |

四组在 1% 类别误报预算下均误报了 3 张无火图和 5 张无烟图。AB 比 B 多检出 14 个小火焰和 3 个小烟雾。以上结果来自单种子验证实验，独立测试集留给最终选型后评估。

## 训练与文档

从 [Home-fire 发布页](https://github.com/PengBo0/Home-fire-dataset/releases/tag/v1.0.0) 获取 `train.zip`、`val.zip`、`test.zip`，放到本地 `01_dataset/`。将匹配冻结哈希的官方 `yolo11n.pt` 放到 `models/`，然后按 [数据复核说明](docs/DATASET.md) 准备数据。

GPU 环境需安装匹配 CUDA 的 PyTorch 和 torchvision。安装 [GPU 训练依赖](requirements-gpu.txt) 后，可执行以下命令检查环境并训练原版基线。

```bash
python 07_baseline.py --check --device 0
python 07_baseline.py --name home640 --device 0
```

- [系统架构](docs/ARCHITECTURE.md)
- [数据划分与许可](docs/DATASET.md)
- [训练、导出与断点恢复](docs/EXPERIMENTS.md)
- [A、B、AB 消融方法](docs/P3_EXPERIMENT.md)
- [失败样本分析](docs/ERROR_ANALYSIS.md)
- [工程测试范围](docs/TEST_REPORT.md)

本项目用于研究与工程验证。
