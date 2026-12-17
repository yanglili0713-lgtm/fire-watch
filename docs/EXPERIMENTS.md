# Home-fire 训练与部署

[同步清单和首跑命令](../README.md)。进入项目根目录后执行命令。旧 D-Fire 命令已停用。

1. `python 07_baseline.py --device 0 --check` 校验 ZIP、配置、初始化文件和清单。首次解码并复核数据，此后检查现有图像及标签。显式 GPU 模式不自动回退，CPU 可用 `--device cpu`，省略设备则自动选择。只使用单卡。GPU 依赖文件面向已有匹配的 torch、torchvision，不包含 Web 服务，服务环境另见 requirements.txt。
2. `python 07_baseline.py --device 0 --name home640` 正式训练并自动完成验证、分析、导出和封存。GPU 默认 4 个 worker，AutoBatch 依据模型探测和当时空闲显存估算，目标约为空闲量的 60%，实际分配可能不同。CPU 默认 batch 4、workers 0。内存不足可另取新名称并指定 `--batch 2 --workers 0`。后续公平比较固定首次成功的 batch 和训练环境。
3. 查看 `03_experiments/home640/train.log`，实际 batch 在 batch.csv，硬件在 environment.json。run/results.csv 包含损失、学习率和验证指标，run/epoch_seconds.csv 为每轮耗时。run/weights 下有 best.pt、last.pt。保留整个实验目录。命令同名不会覆盖。
4. Linux 在训练过程中执行 `touch 03_experiments/home640/PAUSE`，保存当前轮后以 75 退出。使用 `python 07_baseline.py --device 0 --name home640_r1 --resume 03_experiments/home640/run/weights/last.pt` 在新目录接续。必须有原协议文件和可恢复优化器，仅使用自己可信的检查点。正常结束后 last.pt 已去掉优化器。
5. 若训练已结束、后处理未完成，使用 `python 07_baseline.py --device 0 --name home640 --post`。已写完的阶段会跳过。发生中途写入失败时先将不完整的对应阶段目录保留为其他名称，再继续。检查 validation/analysis/report.md 和 export/benchmark.json。导出默认使用 CPU 做两种后端的对照，样本来自验证集。不会将 CPU 计时写成 GPU 延迟。
6. `python 12_freeze.py trend 03_experiments/home640` 查看训练轮数、最佳轮和末段趋势。封存检查会校验初始化、配置、训练结束、权重一致性、验证阈值及 ONNX 对照。确认整个研究的模型和阈值均已锁定后才单独执行 `python 12_freeze.py test 03_experiments/home640 --device 0`。不得据此修改模型或工作点。final_test 目录禁止覆盖。

## 部署

本地默认从 03_experiments/home640/frozen_home 读取 model.onnx 和 deployment.json。其他实验名请将 FIREWATCH_DETECT 指到对应 frozen_home/model.onnx，保持部署文件相邻。模型校验失败或缺失时不启用该检测器。运行 `python 05_serve.py` 后访问 http://127.0.0.1:8765 。也可用 `python 08_predict.py 图片路径`。在取回模型前，如需测试旧页面，可临时设 FIREWATCH_DETECT 为 03_experiments/dev_pilot/export/model.onnx，仅作旧软件回归。视频另有 alarm.yaml 的时序规则，其置信度门限独立于单帧指标，未用新视频标定。
