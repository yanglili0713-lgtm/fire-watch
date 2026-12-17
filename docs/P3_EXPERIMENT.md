# Home-fire 双分支 P3 实验

## 研究问题与先验

本轮只检验一个组合假设。保留原版 YOLO11n 的检测头、损失和下采样主路，在 P3 融合时补充浅层细节和方向上下文，能否在相同背景误报预算下多检出小火焰，同时维持烟雾召回和总体定位精度？基线尚在训练，现阶段无法把任何漏检归因于网络结构。

只统计冻结训练清单。每个框按 640 等比缩放后的面积开平方，得到等面积边长。各列为累积计数。

|类别|总框数|原图面积占比 <1%|边长 <32 px|<16 px|<8 px|
|---|---:|---:|---:|---:|---:|
|火焰|2458|1088|723|213|47|
|烟雾|1553|200|45|1|0|

不足 16 像素的火焰在步长 8 的 P3 上等面积边长不到 2 个网格。优先检验这一群体。烟雾采用原图面积分层和全类别召回，不能由几张极小烟雾样本推出早期预警性能。

## 论文证据与设计取舍

|工作|可借鉴之处|本项目的实现和局限|
|---|---|---|
|[Peng & Kim, YOLO-HF, IEEE Access 2025](https://icms.pknu.ac.kr/network/7909?action=view&no=9972268)|Home-fire 作者报告在 YOLOv5s 上采用 PBCA、RepNCSPELAN4 和 SPD。|同一数据源已有空间重排先例。本文档只提出 P3 分支的候选组合，不能声称首次使用 SPD，也不能把原论文数字与过滤后的划分直接排名。|
|[Lin 等, FPN, CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.html)|跨尺度侧向连接提供细节和语义融合的依据。|仅添加从 P2 到 P3 的细节支路，不增加 P2 检测头，保持输出与现有部署兼容。|
|[Chen 等, FreqFusion, 2024](https://arxiv.org/abs/2408.12879)|区分边界信息损失与区域内高频干扰，借助自适应滤波处理。|A 只取固定局部均值残差，卷积学习哪些细节值得保留。没有实现论文的动态滤波与偏移预测。纹理和反光也可能被放大。|
|[Sunkara & Luo, SPD-Conv, 2022](https://arxiv.org/abs/2208.03641)|空间转通道后卷积，使相邻采样位置进入后续计算。|A 只在旁路重排，按原通道内四个位置压缩。重排可逆，后续压缩会损失信息。|
|[Hou 等, Strip Pooling, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Hou_Strip_Pooling_Rethinking_Spatial_Pooling_for_Scene_Parsing_CVPR_2020_paper.html)|长窄感受野用于方向性上下文。|B 使用可学习的横向和纵向深度卷积，不使用论文中的长条池化。烟雾形状未必沿坐标轴，需实测定位和误报。|

以上为针对当前实验的定向调研。各参考工作中的收益不能直接移植为本模型预期收益，论文新颖性仍需要更广泛的近邻工作核查。

## 网络结构

入口为 13_variant.py。模型实现位于 firewatch/p3.py。先按原版构建两类网络和迁移权重，再包裹第 16 层。P2 来自第 2 层，P3 为原第 16 层输出。两路都用 64 通道。固定 640 方形输入下，特征图分别是 160×160 和 80×80。

* A 计算 P2 减去 3×3 局部均值。PixelUnshuffle(2) 把四个位置重排为 256 通道，用 64 组 1×1 卷积压缩，经过 BN、SiLU 和 1×1 投影。增加 4,480 个参数。
* B 并行计算 P3 的 1×9 和 9×1 深度卷积，求和后经 BN、SiLU 和 1×1 投影。增加 5,376 个参数。
* AB 输出为原 P3 加 A(P2) 和 B(P3)。两个投影末层均零初始化。各支路使用局部随机数状态，使 AB 和单分支共享相同起点。增强后的 P3 也会影响后续 P4、P5。Head 仍输出 8,400 个候选位置。

与基线共享 3,162/1,093 划分、640 输入、官方通用初始化、AdamW、batch 4、workers 2、FP32、seed 42、100 轮上限和 patience 20。只使用独立实验名。无需修改 site-packages。保留 firewatch/p3.py 以加载含自定义类的 PT，导出的标准 ONNX 可独立运行。

## 服务器执行

从本地同步 02_train.py、13_variant.py 和 firewatch/p3.py。02_train.py 提供可选 trainer 接口，未指定时仍用原版。已经在跑的进程无需重启。另可同步本文档、tests/test_p3.py、tests/check_resume.py。无需重新上传数据或重装依赖。

在新的 SSH 窗口开启 tmux new -s fire_ab。进入新会话后，执行下方命令。选一张自己获准使用且当前有空闲算力的非基线卡。四卡繁忙时建议排队，tmux 只保留会话，不分配 GPU。服务器如果有作业调度系统，应先通过它分配资源并沿用其设备映射。

```bash
conda activate paper_gpu
cd /path/to/fire-watch
nvidia-smi
read -rp '可用物理 GPU 编号 (1/2/3): ' GPU
if [[ "$GPU" =~ ^[123]$ ]]; then
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES="$GPU"
  python 13_variant.py AB --device 0
fi
```

这里的 0 为单卡可见后的逻辑编号。程序自动预检，单独预检可加 --check。确认 nvidia-smi 中进程的物理卡号。按 Ctrl+B 再按 D 离开。tmux attach -t fire_ab 用于返回。日志在 03_experiments/home640_AB/train.log。若遇到问题保留原目录，先检查具体报错。正常流程会执行验证、错误样本、导出和封存，不调用最终测试。

```bash
# 随时读取对比，训练中只展示同轮中间指标
python 13_variant.py AB --compare
# 仅在训练结束且后处理未完成时使用，先保留并移开写到一半的阶段目录
python 13_variant.py AB --post --device 0
# 仅在暂停或中断且检查点保留优化器时使用
python 13_variant.py AB --name home640_AB_r1 --resume 03_experiments/home640_AB/run/weights/last.pt --device 0
```

## 如何解读和决定下一步

1. 对比完成后的两份 validation/analysis/report.json。以 mAP50–95 为总体主指标，重点检查 5% 背景误报预算下的小火焰召回。同时看烟雾 AP50、小烟雾召回、无火图火焰误报率、无烟图烟雾误报率及实际误报张数。每个模型独立按同一验证规则定阈值。输出 delta 是候选减基线，比例差 0.01 为 1 个百分点。仅有 33 张空标注图，预算 1%、2%、5%、10% 分别最多允许 0、0、1、3 张误报。不能据此推断现场误报水平。
2. 在 breakdown.json 核对投影尺寸、低分及定位偏差。逐图核对 errors.csv 和叠框图，检查是否以更多反光、灯具或背景边缘误检交换召回。复审前不自动断定具体背景类别。
3. 查看 export/benchmark.json。当前脚本在 CPU 上对照 PyTorch 和 ONNX。共享负载会影响耗时，部署延迟应在相同空闲设备上复测。模型未通过封存检查时先定位原因。
4. 如果 AB 有收益，或火烟存在明显取舍，分别运行 python 13_variant.py A --device 0 和 python 13_variant.py B --device 0，形成原版、A、B、AB 的 2×2 消融。每组沿用同一资源分配规则。对越高越好的指标，交互项为 AB - A - B + 原版。单种子结果可用于初筛，关键结论需多种子配对验证。若 AB 恶化，先核查收敛和误差来源，再决定是否继续投入。
5. 四组完成仍需锁定模型、阈值及比较协议后再进行独立评估。测试集不能参与模型选择。不得将图像级召回解释为事件级召回。

## 已有证据

本机 CPU 已验证 A、B、AB 初始化输出与原版完全相同，两个更新步骤中的分支梯度可用。AB 用 16 张真实训练图与 8 张验证图完成两轮暂停续训、验证、错误样本生成和 ONNX 导出。两类模型由 2,590,230 增至 2,600,086 参数，工具估计 GFLOPs 由 6.4417 增至 6.5744。该估计不完整反映池化、重排、内存访问开销。8 图原始输出最大绝对差约 0.001236，所选阈值无正检框，正检一致性留给正式实验。没有据短训报告精度提升。

[流程日志](../04_outputs/p3_cpu_check.log) · [自动测试](../04_outputs/p3_tests.log)
