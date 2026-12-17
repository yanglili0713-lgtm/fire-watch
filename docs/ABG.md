# YOLO11n-AB-G 单变量实验

本次只在 AB 的 A 分支增加一个共享通道的空间系数。保留现有 A、B、BN、局部种子及零初始化。x 是第 16 层原始 P3，d 为 Detail(P2)，b 为 Context(x)。对 [x,d] 使用 128→1 的 1×1 卷积，G = 2 sigmoid(logits)，输出为 x + G*d + b。门控权重和偏置初始为零，G 初始为 1。这里验证的假设是语义引导是否改善选择性，不能从参数量或门控偏离 1 推断效果。

## 同步与开训

仅新增 14_abg.py、firewatch/abg.py、firewatch/abg_analysis.py、02_configs/abg.yaml 和 tests/check_abg.py。保留已经上线的 02_train.py、13_variant.py 和 firewatch/p3.py 原样。AB-G 新训练从锁定的通用 COCO 权重开始。仅同结构的 AB-G last.pt 可用于续训。

在新终端进入项目目录和 paper_gpu 环境。运行 `python 14_abg.py --inventory` 查看 nvidia-smi。没有明确获准使用且空闲的卡时停止。不要混用原训练 tmux 会话。仅在需要独立复核时运行 `python 14_abg.py --check`，该检查会在 CPU 进行真实数据短训，并将测试产物写在 04_outputs/abg_check 的唯一子目录。

确认已分配的空闲卡后在独立 tmux 会话中执行 `python 14_abg.py --gpu N`，将 N 换成 nvidia-smi 的物理编号。保留已有作业调度器限制。启动器按 UUID 隔离为逻辑 0，检查 GPU 进程、空闲显存和利用率。保护条件为无人运行计算任务、占用不超过 256 MiB、空闲至少 6000 MiB、利用率不超过 5%。在 CPU 检查前后各取三次样本，训练子进程再检查。任何不明确的状态都会停止启动。检查无法替代集群作业调度器的独占分配，也无法防止之后其他任务抢占同一张卡。

程序会检查两组正式实验的协议、冻结清单、实际 batch、解析后的参数、共同轮次的学习率与软件版本。需要先有两组实验的完整首轮日志。发现参数不符时停止，先核对实际配置。启动前自动运行 CPU 集成检查，随后在 03_experiments/home640_ABG/ 独立训练。训练日志 train.log，环境 environment.json，代码快照 source/，权重 run/weights/。训练完成自动进行验证、失败分析、门控诊断、导出和封存。正式测试集不参与此流程。

* 续训时指定新的名字。例如已重新取得空闲卡 N 时使用 `python 14_abg.py --gpu N --name home640_ABG_r1 --resume 03_experiments/home640_ABG/run/weights/last.pt`。只能恢复有优化器状态的检查点。
* 仅后处理失败时保留不完整目录到其他名称，再执行 `python 14_abg.py --post`，使用 CPU。已有的完整阶段会跳过。非默认实验补充 --name。
* 三组都完成且封存后运行 `python 14_abg.py --compare`，在候选目录 comparisons/ 下按时间写出 CSV。如某组尚未封存，稍后再运行。此前的实验文件不改动。

## 解读结果

* run/gate_history.csv 汇总每轮 EMA 验证的全部门控单元，含填充。门控偏差绝对值不超过 0.05 记作接近 1，不小于 0.95 记作饱和。这只是描述性口径。
* gate_analysis/summary.json 与 per_image.csv 来自最佳权重的 640 方形输入，排除填充区。RMS 比按平方和之比开方，分别统计 A、B 和 G×A 相对原始 P3 的幅值。按 GT 矩形框面积给门控格点加权，区分纯火区、纯烟区、重叠区、框外区。框外不等于人工确认的真实背景。直方图 0～2 共 40 档。均值、标准差和区域差异需要一起看，统一放大不等同于空间选择性。
* fire_miss/ 和 background_fp/ 在出现对应事件时生成。左侧原图，右侧固定色标的门控图，蓝色抑制、白色中性、红色增强。绿色框是标注，橙色框为预测。漏检与误报使用同类 IoU 0.5 匹配、验证集最佳微平均 F1 阈值。
* fixed_G1/ 只在临时副本上令门控卷积权重和偏置归零，重新计算验证 AP 和预测。summary.json 同一阈值对照，ap 数组依次为学习门控和固定门控。class_budgets.csv 另按各自阈值做等预算比较。该诊断与独立训练的 AB 对照须分别解读。
* 三组 comparison.csv 比较 AP、分尺寸召回、误报、参数、GFLOPs 和延迟。paired_cpu_p50_ms 与 paired_cpu_p95_ms 采用同一 CPU、同一组验证图，按图像轮换三组的推理先后顺序。各预热 10 次，batch 1，含预处理及后处理，不计读盘。原始独立测速列仅供参考。
* 三组 class_budgets.csv 对火焰和烟雾分别以无火图、无烟图为分母。在 0.01～1.00 的阈值网格中选择各自满足 1%、2%、5%、10% 预算的最低阈值，列出实际误报图数、误报率、整体和小目标召回。每个工作点只评价对应类别。样本内预算不能推断现场误报上限。验证集可用于选择候选模型，独立测试须另行冻结后再运行。
