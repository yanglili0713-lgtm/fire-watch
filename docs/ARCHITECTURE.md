# 系统架构

```text
D-Fire → audit / integrity → dev / full → YOLO11 训练 → 验证 → 冻结评估口径 → 独立测试
                                              ↓ best.pt
                                          ONNX 导出与对齐
                                              ↓
图像 / 视频 / USB / RTSP → inference → video → temporal → store → FastAPI → Vue
```

- `firewatch/common.py` 管理根目录、配置和摘要。Ultralytics 配置与绘图缓存仅写本项目。`01_prepare.py` 管理抽样；训练、评估、导出入口彼此独立。
- `firewatch/inference.py` 用同一接口接入 PyTorch 和 ORT。检测执行 Letterbox、BGR 转 RGB、归一化、类别解析、逐类 NMS、坐标还原和裁剪。分类按短边缩放、中心裁剪，返回全部类别排序。四类分类器不参与检测过滤。模型加载按任务隔离，失败可从 health 查看。固定导出契约不匹配时拒绝加载。
- `firewatch/video.py` 离线逐帧读取，优先用 POS_MSEC，异常时按 FPS 补单调时间戳。WebM 是定帧率展示副本，精确复查使用 JSONL 的 t。USB 和 RTSP 由读线程写入容量 1 的缓冲区，按单调时钟记录采集时间，允许丢弃旧帧。断线释放后重试，连续失败三次结束。实时模式保存事件截图、逐帧结构化记录，不连续录制视频。单个进程只接收一个视频任务，图片请求与视频模型调用用锁串行。
- `firewatch/temporal.py` 每个任务维护一个事件。2 秒滑窗内，火焰或烟雾达到 0.35 才计有效帧，记录两类平均分。出现有效帧进入 SUSPECTED，连续至少 3 帧、窗口命中率至少 60%、命中跨度至少 0.4 秒进入 CONFIRMED。单帧模式省略确认等待。短时消失进入 RECOVERING，再次检出恢复同一事件，无命中达 1.5 秒解除，冷却 5 秒。信号间隔超过 4 秒按断流结束。参数来自 alarm.yaml。事件时间为源内秒数，created 是本机写库时间。停止、结束、断流与恢复通过 reason 区分。
- `firewatch/store.py` 通过 SQLAlchemy Core 管理 SQLite 四表 detection_records、alarm_events、video_tasks、model_versions。媒体使用独立 UUID 路径，数据库保存 JSON、索引时间、模型版本与复核状态。启动时标记非正常中断任务。系统统计按本地自然日记录数汇总。
- `firewatch/app.py` 提供上传、查询和后台执行接口。视频状态通过 WebSocket 推送最近预览，断开可降级轮询。图片限制字节数和像素数，视频校验后缀、首帧及 FPS，上传改名。服务仅适合受信任的本地演示。任务 ID 未绑定用户，不提供互联网访问控制。
- 后续更改 Backbone、Neck、P2、P3、Head 或 Loss 时另建候选配置和训练入口，沿用 manifest、评估脚本和导出契约。若输出格式变化，扩展推理适配器。时序研究独立替换 temporal 并按有标注视频评估。V1.0 未接入旧项目的融合模块。
