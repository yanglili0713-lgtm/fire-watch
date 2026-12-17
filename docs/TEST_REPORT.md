# Home-fire 工程检查

本地 i5-1135G7，Python 3.10.20，torch 2.11.0+cpu，torchvision 0.26.0+cpu，Ultralytics 8.4.69。CPU 预检通过，强制 GPU 时按预期提示 CUDA 不可用。重复扫描 6,500 张，保留清单、排除列表和统计一致。

[自动测试](../04_outputs/home_tests.log) 10 项通过。API、WebSocket、告警回归使用历史 ONNX 和静态图组成的软件视频，仅证明功能路径。沙箱使用离线事件循环。浏览器、摄像头、RTSP、真实事件、GPU 训练和正式封存均未实测。

[独立两轮流程检查](../04_outputs/home_pipeline.log) 使用 16 张训练、8 张验证。验证了暂停、续训和历史保留，生成真实预测、失败样本、报告和静态 640 ONNX。8 张原始输出最大绝对差 0.001709。该短训在选定阈值没有输出检测框，无法证明正检框的一致性。正式封存要求验证命中且导出对照中存在检测框。未评估官方测试集。

---

<details>
<summary>历史 D-Fire 记录，仅存档。旧路径和训练命令已停用，以下内容不适用于 Home-fire。</summary>

# V1.1 工程验收 · 2026-12-16

**已实测**　[10 项进程内测试通过](../04_outputs/v11/tests.log)，用时 15.95 秒。Uvicorn 默认端口 8765 被占用，未终止原进程。可选端口 8766 通过[启动、加载模型、关闭验证](../04_outputs/v11/server_8766.log)。沙箱普通本机 TCP 连接返回 Windows 10013，使用测试专用事件循环和 TestClient。浏览器未完成实际连通和渲染验收。

|范围|实际证据与限制|
|---|---|
|真实验证图|AoF04048.jpg 上传成功，目标检测 4 个火焰框和 1 个烟雾框，检查坐标、置信度、JPEG 响应和历史记录。分类 top-1 为 fire，0.7143，漏掉了共存烟雾。通过接口不等于预测正确|
|上传和错误|单张、批量、损坏图片、无法解码的 MP4、非法 RTSP、互斥视频源、重复启动、无效任务、跨站写入等已测|
|任务与数据库|24 帧离线视频写出及回读 24 帧。另一次提前停止后可重命名源文件。 SQLite 存储检测记录、告警、截图路径，复核状态可读回|
|WebSocket 与时序|用 15 帧火情静态图加 22 帧背景静态图构造 10 FPS 视频。两个模式都处理 37 帧，各收到 7 次含预览的进度更新，各确认一次告警并恢复 NORMAL。时序模式出现 SUSPECTED，单帧模式跳过。停留、恢复及冷却规则另有单元测试|
|训练恢复|[隔离检查](../04_outputs/v11/resume.log) 仅用 16 张训练图和 8 张验证图，两轮 CPU，保存第一轮退出，恢复第二轮，原 last.pt 摘要不变，轮号、日志、耗时和 best.pt 可查。结果不作为算法性能|
|评估防错|测试三类误报分母、同类一对一匹配、IoU 边界、低分候选、混淆、面积分桶、原训练及验证名单、拒绝封存短训权重。正式长跑、封存与独立测试未执行|

本轮软件测试输出在 `04_outputs/tests/1acc1cf63a6648ec97200b6627ef546b`，与服务数据库分开。FFmpeg 输出 VP80 标签警告，OpenCV 回读通过。坏 MP4 的 moov atom 报错来自异常测试。测试目录中找到的视频是软件测试素材，未确认有真实连续火情录像。没有事件级性能结论。

## 可复现命令

```powershell
Set-Location D:\study_work\fire-watch
$py = ".\.venv\Scripts\python.exe"
$env:FIREWATCH_OFFLINE_TEST="1"
$env:FIREWATCH_PORT="8766"
& $py -m pytest -q -s tests
& $py tests/check_server.py
Remove-Item Env:FIREWATCH_OFFLINE_TEST
& $py 05_serve.py --port 8766
```

最后一条在普通本机终端启动。`tests/check_server.py` 会自行启动并关闭服务，运行时需端口空闲。独立检查点测试用 `& $py tests/check_resume.py`，只在隔离目录执行。前端 node --check 已过。已修复端口切换后同源判断、超量选图后预览与提交不一致、切换视频遗留结果、历史页面跳转视频时引用未挂载播放器，以及非法 RTSP 地址解析异常。

## 待真实操作的验收步骤

1. 在平常的 Windows 终端启动后打开 [首页](http://127.0.0.1:8766) 和 [接口页](http://127.0.0.1:8766/docs)。确认 health.ready 为 true，两个模型路径和摘要对应当前部署。记录浏览器版本与启动日志。此处不要求迁移 Vue。
2. 图像页选取 `01_dataset/v11/images/val/fire_smoke/AoF04048.jpg` 和一张 clear 图，检查原图预览、检测框与分数、下载图、分类四类分数、历史缩略图及计数变化。选择超过五张、损坏文件检查提示。
3. 视频页先上传可播放的本地 MP4，核对进度、输出画面、告警截图和时间跳转。完整任务核对 JSONL 行数与输入可解码帧数。第二次运行中途停止，检查 stopped 状态和再次启动。浏览器开发者工具检查 WebSocket 是否持续传 preview 和 frames。断开连接后检查状态轮询。
4. 后端主机接入 USB 摄像头，在实时监控选择编号 0 或实际编号。确认画面、FPS、延迟、框和状态更新。停止后检查设备能再次开启。使用有权限的 RTSP 地址测试连接、临时断流、重新接入与连续失败提示，记录实际恢复过程，截图中隐藏凭据。
5. 在告警页按时间和类别筛选，打开截图，标记确认或误报。重启服务后复查记录和复核状态。数据库位于 `04_outputs/service/records.sqlite3`。浏览器、USB、真实 RTSP 和断线重连均待验收。

## 真实视频计划

分别准备有授权的连续火焰、烟雾、无火烟正常场景录像，优先保留出现前与消失后片段、遮挡及短时干扰。记录文件摘要、来源、帧率、分辨率、时长、类别、标注人和完整性。按视频源分组，避免复用训练帧。区分人工标注的起止区间与未标注录像。不能用软件拼接视频代替。

同一文件、同一模型、相同阈值，分别运行 single 与 temporal，保存两份任务 ID、JSONL、报警详情及截图。核查首次命中、滑窗比例、连续命中、持续状态、短时失检恢复、重复抑制、解除和冷却后再次确认。离线以源内秒数复核，记录丢帧及异常结束。只有完成全时段标注、复核事件区间并取齐该任务全部告警后，才按 EXPERIMENTS 的 `06_events.py` 计算指标。未满这些条件仅给功能观察。

---

# 验收记录 · 2026-12-16

本机 Python 3.10.20、i5-1135G7、CPU。命令从 D 盘根目录执行。详细数值见 [基线报告](BASELINE.md)。

|检查|观察结果|证据|
|---|---|---|
|原库完整性与标签清洗|21,527 张配对，已复核首次异常|01_dataset/verified.jsonl、dev/audit.json|
|种子重建、文件核验|dev 6,056、full 14,479 张通过，集合间哈希和近似组无交集|01_dataset/dev_verify.log、full_verify.log|
|训练与独立验证|检测 3 轮、分类 1 轮完成|03_experiments 下的 train.log、run/results.csv、eval_val/report.json|
|ONNX 导出与 CPU 对齐|两种任务均通过 checker、32 张对照|各实验 export/benchmark.json、export.log|
|静态检查|Python compileall、node --check、冻结摘要校验通过|命令记录见下文|
|前端资源和后端|首页、脚本、Vue 运行库、OpenAPI、Swagger、配置等路由返回成功|04_outputs/acceptance.log、tests/test_system.py|
|REST、批量和数据库|两类任务分别单图及双图，查回 6 条，拒绝坏图片和非法文件路径|独立测试库及日志|
|时序、告警与视频|状态切换、冷却、WebSocket、截图、复核、逐帧写出、提前停止、文件释放通过|独立测试目录|

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py 01_prepare.py --verify-only
& $py 01_prepare.py --mode full --verify-only
& $py -m compileall -q firewatch tests
node --check 05_frontend/app.js
# 仅在禁用 loopback 的 Windows 测试环境中使用
$env:FIREWATCH_OFFLINE_TEST="1"
& $py -m pytest -q -s tests
Remove-Item Env:FIREWATCH_OFFLINE_TEST
```

自动化结果为 5 passed，7.39 秒。`04_outputs/tests/92a091668f344f23baf09bc5edecb08a` 保存该轮 SQLite、日志、视频、截图和时间线，与实际服务库分开。重复一张真实验证图生成 480×320、10 FPS、24 帧 MJPEG 软件测试素材，使用真实检测 ONNX，静态输入 320、batch 1、前后处理开启，未做专门预热，复用接口已加载模型。解码并写回 24 帧，读取输出再次确认 24 帧，产生一个事件。该任务到末帧统计处理速率 35.71 帧/秒，平均帧内耗时 26.71 ms，覆盖解码后至绘制、编码和预览生成，未计浏览器传输。另一次提前停止后源文件成功重命名。OpenCV 提示 VP80 标签兼容性警告，实际 WebM 可用 OpenCV 解码。此素材仅用于软件验证，无事件性能结论。

推理示例见 `04_outputs/predictions/20261216_134749_079643`。验证图 AoF04568 没有通过阈值的框，AoF04048 检出 4 火焰、1 烟雾，后者用 PT 获得相同数量。分类短训对该共存图首选 fire，错误地忽略了烟雾。

## 未通过及未验证

- 沙箱禁止普通本地 TCP 连接，默认 Windows asyncio 卡在 socketpair。测试专用循环仅改变线程唤醒方式，TestClient 直接运行真实 ASGI 应用。`04_outputs/server_live.log` 记录临时测试循环下 Uvicorn 成功监听，检查后已停止。浏览器访问本地站点未获授权，未完成真实网络、浏览器布局交互、播放、HBuilderX 与 Vue 3 运行验收。离线使用原 Vue 2.6.12。
- 未验证 CUDA、USB、真实 RTSP、断流重连、真实火情视频、长时间占用或断点续训。无带起止时间的真实事件标注，无法报告事件召回、每小时误报数及确认延迟。
- 没有正式 100 轮、完整数据训练或独立测试集成绩。已验证完整模式的数据文件。`07_baseline.py` 各主要步骤已分别短跑，完整长流程未经实际验收。当前误报与漏检均较多。

</details>
