# 五类 YOLOE 数据池与轻量适配

当前版本验证冻结 YOLOE-L 后单独训练残差插件。五类顺序固定为 `0 ship`、`1 airplane`、`2 oil_tank`、`3 harbor`、`4 airport`。同一底模可以不装插件，也可以装载独立的插件文件并指定全局 α。

[代码迁移清单](docs/migration_yoloe5.md) · [本机工程验收](docs/smoke_20261214.md) · [本地配置](configs/yoloe5.yaml) · [15 张 val 冒烟清单](configs/smoke_val.csv)

## 本机复现

在 PowerShell 中从新工作树运行。以下命令只做小样本验证。每条命令都在独立进程运行，要求输出目录尚不存在。复制后可按需单独调用，`adapt` 接收由 `build_pool` 生成的 fit.csv。重复使用时先更新 `$run`。

```powershell
Set-Location -LiteralPath 'D:\YOLOv8_yoloe5_data_pool'
$py = 'C:\Users\wangwei\Documents\GitHub\YOLOv8\.venv\Scripts\python.exe'
$run = 'runs\smoke_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$manifest = 'configs\smoke_val.csv'

& $py -B -X utf8 -u -m yoloe5.evaluate --manifest $manifest --smoke --out "$run\base_eval"
& $py -B -X utf8 -u -m yoloe5.build_pool --manifest $manifest --target 2 --select 2 --replay 4 --smoke --out "$run\pool"
& $py -B -X utf8 -u -m yoloe5.adapt --manifest "$run\pool\fit.csv" --steps 4 --smoke --out "$run\adapt"
& $py -B -X utf8 -u -m yoloe5.predict --source 'F:\dataset_open_final\images\val\22_RGB_01442.jpg' --plugin "$run\adapt\plugin.pt" --out "$run\predict"
& $py -B -X utf8 -u -m yoloe5.evaluate --manifest $manifest --smoke --plugin "$run\adapt\plugin.pt" --out "$run\plugin_eval"
```

可在同一终端额外调用内部验收脚本。它读取训练进程保存的指纹，重新载入底模和插件，检查原生导出问题、路由、GT 坐标往返、预测与卸载。这里的负向对照会捕获未适配导出对象的 80 类维度异常，记录到 export_check.json。

```powershell
& $py -B -X utf8 -u -m yoloe5.verification --manifest $manifest --adapt "$run\adapt" --out "$run\verification"
```

## 四个入口

| 模块 | 输入和行为 | 主要输出 |
|---|---|---|
| `yoloe5.evaluate` | 只评估清单中的 eval 行，使用本地 DetectionValidator 的 NMS、逐图匹配和 DetMetrics。固定正方形输入，置信度 0.001，NMS IoU 0.7，max_det 300 | metrics.json 含分类别 P、R、AP50、AP50–95，缺 GT 的类保留空值 |
| `yoloe5.build_pool` | 从 query、candidate 提取冻结底模特征，按目标类别筛选候选、计算 FL1MI，再从 history 中选回放。只用路径与原始字节做重复检查 | selection.json、fit.csv，缓存位于 runs/smoke_cache 或 runs/pool_cache |
| `yoloe5.adapt` | 接受 query、selected、replay 角色，或只有 query 的清单。按固定步数训练六层插件，所有有效 GT 均进入五类检测损失。若步数跨过清单末尾，会按 seed 再次打乱循环 | inputs.json、training.json、独立 FP32 plugin.pt |
| `yoloe5.predict` | 一个或多个 `--source` 原图，无需标签。默认置信度 0.25，单标签 NMS，框坐标恢复到原图像素并裁至边界 | predictions.json，含 xyxy、类别、分值、原图大小和缩放补边 |

推理和评估可省略 `--plugin` 直接使用底模。给定插件时，`--alpha 0` 关闭残差，`--alpha 1` 使用全强度，省略 α 则用文件内的值。工程版没有自动选择 α。所有命令可用 `--config` 指定不同的配置，默认读 configs/yoloe5.yaml。

## 输入约定与边界

- `dataset` 下应有 data.yaml 和配对的 `images/<split>/...`、`labels/<split>/...txt`。类别表和底模必须完全一致。标签每行使用 5 列 YOLO 水平框。预测单图不依赖 data.yaml。
- 清单是 UTF-8 CSV，表头为 `role,image`。image 为数据根目录内路径。query 是有目标类标注的少量图，candidate 是有标注的备选图，history 是独立的历史回放来源，eval 是保留图。每张图只属于一个角色。训练清单的 selected 和 replay 来自两种选样。
- `--smoke` 在本版本只接受 val，插件会标记为 smoke_only。常规适配拒绝使用 val/test 作为拟合输入。现有文件没有正式历史训练池，禁止把冒烟插件或这些临时划分当成现场适配结果。
- 以 1024 输入验证过 FP32、batch 2。16 位灰度按本地 OpenCV 读取路径取高 8 位，L 模式复制成三通道，透明度必须全不透明。PIL 只负责查格式。所有入口采用同一 LetterBox、RGB 和 /255 归一化。
- 底模按 SHA256 和精确模块白名单加载。分类器已固定，独立上下文只给出类别数。没有外部文本模型、自动下载或重复融合。插件绑定底模 SHA、类别、层结构和版本，文件不含原底模和优化器。
- 检索基线的实例项只比较指定类别。层 9 全图均值池化后 L2 归一，层 15、18、21 上逐 GT 框做 3×3 RoIAlign，sampling_ratio=2、aligned=True，分层均值池化及归一化后拼接再归一。整图非负余弦和实例双向最大非负余弦均值各占一半。缓存按底模、图像、标签、输入尺寸、预处理和层定义区分。正式版扩大池规模前要解决全候选相似矩阵的二次开销。
- 当前回放按非目标类已选图数给权重，固定种子打破平局。尚无正式场景去重、标注完备性掩码、模态配额、对照训练或时延保证。当前 smoke 中 oil_tank 只用于演示选样，未预设业务中哪个类实际退化。

本地 Ultralytics 保留在 [ultralytics](ultralytics/)。五类入口均在 [yoloe5](yoloe5/) 中，不经过历史脚本。旧单独船类工具只保留为独立资料，不参与五类链路。
