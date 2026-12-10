# 蒸馏骨干（Backbone）交付说明

本包交付的是**蒸馏得到的骨干权重**，不是可直接推理的检测模型。
它提供的是一个**类无关、多模态通用**的视觉初始化，供下游按自己的任务微调。

---

## 1. 这是什么

| 项 | 值 |
| --- | --- |
| 文件 | `distill_backbone_224.pt`（原始 state_dict，约 196MB） |
| 来源 | DINOv3 ViT-H/16+（域适应教师）→ YOLOE-L 骨干 0–8 层 |
| 蒸馏数据 | 38,326 张无标注图像（SAR 34.4% / RGB 54.7% / IR 10.9%） |
| 蒸馏输入 | 224×224，100 轮，batch 64，4×A100 |
| 蒸馏损失 | 全局队列 KL + 局部 token 自相似 KL（T=0.07，queue 8192） |
| 学生结构 | YOLOE-L（43.6M 全模型），蒸馏只更新骨干 0–8 层 |

**它不包含任何类别标签信息。** 没有“船/飞机/油罐”这类概念，只有这个域的通用视觉特征。

---

## 2. 它不能直接做什么

| ❌ 不能 | 原因 |
| --- | --- |
| 直接 `model.predict()` 出检测框 | 检测头未经下游任务训练 |
| 直接加载为 YOLOE 模型 | 文件是**裸 state_dict**，不是 ultralytics checkpoint |

如果你需要“拿来就能用”的模型，请使用 `01_ready_model/best.pt`。

---

## 3. 正确加载方式

```python
import torch
from ultralytics import YOLOE

# 1) 先用官方结构建模型
model = YOLOE("yoloe-v8l-seg-det.pt")

# 2) 再灌入蒸馏权重（注意前缀处理）
sd = torch.load("distill_backbone_224.pt", map_location="cpu", weights_only=False)
if all(k.startswith("model.model.") for k in sd):
    sd = {k[len("model."):]: v for k, v in sd.items()}
missing, unexpected = model.model.load_state_dict(sd, strict=False)
print("missing:", len(missing), "unexpected:", len(unexpected))   # 期望 0 / 0
```

或直接运行随包脚本：

```bash
python load_backbone.py --backbone distill_backbone_224.pt --check
```

`--check` 会做一次前向，打印骨干输出 shape，确认加载正确。

---

## 4. 微调配方（复现我们 0.9274 的配置）

见 `finetune_template.py`，核心参数：

| 参数 | 值 |
| --- | --- |
| epochs | 160 |
| batch | 32 |
| lr0 | 0.001 |
| optimizer | AdamW，weight_decay 0.025 |
| imgsz | 640 |
| warmup_epochs | 3 |
| mosaic / close_mosaic | 1.0 / 10 |
| scale / translate | 0.6 / 0.1 |
| fliplr / erasing | 0.5 / 0.4 |
| seed | 0 |
| amp | True |
| 算力 | 4×A100 约 6.5 小时；单卡 4090 约 20 小时 |

数据配置：标准 YOLO 格式 `data.yaml`（`names` 支持 dict 或 list，脚本已兼容）。

---

## 5. 预期效果（5 类数据上实测）

| 指标 | 值 |
| --- | --- |
| test mAP50 | 0.9274 |
| test mAP50-95 | 0.7129 |
| 宏平均 Recall @conf 0.25 | 90.24% |
| 单类最低 Recall | 87.85%（harbor） |

> 这是“蒸馏骨干 + 160 轮全参微调”的结果；换数据集后需重新评测。

---

## 6. 已知限制

1. **它是初始化，不是模型**：不微调没有任何检测能力。
2. **224 版本**：与 384 版本相比，检测精度差异在 0.02~0.15 点内（384 版 test mAP50 0.9276），224 更省算力，故作为默认交付。
3. **域绑定**：特征是“遥感/海陆目标”这个域的通用表征，换到完全不同的域（如城市街景）未必占优。
4. **多模态覆盖**：SAR/RGB/IR 都见过，但 IR 占比仅 10.9%，红外任务建议额外加数据。
5. **未 fused**：保留完整提示分支结构，可注入新的文本/视觉提示（这是相对 `01_ready_model/best.pt` 的优势）。

---

## 7. 文件清单

| 文件 | 说明 |
| --- | --- |
| `distill_backbone_224.pt` | 蒸馏骨干权重（裸 state_dict） |
| `load_backbone.py` | 加载与校验脚本 |
| `finetune_template.py` | 微调脚本模板（改路径即可用） |
| `README.md` | 本文件 |
| `MD5SUMS.txt` | 校验和 |
