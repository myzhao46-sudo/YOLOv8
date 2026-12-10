"""从蒸馏骨干出发的微调脚本模板。

用法：
    python finetune_template.py --backbone distill_backbone_224.pt \
        --data /path/to/data.yaml --epochs 160 --batch 32 --name my_run

说明：
  - 脚本先用官方结构建模型，再灌入蒸馏骨干（裸 state_dict），最后启动训练。
  - 数据为 YOLO 标准格式，data.yaml 的 names 支持 dict 或 list。
  - 分类别名会用于生成文本提示嵌入（PE），因此 names 必须真实可读。
"""
import argparse
import os

import torch
import yaml
from ultralytics import YOLOE

OFFICIAL = "yoloe-v8l-seg-det.pt"


def read_names(data_yaml):
    raw = yaml.safe_load(open(data_yaml, encoding="utf-8"))["names"]
    if isinstance(raw, dict):
        return [raw[k] for k in sorted(raw, key=lambda x: int(x))]
    return [str(x) for x in raw]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--official", default=OFFICIAL)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--devices", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="finetune_from_distill")
    args = ap.parse_args()

    names = read_names(args.data)
    print("classes:", names)

    model = YOLOE(args.official)
    sd = torch.load(args.backbone, map_location="cpu", weights_only=False)
    if all(k.startswith("model.model.") for k in sd):
        sd = {k[len("model."):]: v for k, v in sd.items()}
    missing, unexpected = model.model.load_state_dict(sd, strict=False)
    print(f"loaded distilled weights: missing={len(missing)} unexpected={len(unexpected)}")

    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.devices,
        workers=args.workers,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.01,
        weight_decay=0.025,
        warmup_epochs=3,
        warmup_bias_lr=0.0,
        box=7.5, cls=0.5, dfl=1.5,
        mosaic=1.0, close_mosaic=10,
        scale=0.6, translate=0.1, fliplr=0.5, erasing=0.4,
        patience=30, seed=0, amp=True, val=True, plots=True,
        project="runs", name=args.name, exist_ok=True,
    )


if __name__ == "__main__":
    main()
