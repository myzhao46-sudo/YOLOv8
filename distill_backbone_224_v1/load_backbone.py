"""加载蒸馏骨干并校验。

用法：
    python load_backbone.py --backbone distill_backbone_224.pt --check
    python load_backbone.py --backbone distill_backbone_224.pt \
        --official yoloe-v8l-seg-det.pt --image demo.jpg
"""
import argparse

import torch
from ultralytics import YOLOE


def load_into(model, backbone_path):
    sd = torch.load(backbone_path, map_location="cpu", weights_only=False)
    if all(k.startswith("model.model.") for k in sd):
        sd = {k[len("model."):]: v for k, v in sd.items()}
    missing, unexpected = model.model.load_state_dict(sd, strict=False)
    return missing, unexpected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, help="蒸馏骨干 state_dict 路径")
    ap.add_argument("--official", default="yoloe-v8l-seg-det.pt", help="YOLOE 结构权重")
    ap.add_argument("--check", action="store_true", help="做一次前向，打印输出 shape")
    ap.add_argument("--image", default=None, help="可选：用一张图跑一次骨干前向")
    args = ap.parse_args()

    model = YOLOE(args.official)
    missing, unexpected = load_into(model, args.backbone)
    print(f"loaded: missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("  missing sample:", missing[:5])
    if unexpected:
        print("  unexpected sample:", unexpected[:5])
    assert len(missing) == 0 and len(unexpected) == 0, "权重与结构不匹配，请检查版本"

    if args.check or args.image:
        import numpy as np
        x = torch.rand(1, 3, 224, 224) if not args.image else None
        if args.image:
            from PIL import Image
            im = Image.open(args.image).convert("RGB").resize((224, 224))
            x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        seq = model.model.model[:9]
        with torch.no_grad():
            h = x
            for k, layer in enumerate(seq):
                h = layer(h)
                if k == 8:
                    break
        print("backbone output:", tuple(h.shape), "(B,C,H,W)")
    print("OK")


if __name__ == "__main__":
    main()
