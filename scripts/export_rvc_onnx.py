import sys
import torch
import torch.nn as nn

from infer.module.models import (
    SynthesizerTrnMs256NSFsid,
    SynthesizerTrnMs768NSFsid,
)


class RvcOnnxWrapper(nn.Module):
    def __init__(self, net_g: nn.Module):
        super().__init__()
        self.net_g = net_g

    def forward(self, feats, p_len, pitch, pitchf, sid):
        audio, _, _ = self.net_g.infer(feats, p_len, pitch, pitchf, sid)
        return audio


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 export_rvc_onnx.py <input.pth> <output.onnx>")
        sys.exit(1)

    in_path, out_path = sys.argv[1], sys.argv[2]
    cpt = torch.load(in_path, map_location="cpu", weights_only=False)

    cfg = list(cpt["config"])
    if "emb_g.weight" in cpt["weight"]:
        cfg[-3] = cpt["weight"]["emb_g.weight"].shape[0]

    version = cpt.get("version", "v2")
    vec_channels = 768 if version == "v2" else 256
    sr = cpt.get("sr", 40000)

    print(f"Loaded {in_path}: version={version}, sr={sr}, vec_channels={vec_channels}", flush=True)

    model_cls = (
        SynthesizerTrnMs768NSFsid if version == "v2" else SynthesizerTrnMs256NSFsid
    )
    net_g = model_cls(*cfg, is_half=False)
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval()
    if hasattr(net_g, "remove_weight_norm"):
        net_g.remove_weight_norm()

    wrapper = RvcOnnxWrapper(net_g).eval()

    frames = 200
    feats = torch.randn(1, frames, vec_channels, dtype=torch.float32)
    p_len = torch.tensor([frames], dtype=torch.int64)
    pitch = torch.randint(1, 255, (1, frames), dtype=torch.int64)
    pitchf = torch.randn(1, frames, dtype=torch.float32).abs() * 200.0 + 100.0
    sid = torch.tensor([0], dtype=torch.int64)

    export_kwargs = dict(
        input_names=["feats", "p_len", "pitch", "pitchf", "sid"],
        output_names=["audio"],
        dynamic_axes={
            "feats": {1: "frames"},
            "pitch": {1: "frames"},
            "pitchf": {1: "frames"},
            "audio": {2: "samples"},
        },
        opset_version=17,
        do_constant_folding=True,
    )

    try:
        torch.onnx.export(
            wrapper, (feats, p_len, pitch, pitchf, sid), out_path, dynamo=False, **export_kwargs
        )
    except TypeError:
        torch.onnx.export(
            wrapper, (feats, p_len, pitch, pitchf, sid), out_path, **export_kwargs
        )

    print(f"Exported successfully to {out_path}", flush=True)


if __name__ == "__main__":
    main()
