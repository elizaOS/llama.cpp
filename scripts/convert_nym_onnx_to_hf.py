#!/usr/bin/env python3
"""Extract a HuggingFace safetensors directory from a Wismut/nym-pii-multilingual-small ONNX export.

Wismut/nym-pii-multilingual-small ships FP32 ONNX weights (`model.onnx`) with a pruned
vocabulary (198,804 tokens) and irregular depth-pruned 16-layer `layer_types`, without
`model.safetensors`. This script losslessly reconstructs the exact PyTorch/HF
`ModernBertForTokenClassification` state_dict (`model.safetensors`) and normalizes
`config.json` (`vocab_size`) and `tokenizer_config.json` (Transformers 5.x -> 4.x compat)
so `convert_hf_to_gguf.py` can export FP32/FP16/Q8_0 GGUFs directly.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import onnx
from onnx import numpy_helper
import torch
from safetensors.torch import save_file


def convert_onnx_to_hf(src_dir: Path, dst_dir: Path, onnx_file: str = "model.onnx") -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = src_dir / onnx_file
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    model = onnx.load(str(onnx_path))
    inits = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}

    state: dict[str, torch.Tensor] = {}
    for name, arr in inits.items():
        if name.startswith("m."):
            state[name[2:]] = torch.from_numpy(arr.copy())

    for node in model.graph.node:
        if node.op_type == "MatMul" and len(node.input) >= 2 and node.input[1] in inits:
            parts = [p for p in node.name.split("/") if p]
            if len(parts) < 3 or parts[0] != "m" or parts[-1] != "MatMul":
                raise ValueError(f"Unexpected MatMul node name in ONNX graph: {node.name}")
            hf_key = ".".join(parts[1:-1]) + ".weight"
            arr = inits[node.input[1]]
            state[hf_key] = torch.from_numpy(arr.T.copy()).contiguous()

    emb_key = "model.embeddings.tok_embeddings.weight"
    if emb_key not in state:
        raise RuntimeError(f"Missing {emb_key} in extracted state_dict")
    actual_vocab_size = int(state[emb_key].shape[0])

    save_file(state, str(dst_dir / "model.safetensors"))

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    cfg["vocab_size"] = actual_vocab_size
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    tok_json = src_dir / "tokenizer.json"
    if tok_json.is_file():
        shutil.copy2(tok_json, dst_dir / "tokenizer.json")

    tok_cfg_path = src_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        if tok_cfg.get("tokenizer_class") == "TokenizersBackend":
            tok_cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
        if isinstance(tok_cfg.get("extra_special_tokens"), list):
            tok_cfg["additional_special_tokens"] = tok_cfg.pop("extra_special_tokens")
        (dst_dir / "tokenizer_config.json").write_text(
            json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8"
        )

    total_params = sum(t.numel() for t in state.values())
    print(
        f"Extracted {len(state)} tensors ({total_params:,} params, vocab={actual_vocab_size:,}) -> {dst_dir}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src_dir", type=Path, help="Source directory containing model.onnx, config.json, tokenizer.json")
    ap.add_argument("dst_dir", type=Path, help="Destination HF safetensors directory")
    ap.add_argument("--onnx-file", default="model.onnx", help="ONNX filename inside src_dir (default: model.onnx)")
    args = ap.parse_args()
    convert_onnx_to_hf(args.src_dir, args.dst_dir, args.onnx_file)


if __name__ == "__main__":
    main()
