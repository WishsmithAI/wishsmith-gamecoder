#!/usr/bin/env python3
"""
Wishsmith AI — Clean-Room Apache-2.0 Safetensors Linear / TIES-Drop Merger
Replaces LGPL-3.0 MergeKit with a ~120-line zero-copyleft checkpoint interpolation
utility for recovering general base syntax if RLVR/DPO slightly shifts a checkpoint:
  merged_w = (1 - alpha) * finetuned_w + alpha * base_w
Optional magnitude-pruned delta (DELLA-lite) drops tiny noisy deltas below quantile q.

Usage:
  python3 scripts/merge_safetensors_apache.py \
    --base ./base_fp16 --finetuned ./ft_fp16 --out ./merged_fp16 --alpha 0.35 --drop-quantile 0.1
"""
import argparse
import glob
import json
import os
import shutil


def merge_checkpoints(base_dir: str, ft_dir: str, out_dir: str, alpha: float = 0.35, drop_quantile: float = 0.0):
    import torch
    from safetensors.torch import load_file, save_file

    os.makedirs(out_dir, exist_ok=True)
    # Copy tokenizer / config metadata from finetuned checkpoint
    for fname in os.listdir(ft_dir):
        if fname.endswith((".json", ".txt", ".model", ".jinja")) and not fname.endswith(".safetensors.index.json"):
            src = os.path.join(ft_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(out_dir, fname))

    def load_index_map(d):
        idx_path = os.path.join(d, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            return json.load(open(idx_path, "r", encoding="utf-8"))["weight_map"]
        single = os.path.join(d, "model.safetensors")
        if os.path.exists(single):
            return {k: "model.safetensors" for k in load_file(single, device="cpu").keys()}
        shards = sorted(glob.glob(os.path.join(d, "*.safetensors")))
        wmap = {}
        for s in shards:
            bn = os.path.basename(s)
            for k in load_file(s, device="cpu").keys():
                wmap[k] = bn
        return wmap

    base_map = load_index_map(base_dir)
    ft_map = load_index_map(ft_dir)
    base_cache = {}
    out_weight_map = {}

    def get_base_tensor(key):
        shard = base_map[key]
        if shard not in base_cache:
            if len(base_cache) >= 2:
                base_cache.clear()
            base_cache[shard] = load_file(os.path.join(base_dir, shard), device="cpu")
        return base_cache[shard][key]

    ft_shards = sorted(set(ft_map.values()))
    total_tensors = 0
    for shard_name in ft_shards:
        ft_tensors = load_file(os.path.join(ft_dir, shard_name), device="cpu")
        merged_shard = {}
        for k, ft_w in ft_tensors.items():
            if k in base_map and ft_w.is_floating_point():
                b_w = get_base_tensor(k).to(dtype=torch.float32)
                delta = ft_w.to(dtype=torch.float32) - b_w
                if drop_quantile > 0.0 and delta.numel() > 64:
                    thresh = torch.quantile(delta.abs().flatten(), drop_quantile)
                    delta = torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))
                # alpha=0 -> 100% finetuned; alpha=0.35 -> 65% finetuned + 35% untouched parent base
                m_w = b_w + (1.0 - alpha) * delta
                merged_shard[k] = m_w.to(dtype=ft_w.dtype)
            else:
                merged_shard[k] = ft_w
            out_weight_map[k] = shard_name
            total_tensors += 1
        save_file(merged_shard, os.path.join(out_dir, shard_name), metadata={"format": "pt", "merger": "wishsmith-apache2-linear"})

    if len(ft_shards) > 1:
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {"merger": "wishsmith-apache2-linear", "alpha": alpha}, "weight_map": out_weight_map}, f, indent=2)

    print(f"MERGE_APACHE_OK shards={len(ft_shards)} tensors={total_tensors} alpha={alpha} drop_q={drop_quantile} out={out_dir}")


def main():
    ap = argparse.ArgumentParser(description="Clean-room Apache-2.0 safetensors linear/DELLA-lite merger (zero LGPL).")
    ap.add_argument("--base", required=True, help="Untouched Apache-2.0 base FP16 checkpoint dir")
    ap.add_argument("--finetuned", required=True, help="Merged finetuned FP16 checkpoint dir")
    ap.add_argument("--out", required=True, help="Output merged FP16 checkpoint dir")
    ap.add_argument("--alpha", type=float, default=0.35, help="Blend weight toward untouched base (0.3-0.5 recommended)")
    ap.add_argument("--drop-quantile", type=float, default=0.0, help="Optional small-delta pruning quantile (0.0-0.5)")
    args = ap.parse_args()
    merge_checkpoints(args.base, args.finetuned, args.out, args.alpha, args.drop_quantile)


if __name__ == "__main__":
    main()
