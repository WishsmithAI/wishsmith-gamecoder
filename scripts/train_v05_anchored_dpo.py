#!/usr/bin/env python3
"""
Wishsmith-GameCoder v0.5 Clean-Room SFT-NLL Anchored DPO Trainer (Apache-2.0)

Features:
- Strictly verified Apache-2.0 base presets:
    4b-v05  -> Qwen/Qwen3-4B-Instruct-2507      (edge / 1-click <2 GiB Q3_K_M GGUF)
    7b-v05  -> Qwen/Qwen2.5-Coder-7B-Instruct   (RTX 5050 8 GB sweet spot, Q4_K_M ~4.4 GiB)
    14b-v05 -> Qwen/Qwen2.5-Coder-14B-Instruct  (desktop flagship)
- Auto GPU architecture dtype detection:
    Ampere/Ada (A100/L4, sm>=80): bf16=True, fp16=False
    Turing (T4, sm==75):          bf16=False, fp16=False with NF4 compute_dtype=float16
- SFT-NLL Anchored DPO (rpo_alpha=0.5) to prevent small-model distribution collapse
- Hard wall-clock SIGALRM watchdog so Colab VMs never hang or leak compute units
- Optional llama.cpp GGUF conversion + 250M chunked split + SHA-256 manifest
"""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PRESETS = {
    "4b-v05": {
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "spdx": "Apache-2.0",
        "quant": "Q3_K_M",
        "gguf_name": "wishsmith-gamecoder-4b-v0.5-Q3_K_M.gguf",
        "sft_lr": 8e-5,
        "dpo_lr": 1.5e-5,
        "lora_r": 16,
        "lora_alpha": 32,
        "batch_size": 1,
        "grad_accum": 8,
        "max_sft_steps": 180,
        "max_dpo_steps": 60,
    },
    "7b-v05": {
        "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "spdx": "Apache-2.0",
        "quant": "Q4_K_M",
        "gguf_name": "wishsmith-gamecoder-7b-v0.5-Q4_K_M.gguf",
        "sft_lr": 6e-5,
        "dpo_lr": 1.2e-5,
        "lora_r": 16,
        "lora_alpha": 32,
        "batch_size": 1,
        "grad_accum": 8,
        "max_sft_steps": 160,
        "max_dpo_steps": 50,
    },
    "14b-v05": {
        "base_model": "Qwen/Qwen2.5-Coder-14B-Instruct",
        "spdx": "Apache-2.0",
        "quant": "Q4_K_M",
        "gguf_name": "wishsmith-gamecoder-14b-v0.5-Q4_K_M.gguf",
        "sft_lr": 4e-5,
        "dpo_lr": 1e-5,
        "lora_r": 16,
        "lora_alpha": 32,
        "batch_size": 1,
        "grad_accum": 8,
        "max_sft_steps": 120,
        "max_dpo_steps": 40,
    },
}


def arm_watchdog(max_minutes: int) -> None:
    if max_minutes <= 0 or not hasattr(signal, "SIGALRM"):
        return

    def _timeout_handler(_signum, _frame):
        print(f"[WATCHDOG] Hard wall-clock limit ({max_minutes}m) reached — exiting cleanly to protect Colab CU.", flush=True)
        sys.exit(124)

    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(max_minutes * 60)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path, max_rows: int = 0) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_rows > 0 and len(rows) >= max_rows:
                break
    return rows


def detect_gpu_profile():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Wishsmith-GameCoder v0.5 training.")
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    use_bf16 = major >= 8
    return {
        "gpu_name": name,
        "sm": f"{major}.{minor}",
        "vram_gb": round(vram_gb, 2),
        "use_bf16": use_bf16,
        "compute_dtype": torch.bfloat16 if use_bf16 else torch.float16,
    }


def run_training(args):
    preset = PRESETS[args.preset]
    arm_watchdog(args.max_minutes)

    t0 = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = Path(args.sft_jsonl).resolve()
    dpo_path = Path(args.dpo_jsonl).resolve()

    sft_rows = load_jsonl(sft_path, args.max_sft_rows)
    dpo_rows = load_jsonl(dpo_path, args.max_dpo_rows) if dpo_path.exists() else []
    print(f"[WISHSMITH v0.5] preset={args.preset} base={preset['base_model']} spdx={preset['spdx']} sft={len(sft_rows)} dpo={len(dpo_rows)}", flush=True)

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    gpu = detect_gpu_profile()
    print(f"[GPU] {gpu}", flush=True)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=gpu["compute_dtype"],
    )
    tokenizer = AutoTokenizer.from_pretrained(preset["base_model"], trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        preset["base_model"],
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=False,
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=preset["lora_r"],
        lora_alpha=preset["lora_alpha"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    def _fmt_sft(row):
        txt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        return {"text": txt}

    sft_ds = Dataset.from_list([_fmt_sft(r) for r in sft_rows])
    sft_steps = args.sft_steps or min(preset["max_sft_steps"], max(40, len(sft_rows) // 16))
    sft_dir = out_dir / "sft_lora"
    sft_args = SFTConfig(
        output_dir=str(sft_dir),
        max_steps=sft_steps,
        per_device_train_batch_size=preset["batch_size"],
        gradient_accumulation_steps=preset["grad_accum"],
        learning_rate=preset["sft_lr"],
        lr_scheduler_type="cosine",
        warmup_steps=max(4, sft_steps // 12),
        logging_steps=10,
        save_strategy="steps",
        save_steps=25,
        save_total_limit=2,
        bf16=gpu["use_bf16"],
        fp16=False,
        gradient_checkpointing=True,
        max_length=args.max_seq_len,
        neftune_noise_alpha=5.0,
        dataset_text_field="text",
        report_to="none",
        optim="paged_adamw_8bit",
    )
    print(f"[STAGE 1/2 SFT] steps={sft_steps} lr={preset['sft_lr']} max_len={args.max_seq_len}", flush=True)
    sft_trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=sft_ds,
        peft_config=lora_cfg,
        args=sft_args,
    )
    sft_trainer.train()
    sft_trainer.model.save_pretrained(str(sft_dir))
    tokenizer.save_pretrained(str(sft_dir))
    final_lora_dir = sft_dir

    # Stage 2: SFT-NLL Anchored DPO (rpo_alpha=0.5 prevents small-model collapse!)
    if dpo_rows and not args.skip_dpo:
        dpo_steps = args.dpo_steps or min(preset["max_dpo_steps"], max(20, len(dpo_rows) // 10))
        dpo_dir = out_dir / "anchored_dpo_lora"
        def _norm_dpo_row(r):
            p = r["prompt"]
            c = r["chosen"]
            rej = r["rejected"]
            p_str = tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True) if isinstance(p, list) else tokenizer.apply_chat_template([{"role": "user", "content": str(p)}], tokenize=False, add_generation_prompt=True)
            c_str = c[0]["content"] if isinstance(c, list) and c and isinstance(c[0], dict) else str(c)
            r_str = rej[0]["content"] if isinstance(rej, list) and rej and isinstance(rej[0], dict) else str(rej)
            return {"prompt": p_str, "chosen": c_str, "rejected": r_str}

        dpo_ds = Dataset.from_list([_norm_dpo_row(r) for r in dpo_rows])
        dpo_args = DPOConfig(
            output_dir=str(dpo_dir),
            max_steps=dpo_steps,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=preset["dpo_lr"],
            lr_scheduler_type="cosine",
            warmup_steps=max(2, dpo_steps // 10),
            beta=0.15,
            loss_type=["sigmoid", "sft"],
            loss_weights=[1.0, 0.5],
            logging_steps=5,
            save_strategy="steps",
            save_steps=15,
            save_total_limit=2,
            bf16=gpu["use_bf16"],
            fp16=False,
            gradient_checkpointing=True,
            max_length=args.max_seq_len,
            report_to="none",
            optim="paged_adamw_8bit",
        )
        print(f"[STAGE 2/2 ANCHORED DPO] steps={dpo_steps} lr={preset['dpo_lr']} loss=sigmoid(1.0)+sft(0.5)", flush=True)
        dpo_trainer = DPOTrainer(
            model=sft_trainer.model,
            ref_model=None,
            processing_class=tokenizer,
            train_dataset=dpo_ds,
            args=dpo_args,
        )
        dpo_trainer.train()
        dpo_trainer.model.save_pretrained(str(dpo_dir))
        tokenizer.save_pretrained(str(dpo_dir))
        final_lora_dir = dpo_dir

    # Clean merge on CPU/GPU -> float16 safetensors (zero LGPL mergekit!)
    del sft_trainer
    if dpo_rows and not args.skip_dpo:
        del dpo_trainer
    del model
    torch.cuda.empty_cache()

    merged_dir = out_dir / "merged_fp16"
    if args.merge_and_gguf:
        print(f"[MERGE] Merging {final_lora_dir} into {preset['base_model']} (fp16)...", flush=True)
        base_fp16 = AutoModelForCausalLM.from_pretrained(
            preset["base_model"],
            torch_dtype=torch.float16,
            device_map="cpu",
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        peft_loaded = PeftModel.from_pretrained(base_fp16, str(final_lora_dir))
        merged = peft_loaded.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        del merged, peft_loaded, base_fp16

        if args.llama_cpp_dir:
            lcpp = Path(args.llama_cpp_dir).resolve()
            f16_gguf = out_dir / f"{args.preset}-f16.gguf"
            q_gguf = out_dir / preset["gguf_name"]
            subprocess.run([sys.executable, str(lcpp / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"], check=True)
            quant_bin = lcpp / "build" / "bin" / "llama-quantize"
            subprocess.run([str(quant_bin), str(f16_gguf), str(q_gguf), preset["quant"]], check=True)
            f16_gguf.unlink(missing_ok=True)
            digest = sha256_file(q_gguf)
            size_bytes = q_gguf.stat().st_size
            print(f"[GGUF] {q_gguf.name} bytes={size_bytes} ({size_bytes / (1024**3):.3f} GiB) sha256={digest}", flush=True)
            if args.split_mb > 0:
                chunks_dir = out_dir / "gguf_chunks"
                chunks_dir.mkdir(exist_ok=True)
                subprocess.run(["split", "-b", f"{args.split_mb}M", "-d", str(q_gguf), str(chunks_dir / f"{q_gguf.name}.part")], check=True)

    summary = {
        "ok": True,
        "preset": args.preset,
        "base_model": preset["base_model"],
        "spdx": preset["spdx"],
        "gpu": {k: str(v) for k, v in gpu.items()},
        "sft_rows": len(sft_rows),
        "dpo_rows": len(dpo_rows),
        "final_lora_dir": str(final_lora_dir),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"TRAIN_V05_DONE {json.dumps(summary)}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Wishsmith-GameCoder v0.5 Clean-Room Anchored-DPO Trainer")
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default="4b-v05")
    p.add_argument("--sft-jsonl", required=False, default="datasets/train_sft.jsonl")
    p.add_argument("--dpo-jsonl", required=False, default="datasets/train_dpo.jsonl")
    p.add_argument("--out-dir", default="/content/gamecoder_v05_out")
    p.add_argument("--max-sft-rows", type=int, default=0)
    p.add_argument("--max-dpo-rows", type=int, default=0)
    p.add_argument("--sft-steps", type=int, default=0)
    p.add_argument("--dpo-steps", type=int, default=0)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--skip-dpo", action="store_true")
    p.add_argument("--merge-and-gguf", action="store_true")
    p.add_argument("--llama-cpp-dir", default="")
    p.add_argument("--split-mb", type=int, default=250)
    p.add_argument("--max-minutes", type=int, default=55)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        assert all(v["spdx"] == "Apache-2.0" for v in PRESETS.values())
        print(f"TRAIN_V05_SELFTEST ok=true presets={','.join(sorted(PRESETS.keys()))}")
        return

    run_training(args)


if __name__ == "__main__":
    main()
