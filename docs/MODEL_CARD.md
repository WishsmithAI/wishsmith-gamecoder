# Model Card: Wishsmith-GameCoder (`7B` & `14B`, `v0.1` / `v0.2`)

## Overview
- **Developed by:** Wishsmith AI (`wishsmithai.ai`)
- **Base Models:** `Qwen/Qwen2.5-Coder-7B-Instruct` and `Qwen/Qwen2.5-Coder-14B-Instruct` (Apache-2.0)
- **Training Paradigm:** Verifier-Guided Reinforcement Learning with Verifiable Rewards (RLVR) — 4-bit NF4 QLoRA (`r=32`, `alpha=64`, all 7 attention/MLP linear projections) **SFT → Hard-Negative DPO (`beta=0.1`)**, merged to FP16 and quantized to `Q4_K_M` GGUF via `llama.cpp`.
- **Target Domains:**
  1. **Godot 4.4.1** (`.tscn` scene graph structure, `project.godot` `config_version=5`, GDScript 4 `CharacterBody3D`/`Area3D` physics & grounding)
  2. **HTML5 Canvas 2D / WebGL** (single- and multi-file zero-error browser games with responsive `requestAnimationFrame` loops & in-viewport HUD)
  3. **Unity 3D** (valid `!u!1`/`!u!4`/`!u!20` YAML scenes, convex `MeshCollider` on dynamic `Rigidbody`, modern `SceneManager.LoadScene`)
  4. **Wishsmith-Passport Embodied Co-Play** (Voyager spatial skills, multi-building village composition, real-time dual-loop tactics, adversarial safety critic rejection)

## Training Corpora & Zero-Leakage Guarantee
- **`v0.1` Corpus (`corpus_v01_manifest.json`):** `677` SFT rows + `169` verified DPO preference pairs.
- **`v0.2` Corpus (`corpus_manifest.json`):** `1,088` SFT rows + `352` verified DPO preference pairs (adds 18 live Godot 4.4.1 verified canonical scenes, 24 live Headless Chrome CDP verified compact HTML5 games, 6 Unity scenes, 8 Godot fault classes including inline constructors & missing `[gd_scene]` header, 6 Web fault classes, 106 non-eval Mistake Museum traps, and 283 Passport v3.2.0 traces).
- **Strict Zero-Leakage Blocklist:** All `21` `WishBench-QA v2` tasks and all `12` `WishBench-QA v3-heldout` tasks (`33` total slugs) are programmatically blocked during corpus generation and re-verified on every commit by `scripts/verify_gamecoder_repo.mjs` (`heldout_leaks=0`).

## Observed Training Metrics (Google Colab NVIDIA L4, `24 GB` VRAM)

| Checkpoint | SFT Loss | SFT Mean Token Acc | DPO Loss | DPO Reward Accuracy | DPO Reward Margin | GGUF `Q4_K_M` Size |
|---|---:|---:|---:|---:|---:|---:|
| `wishsmith-gamecoder:7b-v0.1` | 0.1581 | 98.15% | 0.1897 | 100.0% | +9.669 | 4.7 GB |
| `wishsmith-gamecoder:7b-v0.2` | 0.0388 (ep 2.54) | 97.75% | converged | — | — | 4.7 GB |
| `wishsmith-gamecoder:14b-v0.1` | 0.2388 | 97.34% | 0.3379 | 100.0% | +6.469 | 9.0 GB |
| `wishsmith-gamecoder:14b-v0.2` | 0.3152 | 96.94% | 0.2959 | 100.0% | +8.517 | 9.0 GB |

## Recommended Checkpoint Selection
- **Best overall 14B game engineer (`9.0 GB`):** **`wishsmith-gamecoder:14b-v0.1`** — `90.5%` on `WishBench-QA v2`, **#1 `+Diag` (`90.5%`)**, **first model ever to hit `8/8` (`100%`) on live Godot 4.4.1**, **`100/100` Track B Creation (`6/6`)**.
- **Best unseen-generalization 14B (`9.0 GB`):** **`wishsmith-gamecoder:14b-v0.2`** — **`75.0%` (`9/12`)** on brand-new unseen `WishBench-QA v3-heldout` (`3/4 = 75%` unseen Godot 4 vs `0/4` base `14B`), **`28/30` (`93.3%`, `14/14` spatial skills)** on Strict Zero-Fallback Passport.
- **Best laptop/edge 7B (`4.7 GB`):** **`wishsmith-gamecoder:7b-v0.2`** for creation & general play (`66.7%` Blind P@1, `83.3/100` Track B Creation, `66.7%` unseen `v3-heldout`, `754 ms` Strict Passport) or **`wishsmith-gamecoder:7b-v0.1`** for pure Godot 4 repair (`87.5%` Godot 4, `86.0` Track A QA, `29/30 = 96.7%` Strict Passport).

## Known Limitations
- `v0.2` dual-file Web training used a single script name (`game.js`), causing occasional filename substitution during multi-file `.js` repair (`broken.js`/`crash.js`); fixed in `scripts/train_gamecoder_colab.py` via 12 varied JS module names for `v0.3`.
- Training at `max_seq_len=2304` on 14B filtered out long multi-file repair examples; future iterations will use `max_seq_len >= 3072`.
- Models are intended for game engineering and local interactive co-play; always pair automated scene/world edits with deterministic verification (`wishsmith check` / `wishsmith heal`) and snapshot rollbacks (`wishsmith-passport`).
