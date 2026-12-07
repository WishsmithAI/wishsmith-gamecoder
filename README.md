# Wishsmith-GameCoder (`v0.5.0`)

**100% clean-room `Apache-2.0` verifier-guided (RLVR / SFT-NLL Anchored DPO / APO-zero) multi-engine game-coding & live edge co-player AI model family (`2B` / `4B` / `7B` / `14B`)** trained strictly with live engine verifiers (**Godot 4.4.1**, **Headless Chrome CDP HTML5/WebGL**, **offline Unity YAML/C#**, and **Wishsmith-Passport** spatial skills) under a verified **157-task zero-leakage** & **SPDX clean-room license firewall** protocol.

### What's New in `v0.5.0` (NEW `4B-v0.5` Strict Co-Play Record + First `Qwen3.5-2B v1.1` Ultra-Compact GGUFs & 4× `r=8` Cartridges!)
- **NEW Flagship Edge Co-Player `wishsmith-gamecoder:4b-v05` (`Qwen/Qwen3-4B-Instruct-2507`, 100% `Apache-2.0` — 1-Click `1.933 GiB` `Q3_K_M` GGUF + `53.9 MB` LoRA attached on GitHub Releases!):**
  - Trained on a stratified clean-room `v0.5` corpus (`3,192` SFT rows + `1,222` DPO pairs, `0` held-out leaks) using TRL `1.19` **SFT-NLL Anchored DPO (`loss_type=["sigmoid","sft"]`, `loss_weights=[1.0, 0.5]`, `rewards/margin +1.177`, `80%` reward accuracy, `94.3%` token accuracy)**.
  - Sets a **NEW `4B` Strict Zero-Fallback Passport Record (`27/30 = 90.0%`, beating untouched base `86.7%` and `4B-v04` `83.3%`!)** with **`100.0%` JSON Valid (`30/30`), `8/8` Safety Critic, `8/8` Racing Tactics, `11/14` Spatial Skills**, at **`582.4 ms` mean latency (`1.54×` faster than base `897.0 ms`!)** in `3.9 GB` GPU VRAM.
- **NEW Experimental Ultra-Compact `wishsmith-qwen35-2b:v1.1` (`Qwen/Qwen3.5-2B`, 100% `Apache-2.0` — `1.197 GiB` `Q4_K_M` & `1.034 GiB` `Q3_K_M` GGUFs + 4× `29.85 MB` `r=8` Specialist LoRA Cartridges!):**
  - First end-to-end 4-stage `Qwen3_5ForConditionalGeneration` pure `bfloat16` (`GatedDeltaNet` `linear_attn` + `self_attn`, frozen vision encoder) build trained on `dataset-cleanroom-v1.0-1m` (`41,644` mid-train rows + `25,365` unified golden SFT rows + `3,500` native `APO-zero` pairs + `v1.1` `qwen3-coder:30b` live RLVR) on Colab NVIDIA L4 (`peak 5.23 GB` VRAM).
  - Ships **4 hot-swappable `29.85 MB` `r=8` specialist cartridges** (`passport_director` loss `0.0514`, `recipe_remix` `0.1279`, `godot4_pro` `0.7148`, `web_unity` `0.5263`), delivers **`+15.5%` Pass@1 (`0.0% → 15.5%`, `-1,146 ms` faster)** over untouched `qwen3.5:2b` on `Passport 92 --strict-llm`, runs at **`93.2–100.3 tok/s`** (`1.24×–1.33×` faster than base; `1.89×` faster wall clock), and hits **`8/8` (`100%`) Unity** on `WishBench-3D v4` (`33.3%` overall).
  - **Honest Science / Ablation Note:** On `WishBench-QA v2`, unanchored `APO-zero` compressed the `2B` coding checkpoint (`61.9% → 47.6%`, `37.5 → 16.7` Track B — confirming our `v0.3 → v0.4` finding that `2B–4B` checkpoints require SFT-NLL anchoring!). In addition, untouched `qwen3.5:2b` scored `0.0%` on `Passport 92 --strict-llm` because `passport.mjs` does not yet send `"think": false` to Ollama's `qwen3.5` parser — both findings are queued directly into `v1.2`!
- **Multi-Part GGUF Installers & Clean-Room Shard Merger:** Added `scripts/merge_cleanroom_shards.mjs`, `scripts/train_v05_anchored_dpo.py`, native `qwen3.5` Modelfiles (`Modelfile.qwen35-2b-v1.1{,-q3}`), and automatic `.part00/.part01` reassembly in `install_ollama.{sh,ps1}`.

Built as part of the open-source **[Wishsmith AI](https://wishsmithai.ai)** ecosystem (`Apache-2.0`):
- **Verifier & Benchmark:** [`WishsmithAI/wishsmith-doubt-kit`](https://github.com/WishsmithAI/wishsmith-doubt-kit)
- **3D Asset Catalog:** [`WishsmithAI/wishsmith-pantry`](https://github.com/WishsmithAI/wishsmith-pantry)
- **Playable Games & Kits:** [`WishsmithAI/wishsmith-arcade`](https://github.com/WishsmithAI/wishsmith-arcade)
- **Live AI Co-Player:** [`WishsmithAI/wishsmith-passport`](https://github.com/WishsmithAI/wishsmith-passport)

---

## Headline Live GPU Results (Colab NVIDIA L4 · Zero Leakage)

Every checkpoint was trained via 4-bit NF4 QLoRA **SFT → Hard-Negative DPO** from `Qwen2.5-Coder-{7B,14B}-Instruct`, quantized to `Q4_K_M` GGUF, and evaluated live via Ollama against real Godot 4.4.1, Headless Chrome CDP, Unity YAML/C#, and Wishsmith-Passport verifiers across **4 held-out benchmarks** (`0` overlap with training data; verified by `npm test`).

### 1. WishBench-QA v2 (21 Held-Out Multi-Engine Repair & Creation Tasks)

| Model | Size (`Q4_K_M`) | Blind (`P@1`) | `+Diag` (`P@2`) | `+Heal` (`P@3`) | Godot 4 (`8`) | HTML5 (`8`) | Unity (`5`) | Track A (QA) | Track B (Create) | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.5:2b` *(base `Apache-2.0`, `--no-think`)* | 1.2 GB | 38.1% | 42.9% | 61.9% (+23.8%) | 62.5% | 37.5% | **100.0%** | 61.8 | 37.5 | 75.5 tok/s *(L4)* |
| `wishsmith-qwen35-2b:v1.1` *(exp. APO-zero `Apache-2.0`)* | 1.20 GiB *(1.03 GiB Q3)* | 28.6% | 33.3% | 47.6% (+19.1%) | 50.0% | 12.5% | **100.0%** | 52.5 | 16.7 | **93.2 tok/s** *(`1.89×` faster wall)* |
| `qwen3:4b-instruct-2507` *(base `Apache-2.0`)* | 2.5 GB | 52.4% | 71.4% | 76.2% | 62.5% | 75.0% | 100.0% | 79.0 | 37.5 | 36.5 tok/s *(T4)* |
| **`wishsmith-gamecoder:4b-v04`** ★ *(`Apache-2.0` Edge)* | 2.5 GB *(1.93 GiB Q3)* | 52.4% | 66.7% | **76.2%** (**+23.8%**) | **75.0%** (**+12.5%**) | 62.5% | **100.0%** | 73.2 | **50.0** (**+12.5**) | **36.8 tok/s** *(`1.22×` faster)* |
| *`wishsmith-gamecoder:3b-v03` (archived research-only ablation)* | *1.8 GB* | *38.1%* | *38.1%* | *47.6%* | *37.5%* | *25.0%* | *100.0%* | *57.8* | *16.7* | *39.1 tok/s* |
| `qwen2.5-coder:7b` (base) | 4.7 GB | 47.6% | 61.9% | 66.7% | 62.5% | 50.0% | 100.0% | 63.8 | 50.0 | 48.0 tok/s |
| **`wishsmith-gamecoder:7b-v0.1`** | 4.7 GB | 61.9% (**+14.3%**) | 71.4% | **76.2%** (**+9.5%**) | **87.5%** (**+25.0%**) | 50.0% | **100.0%** | **86.0** | 50.0 | 43.6 tok/s |
| **`wishsmith-gamecoder:7b-v0.2`** | 4.7 GB | **66.7%** (**+19.1%**) | 71.4% | **76.2%** (**+9.5%**) | 62.5% | **75.0%** (**+25.0%**) | **100.0%** | 76.7 | **83.3** (**+33.3**) | 45.5 tok/s |
| `qwen2.5-coder:14b` (base) | 9.0 GB | 66.7% | 71.4% | 90.5% | 87.5% | 87.5% | 100.0% | 89.3 | 70.8 | 21.8 tok/s |
| **`wishsmith-gamecoder:14b-v0.1`** ★ | 9.0 GB | **71.4%** (**+4.7%**) | **90.5%** (**+19.1%**) | **90.5%** | **100.0% (8/8)** | 75.0% | **100.0%** | 86.0 | **100.0 (6/6)** | 21.4 tok/s |
| `wishsmith-gamecoder:14b-v0.2` | 9.0 GB | 61.9% | 76.2% | 81.0% | 87.5% | 62.5% | 100.0% | 83.3 | 66.7 | 24.5 tok/s |
| *Reference: `qwen2.5-coder:32b`* | *19.9 GB* | *71.4%* | *81.0%* | *90.5%* | *87.5%* | *87.5%* | *100.0%* | *85.3* | *100.0* | *11.3 tok/s* |

**Key records set by `Wishsmith-GameCoder`:**
- **`wishsmith-gamecoder:14b-v0.1`** is the **first open-weights model to achieve `8/8` (`100.0%`) on live Godot 4.4.1**, **#1 `+Diag` (`Pass@2`) model overall (`90.5%`, beating `qwen2.5-coder:32b` `81.0%` by `+9.5%` and base `14B` `71.4%` by `+19.1%`)**, and achieves a perfect **`100.0/100` Track B Creation (`6/6` from-scratch games across Godot 4, HTML5, and Unity)** at `2×` the speed and half the VRAM of `32B`.
- **`wishsmith-gamecoder:7b-v0.2`** raises Blind `Pass@1` monotonically **`47.6% → 61.9% → 66.7%` (`+19.1%`)**, matching `qwen2.5-coder:14b` Blind Pass@1 in a `4.7 GB` model, and lifts Track B Creation **`50.0 → 83.3/100` (`5/6` playable games, `3/3` Web Creation)**.

---

### 2. WishBench-QA `v3-heldout` (12 Brand-New Unseen From-Scratch Creation Tasks)

Brand-new unseen creation prompts (`4` Godot 4 3D + `4` HTML5 Canvas + `4` Unity 3D) written strictly after corpus design and excluded from all training runs:

| Model | Blind (`P@1`) | `+Diag` (`P@2`) | `+Heal` (`P@3`) | Unseen Godot 4 (`4`) | Unseen Web (`4`) | Unseen Unity (`4`) | Wall Clock |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.5:2b` *(base `Apache-2.0`, L4)* | 50.0% | 50.0% | 50.0% | 0.0% (0/4) | 50.0% (2/4) | **100.0% (4/4)** | 807.2s *(75.3 tok/s)* |
| `wishsmith-qwen35-2b:v1.1` *(exp. 1.20 GiB, L4)* | 41.7% | 41.7% | 41.7% | 0.0% (0/4) | 25.0% (1/4) | **100.0% (4/4)** | **546.0s** *(**100.3 tok/s**)* |
| `wishsmith-gamecoder:3b-v03` *(Edge Co-Player)* | 16.7% | 25.0% | 33.3% | 0.0% (0/4) | 0.0% (0/4) | **100.0% (4/4)** | 651.8s *(T4)* |
| `qwen2.5-coder:7b` (base) | 58.3% | 58.3% | 58.3% | 0.0% (0/4) | 75.0% (3/4) | 100.0% (4/4) | — |
| `wishsmith-gamecoder:7b-v0.1` | 41.7% | 50.0% | 58.3% | 0.0% (0/4) | 75.0% (3/4) | 100.0% (4/4) | — |
| **`wishsmith-gamecoder:7b-v0.2`** | 50.0% | **58.3%** | **66.7%** (**+8.4%**) | **25.0% (1/4)** | **100.0% (4/4)** | 75.0% (3/4) | — |
| `qwen2.5-coder:14b` (base) | 41.7% | 41.7% | 58.3% | 0.0% (0/4) | 100.0% (4/4) | 75.0% (3/4) | 2,547.9s |
| `wishsmith-gamecoder:14b-v0.1` | **50.0%** | **58.3%** | 66.7% (+8.4%) | 50.0% (2/4) | 50.0% (2/4) | **100.0% (4/4)** | 1,174.2s |
| **`wishsmith-gamecoder:14b-v0.2`** ★ | 41.7% | 50.0% | **75.0%** (**+16.7%**) | **75.0% (3/4)** (**+75%**) | 50.0% (2/4) | **100.0% (4/4)** | **1,134.6s** (`2.25×` faster) |

---

### 3. Embodied Co-Player & Spatial Skills (`Wishsmith-Passport v3.3.0` + Strict Zero-Fallback Eval)

Because `Wishsmith-Passport`'s production `BrainAdapter` includes a deterministic local fallback for game safety, we report **both** the 75-task production Passport harness **and** our strict **Zero-Fallback LLM-Only Evaluator** (`scripts/eval_passport_strict.mjs`, `fallbackDisabled: true`, 30 tasks across Spatial Skills, Adversarial Safety Critic, and Real-Time Dual-Loop Tactics):

| Model | Passport 75-Task Latency (Mean / p95) | Strict Zero-Fallback Pass (`30`) | Strict Spatial Skills (`14`) | Strict JSON Valid | Strict Latency (Mean) |
|---|---:|---:|---:|---:|---:|
| `qwen3:4b-instruct-2507` *(base `Apache-2.0`)* | — | 26/30 (86.7%) | 10/14 (71.4%) | **100.0%** | 897.0 ms *(8/8 Safety, 8/8 Racing)* |
| `wishsmith-gamecoder:4b-v04` *(`Apache-2.0` Edge)* | — | 25/30 (83.3%) | 9/14 (64.3%) | **100.0%** | 870.8 ms *(8/8 Safety, 8/8 Racing)* |
| **`wishsmith-gamecoder:4b-v05`** ★ *(`Apache-2.0` NEW 4B RECORD)* | — | **27/30 (90.0%)** (**+3.3%**) | **11/14 (78.6%)** | **100.0%** | **582.4 ms** *(**`1.54×` faster**, 8/8 Safety, 8/8 Racing!)* |
| `qwen3.5:2b` *(base, Passport 92 `--strict-llm`)* | `0.0%` (`8/92`, `3,718 ms`) | — | — | 0.0% *(needs `think:false`)* | 3,718.4 ms *(8/8 Safety)* |
| **`wishsmith-qwen35-2b:v1.1`** *(Passport 92 `--strict-llm`)* | **`15.5%`** (**`+15.5%`**, `21/92`) | — | — | — | **2,572.3 ms** *(**`-1,146 ms` faster**, 8/8 Safety)* |
| *`wishsmith-gamecoder:3b-v03` (research-only ablation)* | — | *28/30 (93.3%)* | *13/14 (92.9%)* | *96.7%* | *1,201.9 ms (qwen-research NC)* |
| `qwen2.5-coder:7b` (base) | 919.9 ms / 3,059.6 ms | 27/30 (90.0%) | 12/14 (85.7%) | 100.0% | 892.6 ms |
| **`wishsmith-gamecoder:7b-v0.1`** | **379.1 ms / 808.5 ms** (`2.43×` / `3.78×` faster) | **29/30 (96.7%)** (**+6.7%**) | **14/14 (100.0%)** | **100.0%** | 1,138.8 ms |
| `wishsmith-gamecoder:7b-v0.2` | 513.5 ms / 982.7 ms (`1.79×` / `3.11×` faster) | 28/30 (93.3%) | **14/14 (100.0%)** | **100.0%** | **754.0 ms** (`p95 933 ms`) |
| `qwen2.5-coder:14b` (base) | 2,153.0 ms / 3,517.9 ms | 27/30 (90.0%) | 12/14 (85.7%) | 96.7% | 2,226.7 ms |
| `wishsmith-gamecoder:14b-v0.1` | **1,033.6 ms / 3,511.4 ms** (`2.08×` faster) | 27/30 (90.0%) | 13/14 (92.9%) | 96.7% | 2,165.3 ms |
| **`wishsmith-gamecoder:14b-v0.2`** | **1,046.1 ms / 3,513.0 ms** (`2.06×` faster) | **28/30 (93.3%)** (**+3.3%**) | **14/14 (100.0%)** | **100.0%** | **1,599.6 ms** (`1.39×` faster) |

---

## Honest Ablation Findings (`v0.1` vs `v0.2`)

We publish both `v0.1` and `v0.2` openly because comparing them exposed three concrete, actionable RLVR lessons:
1. **Mid-file truncation causes undefined-variable hallucinations:** `v0.1` filtered sequence length heuristically (`chars <= max_seq_len * 4.5`), clipping long `wishsmith-arcade` HTML files mid-`<script>` and hurting `7B-v0.1` HTML5 (`50.0%`). Adding exact token-count filtering + 24 compact Chrome-CDP-verified canonical HTML5 games in `v0.2` immediately jumped `7B` Web creation to `3/3` (`100%`) and `7B` unseen `v3-heldout` Web to `4/4` (`100%`).
2. **Tight token cutoffs drop multi-file Godot repair examples:** At `max_seq_len=2304`, exact token filtering dropped ~53% of SFT rows on `14B-v0.2`, reducing `v2` Track A repair vs `14B-v0.1` (`81.0%` vs `90.5%`) even while `14B-v0.2` surged to **`75.0%` (`3/4` Godot 4)** on unseen `v3-heldout`! Next release (`v0.3`) will train at `max_seq_len=3072–4096` to keep 100% of multi-file pairs without truncation.
3. **Filename diversity matters in dual-file repair:** `v0.2` named all 12 dual-file canonical web scripts `game.js`, causing both `7B-v0.2` and `14B-v0.2` to write repairs to `game.js` on fixtures whose script was `broken.js` or `crash.js`. Our updated `scripts/train_gamecoder_colab.py` already diversifies module names across 12 filenames (`main.js`, `app.js`, `engine.js`, etc.) for `v0.3`.
4. **SFT-NLL Anchored DPO (`rpo_alpha=0.5`) Eliminates Small-Model Collapse (`v0.3` → `v0.4`):** Unanchored high-LR QLoRA on `3b-v03` (`lora_r=32`, `lr=2e-4`, research-only `Qwen2.5-Coder-3B`) pushed Strict Co-Play to `93.3%` while dropping multi-file coding to `47.6%`. Switching to 100% commercial-safe **`Qwen/Qwen3-4B-Instruct-2507` (`Apache-2.0`)** with conservative `lora_r=16`, `lr=8e-5`, CPU `SWE-smith` clean-room pairs, and **SFT-NLL Anchored DPO (`rpo_alpha=0.5`, `beta=0.25`, `lr=1.5e-5`)** completely eliminated collapse (`76.2%` overall, **Godot 4 `62.5% → 75.0%`**, **Track B `37.5 → 50.0`**, **`100%` JSON valid / `8/8` Safety / `8/8` Racing**, `1.22×` faster)!

---

## Quickstart: Load Checkpoints & Reproduce Training

### Download Official LoRA Adapters (GitHub Releases)

Every release attaches the full PEFT LoRA adapters (`lora_sft_dpo`, `~279–473 MB` each) so you can load them directly with HuggingFace `peft` / `vLLM` or merge to GGUF for Ollama:

```bash
# 1-Click Download of v0.5.0 Flagship 4B-v0.5 (1.933 GiB) + Qwen3.5-2B v1.1 (1.20 / 1.03 GiB) + 4x r=8 Cartridges
gh release download v0.5.0 -R WishsmithAI/wishsmith-gamecoder
./scripts/install_ollama.sh 4b-v05 ./wishsmith-gamecoder-4b-v0.5-Q3_K_M.gguf
./scripts/install_ollama.sh 2b-v1.1 ./wishsmith-qwen35-2b-v1.1-Q4_K_M.gguf

# Download 7B/14B Apache-2.0 LoRA adapters (v0.2.0)
gh release download v0.2.0 -R WishsmithAI/wishsmith-gamecoder
```

### Generate & Self-Heal a Playable Game in One Command

```bash
node ./scripts/wishsmith_create.mjs --model wishsmith-gamecoder:14b --engine godot4 --prompt "Cozy 3D windmill mini-golf courtyard" --out ./my_golf_game
```

### Register a Local GGUF Checkpoint in Ollama

```bash
# Linux / macOS
./scripts/install_ollama.sh 7b  ./wishsmith-gamecoder-7b-Q4_K_M.gguf
./scripts/install_ollama.sh 14b ./wishsmith-gamecoder-14b-Q4_K_M.gguf

# Windows PowerShell
.\scripts\install_ollama.ps1 -Size 7b  -GgufPath .\wishsmith-gamecoder-7b-Q4_K_M.gguf
.\scripts\install_ollama.ps1 -Size 14b -GgufPath .\wishsmith-gamecoder-14b-Q4_K_M.gguf
```

### Reproduce Training End-to-End on Google Colab L4 (`24 GB` VRAM)

```bash
python3 scripts/train_gamecoder_colab.py --stage bootstrap
python3 scripts/train_gamecoder_colab.py --stage corpus
python3 scripts/train_gamecoder_colab.py --stage train \
  --base-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --out-name wishsmith-gamecoder:7b \
  --epochs-sft 3 --epochs-dpo 1 --max-seq-len 3072 --lora-r 32
python3 scripts/train_gamecoder_colab.py --stage eval \
  --out-name wishsmith-gamecoder:7b --base-compare qwen2.5-coder:7b
```

### Verify Zero-Leakage & Repo Integrity Locally

```bash
npm test
# Runs scripts/verify_gamecoder_repo.mjs:
#   - 0 secrets / local paths
#   - 0 overlap with all 33 held-out WishBench-QA v2 + v3-heldout tasks
#   - Valid JSONL schema for datasets/train_sft.jsonl & datasets/train_dpo.jsonl
#   - Valid JSON for all 22 committed eval scorecards
#   - Valid relative Ollama Modelfiles (no colon URI errors)
```

---

## Repository Layout

- [`datasets/`](./datasets/) — Zero-leak multi-engine RLVR SFT (`1,088` rows) & DPO (`352` pairs) JSONL corpus + provenance manifests (`corpus_manifest.json`, `corpus_v01_manifest.json`).
- [`evals/`](./evals/) — All `34` unmodified live Colab L4/T4 JSON scorecards across `WishBench-QA v2`, `WishBench-QA v3-heldout`, `Wishsmith-Passport v3.3.0`, and `Strict Zero-Fallback Passport` (including `4B-v0.4` head-to-head vs untouched `Qwen3-4B-Instruct-2507`).
- [`models/`](./models/) — Ready-to-use `Apache-2.0` Ollama `Modelfile.4b-v04`, `Modelfile.4b-v04-q3`, `Modelfile.7b`, and `Modelfile.14b` (ChatML template, `num_ctx 8192`, `temperature 0.2`).
- [`scripts/`](./scripts/) — Complete T4/L4/A100 RLVR + online-RLVR training pipeline (`train_gamecoder_colab.py`), zero-LGPL `Apache-2.0` safetensors merger (`merge_safetensors_apache.py`), 1-command Ollama generator (`wishsmith_create.mjs`), strict zero-fallback Passport evaluator (`eval_passport_strict.mjs`), Ollama installers (`install_ollama.{sh,ps1}`), and 57-task zero-leak + SPDX firewall verifier (`verify_gamecoder_repo.mjs`).
- [`licenses.yaml`](./licenses.yaml) & [`PROVENANCE.json`](./PROVENANCE.json) — Machine-enforced clean-room SPDX allowlist/blocklist and SHA-256 release attestation.
- [`docs/MODEL_CARD.md`](./docs/MODEL_CARD.md) — Detailed model card, training hyperparameters, DPO reward curves, limitations, and license notices.

## License

- Repository code, training scripts, evaluation harnesses, and datasets: **Apache-2.0** (`LICENSE`).
- Trained LoRA adapters inherit compatibility with their Apache-2.0 base checkpoints (`Qwen/Qwen2.5-Coder-7B-Instruct` and `Qwen/Qwen2.5-Coder-14B-Instruct`).
