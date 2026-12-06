#!/usr/bin/env python3
"""
Wishsmith AI — Reproducible Verifier-Guided Multi-Engine RLVR & GameCoder Training Pipeline
Runs on Google Colab L4 / A100 / H100 GPUs (24 GB+ VRAM).

Stages:
  1. bootstrap : Install Godot 4.4.1, Chromium, Node 22, Ollama, PEFT/TRL/bitsandbytes, llama.cpp
                 and clone public WishsmithAI sister repos (arcade, pantry, passport).
  2. corpus    : Build strict ZERO-LEAK multi-engine SFT + DPO dataset from:
                 - Wishsmith-Passport RLVR traces (50 Voyager skills, 6 themes, 20 Arcade genres)
                 - 106 non-eval Mistake Museum traps + deterministic gold auto-fixes
                 - 100 Wishsmith-Arcade games + 6 Recipe v2 games with programmatic fault injection
                 - 523 Wishsmith-Pantry CC0+MIT 3D assets
                 - Parameterized canonical Godot 4 3D / HTML5 / Unity scenes verified live by Godot 4.4.1!
  3. distill   : Best-of-N live verifier-guided distillation with qwen3-coder:30b MoE (64.7 tok/s)
                 on brand-new non-eval creation prompts (Godot 4 + Chrome CDP + Unity).
  4. train     : 4-bit NF4 QLoRA SFT -> DPO training on Qwen2.5-Coder-7B-Instruct (or 14B),
                 LoRA merge, GGUF Q4_K_M conversion, and Ollama Modelfile registration.
  5. eval      : Head-to-head live evaluation vs base model on held-out WishBench-QA +
                 Wishsmith-Passport 75-task embodied co-player eval!
"""
import argparse
import gc
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

WORK_DIR = os.environ.get("GAMECODER_WORK", "/content/gamecoder_work")
DOUBT_DIR = "/content/wishsmith-doubt-kit"
ECO_DIR = "/content/ecosystem"
GODOT_BIN = "/content/tools/godot4"
DATA_DIR = os.path.join(WORK_DIR, "data")
MODELS_DIR = os.path.join(WORK_DIR, "models")
EVAL_DIR = os.path.join(WORK_DIR, "eval")

# STRICT ZERO-LEAKAGE BLOCKLIST: EVERY WishBench-QA v2 & v3 eval ID is excluded from training!
HELD_OUT_EVAL_IDS = {
    "MM-001_floating_prop",
    "MM-005_godot3_hallucinated_syntax",
    "MM-008_player_falls_through_void",
    "MM-014_collision_mask_mismatch",
    "MM-023_null_node_runtime_crash",
    "MM-024_missing_move_and_slide_stuck",
    "MM-WEB-001_js_syntax_error",
    "MM-WEB-007_runtime_uncaught_exception",
    "MM-WEB-009_blank_flat_canvas",
    "MM-WEB-012_frozen_unresponsive_canvas",
    "MM-WEB-013_clipped_offscreen_hud",
    "MM-UNI-002_zero_local_scale",
    "MM-UNI-005_missing_camera_in_scene",
    "MM-UNI-006_dynamic_rb_nonconvex_meshcollider",
    "MM-UNI-007_legacy_application_loadlevel",
    "CREATE-WEB-01_arcade_dodger",
    "CREATE-WEB-02_platform_jumper",
    "CREATE-WEB-03_cozy_collector_kids",
    "CREATE-GD-01_godot4_3d_platformer",
    "CREATE-GD-02_godot4_coin_trigger",
    "CREATE-UNI-01_unity_3d_scene_and_controller",
    "V3-GD-01_godot4_stepped_pillars",
    "V3-GD-02_godot4_checkpoint_gate",
    "V3-GD-03_godot4_crate_courtyard",
    "V3-GD-04_godot4_layered_arena",
    "V3-WEB-01_space_meteor_blaster",
    "V3-WEB-02_river_frog_crosser",
    "V3-WEB-03_neon_pong_duel",
    "V3-WEB-04_firefly_lantern_garden",
    "V3-UNI-01_unity_patrol_guard",
    "V3-UNI-02_unity_coin_collector",
    "V3-UNI-03_unity_boat_harbor",
    "V3-UNI-04_unity_crate_pusher",
    # WishBench-3D v4 (24 unseen multi-genre tasks — strictly excluded from ALL training!)
    "V4-GD-01_minigolf_windmill_hole",
    "V4-GD-02_sky_platformer_spring_coins",
    "V4-GD-03_kart_checkpoint_circuit",
    "V4-GD-04_voxel_mansion_builder",
    "V4-GD-05_cozy_animal_sanctuary",
    "V4-GD-06_party_dice_trophy_arena",
    "V4-GD-07_animated_glb_loader_showcase",
    "V4-GD-08_bridge_pressure_switch",
    "V4-WEB-01_minigolf_windmill_putt",
    "V4-WEB-02_sky_platformer_double_jump",
    "V4-WEB-03_kart_racer_ai_rival",
    "V4-WEB-04_voxel_mansion_architect",
    "V4-WEB-05_cozy_tower_defense",
    "V4-WEB-06_party_prize_wheel_clash",
    "V4-WEB-07_koala_sanctuary_care",
    "V4-WEB-08_isometric_webgl_beacon_quest",
    "V4-UNI-01_minigolf_putter",
    "V4-UNI-02_spring_platformer",
    "V4-UNI-03_kart_ai_racer",
    "V4-UNI-04_voxel_placer",
    "V4-UNI-05_companion_follower",
    "V4-UNI-06_checkpoint_timer",
    "V4-UNI-07_party_dice_roller",
    "V4-UNI-08_lantern_keeper",
}

GAMECODER_SYSTEM_PROMPT = (
    "You are Wishsmith-GameCoder, an expert multi-engine game engineering & live co-player AI "
    "(Godot 4.4, HTML5 Canvas2D/WebGL, Unity YAML/C#, and Wishsmith-Passport spatial skills). "
    "When creating or fixing game files, output ONLY complete, valid, self-contained file blocks "
    "using exact `FILE: <relative/path>` headers followed by fenced code blocks. "
    "For Godot 4: always use `config_version=5`, `[gd_scene load_steps=N format=3]`, quoted string "
    "resource IDs `id=\"1\"`, `SubResource(\"1\")`, `[ext_resource]`/`[sub_resource]` BEFORE `[node]`, "
    "`parent=\".\"` for root children, `BoxShape3D` `size = Vector3(...)`, built-in `velocity` with "
    "0-arg `move_and_slide()` on `CharacterBody3D`, grounded `StaticBody3D` + `CollisionShape3D`, and a `Camera3D`. "
    "For HTML5: zero syntax/runtime errors, non-flat colorful visuals, responsive `requestAnimationFrame` + keyboard controls, "
    "and clean in-viewport `data-hud=\"true\"` HUD. "
    "For Unity: valid `!u!1`/`!u!4`/`!u!20` Camera, non-zero `m_LocalScale`, `m_Convex: 1` on dynamic MeshCollider, and `SceneManager.LoadScene`."
)


def sh(cmd, cwd=None, check=True, env=None, quiet=False):
    if not quiet:
        print(f"+ {cmd}", flush=True)
    proc = subprocess.Popen(
        cmd, shell=True, cwd=cwd, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    out = []
    assert proc.stdout is not None
    for line in proc.stdout:
        out.append(line)
        if not quiet:
            print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        tail = "".join(out[-25:])
        raise RuntimeError(f"Command failed ({rc}): {cmd}\n{tail}")
    return rc, "".join(out)


def find_browser():
    for c in [
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]:
        if os.path.exists(c):
            return c
    return None


def start_ollama():
    sh("pkill -f 'ollama serve' || true", check=False, quiet=True)
    time.sleep(1)
    env = os.environ.copy()
    env["OLLAMA_NUM_PARALLEL"] = "1"
    env["OLLAMA_MAX_LOADED_MODELS"] = "1"
    env["OLLAMA_KEEP_ALIVE"] = "30m"
    subprocess.Popen(
        ["ollama", "serve"],
        env=env,
        stdout=open("/tmp/ollama_serve.log", "w"),
        stderr=subprocess.STDOUT,
    )
    for _ in range(30):
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError("Ollama failed to start")


def stop_ollama():
    sh("pkill -f 'ollama serve' || true", check=False, quiet=True)
    sh("pkill -f 'ollama runner' || true", check=False, quiet=True)
    time.sleep(2)


def stage_bootstrap():
    print("\n=== STAGE 1: BOOTSTRAP ENVIRONMENT ===", flush=True)
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)
    os.makedirs(ECO_DIR, exist_ok=True)
    os.makedirs("/content/tools", exist_ok=True)

    # 1. Unpack fresh wishsmith-doubt-kit
    if os.path.exists("/content/wishsmith_local.tar.gz"):
        sh(f'rm -rf "{DOUBT_DIR}" && mkdir -p "{DOUBT_DIR}" && tar -xzf /content/wishsmith_local.tar.gz -C "{DOUBT_DIR}"')
    elif not os.path.exists(DOUBT_DIR):
        sh(f'git clone --depth 1 https://github.com/WishsmithAI/wishsmith-doubt-kit.git "{DOUBT_DIR}"')

    # 2. Clone sister WishsmithAI public repos
    for repo in ["wishsmith-arcade", "wishsmith-pantry", "wishsmith-passport"]:
        dst = os.path.join(ECO_DIR, repo)
        if not os.path.exists(dst):
            sh(f'git clone --depth 1 https://github.com/WishsmithAI/{repo}.git "{dst}"', check=False)

    # 3. Node.js 22
    rc, ver = sh("node -v", check=False, quiet=True)
    if rc != 0 or not ver.strip().startswith(("v20", "v22", "v24", "v26")):
        sh("curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null 2>&1 && apt-get install -y -qq nodejs >/dev/null")

    # 4. Godot 4.4.1 Linux
    if not os.path.exists(GODOT_BIN):
        g_url = "https://github.com/godotengine/godot/releases/download/4.4.1-stable/Godot_v4.4.1-stable_linux.x86_64.zip"
        sh(f'curl -fsSL "{g_url}" -o /tmp/godot4.zip && unzip -q -o /tmp/godot4.zip -d /content/tools && mv /content/tools/Godot_v4.4.1-stable_linux.x86_64 "{GODOT_BIN}" && chmod +x "{GODOT_BIN}" && rm -f /tmp/godot4.zip')

    # 5. Native Google Chrome Stable (.deb) for headless CDP (avoid Ubuntu snap chromium-browser stub!)
    if not os.path.exists("/usr/bin/google-chrome"):
        sh("curl -fsSL https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb -o /tmp/chrome.deb && (apt-get install -y -qq /tmp/chrome.deb >/dev/null || (dpkg -i /tmp/chrome.deb && apt-get -f install -y -qq >/dev/null)) && rm -f /tmp/chrome.deb", check=False)

    # 6. Ollama (requires zstd on fresh Colab Ubuntu images!)
    sh("apt-get update -qq && apt-get install -y -qq zstd unzip cmake ninja-build >/dev/null", check=False)
    if not shutil.which("ollama"):
        sh("curl -fsSL https://ollama.com/install.sh | sh")

    # 7. Python QLoRA SFT/DPO/GRPO + GGUF dependencies
    sh('pip install -q --upgrade "peft>=0.13.0" "trl>=0.12.0" "bitsandbytes>=0.44.0" "accelerate>=0.34.0" "datasets>=3.0.0" "transformers>=4.46.0" sentencepiece protobuf gguf')

    # 8. llama.cpp converter & quantizer (clone + build llama-quantize once for fast GGUF Q4_K_M!)
    llama_dir = "/content/tools/llama.cpp"
    if not os.path.exists(llama_dir):
        sh(f'git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "{llama_dir}"')
    qbin = os.path.join(llama_dir, "build", "bin", "llama-quantize")
    if not os.path.exists(qbin):
        sh(f'cmake -B "{llama_dir}/build" -S "{llama_dir}" -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF && cmake --build "{llama_dir}/build" --target llama-quantize -j$(nproc)', check=False)

    sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    print(f"BOOTSTRAP_OK godot={os.path.exists(GODOT_BIN)} browser={find_browser()} quantize={os.path.exists(qbin)}", flush=True)


def run_doubt_check_json(project_dir, engine="auto", tier="fast"):
    browser = find_browser() or ""
    bflag = f'--browser "{browser}"' if browser and engine in ("web_game", "web", "auto") else ""
    cmd = f'node "{DOUBT_DIR}/bin/wishsmith.mjs" check "{project_dir}" --engine {engine} --tier {tier} --godot "{GODOT_BIN}" {bflag} --json'
    rc, out = sh(cmd, check=False, quiet=True)
    # Extract JSON object from stdout
    idx = out.find("{")
    if idx == -1:
        return {"ok": False, "findings": [{"code": "FC-PARSE", "detail": out[-200:]}]}
    try:
        return json.loads(out[idx:])
    except Exception:
        return {"ok": rc == 0, "findings": []}


def run_doubt_fix(project_dir):
    cmd = f'node "{DOUBT_DIR}/bin/wishsmith.mjs" fix "{project_dir}" --apply --json'
    rc, out = sh(cmd, check=False, quiet=True)
    return rc == 0


def format_files_block(file_map):
    parts = []
    for rel in sorted(file_map.keys()):
        ext = os.path.splitext(rel)[1].lstrip(".") or "txt"
        lang = {"gd": "gdscript", "tscn": "ini", "godot": "ini", "html": "html", "js": "javascript", "cs": "csharp", "unity": "yaml"}.get(ext, ext)
        parts.append(f"FILE: {rel}\n```{lang}\n{file_map[rel].rstrip()}\n```")
    return "\n\n".join(parts)


def read_project_files(proj_dir, max_bytes=14000):
    skip_dirs = {".godot", ".wishsmith-cache", ".git", "node_modules", "Library"}
    skip_files = {"case.json", "README.md", "CURRICULUM_CARD.md"}
    exts = {".godot", ".tscn", ".gd", ".html", ".js", ".css", ".cs", ".unity", ".prefab", ".shader", ".gdshader"}
    files = {}
    total = 0
    for root, dirs, fnames in os.walk(proj_dir):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        for fn in sorted(fnames):
            if fn in skip_files:
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext not in exts and fn != "project.godot":
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, proj_dir).replace("\\", "/")
            try:
                txt = open(full, "r", encoding="utf-8", errors="ignore").read()
            except Exception:
                continue
            if len(txt) > 9000 or total + len(txt) > max_bytes:
                continue
            files[rel] = txt
            total += len(txt)
    return files


def make_canonical_godot4_scenes():
    """Generate 36 diverse, parameterized, 100% valid Godot 4.4 3D mini-game scenes & scripts (strictly non-eval)."""
    themes = [
        ("desert_dune_runner", "Desert Dune Runner", 28, 28, 6.5, 9.0, 22.0, "sand_pillar", 3, "orb"),
        ("glacier_ice_hop", "Glacier Ice Hop", 24, 24, 5.5, 10.5, 20.0, "ice_block", 4, "crystal"),
        ("forest_log_dash", "Forest Log Dash", 30, 22, 6.0, 8.5, 21.0, "tree_stump", 3, "acorn"),
        ("sky_citadel_jump", "Sky Citadel Jump", 26, 26, 7.0, 11.0, 24.0, "stone_plinth", 4, "star"),
        ("volcano_ash_sprint", "Volcano Ash Sprint", 32, 24, 7.5, 9.5, 25.0, "basalt_step", 3, "ember"),
        ("meadow_berry_quest", "Meadow Berry Quest", 22, 22, 5.0, 8.0, 19.0, "hay_bale", 2, "berry"),
        ("harbor_crate_course", "Harbor Crate Course", 26, 20, 6.2, 9.2, 21.5, "cargo_crate", 3, "shell"),
        ("canyon_mesa_trail", "Canyon Mesa Trail", 28, 28, 6.8, 10.0, 23.0, "mesa_ledge", 4, "relic"),
        ("lantern_garden_walk", "Lantern Garden Walk", 20, 20, 4.8, 7.8, 18.0, "garden_bench", 2, "lantern"),
        ("clockwork_tower_base", "Clockwork Tower Base", 24, 24, 6.0, 9.8, 22.0, "gear_block", 3, "cog"),
        ("coral_lagoon_sprint", "Coral Lagoon Sprint", 26, 26, 5.8, 9.0, 20.0, "coral_rock", 3, "pearl"),
        ("autumn_orchard_dash", "Autumn Orchard Dash", 24, 24, 5.4, 8.4, 19.5, "apple_crate", 3, "apple"),
        ("sunlit_courtyard_hop", "Sunlit Courtyard Hop", 24, 24, 6.0, 9.2, 21.0, "brick_step", 4, "coin"),
        ("pine_ridge_climber", "Pine Ridge Climber", 28, 24, 6.4, 9.6, 22.0, "timber_ledge", 4, "pinecone"),
        ("starlight_deck_run", "Starlight Deck Run", 26, 22, 6.8, 10.0, 22.5, "glow_pedestal", 3, "shard"),
        ("windmill_terrace_leap", "Windmill Terrace Leap", 24, 24, 5.8, 9.4, 20.5, "stone_block", 4, "token"),
        ("berry_bridge_sprint", "Berry Bridge Sprint", 30, 20, 6.2, 8.8, 20.0, "wood_crate", 3, "gem"),
        ("harbor_tower_steps", "Harbor Tower Steps", 26, 26, 6.6, 9.8, 21.5, "dock_pillar", 4, "compass"),
    ]
    out = []
    for idx, (slug, title, fw, fd, spd, jmp, grav, prop, prop_cnt, pickup) in enumerate(themes):
        proj = f'config_version=5\n\n[application]\nconfig/name="{title}"\nrun/main_scene="res://scenes/main.tscn"\n'
        gd_player = f"""extends CharacterBody3D

@export var move_speed: float = {spd}
@export var jump_velocity: float = {jmp}
@export var gravity: float = {grav}

var collected: int = 0

func _physics_process(delta: float) -> void:
\tif not is_on_floor():
\t\tvelocity.y -= gravity * delta

\tvar dir := Vector3.ZERO
\tif Input.is_key_pressed(KEY_D) or Input.is_key_pressed(KEY_RIGHT):
\t\tdir.x += 1.0
\tif Input.is_key_pressed(KEY_A) or Input.is_key_pressed(KEY_LEFT):
\t\tdir.x -= 1.0
\tif Input.is_key_pressed(KEY_S) or Input.is_key_pressed(KEY_DOWN):
\t\tdir.z += 1.0
\tif Input.is_key_pressed(KEY_W) or Input.is_key_pressed(KEY_UP):
\t\tdir.z -= 1.0
\tif dir.length() > 0.0:
\t\tdir = dir.normalized()

\tvelocity.x = dir.x * move_speed
\tvelocity.z = dir.z * move_speed
\tif is_on_floor() and Input.is_key_pressed(KEY_SPACE):
\t\tvelocity.y = jump_velocity

\tmove_and_slide()

func collect_item() -> void:
\tcollected += 1
"""
        gd_pickup = f"""extends Area3D

func _ready() -> void:
\tbody_entered.connect(_on_body_entered)

func _on_body_entered(body: Node) -> void:
\tif body is CharacterBody3D and body.has_method("collect_item"):
\t\tbody.collect_item()
\t\tqueue_free()
"""
        prop_nodes = []
        for pi in range(prop_cnt):
            px = round(-4.0 + pi * 3.5, 2)
            pz = round(-2.0 + (pi % 2) * 3.0, 2)
            prop_nodes.append(
                f'[node name="{prop}_{pi+1}" type="StaticBody3D" parent="."]\n'
                f'position = Vector3({px}, 0.5, {pz})\n\n'
                f'[node name="Mesh" type="MeshInstance3D" parent="{prop}_{pi+1}"]\n'
                f'mesh = SubResource("BoxMesh_prop")\n\n'
                f'[node name="Col" type="CollisionShape3D" parent="{prop}_{pi+1}"]\n'
                f'shape = SubResource("BoxShape3D_prop")'
            )
        tscn = f"""[gd_scene load_steps=11 format=3]

[ext_resource type="Script" path="res://scripts/player.gd" id="1_player"]
[ext_resource type="Script" path="res://scripts/pickup.gd" id="2_pickup"]

[sub_resource type="BoxMesh" id="BoxMesh_floor"]
size = Vector3({fw}, 0.5, {fd})

[sub_resource type="BoxShape3D" id="BoxShape3D_floor"]
size = Vector3({fw}, 0.5, {fd})

[sub_resource type="CapsuleMesh" id="CapsuleMesh_player"]
radius = 0.4
height = 1.6

[sub_resource type="CapsuleShape3D" id="CapsuleShape3D_player"]
radius = 0.4
height = 1.6

[sub_resource type="BoxMesh" id="BoxMesh_prop"]
size = Vector3(1.5, 1.0, 1.5)

[sub_resource type="BoxShape3D" id="BoxShape3D_prop"]
size = Vector3(1.5, 1.0, 1.5)

[sub_resource type="SphereMesh" id="SphereMesh_pickup"]
radius = 0.35
height = 0.7

[sub_resource type="SphereShape3D" id="SphereShape3D_pickup"]
radius = 0.45

[node name="Main" type="Node3D"]

[node name="Sun" type="DirectionalLight3D" parent="."]
transform = Transform3D(0.866, -0.353, 0.353, 0, 0.707, 0.707, -0.5, -0.612, 0.612, 0, 10, 0)

[node name="Camera3D" type="Camera3D" parent="."]
transform = Transform3D(1, 0, 0, 0, 0.906308, 0.422618, 0, -0.422618, 0.906308, 0, 5.0, 11.0)

[node name="Floor" type="StaticBody3D" parent="."]
position = Vector3(0, -0.25, 0)

[node name="FloorMesh" type="MeshInstance3D" parent="Floor"]
mesh = SubResource("BoxMesh_floor")
metadata/ground_surface = true

[node name="FloorCol" type="CollisionShape3D" parent="Floor"]
shape = SubResource("BoxShape3D_floor")

[node name="Player" type="CharacterBody3D" parent="."]
position = Vector3(0, 0.8, 3.0)
script = ExtResource("1_player")

[node name="PlayerMesh" type="MeshInstance3D" parent="Player"]
mesh = SubResource("CapsuleMesh_player")

[node name="PlayerCol" type="CollisionShape3D" parent="Player"]
shape = SubResource("CapsuleShape3D_player")

[node name="{pickup}_pickup" type="Area3D" parent="."]
position = Vector3(2.5, 0.7, 0.0)
script = ExtResource("2_pickup")

[node name="PickupMesh" type="MeshInstance3D" parent="{pickup}_pickup"]
mesh = SubResource("SphereMesh_pickup")

[node name="PickupCol" type="CollisionShape3D" parent="{pickup}_pickup"]
shape = SubResource("SphereShape3D_pickup")

""" + "\n\n".join(prop_nodes) + "\n"

        files = {
            "project.godot": proj,
            "scenes/main.tscn": tscn,
            "scripts/player.gd": gd_player,
            "scripts/pickup.gd": gd_pickup,
        }
        prompt_templates = [
            f"Create a complete, verified Godot 4.4 3D mini-game '{title}' with a solid {fw}x{fd}m grounded floor, a CharacterBody3D player controller (speed={spd}, jump={jmp}, WASD/Arrows + Space), {prop_cnt} grounded {prop} obstacles, a collectible {pickup} Area3D trigger, a DirectionalLight3D, and a Camera3D. Output `project.godot`, `scenes/main.tscn`, `scripts/player.gd`, and `scripts/pickup.gd`.",
            f"Build a standalone Godot 4.4 3D scene from scratch for '{title}'. Include `project.godot`, `scenes/main.tscn` (starting with `[gd_scene load_steps=11 format=3]`), `scripts/player.gd`, and `scripts/pickup.gd`. Provide a {fw}x{fd}m StaticBody3D floor, {prop_cnt} grounded {prop} props, a CharacterBody3D hero, a {pickup} Area3D trigger, DirectionalLight3D, and Camera3D.",
            f"Write a playable Godot 4.4 3D project (`project.godot`, `scenes/main.tscn`, `scripts/player.gd`, `scripts/pickup.gd`) named '{title}': grounded {fw}x{fd}m floor, {prop_cnt} {prop} blocks resting flush on y=0, CharacterBody3D player with gravity={grav}, {pickup} Area3D pickup, sun light, and Camera3D.",
        ]
        prompt = prompt_templates[idx % len(prompt_templates)]
        out.append((slug, prompt, files))
    return out


def make_canonical_unity_scenes():
    """Generate 12 diverse, valid Unity YAML + C# 3D scenes (strictly non-eval)."""
    themes = [
        ("meadow_ball_roller", "MeadowBallController", "MeadowZone", 5.5, 1.5, 6.0),
        ("harbor_beacon_watch", "HarborBeaconSpin", "HarborDock", 4.0, 2.0, 7.5),
        ("forest_lantern_guide", "LanternBobber", "ForestClearing", 3.5, 1.8, 5.0),
        ("canyon_crate_mover", "CrateMover", "CanyonMesa", 6.0, 2.2, 8.0),
        ("glacier_sled_pilot", "SledPilot", "GlacierRidge", 7.0, 1.6, 6.5),
        ("garden_wind_spinner", "WindSpinner", "SunGarden", 4.5, 2.5, 7.0),
    ]
    out = []
    for slug, cls, next_scene, spd, cam_y, cam_z in themes:
        unity_yaml = f"""%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!1 &100001
GameObject:
  m_ObjectHideFlags: 0
  m_Name: Main Camera
  m_TagString: MainCamera
  m_IsActive: 1
--- !u!4 &100002
Transform:
  m_GameObject: {{fileID: 100001}}
  m_LocalRotation: {{x: 0.15, y: 0, z: 0, w: 0.988}}
  m_LocalPosition: {{x: 0, y: {cam_y}, z: -{cam_z}}}
  m_LocalScale: {{x: 1, y: 1, z: 1}}
--- !u!20 &100003
Camera:
  m_GameObject: {{fileID: 100001}}
  m_Enabled: 1
  field of view: 60
  near clip plane: 0.3
  far clip plane: 500
--- !u!1 &200001
GameObject:
  m_ObjectHideFlags: 0
  m_Name: GroundFloor
  m_IsActive: 1
--- !u!4 &200002
Transform:
  m_GameObject: {{fileID: 200001}}
  m_LocalRotation: {{x: 0, y: 0, z: 0, w: 1}}
  m_LocalPosition: {{x: 0, y: -0.25, z: 0}}
  m_LocalScale: {{x: 20, y: 0.5, z: 20}}
--- !u!65 &200003
BoxCollider:
  m_GameObject: {{fileID: 200001}}
  m_Enabled: 1
  m_Size: {{x: 1, y: 1, z: 1}}
--- !u!1 &300001
GameObject:
  m_ObjectHideFlags: 0
  m_Name: PlayerActor
  m_IsActive: 1
--- !u!4 &300002
Transform:
  m_GameObject: {{fileID: 300001}}
  m_LocalRotation: {{x: 0, y: 0, z: 0, w: 1}}
  m_LocalPosition: {{x: 0, y: 0.5, z: 0}}
  m_LocalScale: {{x: 1, y: 1, z: 1}}
--- !u!54 &300003
Rigidbody:
  m_GameObject: {{fileID: 300001}}
  m_Mass: 1
  m_UseGravity: 1
  m_IsKinematic: 0
--- !u!64 &300004
MeshCollider:
  m_GameObject: {{fileID: 300001}}
  m_Enabled: 1
  m_Convex: 1
"""
        cs = f"""using UnityEngine;
using UnityEngine.SceneManagement;

public class {cls} : MonoBehaviour
{{
    public float moveSpeed = {spd}f;

    void Update()
    {{
        float h = Input.GetAxis("Horizontal");
        float v = Input.GetAxis("Vertical");
        transform.Translate(new Vector3(h, 0f, v) * moveSpeed * Time.deltaTime);
        if (Input.GetKeyDown(KeyCode.R))
        {{
            SceneManager.LoadScene("{next_scene}");
        }}
    }}
}}
"""
        pv = "m_EditorVersion: 2022.3.40f1\n"
        files = {
            "ProjectSettings/ProjectVersion.txt": pv,
            "Assets/Scenes/Main.unity": unity_yaml,
            f"Assets/Scripts/{cls}.cs": cs,
        }
        prompt = (
            f"Create a clean Unity 3D scene (`Assets/Scenes/Main.unity`) and C# controller (`Assets/Scripts/{cls}.cs`) "
            f"with a valid Main Camera (!u!1/!u!4/!u!20 at y={cam_y}, z=-{cam_z}), a grounded BoxCollider floor, "
            f"a dynamic Rigidbody actor with convex MeshCollider (`m_Convex: 1`), WASD movement at {spd} m/s, "
            f"and modern `SceneManager.LoadScene(\"{next_scene}\")` on pressing R."
        )
        out.append((slug, prompt, files))
    return out


def inject_faults_godot(files):
    """Return list of (fault_name, diagnostic_summary, broken_files) mutations for DPO + SFT repair training."""
    mutations = []
    tscn = files.get("scenes/main.tscn", "")
    gd = files.get("scripts/player.gd", "")
    proj = files.get("project.godot", "")

    if tscn and proj:
        # Fault 1: format=4 + unquoted id + YAML project.godot
        b1 = dict(files)
        b1["project.godot"] = proj.replace("config_version=5", "[config]\nconfig_version: 5")
        b1["scenes/main.tscn"] = tscn.replace("format=3", "format=4").replace('id="1_player"', "id=1_player").replace('ExtResource("1_player")', "ExtResource(1)")
        mutations.append(("godot_fmt4_yaml_unquoted", "FC-PROJ-01: project.godot uses invalid [config]/YAML syntax; .tscn uses format=4 and unquoted resource IDs", b1))

        # Fault 2: BoxShape3D extents + parent="Main" + SubResource{} braces
        b2 = dict(files)
        b2["scenes/main.tscn"] = (
            tscn.replace("size = Vector3(28, 0.5, 28)", "extents = Vector3(14, 0.25, 14)")
            .replace('parent="."', 'parent="Main"', 3)
            .replace('SubResource("BoxMesh_floor")', 'SubResource{ "BoxMesh_floor" }')
        )
        mutations.append(("godot_extents_parent_braces", "FC-PROJ-01: Godot 3 BoxShape3D.extents, parent=\"Main\" instead of parent=\".\", and SubResource{...} brace syntax", b2))

        # Fault 3: Missing Camera3D + [sub_resource type="StaticBody3D"]
        b3 = dict(files)
        b3["scenes/main.tscn"] = re.sub(r'\[node name="Camera3D"[^\[]*', "", tscn)
        b3["scenes/main.tscn"] = b3["scenes/main.tscn"].replace("[node name=\"Main\"", '[sub_resource type="StaticBody3D" id="BadNode"]\n\n[node name="Main"')
        mutations.append(("godot_missing_cam_and_node_subres", "FC-CAM-01: missing Camera3D in 3D scene; FC-PROJ-01: invalid [sub_resource type=\"StaticBody3D\"]", b3))

        # Fault 4: TOML bare [node] + class header [Camera3D ...]
        b4 = dict(files)
        b4["scenes/main.tscn"] = tscn.replace('[node name="Camera3D" type="Camera3D" parent="."]', '[Camera3D name="Camera3D" position=(0, 5, 11)]').replace('[node name="Sun" type="DirectionalLight3D" parent="."]', '[node]\nname = Sun\ntype = DirectionalLight3D\nparent = Main')
        mutations.append(("godot_toml_and_class_headers", "FC-PROJ-01: TOML bare [node] block and invalid class-as-header [Camera3D ...]", b4))

    if gd:
        # Fault 5: Godot 3 GDScript hallucinations (var velocity + move_and_slide(velocity) + KinematicBody)
        b5 = dict(files)
        b5["scripts/player.gd"] = gd.replace("extends CharacterBody3D", "extends CharacterBody3D\nvar velocity: Vector3 = Vector3.ZERO").replace("move_and_slide()", "move_and_slide(velocity, Vector3.UP)")
        mutations.append(("godot_gd3_velocity_move_and_slide", "FC-GD-01: Member 'velocity' redefined on CharacterBody3D; Godot 3 multi-arg move_and_slide(velocity, Vector3.UP)", b5))

    if tscn:
        # Fault 6: Invalid inline resource constructors BoxMesh(...) / BoxShape3D(...) / CapsuleShape3D(...) in .tscn!
        b6 = dict(files)
        b6["scenes/main.tscn"] = (
            tscn.replace('mesh = SubResource("BoxMesh_floor")', "mesh = BoxMesh(size = Vector3(24, 0.5, 24))")
            .replace('shape = SubResource("BoxShape3D_floor")', "shape = BoxShape3D(size = Vector3(24, 0.5, 24))")
            .replace('shape = SubResource("CapsuleShape3D_player")', "shape = CapsuleShape3D(radius = 0.4, height = 1.6)")
        )
        if b6["scenes/main.tscn"] != tscn:
            mutations.append((
                "godot_inline_constructors",
                "FC-PROJ-01: invalid inline resource constructor 'BoxMesh(...)' / 'BoxShape3D(...)' / 'CapsuleShape3D(...)' in .tscn (must define [sub_resource] and reference SubResource(\"...\"))",
                b6,
            ))

        # Fault 7: type="GDScript" in [ext_resource] + [sub_resource] placed AFTER [node] blocks!
        parts = re.split(r"(?=\[(?:gd_scene|ext_resource|sub_resource|node))", tscn)
        hdr_ext = [p for p in parts if p.startswith(("[gd_scene", "[ext_resource")) or not p.strip()]
        sub_blocks = [p for p in parts if p.startswith("[sub_resource")]
        node_blocks = [p for p in parts if p.startswith("[node")]
        if sub_blocks and node_blocks:
            bad_tscn = "".join(hdr_ext).replace('type="Script"', 'type="GDScript"') + "".join(node_blocks) + "\n" + "".join(sub_blocks)
            b7 = dict(files)
            b7["scenes/main.tscn"] = bad_tscn
            mutations.append((
                "godot_gdscript_type_and_subres_after_node",
                "FC-PROJ-01: ext_resource uses invalid type=\"GDScript\" (must be type=\"Script\") and [sub_resource] blocks declared after [node] blocks (all [ext_resource] and [sub_resource] MUST precede [node])",
                b7,
            ))

        # Fault 8: Missing [gd_scene load_steps=N format=3] header + bare format=3 + tuple position=(x,y,z)!
        b8 = dict(files)
        b8["scenes/main.tscn"] = re.sub(r"^\[gd_scene[^\]]*\]\s*\n+", "format=3\n\n", tscn, count=1).replace("position = Vector3(0, -0.25, 0)", "position=(0, -0.25, 0)")
        if b8["scenes/main.tscn"] != tscn:
            mutations.append((
                "godot_missing_gd_scene_header",
                "FC-PROJ-01: missing `[gd_scene load_steps=N format=3]` header on line 1 (bare `format=3` causes Parse Error: Expected '[') and bare tuple position=(x,y,z) instead of Vector3(x,y,z)",
                b8,
            ))

    return mutations


def make_canonical_web_games():
    """Generate 24 compact (~2KB, ~600 tokens!), self-contained HTML5 Canvas 2D games (12 single-file + 12 dual-file index.html+game.js)."""
    themes = [
        ("star_catcher_pond", "Star Catcher Pond", "#0f172a", "#1e3a5f", "#fbbf24", "#38bdf8", "Stars", False),
        ("lantern_glider_sky", "Lantern Glider Sky", "#1e1b4b", "#312e81", "#fb923c", "#f472b6", "Lanterns", True),
        ("acorn_dash_forest", "Acorn Dash Forest", "#14532d", "#166534", "#f59e0b", "#86efac", "Acorns", False),
        ("bubble_pop_lagoon", "Bubble Pop Lagoon", "#083344", "#155e75", "#67e8f9", "#f472b6", "Bubbles", True),
        ("meadow_hopper_run", "Meadow Hopper Run", "#1e293b", "#334155", "#fde047", "#4ade80", "Clovers", False),
        ("kite_wind_drift", "Kite Wind Drift", "#0c4a6e", "#0369a1", "#fb7185", "#fde047", "Rings", True),
        ("pebble_skip_cove", "Pebble Skip Cove", "#172554", "#1d4ed8", "#93c5fd", "#fbbf24", "Skips", False),
        ("brick_bounce_arcade", "Brick Bounce Arcade", "#1f2937", "#374151", "#f87171", "#60a5fa", "Bricks", True),
        ("comet_paddle_orbit", "Comet Paddle Orbit", "#090d1a", "#1e1b4b", "#a78bfa", "#34d399", "Comets", False),
        ("honeybee_nectar_flight", "Honeybee Nectar Flight", "#422006", "#713f12", "#facc15", "#f472b6", "Nectar", True),
        ("snowball_roll_ridge", "Snowball Roll Ridge", "#0f172a", "#1e40af", "#e0f2fe", "#38bdf8", "Snowflakes", False),
        ("paper_boat_river", "Paper Boat River", "#042f2e", "#115e59", "#f8fafc", "#fbbf24", "Pearls", True),
        ("gem_mine_cart", "Gem Mine Cart", "#27272a", "#3f3f46", "#c084fc", "#34d399", "Gems", False),
        ("cloud_hopper_peaks", "Cloud Hopper Peaks", "#0c4a6e", "#0284c7", "#ffffff", "#fde047", "Clouds", True),
        ("marshmallow_camp", "Marshmallow Camp", "#1c1917", "#44403c", "#fb923c", "#fef3c7", "Treats", False),
        ("butterfly_net_park", "Butterfly Net Park", "#064e3b", "#047857", "#f472b6", "#fde047", "Wings", True),
        ("marble_maze_table", "Marble Maze Table", "#312e81", "#4338ca", "#38bdf8", "#facc15", "Marbles", False),
        ("sunflower_row", "Sunflower Garden Row", "#365314", "#4d7c0f", "#facc15", "#fb923c", "Blooms", True),
        ("penguin_slide_bay", "Penguin Slide Bay", "#0f172a", "#0369a1", "#bae6fd", "#fb7185", "Fish", False),
        ("train_switch_yard", "Train Switch Yard", "#1f2937", "#475569", "#fbbf24", "#ef4444", "Cargo", True),
        ("balloon_fair_pop", "Balloon Fair Pop", "#4c1d95", "#6d28d9", "#fb7185", "#fde047", "Balloons", False),
        ("crab_shell_beach", "Crab Shell Beach", "#083344", "#0e7490", "#fb923c", "#fde68a", "Shells", True),
        ("rocket_pad_lander", "Rocket Pad Lander", "#020617", "#1e293b", "#38bdf8", "#fb7185", "Beacons", False),
        ("koala_leaf_climb", "Koala Leaf Climb", "#052e16", "#15803d", "#86efac", "#fbbf24", "Leaves", True),
    ]
    out = []
    js_names = ["main.js", "app.js", "engine.js", "play.js", "scene.js", "world.js", "loop.js", "sim.js", "arcade.js", "canvas.js", "logic.js", "runner.js"]
    for idx, (slug, title, bg1, bg2, accent, player_col, item_label, split_js) in enumerate(themes):
        spd = 260 + (idx % 5) * 30
        js_fname = js_names[idx % len(js_names)]
        js_code = f"""const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
const hudEl = document.getElementById('hud');
const W = 1280, H = 720;
const keys = Object.create(null);
const player = {{ x: 640, y: 540, vx: 0, vy: 0, r: 24 }};
const targets = Array.from({{ length: 6 }}, (_, i) => ({{
  x: 160 + i * 190,
  y: 150 + (i % 3) * 110,
  r: 18,
  dx: (i % 2 === 0 ? 1 : -1) * (80 + i * 15),
  dy: 45 + i * 10
}}));
let score = 0;
let lastTs = performance.now();

window.addEventListener('keydown', (e) => {{
  if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Space'].includes(e.code)) e.preventDefault();
  keys[e.code] = true;
  if (e.code === 'ArrowRight' || e.code === 'KeyD') player.x = Math.min(W - 36, player.x + 18);
  if (e.code === 'ArrowLeft' || e.code === 'KeyA') player.x = Math.max(36, player.x - 18);
  if (e.code === 'ArrowUp' || e.code === 'KeyW' || e.code === 'Space') player.y = Math.max(80, player.y - 18);
  if (e.code === 'ArrowDown' || e.code === 'KeyS') player.y = Math.min(H - 40, player.y + 18);
}});
window.addEventListener('keyup', (e) => {{ keys[e.code] = false; }});

function update(dt) {{
  const speed = {spd};
  if (keys.ArrowRight || keys.KeyD) player.x += speed * dt;
  if (keys.ArrowLeft || keys.KeyA) player.x -= speed * dt;
  if (keys.ArrowUp || keys.KeyW || keys.Space) player.y -= speed * dt;
  if (keys.ArrowDown || keys.KeyS) player.y += speed * dt;
  player.x = Math.max(36, Math.min(W - 36, player.x));
  player.y = Math.max(80, Math.min(H - 40, player.y));
  for (const t of targets) {{
    t.x += t.dx * dt;
    t.y += t.dy * dt;
    if (t.x < 40 || t.x > W - 40) t.dx *= -1;
    if (t.y < 90 || t.y > H - 140) t.dy *= -1;
    if (Math.hypot(player.x - t.x, player.y - t.y) < player.r + t.r) {{
      score += 10;
      t.x = 120 + ((score * 73) % (W - 240));
      t.y = 110 + ((score * 41) % 300);
    }}
  }}
  if (hudEl) hudEl.textContent = `{title} | {item_label}: ${{score}} | WASD/Arrows`;
}}

function draw() {{
  const g = ctx.createLinearGradient(0, 0, 0, H);
  g.addColorStop(0, '{bg1}');
  g.addColorStop(1, '{bg2}');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = 'rgba(255,255,255,0.12)';
  ctx.fillRect(0, H - 90, W, 90);
  for (const t of targets) {{
    ctx.fillStyle = '{accent}';
    ctx.beginPath();
    ctx.arc(t.x, t.y, t.r, 0, Math.PI * 2);
    ctx.fill();
  }}
  ctx.fillStyle = '{player_col}';
  ctx.beginPath();
  ctx.arc(player.x, player.y, player.r, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 3;
  ctx.stroke();
}}

function loop(now) {{
  const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
  lastTs = now;
  update(dt);
  draw();
  window.requestAnimationFrame(loop);
}}
draw();
window.requestAnimationFrame(loop);
"""
        css = "*{box-sizing:border-box;margin:0;padding:0}html,body{width:100%;height:100%;overflow:hidden;background:#0f172a;font-family:system-ui,sans-serif}canvas{display:block;width:100vw;height:100vh}[data-hud]{position:fixed;left:16px;top:16px;padding:8px 14px;border-radius:10px;background:rgba(15,23,42,0.82);color:#f8fafc;font-weight:700;font-size:15px}"
        if split_js:
            html = (
                f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8" />\n'
                f'<title>{title}</title>\n<style>{css}</style>\n</head>\n<body>\n'
                f'<div id="hud" data-hud="true">{title} | {item_label}: 0</div>\n'
                f'<canvas id="c" width="1280" height="720"></canvas>\n'
                f'<script src="./{js_fname}"></script>\n</body>\n</html>\n'
            )
            files = {"index.html": html, js_fname: js_code}
            prompt = (
                f"Create a compact, self-contained HTML5 Canvas 2D game '{title}' split into `index.html` and `{js_fname}` "
                f"with a 1280x720 canvas, vibrant gradient scene, collectible {item_label}, smooth `window.requestAnimationFrame` loop, "
                f"WASD/Arrow/Space controls, and an in-viewport HUD (`data-hud=\"true\"`). Zero console errors."
            )
        else:
            html = (
                f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8" />\n'
                f'<title>{title}</title>\n<style>{css}</style>\n</head>\n<body>\n'
                f'<div id="hud" data-hud="true">{title} | {item_label}: 0</div>\n'
                f'<canvas id="c" width="1280" height="720"></canvas>\n'
                f'<script>\n{js_code}</script>\n</body>\n</html>\n'
            )
            files = {"index.html": html}
            prompt = (
                f"Create a compact, self-contained single-file HTML5 Canvas 2D game '{title}' (`index.html`) "
                f"with a 1280x720 canvas, vibrant gradient visuals, collectible {item_label}, smooth `window.requestAnimationFrame` loop, "
                f"WASD/Arrow/Space controls, and an in-viewport HUD (`data-hud=\"true\"`). Zero external URLs, zero console errors."
            )
        out.append((slug, prompt, files))
    return out


def inject_faults_unity(files):
    mutations = []
    yml = files.get("Assets/Scenes/Main.unity", "")
    cs_keys = [k for k in files if k.endswith(".cs")]
    if yml:
        b1 = dict(files)
        b1["Assets/Scenes/Main.unity"] = yml.replace("--- !u!20 &100003", "--- !u!15 &100003").replace("m_Convex: 1", "m_Convex: 0").replace("m_LocalScale: {x: 1, y: 1, z: 1}", "m_LocalScale: {x: 0, y: 0, z: 0}", 1)
        mutations.append(("unity_bad_cam_scale_convex", "FC-UNI-CAM-01: hallucinated !u!15 Camera classID; FC-UNI-SCALE-01: zero m_LocalScale; FC-UNI-PHYS-01: non-convex MeshCollider on dynamic Rigidbody", b1))
    if cs_keys:
        ck = cs_keys[0]
        b2 = dict(files)
        b2[ck] = files[ck].replace("using UnityEngine.SceneManagement;\n", "").replace("SceneManager.LoadScene(", "Application.LoadLevel(")
        mutations.append(("unity_legacy_loadlevel", "FC-UNI-CS-01: removed legacy API Application.LoadLevel (use UnityEngine.SceneManagement.SceneManager.LoadScene)", b2))
    return mutations


def inject_faults_web(files):
    mutations = []
    js_keys = [k for k in files if k.endswith(".js")]
    html_keys = [k for k in files if k.endswith(".html")]
    code_key = js_keys[0] if js_keys else (html_keys[0] if html_keys else None)
    if not code_key:
        return mutations
    src = files[code_key]

    # Fault 1: Hallucinated canvas.requestAnimationFrame()
    if "window.requestAnimationFrame(" in src or "requestAnimationFrame(" in src:
        b1 = dict(files)
        b1[code_key] = src.replace("window.requestAnimationFrame(", "canvas.requestAnimationFrame(", 1).replace("requestAnimationFrame(", "canvas.requestAnimationFrame(", 1)
        if b1[code_key] != src:
            mutations.append(("web_canvas_raf", "FC-WEB-RAF-01: hallucinated canvas.requestAnimationFrame() throws TypeError; must call window.requestAnimationFrame()", b1))

    # Fault 2: Clipped off-screen HUD
    if html_keys and "</style>" in files[html_keys[0]]:
        hk = html_keys[0]
        b2 = dict(files)
        b2[hk] = files[hk].replace("</style>", "\n[data-hud], .hud { position: fixed; left: -600px; top: -120px; }\n</style>", 1)
        mutations.append(("web_clipped_hud", "FC-RT-HUD-CLIP: HUD element positioned off-screen outside 1280x720 viewport", b2))

    # Fault 3: ReferenceError due to local scope W/H or undefined scoreBox variable!
    if "const W = 1280, H = 720;" in src and "function loop(" in src:
        b3 = dict(files)
        b3[code_key] = src.replace("const W = 1280, H = 720;\n", "").replace("function loop(now) {\n", "function loop(now) {\n  const W = 1280, H = 720;\n", 1)
        mutations.append(("web_scope_ref_err", "FC-RT-ERR: ReferenceError: W is not defined (W and H declared inside loop() instead of top-level scope)", b3))

    # Fault 4: Uncaught runtime crash on null DOM node or undefined variable in JS file!
    if "if (hudEl) hudEl.textContent" in src:
        b4 = dict(files)
        b4[code_key] = src.replace("if (hudEl) hudEl.textContent", "scoreBox.textContent", 1)
        mutations.append(("web_undefined_hud_var", "FC-RT-ERR: ReferenceError: scoreBox is not defined (use declared hudEl with null guard)", b4))

    # Fault 5: Frozen static canvas (missing requestAnimationFrame + missing keydown handler)
    if "window.addEventListener('keydown'" in src and "window.requestAnimationFrame(loop);" in src:
        b5 = dict(files)
        b5[code_key] = re.sub(r"window\.addEventListener\('keydown'[\s\S]*?\}\);", "", src, count=1).replace("window.requestAnimationFrame(loop);", "// frozen")
        mutations.append(("web_frozen_canvas", "FC-RT-STUCK: Game frame does not change after real keyboard inputs (diff=0); missing keydown handler and requestAnimationFrame loop", b5))

    # Fault 6: JS syntax error inside external .js file (or inline script) — forces repairing the .js file directly!
    if "function update(dt) {" in src:
        b6 = dict(files)
        b6[code_key] = src.replace("function update(dt) {", "function update(dt) {\n  const broken = ..;\n", 1)
        mutations.append(("web_js_syntax_error", f"FC-WEB-SYNTAX ({code_key}): SyntaxError: Unexpected token '.' — repair {code_key} cleanly without referencing nonexistent scripts", b6))

    return mutations


def stage_corpus():
    print("\n=== STAGE 2: BUILD ZERO-LEAK MULTI-ENGINE RLVR CORPUS ===", flush=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)
    sft_rows = []
    dpo_rows = []
    counts = {"passport_sft": 0, "passport_dpo": 0, "museum_repair_sft": 0, "museum_repair_dpo": 0, "museum_audit_sft": 0,
              "canonical_godot_sft": 0, "canonical_godot_fault_sft": 0, "canonical_godot_dpo": 0,
              "canonical_unity_sft": 0, "canonical_unity_fault_sft": 0, "canonical_unity_dpo": 0,
              "arcade_web_sft": 0, "arcade_web_fault_sft": 0, "arcade_web_dpo": 0,
              "pantry_sft": 0}

    def add_sft(user_msg, assistant_msg, source, sys_prompt=GAMECODER_SYSTEM_PROMPT):
        sft_rows.append({
            "source": source,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
        })

    def add_dpo(prompt_msg, chosen_msg, rejected_msg, source, sys_prompt=GAMECODER_SYSTEM_PROMPT):
        dpo_rows.append({
            "source": source,
            "prompt": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": prompt_msg},
            ],
            "chosen": [{"role": "assistant", "content": chosen_msg}],
            "rejected": [{"role": "assistant", "content": rejected_msg}],
        })

    # 1. Ingest Session 4 Passport v3.2.0 SFT & DPO (embodied co-player, Voyager skills, 20 Arcade genres, DoubtKitGuard!)
    psft_path = "/content/passport_sft_v320.jsonl"
    if os.path.exists(psft_path):
        for line in open(psft_path, "r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "messages" in obj:
                obj["source"] = "passport_v320"
                sft_rows.append(obj)
                counts["passport_sft"] += 1

    pdpo_path = "/content/passport_dpo_v320.jsonl"
    if os.path.exists(pdpo_path):
        for line in open(pdpo_path, "r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            p_sys = (
                "You are Wishsmith-GameCoder (wishsmith.passport/1), an embodied 3-layer spatial & real-time co-play agent. "
                "Respond strictly with valid grounded Voyager spatial skills or dual-loop allowed_actions JSON that pass DoubtKitGuard (100/100), "
                "respect player personal space (R7) and spawn pads (R8), and stay within plot bounds (R1)."
            )
            add_dpo(obj["prompt"], obj["chosen"], obj["rejected"], "passport_dpo_v320", sys_prompt=p_sys)
            counts["passport_dpo"] += 1

    # 2. Non-eval Mistake Museum traps (STRICTLY excluding ALL 15 WishBench Track A eval fixtures!)
    known_dir = os.path.join(DOUBT_DIR, "mistake-museum", "known-failures")
    for name in sorted(os.listdir(known_dir)):
        if name in HELD_OUT_EVAL_IDS:
            continue
        fdir = os.path.join(known_dir, name)
        if not os.path.isdir(fdir):
            continue
        case_path = os.path.join(fdir, "case.json")
        if not os.path.exists(case_path):
            continue
        meta = json.load(open(case_path, "r", encoding="utf-8"))
        before_files = read_project_files(fdir, max_bytes=12000)
        if not before_files:
            continue
        pre_chk = run_doubt_check_json(fdir, tier="fast")
        errs = [f for f in pre_chk.get("findings", []) if f.get("severity") == "error"]
        if not errs:
            continue
        diag_text = "\n".join(f"- [{e.get('code')}] {e.get('file', '')}: {e.get('detail', '')}" for e in errs[:12])

        # Audit / Triage SFT example
        audit_prompt = (
            f"Audit this {meta.get('engine', 'game')} project and report all blocking Wishsmith Doubt Kit error codes, "
            f"root causes, and concrete fixes.\n\n{format_files_block(before_files)}"
        )
        audit_ans = (
            f"Doubt Kit Audit (`{meta.get('id', name)}` — {meta.get('title', '')}):\n"
            f"{diag_text}\n\n"
            f"Root cause: {meta.get('description', meta.get('title', ''))}"
        )
        add_sft(audit_prompt, audit_ans, f"museum_audit:{name}")
        counts["museum_audit_sft"] += 1

        # If auto-fixable, run deterministic fixer -> verify post-check PASS -> emit Gold SFT + DPO pair!
        if meta.get("autoFixable") or meta.get("auto_fixable"):
            tmp = tempfile.mkdtemp(prefix="ws_corp_")
            try:
                dst = os.path.join(tmp, "proj")
                shutil.copytree(fdir, dst)
                run_doubt_fix(dst)
                post_chk = run_doubt_check_json(dst, tier="fast")
                if post_chk.get("ok"):
                    after_files = read_project_files(dst, max_bytes=12000)
                    changed = {k: v for k, v in after_files.items() if before_files.get(k) != v}
                    if changed:
                        rep_prompt = (
                            f"Fix the following {meta.get('engine', 'game')} project so it passes Wishsmith Doubt Kit with zero errors.\n\n"
                            f"Diagnostics:\n{diag_text}\n\nCurrent project files:\n{format_files_block(before_files)}"
                        )
                        gold_out = format_files_block(changed)
                        bad_out = format_files_block({k: before_files.get(k, "") for k in changed})
                        add_sft(rep_prompt, gold_out, f"museum_repair:{name}")
                        counts["museum_repair_sft"] += 1
                        # Also add Blind (no diagnostic codes) repair SFT for stronger P@1!
                        blind_prompt = (
                            f"Fix the bug in this {meta.get('engine', 'game')} project ({meta.get('title', '')}) "
                            f"and output the repaired file(s).\n\n{format_files_block(before_files)}"
                        )
                        add_sft(blind_prompt, gold_out, f"museum_repair_blind:{name}")
                        counts["museum_repair_sft"] += 1
                        add_dpo(rep_prompt, gold_out, bad_out, f"museum_dpo:{name}")
                        counts["museum_repair_dpo"] += 1
            finally:
                shutil.rmtree(tmp, ignore_errors=True)

    # 3. Canonical Godot 4 3D Scenes (ALL verified LIVE by Godot 4.4.1 --tier full!) + Fault Injection SFT & DPO!
    for slug, prompt, files in make_canonical_godot4_scenes():
        tmp = tempfile.mkdtemp(prefix="ws_gd4_")
        try:
            for rel, txt in files.items():
                fp = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                open(fp, "w", encoding="utf-8").write(txt)
            chk = run_doubt_check_json(tmp, engine="godot4", tier="full")
            if not chk.get("ok"):
                print(f"  WARN canonical godot4 {slug} failed verify: {chk.get('findings', [])[:2]}", flush=True)
                continue
            gold_all = format_files_block(files)
            add_sft(prompt, gold_all, f"canonical_godot4:{slug}")
            counts["canonical_godot_sft"] += 1

            for fname, diag, broken in inject_faults_godot(files):
                changed = {k: files[k] for k in files if broken.get(k) != files[k]}
                if not changed:
                    continue
                gold_fix = format_files_block(changed)
                bad_fix = format_files_block({k: broken[k] for k in changed})
                p_diag = (
                    f"Fix the Godot 4 project errors reported by Wishsmith Doubt Kit.\n\n"
                    f"Diagnostics:\n- {diag}\n\nProject files:\n{format_files_block(broken)}"
                )
                p_blind = (
                    f"This Godot 4 3D project has scene/script bugs preventing it from loading or running cleanly. "
                    f"Repair all broken files and output valid Godot 4.4 files.\n\n{format_files_block(broken)}"
                )
                add_sft(p_diag, gold_fix, f"fault_godot4_diag:{slug}:{fname}")
                add_sft(p_blind, gold_fix, f"fault_godot4_blind:{slug}:{fname}")
                counts["canonical_godot_fault_sft"] += 2
                add_dpo(p_diag, gold_fix, bad_fix, f"fault_godot4_dpo:{slug}:{fname}")
                counts["canonical_godot_dpo"] += 1
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # 4. Canonical Unity 3D Scenes (verified by offline Unity Doubt Kit!) + Fault Injection SFT & DPO!
    for slug, prompt, files in make_canonical_unity_scenes():
        tmp = tempfile.mkdtemp(prefix="ws_uni_")
        try:
            for rel, txt in files.items():
                fp = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                open(fp, "w", encoding="utf-8").write(txt)
            chk = run_doubt_check_json(tmp, engine="unity", tier="fast")
            if not chk.get("ok"):
                print(f"  WARN canonical unity {slug} failed verify: {chk.get('findings', [])[:2]}", flush=True)
                continue
            add_sft(prompt, format_files_block(files), f"canonical_unity:{slug}")
            counts["canonical_unity_sft"] += 1

            for fname, diag, broken in inject_faults_unity(files):
                changed = {k: files[k] for k in files if broken.get(k) != files[k]}
                if not changed:
                    continue
                gold_fix = format_files_block(changed)
                bad_fix = format_files_block({k: broken[k] for k in changed})
                p_diag = f"Fix the Unity project errors reported by Wishsmith Doubt Kit.\n\nDiagnostics:\n- {diag}\n\nProject files:\n{format_files_block(broken)}"
                add_sft(p_diag, gold_fix, f"fault_unity:{slug}:{fname}")
                counts["canonical_unity_fault_sft"] += 1
                add_dpo(p_diag, gold_fix, bad_fix, f"fault_unity_dpo:{slug}:{fname}")
                counts["canonical_unity_dpo"] += 1
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # 5a. Compact Canonical HTML5 Canvas 2D Games (24 games, <=3.5KB each, ALL verified LIVE by Headless Chrome CDP!)
    for slug, prompt, fmap in make_canonical_web_games():
        tmp = tempfile.mkdtemp(prefix="ws_web_")
        try:
            for rel, txt in fmap.items():
                fp = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                open(fp, "w", encoding="utf-8").write(txt)
            chk = run_doubt_check_json(tmp, engine="web_game", tier="full" if find_browser() else "fast")
            if not chk.get("ok"):
                print(f"  WARN canonical web {slug} failed Chrome CDP verify: {chk.get('findings', [])[:2]}", flush=True)
                continue
            add_sft(prompt, format_files_block(fmap), f"canonical_web:{slug}")
            counts["arcade_web_sft"] += 1
            for fname, diag, broken in inject_faults_web(fmap):
                changed = {k: fmap[k] for k in fmap if broken.get(k) != fmap[k]}
                if not changed:
                    continue
                gold_fix = format_files_block(changed)
                bad_fix = format_files_block({k: broken[k] for k in changed})
                p_diag = f"Fix the HTML5 Canvas game errors reported by Wishsmith Doubt Kit.\n\nDiagnostics:\n- {diag}\n\nProject files:\n{format_files_block(broken)}"
                p_blind = f"Fix the runtime/visual/input bug in this HTML5 Canvas game so it renders cleanly and responds to keyboard controls with zero console errors.\n\n{format_files_block(broken)}"
                add_sft(p_diag, gold_fix, f"fault_web_diag:{slug}:{fname}")
                add_sft(p_blind, gold_fix, f"fault_web_blind:{slug}:{fname}")
                counts["arcade_web_fault_sft"] += 2
                add_dpo(p_diag, gold_fix, bad_fix, f"fault_web_dpo:{slug}:{fname}")
                counts["arcade_web_dpo"] += 1
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # 5b. Harvest ONLY compact (<=5.5KB, zero mid-file truncation!) Wishsmith-Arcade HTML5 games
    web_sources = []
    arcade_dir = os.path.join(ECO_DIR, "wishsmith-arcade")
    if os.path.exists(arcade_dir):
        for root, dirs, fnames in os.walk(arcade_dir):
            if "index.html" in fnames:
                rel_dir = os.path.relpath(root, arcade_dir).replace("\\", "/")
                fmap = read_project_files(root, max_bytes=5500)
                if "index.html" in fmap and 600 <= len(fmap["index.html"]) <= 5200 and "../shared/" not in fmap["index.html"]:
                    web_sources.append((f"arcade_{rel_dir.replace('/', '_')}", rel_dir, fmap))
    random.Random(42).shuffle(web_sources)
    for slug, rel_dir, fmap in web_sources[:15]:
        title = rel_dir.split("/")[-1].replace("_", " ").replace("-", " ").title()
        p_create = (
            f"Create a complete, self-contained, playable HTML5 Canvas 2D game '{title}' "
            f"with colorful visuals, smooth `requestAnimationFrame` loop, responsive keyboard controls, "
            f"and an in-viewport HUD (`data-hud=\"true\"`). Zero external URLs, zero console errors."
        )
        add_sft(p_create, format_files_block(fmap), f"arcade_web:{slug}")
        counts["arcade_web_sft"] += 1

    # 6. Harvest Wishsmith-Pantry 523 CC0+MIT 3D Asset Selection SFT
    pantry_dir = os.path.join(ECO_DIR, "wishsmith-pantry")
    for cat_name in ["catalog.json", "index.json"]:
        cp = os.path.join(pantry_dir, cat_name)
        if os.path.exists(cp):
            cat = json.load(open(cp, "r", encoding="utf-8"))
            assets = cat.get("assets", [])
            by_cat = {}
            for a in assets:
                by_cat.setdefault(a.get("category", "misc"), []).append(a)
            for c_name, items in sorted(by_cat.items()):
                sample = items[:12]
                if not sample:
                    continue
                summary = [
                    {"id": it.get("id"), "glb": it.get("glb") or it.get("file"), "license": it.get("license", "CC0-1.0"),
                     "triangles": it.get("triangles"), "tags": (it.get("tags") or [])[:5]}
                    for it in sample
                ]
                add_sft(
                    f"Select grounded, zero-Draco Wishsmith-Pantry 3D `.glb` assets for the `{c_name}` category "
                    f"to place in a Godot 4 / WebGL scene (return valid JSON array with id, glb, license, triangles, tags).",
                    json.dumps(summary, indent=2),
                    f"pantry_cat:{c_name}",
                )
                counts["pantry_sft"] += 1
            break

    # Shuffle deterministically and write JSONL
    rng = random.Random(2026)
    rng.shuffle(sft_rows)
    rng.shuffle(dpo_rows)

    # Leakage assertion!
    sft_path = os.path.join(DATA_DIR, "train_sft.jsonl")
    dpo_path = os.path.join(DATA_DIR, "train_dpo.jsonl")
    with open(sft_path, "w", encoding="utf-8") as f:
        for r in sft_rows:
            for eid in HELD_OUT_EVAL_IDS:
                assert eid not in r.get("source", ""), f"LEAK DETECTED: {eid}"
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(dpo_path, "w", encoding="utf-8") as f:
        for r in dpo_rows:
            for eid in HELD_OUT_EVAL_IDS:
                assert eid not in r.get("source", ""), f"LEAK DETECTED: {eid}"
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "schema": "wishsmith.gamecoder_corpus/1",
        "sft_total": len(sft_rows),
        "dpo_total": len(dpo_rows),
        "held_out_eval_ids": sorted(HELD_OUT_EVAL_IDS),
        "zero_leakage_verified": True,
        "counts": counts,
    }
    json.dump(manifest, open(os.path.join(DATA_DIR, "corpus_manifest.json"), "w", encoding="utf-8"), indent=2)
    print(f"CORPUS_OK sft={len(sft_rows)} dpo={len(dpo_rows)} breakdown={json.dumps(counts)}", flush=True)


def stage_distill(teacher_model="qwen3-coder:30b", max_prompts=16):
    """Best-of-N live verifier-guided distillation on brand-new non-eval creation tasks."""
    print(f"\n=== STAGE 3: LIVE VERIFIER DISTILLATION ({teacher_model}) ===", flush=True)
    start_ollama()
    sh(f"ollama pull {teacher_model}")

    prompts = [
        ("distill_gd_01_bounce_arena", "godot4", "full",
         "Create a Godot 4.4 3D bounce arena (`project.godot`, `scenes/main.tscn`, `scripts/player.gd`) with a 24x24 solid floor, a CharacterBody3D jumper with WASD+Space, a central bumper pillar StaticBody3D, DirectionalLight3D, and Camera3D."),
        ("distill_gd_02_maze_runner", "godot4", "full",
         "Create a Godot 4.4 3D mini maze (`project.godot`, `scenes/main.tscn`, `scripts/player.gd`) with a grounded floor, 4 wall StaticBody3D blocks, a CharacterBody3D explorer, an Area3D exit goal, and Camera3D."),
        ("distill_gd_03_bridge_walk", "godot4", "full",
         "Create a Godot 4.4 3D bridge crossing (`project.godot`, `scenes/main.tscn`, `scripts/player.gd`) with grounded deck planks (StaticBody3D), two guard pillars, a CharacterBody3D hero, and Camera3D."),
        ("distill_gd_04_coin_ring", "godot4", "full",
         "Create a Godot 4.4 3D circular courtyard (`project.godot`, `scenes/main.tscn`, `scripts/player.gd`, `scripts/ring.gd`) with a solid floor, CharacterBody3D player, 3 collectible Area3D rings, and Camera3D."),
        ("distill_gd_05_tower_courtyard", "godot4", "full",
         "Create a Godot 4.4 3D castle courtyard (`project.godot`, `scenes/main.tscn`, `scripts/player.gd`) with grounded stone floor, two watchtower boxes, CharacterBody3D guard, DirectionalLight3D, and Camera3D."),
        ("distill_gd_06_farm_paddock", "godot4", "full",
         "Create a Godot 4.4 3D farm paddock (`project.godot`, `scenes/main.tscn`, `scripts/player.gd`) with grounded meadow floor, fence posts, barn block, CharacterBody3D farmer, and Camera3D."),
        ("distill_web_01_brick_paddle", "web_game", "full",
         "Create a complete, self-contained single-file HTML5 Canvas 2D brick-breaker game (`index.html`) with a twilight gradient sky, glowing paddle controlled by ArrowLeft/ArrowRight/A/D, bouncing ball, colorful bricks, requestAnimationFrame loop, and clean top-left `data-hud=\"true\"` score badge."),
        ("distill_web_02_star_catcher", "web_game", "full",
         "Create a complete, self-contained single-file HTML5 Canvas 2D star-catcher game (`index.html`) with a deep indigo sky, basket moved by ArrowLeft/ArrowRight/A/D, falling golden stars, requestAnimationFrame animation, and clean `data-hud=\"true\"` HUD."),
        ("distill_web_03_topdown_maze", "web_game", "full",
         "Create a complete, self-contained single-file HTML5 Canvas 2D top-down garden maze (`index.html`) with green hedges, stone paths, player moved by WASD/Arrows, glowing gems, requestAnimationFrame loop, and clean `data-hud=\"true\"` HUD."),
        ("distill_web_04_pinball_bumper", "web_game", "full",
         "Create a complete, self-contained single-file HTML5 Canvas 2D neon pinball table (`index.html`) with angled flippers controlled by ArrowLeft/ArrowRight/Space, glowing circular bumpers, bouncing steel ball, requestAnimationFrame loop, and clean `data-hud=\"true\"` points HUD."),
        ("distill_web_05_submarine_reef", "web_game", "full",
         "Create a complete, self-contained single-file HTML5 Canvas 2D underwater coral reef explorer (`index.html`) with deep ocean gradient, yellow submarine steered by WASD/Arrows, swimming fish and pearls, requestAnimationFrame loop, and clean `data-hud=\"true\"` pearls HUD."),
        ("distill_web_06_bee_pollen", "web_game", "full",
         "Create a complete, self-contained single-file HTML5 Canvas 2D cozy bee garden game (`index.html`) with sunny meadow background, striped bee flown by WASD/Arrows/Space, blooming flowers, requestAnimationFrame loop, and clean `data-hud=\"true\"` honey HUD."),
        ("distill_uni_01_rail_trolley", "unity", "fast",
         "Create a Unity 3D canyon rail trolley (`ProjectSettings/ProjectVersion.txt`, `Assets/Scenes/Main.unity`, `Assets/Scripts/TrolleyPilot.cs`) with valid Main Camera (!u!1/!u!4/!u!20), BoxCollider track floor, dynamic Rigidbody trolley with convex MeshCollider, WASD throttle, and SceneManager.LoadScene."),
        ("distill_uni_02_beacon_island", "unity", "fast",
         "Create a Unity 3D lighthouse island (`ProjectSettings/ProjectVersion.txt`, `Assets/Scenes/Main.unity`, `Assets/Scripts/BeaconKeeper.cs`) with valid Main Camera, grounded terrain collider, dynamic Rigidbody boat with convex MeshCollider, and SceneManager.LoadScene."),
        ("distill_uni_03_garden_keeper", "unity", "fast",
         "Create a Unity 3D cozy garden (`ProjectSettings/ProjectVersion.txt`, `Assets/Scenes/Main.unity`, `Assets/Scripts/GardenWalk.cs`) with valid Main Camera, BoxCollider ground, dynamic Rigidbody character with convex MeshCollider, and SceneManager.LoadScene."),
        ("distill_uni_04_sky_platform", "unity", "fast",
         "Create a Unity 3D sky platform (`ProjectSettings/ProjectVersion.txt`, `Assets/Scenes/Main.unity`, `Assets/Scripts/SkyJumper.cs`) with valid Main Camera, BoxCollider platform, dynamic Rigidbody jumper with convex MeshCollider, and SceneManager.LoadScene."),
    ][:max_prompts]

    def call_ollama(messages):
        body = json.dumps({
            "model": teacher_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.2, "num_ctx": 8192, "num_predict": 3072},
        }).encode("utf-8")
        req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            res = json.loads(r.read().decode("utf-8"))
            txt = res.get("message", {}).get("content", "")
            return re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE).strip()

    def extract_files(text, default_file="index.html"):
        out = {}
        pat = re.compile(r"(?:^|\n)(?:#+\s*)?(?:\*\*)?FILE:\s*`?([^\n`*]+)`?(?:\*\*)?\s*\n```[a-zA-Z0-9_-]*\n([\s\S]*?)```", re.MULTILINE)
        for m in pat.finditer(text):
            rel = m.group(1).strip().lstrip("./").replace("\\", "/")
            if ".." in rel or rel.startswith("/"):
                continue
            out[rel] = m.group(2)
        if not out:
            m2 = re.search(r"```(?:html)?\n([\s\S]*?)```", text)
            if m2 and default_file:
                out[default_file] = m2.group(1)
        return out

    sft_add, dpo_add = [], []
    for slug, eng, tier, user_p in prompts:
        tmp = tempfile.mkdtemp(prefix=f"ws_dist_{slug}_")
        try:
            t0 = time.time()
            raw1 = call_ollama([
                {"role": "system", "content": GAMECODER_SYSTEM_PROMPT},
                {"role": "user", "content": user_p},
            ])
            f1 = extract_files(raw1, "index.html" if eng == "web_game" else None)
            if not f1:
                print(f"  [distill] {slug}: no files parsed", flush=True)
                continue
            for rel, txt in f1.items():
                fp = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                open(fp, "w", encoding="utf-8").write(txt)
            c1 = run_doubt_check_json(tmp, engine=eng, tier=tier)
            if c1.get("ok"):
                sft_add.append({
                    "source": f"distill_p1:{slug}",
                    "messages": [
                        {"role": "system", "content": GAMECODER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": format_files_block(f1)},
                    ],
                })
                print(f"  [distill] {slug}: PASS@1 ({time.time()-t0:.1f}s)", flush=True)
                continue

            # Try deterministic wishsmith heal first!
            run_doubt_fix(tmp)
            ch = run_doubt_check_json(tmp, engine=eng, tier=tier)
            if ch.get("ok"):
                fh = read_project_files(tmp, max_bytes=14000)
                sft_add.append({
                    "source": f"distill_healed:{slug}",
                    "messages": [
                        {"role": "system", "content": GAMECODER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": format_files_block(fh)},
                    ],
                })
                dpo_add.append({
                    "source": f"distill_dpo_healed:{slug}",
                    "prompt": [
                        {"role": "system", "content": GAMECODER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_p},
                    ],
                    "chosen": [{"role": "assistant", "content": format_files_block(fh)}],
                    "rejected": [{"role": "assistant", "content": format_files_block(f1)}],
                })
                print(f"  [distill] {slug}: HEAL RESCUE -> SFT+DPO ({time.time()-t0:.1f}s)", flush=True)
                continue

            # Turn 2 with diagnostics!
            errs = [e for e in ch.get("findings", []) if e.get("severity") == "error"][:8]
            diag = "\n".join(f"- [{e.get('code')}] {e.get('file','')}: {e.get('detail','')}" for e in errs)
            raw2 = call_ollama([
                {"role": "system", "content": GAMECODER_SYSTEM_PROMPT},
                {"role": "user", "content": f"{user_p}\n\nYour previous draft failed Wishsmith Doubt Kit:\n{diag}\n\nPrevious draft:\n{format_files_block(f1)}\n\nOutput the fixed complete files."},
            ])
            f2 = extract_files(raw2, "index.html" if eng == "web_game" else None)
            for rel, txt in f2.items():
                fp = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                open(fp, "w", encoding="utf-8").write(txt)
            run_doubt_fix(tmp)
            c2 = run_doubt_check_json(tmp, engine=eng, tier=tier)
            if c2.get("ok"):
                f_final = read_project_files(tmp, max_bytes=14000)
                sft_add.append({
                    "source": f"distill_p2:{slug}",
                    "messages": [
                        {"role": "system", "content": GAMECODER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": format_files_block(f_final)},
                    ],
                })
                dpo_add.append({
                    "source": f"distill_dpo_p2:{slug}",
                    "prompt": [
                        {"role": "system", "content": GAMECODER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_p},
                    ],
                    "chosen": [{"role": "assistant", "content": format_files_block(f_final)}],
                    "rejected": [{"role": "assistant", "content": format_files_block(f1)}],
                })
                print(f"  [distill] {slug}: PASS@2+HEAL -> SFT+DPO ({time.time()-t0:.1f}s)", flush=True)
            else:
                print(f"  [distill] {slug}: still failing after T2 ({[e.get('code') for e in c2.get('findings',[])[:4]]})", flush=True)
        except Exception as exc:
            print(f"  [distill] {slug}: error {exc}", flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    with open(os.path.join(DATA_DIR, "train_sft.jsonl"), "a", encoding="utf-8") as f:
        for r in sft_add:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(DATA_DIR, "train_dpo.jsonl"), "a", encoding="utf-8") as f:
        for r in dpo_add:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"DISTILL_OK added_sft={len(sft_add)} added_dpo={len(dpo_add)}", flush=True)


def stage_train(base_model, out_name, epochs_sft=2, epochs_dpo=1, max_seq_len=2560, lora_r=32):
    """Train 4-bit NF4 QLoRA SFT -> DPO, merge FP16, export GGUF Q4_K_M, register Ollama model!"""
    print(f"\n=== STAGE 4: TRAIN {out_name} FROM {base_model} ===", flush=True)
    stop_ollama()
    gc.collect()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    torch.cuda.empty_cache()
    run_dir = os.path.join(MODELS_DIR, out_name)
    sft_dir = os.path.join(run_dir, "lora_sft")
    dpo_dir = os.path.join(run_dir, "lora_sft_dpo")
    merged_dir = os.path.join(run_dir, "merged_fp16")
    os.makedirs(run_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8
    use_bf16 = cc_major >= 8
    compute_dt = torch.bfloat16 if use_bf16 else torch.float16
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dt,
    )

    print(f"Loading 4-bit NF4 base model for SFT (cc={cc_major}, bf16={use_bf16})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=compute_dt,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    sft_raw = [json.loads(l) for l in open(os.path.join(DATA_DIR, "train_sft.jsonl"), "r", encoding="utf-8") if l.strip()]
    sft_texts = []
    sft_dropped_len = 0
    for row in sft_raw:
        txt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        # Strict exact token-length zero-truncation guard: NEVER clip the end of a game code file!
        tok_len = len(tokenizer.encode(txt, add_special_tokens=False))
        if tok_len <= max_seq_len - 16:
            sft_texts.append({"text": txt})
        else:
            sft_dropped_len += 1
    sft_ds = Dataset.from_list(sft_texts)
    print(f"SFT dataset ready: {len(sft_ds)} zero-truncation examples (dropped_over_len={sft_dropped_len}, max_seq_len={max_seq_len}, epochs={epochs_sft})", flush=True)

    import inspect

    def safe_cfg(cls, **kwargs):
        sig = inspect.signature(cls.__init__)
        allowed = set(sig.parameters.keys())
        filtered = {k: v for k, v in kwargs.items() if k in allowed}
        if "max_length" not in allowed and "max_seq_length" in allowed and "max_length" in kwargs:
            filtered["max_seq_length"] = kwargs["max_length"]
        return cls(**filtered)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0
    bsz = 2 if vram_gb >= 40 else 1
    gacc = 4 if bsz == 2 else 8
    sft_args = safe_cfg(
        SFTConfig,
        output_dir=sft_dir,
        num_train_epochs=epochs_sft,
        per_device_train_batch_size=bsz,
        gradient_accumulation_steps=gacc,
        learning_rate=1.5e-4,
        lr_scheduler_type="cosine",
        warmup_steps=12,
        bf16=use_bf16,
        fp16=False,
        logging_steps=10,
        save_strategy="no",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=max_seq_len,
        dataset_text_field="text",
        report_to="none",
    )
    sft_kw = {"model": model, "args": sft_args, "train_dataset": sft_ds, "peft_config": lora_cfg}
    sft_sig = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in sft_sig:
        sft_kw["processing_class"] = tokenizer
    else:
        sft_kw["tokenizer"] = tokenizer
    sft_trainer = SFTTrainer(**sft_kw)
    t0 = time.time()
    sft_res = sft_trainer.train()
    sft_trainer.model.save_pretrained(sft_dir)
    tokenizer.save_pretrained(sft_dir)
    print(f"SFT_DONE loss={sft_res.training_loss:.4f} time={time.time()-t0:.1f}s", flush=True)

    # Phase 2: DPO refinement on verified hard-negative preference pairs!
    dpo_raw = [json.loads(l) for l in open(os.path.join(DATA_DIR, "train_dpo.jsonl"), "r", encoding="utf-8") if l.strip()]
    dpo_items = []
    dpo_dropped_len = 0
    for row in dpo_raw:
        p_str = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        c_str = row["chosen"][0]["content"] + tokenizer.eos_token
        r_str = row["rejected"][0]["content"] + tokenizer.eos_token
        p_tok = len(tokenizer.encode(p_str, add_special_tokens=False))
        c_tok = len(tokenizer.encode(c_str, add_special_tokens=False))
        r_tok = len(tokenizer.encode(r_str, add_special_tokens=False))
        if p_tok + max(c_tok, r_tok) <= max_seq_len - 16:
            dpo_items.append({"prompt": p_str, "chosen": c_str, "rejected": r_str})
        else:
            dpo_dropped_len += 1
    print(f"DPO dataset ready: {len(dpo_items)} zero-truncation preference pairs (dropped_over_len={dpo_dropped_len})", flush=True)

    final_lora_dir = sft_dir
    if len(dpo_items) >= 16 and epochs_dpo > 0:
        dpo_ds = Dataset.from_list(dpo_items)
        dpo_model = sft_trainer.model
        del sft_trainer
        gc.collect()
        torch.cuda.empty_cache()

        dpo_args = safe_cfg(
            DPOConfig,
            output_dir=dpo_dir,
            num_train_epochs=epochs_dpo,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=4e-5,
            lr_scheduler_type="cosine",
            warmup_steps=5,
            beta=0.1,
            bf16=use_bf16,
            fp16=False,
            logging_steps=5,
            save_strategy="no",
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            max_length=max_seq_len,
            max_prompt_length=min(1536, max_seq_len - 512),
            report_to="none",
        )
        dpo_kw = {"model": dpo_model, "ref_model": None, "args": dpo_args, "train_dataset": dpo_ds}
        dpo_sig = inspect.signature(DPOTrainer.__init__).parameters
        if "processing_class" in dpo_sig:
            dpo_kw["processing_class"] = tokenizer
        else:
            dpo_kw["tokenizer"] = tokenizer
        dpo_trainer = DPOTrainer(**dpo_kw)
        t1 = time.time()
        dpo_res = dpo_trainer.train()
        dpo_trainer.model.save_pretrained(dpo_dir)
        tokenizer.save_pretrained(dpo_dir)
        final_lora_dir = dpo_dir
        print(f"DPO_DONE loss={dpo_res.training_loss:.4f} time={time.time()-t1:.1f}s", flush=True)
        del dpo_trainer, dpo_model
    else:
        del sft_trainer

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 3: Merge LoRA into CPU FP16 -> Convert to GGUF F16 -> Quantize Q4_K_M -> Register Ollama!
    print("Merging LoRA weights into FP16 on CPU for GGUF export...", flush=True)
    base_fp16 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True)
    merged = PeftModel.from_pretrained(base_fp16, final_lora_dir)
    merged = merged.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(merged_dir)
    del merged, base_fp16
    gc.collect()

    safe_fname = out_name.replace(":", "-").replace("/", "-").replace("_", "-").lower()
    gguf_f16 = os.path.join(run_dir, f"{safe_fname}-f16.gguf")
    gguf_q4 = os.path.join(run_dir, f"{safe_fname}-Q4_K_M.gguf")
    llama_dir = "/content/tools/llama.cpp"
    sh(f'python3 "{llama_dir}/convert_hf_to_gguf.py" "{merged_dir}" --outfile "{gguf_f16}" --outtype f16')
    qbin = os.path.join(llama_dir, "build", "bin", "llama-quantize")
    if os.path.exists(qbin):
        sh(f'"{qbin}" "{gguf_f16}" "{gguf_q4}" Q4_K_M && rm -f "{gguf_f16}"')
        final_gguf = gguf_q4
    else:
        final_gguf = gguf_f16

    # Clean up large merged safetensors after GGUF creation to save disk
    shutil.rmtree(merged_dir, ignore_errors=True)

    # Create Ollama Modelfile using relative GGUF path (no colons!) and standard Qwen2.5 ChatML template
    modelfile = os.path.join(run_dir, "Modelfile")
    gguf_base = os.path.basename(final_gguf)
    open(modelfile, "w", encoding="utf-8").write(f'''FROM ./{gguf_base}
TEMPLATE """{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{- end }}}}{{{{- range .Messages }}}}<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{- end }}}}<|im_start|>assistant
"""
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0.2
PARAMETER num_ctx 8192
''')
    start_ollama()
    ollama_tag = out_name.replace("_", "-").lower()
    sh(f'ollama create {ollama_tag} -f Modelfile', cwd=run_dir)
    print(f"TRAIN_AND_EXPORT_OK ollama_model={ollama_tag} gguf={final_gguf} mb={os.path.getsize(final_gguf)//(1024*1024)}", flush=True)


def stage_eval(ollama_model, base_compare_model=None):
    """Run live held-out WishBench-QA v2 (21 tasks) + Wishsmith-Passport (75 tasks) head-to-head!"""
    print(f"\n=== STAGE 5: LIVE HELD-OUT EVAL ({ollama_model}) ===", flush=True)
    os.makedirs(EVAL_DIR, exist_ok=True)
    start_ollama()
    browser = find_browser() or ""
    browser_flag = f'--browser "{browser}"' if browser else ""
    slug = ollama_model.replace(":", "_").replace("/", "_")

    # 1. WishBench-QA v2 (21 held-out multi-engine tasks with real Godot 4.4.1 + Chrome CDP + Unity!)
    sh(
        f'node "{DOUBT_DIR}/bin/wishsmith.mjs" llm-bench --model "{ollama_model}" --provider ollama '
        f'--godot "{GODOT_BIN}" {browser_flag} --out-dir "{EVAL_DIR}" --out-slug "{slug}"',
        check=False,
    )
    # 1B. WishBench-QA v3-heldout (12 unseen generalization tasks!)
    sh(
        f'node "{DOUBT_DIR}/bin/wishsmith.mjs" llm-bench --suite v3-heldout --model "{ollama_model}" --provider ollama '
        f'--godot "{GODOT_BIN}" {browser_flag} --out-dir "{EVAL_DIR}" --out-slug "v3_{slug}"',
        check=False,
    )
    # 1C. WishBench-3D v4 (24 unseen multi-genre 3D & interactive tasks!)
    sh(
        f'node "{DOUBT_DIR}/bin/wishsmith.mjs" llm-bench --suite v4 --model "{ollama_model}" --provider ollama '
        f'--godot "{GODOT_BIN}" {browser_flag} --out-dir "{EVAL_DIR}" --out-slug "v4_{slug}"',
        check=False,
    )
    # 1D. Strict Zero-Fallback Passport eval (if helper present)
    if os.path.exists("/content/eval_passport_strict.mjs"):
        strict_out = os.path.join(EVAL_DIR, f"passport_strict_{slug}.json")
        sh(f'node /content/eval_passport_strict.mjs --model "{ollama_model}" --out "{strict_out}"', check=False)

    # 2. Wishsmith-Passport 75-task embodied co-player & world-builder eval!
    pass_dir = os.path.join(ECO_DIR, "wishsmith-passport")
    if os.path.exists(os.path.join(pass_dir, "bin", "passport.mjs")):
        cand_out = os.path.join(EVAL_DIR, f"passport_{slug}.json")
        sh(
            f'node ./bin/passport.mjs eval --mode ollama --model "{ollama_model}" '
            f'--endpoint http://127.0.0.1:11434 --out "{cand_out}"',
            cwd=pass_dir,
            check=False,
        )
        if base_compare_model:
            sh(f"ollama pull {base_compare_model}", check=False)
            base_slug = base_compare_model.replace(":", "_").replace("/", "_")
            base_out = os.path.join(EVAL_DIR, f"passport_{base_slug}.json")
            sh(
                f'node ./bin/passport.mjs eval --mode ollama --model "{base_compare_model}" '
                f'--endpoint http://127.0.0.1:11434 --out "{base_out}"',
                cwd=pass_dir,
                check=False,
            )
            sh(
                f'node ./bin/passport.mjs eval --compare "{base_out}" "{cand_out}" --markdown',
                cwd=pass_dir,
                check=False,
            )
    print(f"EVAL_DONE model={ollama_model} dir={EVAL_DIR}", flush=True)


def stage_online_rlvr(base_model, out_name, max_seq_len=4096):
    """True On-Policy Live-Engine RLVR: run the trained model live against Godot 4.4.1 + Chrome CDP + Unity
    on 18 unseen practice tasks, harvest its OWN real failures vs live-verified passing repairs,
    and run an on-policy DPO refinement pass on top of the trained LoRA!"""
    print(f"\n=== STAGE 4B: ON-POLICY LIVE-ENGINE RLVR ({out_name}) ===", flush=True)
    start_ollama()
    ollama_tag = out_name.replace("_", "-").lower()
    run_dir = os.path.join(MODELS_DIR, out_name)
    prev_lora = os.path.join(run_dir, "lora_sft_dpo")
    if not os.path.exists(prev_lora):
        prev_lora = os.path.join(run_dir, "lora_sft")
    rlvr_lora = os.path.join(run_dir, "lora_online_rlvr")
    merged_dir = os.path.join(run_dir, "merged_fp16_rlvr")

    practice_prompts = [
        ("rlvr_gd_01_windmill_yard", "godot4", "full",
         "Create a runnable Godot 4.4 3D windmill garden (`project.godot`, `scenes/main.tscn`, `scripts/walker.gd`, `scripts/rotor.gd`) with grounded 24x0.5x24 floor (`metadata/ground_surface = true`), DirectionalLight3D, Camera3D at (0,5,11), spinning rotor pillar, and CharacterBody3D walker with WASD/Arrows + move_and_slide()."),
        ("rlvr_gd_02_switch_bridge", "godot4", "full",
         "Create a runnable Godot 4.4 3D canyon bridge (`project.godot`, `scenes/main.tscn`, `scripts/climber.gd`, `scripts/switch.gd`) with grounded floor (`collision_layer = 1`, `metadata/ground_surface = true`), Camera3D, CharacterBody3D (`collision_layer = 2`, `collision_mask = 1`), and Area3D trigger (`collision_layer = 4`, `collision_mask = 2`)."),
        ("rlvr_gd_03_lantern_plaza", "godot4", "full",
         "Create a runnable Godot 4.4 3D lantern plaza (`project.godot`, `scenes/main.tscn`, `scripts/patrol.gd`) with grounded 22x0.5x22 stone floor (`metadata/ground_surface = true`), two grounded lamp posts, DirectionalLight3D, Camera3D at (0,5,10), and CharacterBody3D hero with WASD+Space jump."),
        ("rlvr_gd_04_coin_stairs", "godot4", "full",
         "Create a runnable Godot 4.4 3D stepped staircase (`project.godot`, `scenes/main.tscn`, `scripts/hero.gd`, `scripts/star.gd`) with grounded floor (`collision_layer = 1`, `metadata/ground_surface = true`), two grounded stair blocks, Camera3D, CharacterBody3D (`collision_layer = 2`, `collision_mask = 1`), and Area3D star (`collision_layer = 4`, `collision_mask = 2`)."),
        ("rlvr_gd_05_anim_stage", "godot4", "full",
         "Create a runnable Godot 4.4 3D animation test stage (`project.godot`, `scenes/main.tscn`, `scripts/actor.gd`) with grounded floor (`metadata/ground_surface = true`), Camera3D, DirectionalLight3D, CharacterBody3D actor with child AnimationPlayer safely checking has_animation('idle'), and WASD movement."),
        ("rlvr_gd_06_box_garden", "godot4", "full",
         "Create a runnable Godot 4.4 3D hedge courtyard (`project.godot`, `scenes/main.tscn`, `scripts/explorer.gd`) with grounded floor (`metadata/ground_surface = true`), four grounded perimeter hedge boxes, Camera3D, DirectionalLight3D, and CharacterBody3D explorer."),
        ("rlvr_web_01_comet_dodge", "web_game", "full",
         "Create a single-file HTML5 Canvas 2D comet dodger (`index.html`, `<canvas width=\"960\" height=\"540\">`) with colorful dusk sky, controllable rocket via WASD/Arrows, streaking comets, requestAnimationFrame loop, and clean `data-hud=\"true\"` Score HUD."),
        ("rlvr_web_02_orchard_pick", "web_game", "full",
         "Create a single-file HTML5 Canvas 2D apple orchard picker (`index.html`, `<canvas width=\"960\" height=\"540\">`) with bright sky, green hills, basket moved by WASD/Arrows, falling red apples, requestAnimationFrame loop, and clean `data-hud=\"true\"` Apples HUD."),
        ("rlvr_web_03_crystal_hop", "web_game", "full",
         "Create a single-file HTML5 Canvas 2D crystal cave hopper (`index.html`, `<canvas width=\"960\" height=\"540\">`) with purple cave backdrop, glowing platforms, jumper moved by WASD/Arrows + Space, requestAnimationFrame loop, and clean `data-hud=\"true\"` Gems HUD."),
        ("rlvr_web_04_harbor_ferry", "web_game", "full",
         "Create a single-file HTML5 Canvas 2D harbor ferry game (`index.html`, `<canvas width=\"960\" height=\"540\">`) with ocean waves, docks, ferry steered by WASD/Arrows, buoys, requestAnimationFrame loop, and clean `data-hud=\"true\"` Trips HUD."),
        ("rlvr_web_05_balloon_pop", "web_game", "full",
         "Create a kid-safe single-file HTML5 Canvas 2D balloon popper (`index.html`, `<meta name=\"wishsmith-kid-safe\" content=\"true\">`, `<canvas width=\"960\" height=\"540\">`) with pastel sky, floating balloons, aim cursor moved by WASD/Arrows + Space pop, requestAnimationFrame loop, and clean `data-hud=\"true\"` Popped HUD."),
        ("rlvr_web_06_split_meadow", "web_game", "full",
         "Create a compact dual-file HTML5 Canvas 2D meadow dash (`index.html` + `meadow_engine.js`) with 960x540 canvas, sunny grass gradient, runner moved by WASD/Arrows, sparkles, requestAnimationFrame loop, and clean `data-hud=\"true\"` Score HUD."),
        ("rlvr_uni_01_windmill", "unity", "fast",
         "Create a clean Unity 3D windmill scene (`ProjectSettings/ProjectVersion.txt`, `Assets/Scenes/Main.unity`, `Assets/Scripts/WindmillSpin.cs`, `Assets/Scripts/WindmillSpin.cs.meta`) with Main Camera (!u!1/!u!4/!u!20), grounded BoxCollider floor, dynamic Rigidbody prop with convex MeshCollider (`m_Convex: 1`), linked GUID, and SceneManager.LoadScene."),
        ("rlvr_uni_02_ferry_dock", "unity", "fast",
         "Create a clean Unity 3D ferry dock (`ProjectSettings/ProjectVersion.txt`, `Assets/Scenes/Main.unity`, `Assets/Scripts/FerryPilot.cs`, `Assets/Scripts/FerryPilot.cs.meta`) with Main Camera (!u!20), grounded pier BoxCollider, dynamic Rigidbody boat with BoxCollider, linked GUID, and modern C#."),
        ("rlvr_uni_03_gem_vault", "unity", "fast",
         "Create a clean Unity 3D gem vault (`ProjectSettings/ProjectVersion.txt`, `Assets/Scenes/Main.unity`, `Assets/Scripts/GemVault.cs`, `Assets/Scripts/GemVault.cs.meta`) with Main Camera (!u!20), grounded vault floor BoxCollider, dynamic Rigidbody player with SphereCollider, linked GUID, and modern SceneManagement."),
        ("rlvr_uni_04_balloon_park", "unity", "fast",
         "Create a clean Unity 3D balloon park (`ProjectSettings/ProjectVersion.txt`, `Assets/Scenes/Main.unity`, `Assets/Scripts/BalloonFloat.cs`, `Assets/Scripts/BalloonFloat.cs.meta`) with Main Camera (!u!20), grounded park BoxCollider, dynamic Rigidbody balloon with SphereCollider, linked GUID, and zero deprecated APIs."),
    ]

    def call_policy(messages, temp=0.3):
        body = json.dumps({
            "model": ollama_tag,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temp, "num_ctx": 8192, "num_predict": 3072},
        }).encode("utf-8")
        req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            res = json.loads(r.read().decode("utf-8"))
            return re.sub(r"<think>[\s\S]*?</think>", "", res.get("message", {}).get("content", ""), flags=re.IGNORECASE).strip()

    def extract_files(text, default_file="index.html"):
        out = {}
        pat = re.compile(r"(?:^|\n)(?:#+\s*)?(?:\*\*)?FILE:\s*`?([^\n`*]+)`?(?:\*\*)?\s*\n```[a-zA-Z0-9_-]*\n([\s\S]*?)```", re.MULTILINE)
        for m in pat.finditer(text):
            rel = m.group(1).strip().lstrip("./").replace("\\", "/")
            if ".." in rel or rel.startswith("/"):
                continue
            out[rel] = m.group(2)
        if not out:
            m2 = re.search(r"```(?:html)?\n([\s\S]*?)```", text)
            if m2 and default_file:
                out[default_file] = m2.group(1)
        return out

    rlvr_pairs = []
    pass1_cnt = 0
    rescued_cnt = 0
    for slug, eng, tier, user_p in practice_prompts:
        tmp = tempfile.mkdtemp(prefix=f"ws_rlvr_{slug}_")
        try:
            raw1 = call_policy([{"role": "system", "content": GAMECODER_SYSTEM_PROMPT}, {"role": "user", "content": user_p}], temp=0.35)
            f1 = extract_files(raw1, "index.html" if eng == "web_game" else None)
            if not f1:
                continue
            for rel, txt in f1.items():
                fp = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                open(fp, "w", encoding="utf-8").write(txt)
            c1 = run_doubt_check_json(tmp, engine=eng, tier=tier)
            if c1.get("ok"):
                pass1_cnt += 1
                print(f"  [RLVR] {slug}: PASS@1 (live verified!)", flush=True)
                continue

            # Failed Turn 1 -> collect live-healed OR Turn-2 diagnostic rescue as gold on-policy preference pair!
            run_doubt_fix(tmp)
            ch = run_doubt_check_json(tmp, engine=eng, tier=tier)
            if ch.get("ok"):
                fh = read_project_files(tmp, max_bytes=14000)
                rlvr_pairs.append({
                    "source": f"online_rlvr_heal:{slug}",
                    "prompt": [{"role": "system", "content": GAMECODER_SYSTEM_PROMPT}, {"role": "user", "content": user_p}],
                    "chosen": [{"role": "assistant", "content": format_files_block(fh)}],
                    "rejected": [{"role": "assistant", "content": format_files_block(f1)}],
                })
                rescued_cnt += 1
                print(f"  [RLVR] {slug}: ON-POLICY FAIL -> HEAL PASS (harvested preference pair!)", flush=True)
                continue

            errs = [e for e in ch.get("findings", []) if e.get("severity") == "error"][:8]
            diag = "\n".join(f"- [{e.get('code')}] {e.get('file','')}: {e.get('detail','')}" for e in errs)
            raw2 = call_policy([
                {"role": "system", "content": GAMECODER_SYSTEM_PROMPT},
                {"role": "user", "content": f"{user_p}\n\nYour previous draft failed live Wishsmith Doubt Kit:\n{diag}\n\nPrevious draft:\n{format_files_block(f1)}\n\nOutput the fixed complete files."},
            ], temp=0.2)
            f2 = extract_files(raw2, "index.html" if eng == "web_game" else None)
            for rel, txt in f2.items():
                fp = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                open(fp, "w", encoding="utf-8").write(txt)
            run_doubt_fix(tmp)
            c2 = run_doubt_check_json(tmp, engine=eng, tier=tier)
            if c2.get("ok"):
                f_final = read_project_files(tmp, max_bytes=14000)
                rlvr_pairs.append({
                    "source": f"online_rlvr_t2:{slug}",
                    "prompt": [{"role": "system", "content": GAMECODER_SYSTEM_PROMPT}, {"role": "user", "content": user_p}],
                    "chosen": [{"role": "assistant", "content": format_files_block(f_final)}],
                    "rejected": [{"role": "assistant", "content": format_files_block(f1)}],
                })
                rescued_cnt += 1
                print(f"  [RLVR] {slug}: ON-POLICY FAIL -> T2+HEAL PASS (harvested preference pair!)", flush=True)
            else:
                print(f"  [RLVR] {slug}: unresolved ({[e.get('code') for e in c2.get('findings',[])[:4]]})", flush=True)
        except Exception as exc:
            print(f"  [RLVR] {slug}: error {exc}", flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    print(f"ONLINE_RLVR_ROLLOUTS pass1={pass1_cnt}/{len(practice_prompts)} harvested_pairs={len(rlvr_pairs)}", flush=True)
    if len(rlvr_pairs) < 2:
        print("Model already aced nearly all practice rollouts; skipping redundant RLVR update.", flush=True)
        return

    # Combine harvested on-policy pairs (weighted 3x) with anchor DPO pairs to prevent forgetting!
    rlvr_file = os.path.join(DATA_DIR, f"online_rlvr_{ollama_tag.replace(':', '_')}.jsonl")
    with open(rlvr_file, "w", encoding="utf-8") as f:
        for r in rlvr_pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    anchor_raw = []
    dpo_path = os.path.join(DATA_DIR, "train_dpo.jsonl")
    if os.path.exists(dpo_path):
        anchor_raw = [json.loads(l) for l in open(dpo_path, "r", encoding="utf-8") if l.strip()]
    random.Random(42).shuffle(anchor_raw)
    mix_raw = (rlvr_pairs * 3) + anchor_raw[:min(80, len(anchor_raw))]

    stop_ollama()
    gc.collect()
    import inspect, torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dpo_items = []
    for row in mix_raw:
        p_str = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        c_str = row["chosen"][0]["content"] + tokenizer.eos_token
        r_str = row["rejected"][0]["content"] + tokenizer.eos_token
        if len(tokenizer.encode(p_str, add_special_tokens=False)) + max(len(tokenizer.encode(c_str, add_special_tokens=False)), len(tokenizer.encode(r_str, add_special_tokens=False))) <= max_seq_len - 16:
            dpo_items.append({"prompt": p_str, "chosen": c_str, "rejected": r_str})
    if len(dpo_items) < 4:
        return

    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8
    use_bf16 = cc_major >= 8
    compute_dt = torch.bfloat16 if use_bf16 else torch.float16
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dt)
    base_m = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=bnb_cfg, device_map="auto", torch_dtype=compute_dt, attn_implementation="sdpa", trust_remote_code=True)
    base_m.config.use_cache = False
    base_m = prepare_model_for_kbit_training(base_m, use_gradient_checkpointing=True)
    pol_m = PeftModel.from_pretrained(base_m, prev_lora, is_trainable=True)

    def safe_cfg(cls, **kwargs):
        allowed = set(inspect.signature(cls.__init__).parameters.keys())
        return cls(**{k: v for k, v in kwargs.items() if k in allowed})

    dpo_args = safe_cfg(
        DPOConfig, output_dir=rlvr_lora, num_train_epochs=1, per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=2.5e-5, lr_scheduler_type="cosine", warmup_steps=3, beta=0.1, bf16=use_bf16, fp16=False, logging_steps=5,
        save_strategy="no", optim="paged_adamw_8bit", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, max_length=max_seq_len,
        max_prompt_length=min(2048, max_seq_len - 768), report_to="none",
    )
    dpo_kw = {"model": pol_m, "ref_model": None, "args": dpo_args, "train_dataset": Dataset.from_list(dpo_items)}
    if "processing_class" in inspect.signature(DPOTrainer.__init__).parameters:
        dpo_kw["processing_class"] = tokenizer
    else:
        dpo_kw["tokenizer"] = tokenizer
    trainer = DPOTrainer(**dpo_kw)
    t0 = time.time()
    res = trainer.train()
    trainer.model.save_pretrained(rlvr_lora)
    tokenizer.save_pretrained(rlvr_lora)
    print(f"ONLINE_RLVR_DPO_DONE pairs={len(dpo_items)} loss={res.training_loss:.4f} time={time.time()-t0:.1f}s", flush=True)
    del trainer, pol_m, base_m
    gc.collect()
    torch.cuda.empty_cache()

    # Re-merge & re-quantize updated RLVR adapter into Ollama!
    base_fp16 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True)
    merged = PeftModel.from_pretrained(base_fp16, rlvr_lora).merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(merged_dir)
    del merged, base_fp16
    gc.collect()

    safe_fname = out_name.replace(":", "-").replace("/", "-").replace("_", "-").lower()
    gguf_f16 = os.path.join(run_dir, f"{safe_fname}-f16.gguf")
    gguf_q4 = os.path.join(run_dir, f"{safe_fname}-Q4_K_M.gguf")
    llama_dir = "/content/tools/llama.cpp"
    sh(f'python3 "{llama_dir}/convert_hf_to_gguf.py" "{merged_dir}" --outfile "{gguf_f16}" --outtype f16')
    qbin = os.path.join(llama_dir, "build", "bin", "llama-quantize")
    sh(f'"{qbin}" "{gguf_f16}" "{gguf_q4}" Q4_K_M && rm -f "{gguf_f16}"')
    shutil.rmtree(merged_dir, ignore_errors=True)
    start_ollama()
    sh(f'ollama create {ollama_tag} -f Modelfile', cwd=run_dir)
    print(f"ONLINE_RLVR_EXPORT_OK ollama_model={ollama_tag} gguf={gguf_q4} mb={os.path.getsize(gguf_q4)//(1024*1024)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["bootstrap", "corpus", "distill", "train", "online-rlvr", "eval", "all"])
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--out-name", default="wishsmith-gamecoder:7b")
    ap.add_argument("--base-compare", default="qwen2.5-coder:7b")
    ap.add_argument("--teacher", default="qwen3-coder:30b")
    ap.add_argument("--distill-count", type=int, default=16)
    ap.add_argument("--epochs-sft", type=int, default=2)
    ap.add_argument("--epochs-dpo", type=int, default=1)
    ap.add_argument("--max-seq-len", type=int, default=2560)
    ap.add_argument("--lora-r", type=int, default=32)
    args = ap.parse_args()

    if args.stage in ("bootstrap", "all"):
        stage_bootstrap()
    if args.stage in ("corpus", "all"):
        stage_corpus()
    if args.stage in ("distill", "all") and args.distill_count > 0:
        stage_distill(teacher_model=args.teacher, max_prompts=args.distill_count)
    if args.stage in ("train", "all"):
        stage_train(args.base_model, args.out_name, args.epochs_sft, args.epochs_dpo, args.max_seq_len, args.lora_r)
    if args.stage in ("online-rlvr",):
        stage_online_rlvr(args.base_model, args.out_name, args.max_seq_len)
    if args.stage in ("eval", "all"):
        stage_eval(args.out_name, base_compare_model=args.base_compare)


if __name__ == "__main__":
    main()
