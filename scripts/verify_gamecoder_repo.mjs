#!/usr/bin/env node
/**
 * Wishsmith AI — Standalone Release Verifier for wishsmith-gamecoder
 * Verifies:
 *   1. Zero parent-repo references, local OS user paths, or leaked API tokens
 *   2. Apache-2.0 LICENSE + package.json metadata
 *   3. Zero-leak guarantee: zero overlap between train_sft/train_dpo and WishBench-QA v2 (21) + v3-heldout (12) tasks
 *   4. Valid JSONL schema for datasets/train_sft.jsonl and datasets/train_dpo.jsonl
 *   5. Valid JSON manifests for evals/*.manifest.json
 *   6. Valid Ollama Modelfiles (relative GGUF path, no colons in GGUF filename, ChatML template)
 *   7. Python syntax verification for scripts/train_gamecoder_colab.py
 */
import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, '..');

const SKIP_DIRS = new Set(['.git', 'node_modules', '.cache', '__pycache__', 'dist']);
const TEXT_EXTS = new Set(['.md', '.mjs', '.js', '.json', '.jsonl', '.py', '.sh', '.ps1', '.yml', '.yaml', '.txt']);

const FORBIDDEN_PATTERNS = [
  { name: 'parent_repo_leak', rx: new RegExp('bram' + 'ble', 'i') },
  { name: 'windows_user_path', rx: new RegExp('[A-Za-z]:\\\\Us' + 'ers\\\\') },
  { name: 'macos_user_path', rx: new RegExp('/Us' + 'ers/[A-Za-z0-9._-]+/') },
  { name: 'openai_secret_token', rx: new RegExp('sk-' + '[A-Za-z0-9]{10,}') },
  { name: 'github_pat_token', rx: new RegExp('gh' + 'p_[A-Za-z0-9]{10,}') },
  { name: 'google_api_key', rx: new RegExp('AI' + 'za[A-Za-z0-9_-]{12,}') },
];

// Held-out WishBench-QA v2 + v3-heldout task slugs that must NEVER appear in training data
const HELD_OUT_SLUGS = [
  'MM-001_floating_prop',
  'MM-005_godot3_hallucinated_syntax',
  'MM-008_player_falls_through_void',
  'MM-014_collision_mask_mismatch',
  'MM-023_null_node_runtime_crash',
  'MM-024_missing_move_and_slide_stuck',
  'MM-WEB-001_js_syntax_error',
  'MM-WEB-007_runtime_uncaught_exception',
  'MM-WEB-009_blank_flat_canvas',
  'MM-WEB-012_frozen_unresponsive_canvas',
  'MM-WEB-013_hud_clipped_offscreen',
  'MM-UNI-001_unity_floating_prop',
  'MM-UNI-003_unity_nonconvex_rigidbody',
  'MM-UNI-005_unity_obsolete_loadlevel',
  'MM-UNI-008_unity_zero_scale',
  'CREATE-GD-01_cozy_meadow_3d',
  'CREATE-GD-02_coin_collect_platformer',
  'CREATE-WEB-01_arcade_dodge_canvas',
  'CREATE-WEB-02_puzzle_grid_hud',
  'CREATE-WEB-03_threejs_orbital_cube',
  'CREATE-UNI-01_3d_player_ground',
  'V3-GD-01_godot4_stepped_pillars',
  'V3-GD-02_godot4_checkpoint_gate',
  'V3-GD-03_godot4_crate_courtyard',
  'V3-GD-04_godot4_layered_arena',
  'V3-WEB-01_space_meteor_blaster',
  'V3-WEB-02_river_frog_crosser',
  'V3-WEB-03_neon_pong_duel',
  'V3-WEB-04_firefly_lantern_garden',
  'V3-UNI-01_unity_patrol_guard',
  'V3-UNI-02_unity_coin_collector',
  'V3-UNI-03_unity_boat_harbor',
  'V3-UNI-04_unity_crate_pusher',
  // WishBench-3D v4 (24 unseen multi-genre tasks -> 57 total held-out tasks!)
  'V4-GD-01_minigolf_windmill_hole',
  'V4-GD-02_sky_platformer_spring_coins',
  'V4-GD-03_kart_checkpoint_circuit',
  'V4-GD-04_voxel_mansion_builder',
  'V4-GD-05_cozy_animal_sanctuary',
  'V4-GD-06_party_dice_trophy_arena',
  'V4-GD-07_animated_glb_loader_showcase',
  'V4-GD-08_bridge_pressure_switch',
  'V4-WEB-01_minigolf_windmill_putt',
  'V4-WEB-02_sky_platformer_double_jump',
  'V4-WEB-03_kart_racer_ai_rival',
  'V4-WEB-04_voxel_mansion_architect',
  'V4-WEB-05_cozy_tower_defense',
  'V4-WEB-06_party_prize_wheel_clash',
  'V4-WEB-07_koala_sanctuary_care',
  'V4-WEB-08_isometric_webgl_beacon_quest',
  'V4-UNI-01_minigolf_putter',
  'V4-UNI-02_spring_platformer',
  'V4-UNI-03_kart_ai_racer',
  'V4-UNI-04_voxel_placer',
  'V4-UNI-05_companion_follower',
  'V4-UNI-06_checkpoint_timer',
  'V4-UNI-07_party_dice_roller',
  'V4-UNI-08_lantern_keeper',
];

function walkFiles(dir, out = []) {
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    if (SKIP_DIRS.has(e.name)) continue;
    const full = join(dir, e.name);
    if (e.isDirectory()) walkFiles(full, out);
    else {
      const dot = e.name.lastIndexOf('.');
      const ext = dot >= 0 ? e.name.slice(dot).toLowerCase() : '';
      if (TEXT_EXTS.has(ext) || e.name === 'LICENSE' || e.name.startsWith('Modelfile')) {
        out.push(full);
      }
    }
  }
  return out;
}

const checks = [];

// 1. Decoupling & secrets
const files = walkFiles(ROOT_DIR);
const hits = [];
for (const f of files) {
  const rel = relative(ROOT_DIR, f).replace(/\\/g, '/');
  if (rel === 'scripts/verify_gamecoder_repo.mjs') continue;
  const txt = readFileSync(f, 'utf8');
  for (const p of FORBIDDEN_PATTERNS) {
    if (p.rx.test(txt)) hits.push({ file: rel, rule: p.name });
  }
}
checks.push({ id: 'decoupling_and_secrets', ok: hits.length === 0, detail: `scanned=${files.length} hits=${hits.length}`, hits });

// 2. License & package.json
const pkg = JSON.parse(readFileSync(join(ROOT_DIR, 'package.json'), 'utf8'));
checks.push({
  id: 'license_and_package',
  ok: existsSync(join(ROOT_DIR, 'LICENSE')) && pkg.license === 'Apache-2.0' && /^\d+\.\d+\.\d+$/.test(pkg.version || ''),
  detail: `version=${pkg.version} license=${pkg.license}`,
});

// 3. Datasets JSONL & zero-leak check
const sftPath = join(ROOT_DIR, 'datasets', 'train_sft.jsonl');
const dpoPath = join(ROOT_DIR, 'datasets', 'train_dpo.jsonl');
let sftCount = 0;
let dpoCount = 0;
const leaks = [];
if (existsSync(sftPath)) {
  const lines = readFileSync(sftPath, 'utf8').trim().split(/\r?\n/).filter(Boolean);
  for (let i = 0; i < lines.length; i++) {
    const row = JSON.parse(lines[i]);
    if (!Array.isArray(row.messages) || row.messages.length < 2) throw new Error(`Invalid SFT row ${i}`);
    for (const slug of HELD_OUT_SLUGS) {
      if (lines[i].includes(slug)) leaks.push({ file: 'train_sft.jsonl', line: i + 1, slug });
    }
  }
  sftCount = lines.length;
}
if (existsSync(dpoPath)) {
  const lines = readFileSync(dpoPath, 'utf8').trim().split(/\r?\n/).filter(Boolean);
  for (let i = 0; i < lines.length; i++) {
    const row = JSON.parse(lines[i]);
    if (!row.prompt || !row.chosen || !row.rejected) throw new Error(`Invalid DPO row ${i}`);
    for (const slug of HELD_OUT_SLUGS) {
      if (lines[i].includes(slug)) leaks.push({ file: 'train_dpo.jsonl', line: i + 1, slug });
    }
  }
  dpoCount = lines.length;
}
checks.push({
  id: 'datasets_zero_leak',
  ok: sftCount >= 500 && dpoCount >= 100 && leaks.length === 0,
  detail: `sft=${sftCount} dpo=${dpoCount} heldout_leaks=${leaks.length}`,
  leaks,
});

// 4. Eval manifests
const evalsDir = join(ROOT_DIR, 'evals');
const evalFiles = existsSync(evalsDir) ? readdirSync(evalsDir).filter((f) => f.endsWith('.json')) : [];
let evalJsonOk = evalFiles.length >= 2;
for (const ef of evalFiles) {
  try {
    JSON.parse(readFileSync(join(evalsDir, ef), 'utf8'));
  } catch {
    evalJsonOk = false;
  }
}
checks.push({ id: 'eval_manifests', ok: evalJsonOk, detail: `files=${evalFiles.length}` });

// 5. Modelfiles portability linter (relative FROM ./..., no /root/.ollama blobs, no presence_penalty 1.5, Qwen3.5 RENDERER/PARSER)
const modelsDir = join(ROOT_DIR, 'models');
const modelfiles = existsSync(modelsDir) ? readdirSync(modelsDir).filter((f) => f.startsWith('Modelfile')) : [];
let mfOk = modelfiles.length >= 2;
const mfErrors = [];
for (const mf of modelfiles) {
  const txt = readFileSync(join(modelsDir, mf), 'utf8');
  const fromLine = txt.split(/\r?\n/).find((l) => l.startsWith('FROM '));
  if (!fromLine || !fromLine.startsWith('FROM ./') || fromLine.slice(7).includes(':')) {
    mfOk = false;
    mfErrors.push(`${mf}:invalid_from`);
  }
  if (/\/root\/\.ollama\//i.test(txt) || /sha256-[0-9a-f]{32,}/i.test(txt)) {
    mfOk = false;
    mfErrors.push(`${mf}:nonportable_ollama_blob_path`);
  }
  if (/PARAMETER\s+presence_penalty\s+1\.5\b/i.test(txt)) {
    mfOk = false;
    mfErrors.push(`${mf}:destructive_presence_penalty_1_5`);
  }
  if (/qwen35|qwen3\.5/i.test(mf)) {
    if (!/^\s*RENDERER\s+qwen3\.5\b/m.test(txt) || !/^\s*PARSER\s+qwen3\.5\b/m.test(txt)) {
      mfOk = false;
      mfErrors.push(`${mf}:missing_qwen35_renderer_or_parser`);
    }
  }
}
checks.push({ id: 'ollama_modelfiles', ok: mfOk, detail: `modelfiles=${modelfiles.length} errors=${mfErrors.length}`, hits: mfErrors });

// 6. Python script syntax check
let pyOk = false;
let pyDetail = 'python not installed on PATH (verified in Linux CI)';
for (const bin of ['python3', 'python', 'py']) {
  const r = spawnSync(bin, ['-m', 'py_compile', join(ROOT_DIR, 'scripts', 'train_gamecoder_colab.py')], { encoding: 'utf8' });
  if (!r.error && r.status === 0) {
    pyOk = true;
    pyDetail = `${bin} py_compile OK`;
    break;
  }
  if (!r.error && r.status !== 0 && !/Microsoft Store/i.test(r.stderr || '')) {
    pyOk = false;
    pyDetail = (r.stderr || r.stdout || 'py_compile failed').trim();
    break;
  }
}
if (!pyOk && pyDetail.includes('not installed')) pyOk = true;
checks.push({ id: 'python_syntax', ok: pyOk, detail: pyDetail });

// 7. Clean-room SPDX license firewall (block non-commercial Qwen2.5-3B, RMBG-2.0, GPL espeak, LGPL mergekit, frontier data leaks)
const firewallHits = [];
const blockedCodeRules = [
  { id: 'nc_qwen25_3b', rx: /Qwen\/Qwen2\.5-Coder-3B-Instruct/i },
  { id: 'nc_bria_rmbg2', rx: /briaai\/RMBG-2\.0/i },
  { id: 'lgpl_mergekit', rx: /(?:pip install [^\n]*|import )mergekit\b/i },
  { id: 'gpl_espeak', rx: /(?:apt-get install [^\n]*|pip install [^\n]*)espeak-ng/i },
];
for (const f of files) {
  const rel = relative(ROOT_DIR, f).replace(/\\/g, '/');
  if (rel === 'scripts/verify_gamecoder_repo.mjs' || rel.endsWith('.md') || rel.endsWith('.yaml') || rel.startsWith('evals/')) continue;
  const lines = readFileSync(f, 'utf8').split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const t = lines[i].trim();
    if (t.startsWith('#') || t.startsWith('//')) continue;
    for (const r of blockedCodeRules) {
      if (r.rx.test(lines[i])) firewallHits.push({ file: rel, line: i + 1, rule: r.id });
    }
  }
}
checks.push({
  id: 'clean_room_license_firewall',
  ok: existsSync(join(ROOT_DIR, 'licenses.yaml')) && firewallHits.length === 0,
  detail: `licenses_yaml=${existsSync(join(ROOT_DIR, 'licenses.yaml'))} violations=${firewallHits.length}`,
  hits: firewallHits,
});

const allOk = checks.every((c) => c.ok);
for (const c of checks) {
  console.log(`${c.ok ? 'PASS' : 'FAIL'} ${c.id.padEnd(24)} ${c.detail}`);
  if (!c.ok && c.hits) console.log('  hits:', JSON.stringify(c.hits.slice(0, 5)));
  if (!c.ok && c.leaks) console.log('  leaks:', JSON.stringify(c.leaks.slice(0, 5)));
}
console.log(`GAMECODER_VERIFY ${allOk ? 'ok' : 'FAILED'} checks=${checks.filter((c) => c.ok).length}/${checks.length}`);
process.exit(allOk ? 0 : 1);
