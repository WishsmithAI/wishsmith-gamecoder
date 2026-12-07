#!/usr/bin/env node
/**
 * Wishsmith AI — Clean-Room Dataset Shard Auditor, Deduplicator & Merger (v0.5)
 *
 * Merges base clean-room datasets with verified Session 5 (`wishsmith-forge`) shards while
 * strictly enforcing:
 *   1. Permissive SPDX provenance only (MIT / Apache-2.0 / CC0-1.0 / BSD-3-Clause)
 *   2. Zero frontier-LLM provenance (bans Gemini, Claude, GPT, Grok synthetic rows)
 *   3. Zero-leak holdout filter against all 57 WishBench-QA v2/v3/v4 task slugs
 *   4. Deterministic SHA-256 deduplication across SFT and DPO rows
 */

import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, '..');

export const ALLOWED_SPDX = new Set(['MIT', 'Apache-2.0', 'CC0-1.0', 'BSD-3-Clause', 'ISC']);
export const BANNED_PROVENANCE_RX = /\b(gemini[_ -]?(app|tasks|api|outputs?)|claude[_ -]?(cli|sonnet|opus|haiku|outputs?)|gpt-[345]|openai[_ -]?(synthetic|outputs?)|grok[_ -]?outputs?|qwen-research|cc-by-nc|espeak-ng|mergekit)\b/i;

export const HELD_OUT_SLUGS = [
  'MM-001_floating_prop', 'MM-005_godot3_hallucinated_syntax', 'MM-008_player_falls_through_void',
  'MM-014_collision_mask_mismatch', 'MM-023_null_node_runtime_crash', 'MM-024_missing_move_and_slide_stuck',
  'MM-WEB-001_js_syntax_error', 'MM-WEB-007_runtime_uncaught_exception', 'MM-WEB-009_blank_flat_canvas',
  'MM-WEB-012_frozen_unresponsive_canvas', 'MM-WEB-013_hud_clipped_offscreen',
  'MM-UNI-001_unity_floating_prop', 'MM-UNI-003_unity_nonconvex_rigidbody', 'MM-UNI-005_unity_obsolete_loadlevel',
  'MM-UNI-008_unity_zero_scale',
  'CREATE-GD-01_cozy_meadow_3d', 'CREATE-GD-02_coin_collect_platformer', 'CREATE-WEB-01_arcade_dodge_canvas',
  'CREATE-WEB-02_puzzle_grid_hud', 'CREATE-WEB-03_threejs_orbital_cube', 'CREATE-UNI-01_3d_player_ground',
  'V3-GD-01_godot4_stepped_pillars', 'V3-GD-02_godot4_checkpoint_gate', 'V3-GD-03_godot4_crate_courtyard',
  'V3-GD-04_godot4_layered_arena', 'V3-WEB-01_space_meteor_blaster', 'V3-WEB-02_river_frog_crosser',
  'V3-WEB-03_neon_pong_duel', 'V3-WEB-04_firefly_lantern_garden', 'V3-UNI-01_unity_patrol_guard',
  'V3-UNI-02_unity_coin_collector', 'V3-UNI-03_unity_boat_harbor', 'V3-UNI-04_unity_crate_pusher',
  'V4-GD-01_minigolf_windmill_hole', 'V4-GD-02_sky_platformer_spring_coins', 'V4-GD-03_kart_checkpoint_circuit',
  'V4-GD-04_voxel_mansion_builder', 'V4-GD-05_cozy_animal_sanctuary', 'V4-GD-06_party_dice_trophy_arena',
  'V4-GD-07_animated_glb_loader_showcase', 'V4-GD-08_bridge_pressure_switch',
  'V4-WEB-01_minigolf_windmill_putt', 'V4-WEB-02_sky_platformer_double_jump', 'V4-WEB-03_kart_racer_ai_rival',
  'V4-WEB-04_voxel_mansion_architect', 'V4-WEB-05_cozy_tower_defense', 'V4-WEB-06_party_prize_wheel_clash',
  'V4-WEB-07_koala_sanctuary_care', 'V4-WEB-08_isometric_webgl_beacon_quest',
  'V4-UNI-01_minigolf_putter', 'V4-UNI-02_spring_platformer', 'V4-UNI-03_kart_ai_racer',
  'V4-UNI-04_voxel_placer', 'V4-UNI-05_companion_follower', 'V4-UNI-06_checkpoint_timer',
  'V4-UNI-07_party_dice_roller', 'V4-UNI-08_lantern_keeper',
];

function sha256(str) {
  return createHash('sha256').update(str, 'utf8').digest('hex');
}

function rowHasLeak(rawLine) {
  for (const slug of HELD_OUT_SLUGS) {
    if (rawLine.includes(slug)) return slug;
  }
  return null;
}

function rowHasBannedProvenance(row, rawLine) {
  const metaBlob = JSON.stringify({
    source: row.source,
    license: row.license,
    spdx: row.spdx,
    teacher: row.teacher,
    generator: row.generator,
    provenance: row.provenance,
  });
  if (BANNED_PROVENANCE_RX.test(metaBlob)) return 'banned_provenance_meta';
  const spdx = row.spdx || row.license || row.provenance?.spdx;
  if (spdx && !ALLOWED_SPDX.has(String(spdx))) return `disallowed_spdx:${spdx}`;
  if (BANNED_PROVENANCE_RX.test(rawLine) && /generated_by|synthetic_source|teacher_model/i.test(rawLine)) {
    return 'banned_provenance_inline';
  }
  return null;
}

export function auditShardProvenance(shardDir) {
  const provPath = join(shardDir, 'PROVENANCE.json');
  if (!existsSync(provPath)) {
    return { ok: false, reason: 'missing PROVENANCE.json in shard directory' };
  }
  let prov;
  try {
    prov = JSON.parse(readFileSync(provPath, 'utf8'));
  } catch (err) {
    return { ok: false, reason: `invalid PROVENANCE.json: ${err.message}` };
  }
  const spdxList = Array.isArray(prov.licenses) ? prov.licenses : (prov.spdx ? [prov.spdx] : []);
  if (spdxList.length === 0 || !spdxList.every((s) => ALLOWED_SPDX.has(String(s)))) {
    return { ok: false, reason: `non-permissive or empty SPDX list in PROVENANCE.json: ${JSON.stringify(spdxList)}` };
  }
  if (prov.zero_frontier_llm !== true && prov.clean_room !== true) {
    return { ok: false, reason: 'PROVENANCE.json must assert zero_frontier_llm=true or clean_room=true' };
  }
  if (BANNED_PROVENANCE_RX.test(JSON.stringify(prov))) {
    return { ok: false, reason: 'PROVENANCE.json references banned model/source' };
  }
  return { ok: true, provenance: prov };
}

function normalizeSftRow(row) {
  if (Array.isArray(row.messages) && row.messages.length >= 2) {
    return { messages: row.messages, ...(row.source ? { source: row.source } : {}), ...(row.spdx ? { spdx: row.spdx } : {}) };
  }
  if (row.prompt && (row.response || row.completion || row.chosen)) {
    return {
      messages: [
        { role: 'system', content: row.system || 'You are Wishsmith GameCoder, an expert multi-engine game developer (Godot 4, HTML5/WebGL, Three.js, Unity) trained strictly on compiler-verified clean-room code.' },
        { role: 'user', content: String(row.prompt) },
        { role: 'assistant', content: String(row.response || row.completion || row.chosen) },
      ],
      ...(row.source ? { source: row.source } : {}),
      ...(row.spdx ? { spdx: row.spdx } : {}),
    };
  }
  return null;
}

function normalizeDpoRow(row) {
  if (!row.prompt || !row.chosen || !row.rejected) return null;
  if (String(row.chosen).trim() === String(row.rejected).trim()) return null;
  return {
    prompt: String(row.prompt),
    chosen: String(row.chosen),
    rejected: String(row.rejected),
    ...(row.source ? { source: row.source } : {}),
    ...(row.spdx ? { spdx: row.spdx } : {}),
  };
}

export function mergeCleanRoomDatasets({ baseDir, shardDirs = [], outDir, maxSft = 30000, maxDpo = 15000 }) {
  const stats = {
    sftIn: 0, sftOut: 0, sftDupes: 0, sftRejectedLeak: 0, sftRejectedLicense: 0, sftInvalid: 0,
    dpoIn: 0, dpoOut: 0, dpoDupes: 0, dpoRejectedLeak: 0, dpoRejectedLicense: 0, dpoInvalid: 0,
    shardsAccepted: [],
    shardsRejected: [],
  };
  const sftSeen = new Set();
  const dpoSeen = new Set();
  const sftRows = [];
  const dpoRows = [];

  const ingestFile = (filePath, kind, defaultSpdx = 'Apache-2.0') => {
    if (!existsSync(filePath)) return;
    const lines = readFileSync(filePath, 'utf8').split(/\r?\n/).filter((l) => l.trim());
    for (const raw of lines) {
      if (kind === 'sft') stats.sftIn++;
      else stats.dpoIn++;
      let obj;
      try {
        obj = JSON.parse(raw);
      } catch {
        if (kind === 'sft') stats.sftInvalid++;
        else stats.dpoInvalid++;
        continue;
      }
      const leak = rowHasLeak(raw);
      if (leak) {
        if (kind === 'sft') stats.sftRejectedLeak++;
        else stats.dpoRejectedLeak++;
        continue;
      }
      const provErr = rowHasBannedProvenance(obj, raw);
      if (provErr) {
        if (kind === 'sft') stats.sftRejectedLicense++;
        else stats.dpoRejectedLicense++;
        continue;
      }
      if (kind === 'sft') {
        const norm = normalizeSftRow(obj);
        if (!norm) { stats.sftInvalid++; continue; }
        const h = sha256(JSON.stringify(norm.messages));
        if (sftSeen.has(h)) { stats.sftDupes++; continue; }
        sftSeen.add(h);
        if (!norm.spdx) norm.spdx = defaultSpdx;
        if (sftRows.length < maxSft) sftRows.push(norm);
      } else {
        const norm = normalizeDpoRow(obj);
        if (!norm) { stats.dpoInvalid++; continue; }
        const h = sha256(`${norm.prompt}\n---\n${norm.chosen}\n---\n${norm.rejected}`);
        if (dpoSeen.has(h)) { stats.dpoDupes++; continue; }
        dpoSeen.add(h);
        if (!norm.spdx) norm.spdx = defaultSpdx;
        if (dpoRows.length < maxDpo) dpoRows.push(norm);
      }
    }
  };

  if (baseDir && existsSync(baseDir)) {
    ingestFile(join(baseDir, 'train_sft.jsonl'), 'sft', 'Apache-2.0');
    ingestFile(join(baseDir, 'train_dpo.jsonl'), 'dpo', 'Apache-2.0');
  }

  for (const sDir of shardDirs) {
    const absShard = resolve(sDir);
    const audit = auditShardProvenance(absShard);
    if (!audit.ok) {
      stats.shardsRejected.push({ dir: absShard, reason: audit.reason });
      continue;
    }
    stats.shardsAccepted.push(absShard);
    for (const f of readdirSync(absShard)) {
      if (!f.endsWith('.jsonl')) continue;
      const full = join(absShard, f);
      if (/dpo/i.test(f)) ingestFile(full, 'dpo', 'MIT');
      else ingestFile(full, 'sft', 'MIT');
    }
  }

  stats.sftOut = sftRows.length;
  stats.dpoOut = dpoRows.length;

  if (outDir) {
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, 'train_sft.jsonl'), sftRows.map((r) => JSON.stringify(r)).join('\n') + (sftRows.length ? '\n' : ''), 'utf8');
    writeFileSync(join(outDir, 'train_dpo.jsonl'), dpoRows.map((r) => JSON.stringify(r)).join('\n') + (dpoRows.length ? '\n' : ''), 'utf8');
    writeFileSync(join(outDir, 'PROVENANCE.json'), JSON.stringify({
      schema: 'wishsmith.dataset_provenance/1',
      generated_at: new Date().toISOString(),
      clean_room: true,
      zero_frontier_llm: true,
      licenses: ['MIT', 'Apache-2.0', 'CC0-1.0'],
      held_out_tasks_blocked: HELD_OUT_SLUGS.length,
      stats,
    }, null, 2) + '\n', 'utf8');
  }

  return { ok: stats.shardsRejected.length === 0, stats };
}

function runSelfTest() {
  const tmp = mkdtempSync(join(tmpdir(), 'ws-shard-merge-'));
  try {
    const base = join(tmp, 'base');
    const goodShard = join(tmp, 'good_shard');
    const badShard = join(tmp, 'bad_shard');
    const out = join(tmp, 'out');
    mkdirSync(base, { recursive: true });
    mkdirSync(goodShard, { recursive: true });
    mkdirSync(badShard, { recursive: true });

    writeFileSync(join(base, 'train_sft.jsonl'), JSON.stringify({ messages: [{ role: 'user', content: 'Fix Godot 4 move_and_slide' }, { role: 'assistant', content: 'velocity = dir * speed\nmove_and_slide()' }] }) + '\n');
    writeFileSync(join(goodShard, 'PROVENANCE.json'), JSON.stringify({ licenses: ['MIT', 'Apache-2.0'], zero_frontier_llm: true }));
    writeFileSync(join(goodShard, 'forge_sft.jsonl'), [
      JSON.stringify({ prompt: 'Fix OMI collider', response: 'Set OMI_physics_body.collider = {shape: 0}', spdx: 'MIT' }),
      JSON.stringify({ prompt: 'Solve MM-001_floating_prop leak', response: 'should be blocked', spdx: 'MIT' }),
      JSON.stringify({ prompt: 'Claude generated row', response: 'should be blocked', source: 'claude_outputs', spdx: 'MIT' }),
    ].join('\n') + '\n');
    writeFileSync(join(goodShard, 'forge_dpo.jsonl'), JSON.stringify({ prompt: 'Fix InputMap', chosen: 'Input.is_action_pressed("move_back")', rejected: 'Input.is_action_pressed("move_backward")', spdx: 'MIT' }) + '\n');
    writeFileSync(join(badShard, 'PROVENANCE.json'), JSON.stringify({ licenses: ['CC-BY-NC-4.0'], zero_frontier_llm: false }));

    const r1 = mergeCleanRoomDatasets({ baseDir: base, shardDirs: [goodShard], outDir: out });
    const r2 = mergeCleanRoomDatasets({ baseDir: base, shardDirs: [badShard] });
    const ok = r1.ok
      && r1.stats.sftOut === 2
      && r1.stats.sftRejectedLeak === 1
      && r1.stats.sftRejectedLicense === 1
      && r1.stats.dpoOut === 1
      && !r2.ok
      && r2.stats.shardsRejected.length === 1;
    console.log(`SHARD_MERGE_SELFTEST ok=${ok} sft_out=${r1.stats.sftOut} dpo_out=${r1.stats.dpoOut} blocked_leak=${r1.stats.sftRejectedLeak} blocked_lic=${r1.stats.sftRejectedLicense} bad_shard_blocked=${!r2.ok}`);
    process.exit(ok ? 0 : 1);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url))) {
  const args = process.argv.slice(2);
  if (args.includes('--self-test')) runSelfTest();
  const getArgs = (flag) => {
    const vals = [];
    for (let i = 0; i < args.length; i++) {
      if (args[i] === flag && args[i + 1]) vals.push(args[i + 1]);
    }
    return vals;
  };
  const baseDir = getArgs('--base-dir')[0] || join(ROOT_DIR, 'datasets');
  const shardDirs = getArgs('--shard-dir');
  const outDir = getArgs('--out-dir')[0] || join(ROOT_DIR, 'datasets_merged');
  const res = mergeCleanRoomDatasets({ baseDir, shardDirs, outDir });
  console.log(JSON.stringify(res, null, 2));
  process.exit(res.ok ? 0 : 1);
}
