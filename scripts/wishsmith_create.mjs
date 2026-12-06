#!/usr/bin/env node
/**
 * Wishsmith-GameCoder — One-Command Local Game Generator & Self-Healing Runner (Zero Dependencies)
 *
 * Usage:
 *   node scripts/wishsmith_create.mjs --prompt "Create a 3D mini-golf castle" --engine godot4 --out ./my_golf --model wishsmith-gamecoder:14b
 *   node scripts/wishsmith_create.mjs --self-test
 */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const SYSTEM_PROMPT = [
  'You are Wishsmith-GameCoder, an expert multi-engine game developer (Godot 4.4, HTML5 Canvas/WebGL, Unity YAML/C#).',
  'Output EVERY created file in full using this exact format:',
  '',
  'FILE: relative/path/to/file.ext',
  '```',
  '<complete file content>',
  '```',
  '',
  'Never use placeholders like `// ... rest of file`. Keep projects self-contained with zero external URLs.',
].join('\n');

export function parseFileBlocks(text, defaultFile = 'index.html') {
  const out = {};
  const rx = /(?:^|\n)(?:#+\s*)?(?:\*\*)?FILE:\s*`?([^\n`*]+)`?(?:\*\*)?\s*\n```[a-zA-Z0-9_-]*\n([\s\S]*?)```/gm;
  let m;
  while ((m = rx.exec(String(text || ''))) !== null) {
    const rel = m[1].trim().replace(/^\.\//, '').replace(/\\/g, '/');
    if (!rel || rel.includes('..') || rel.startsWith('/')) continue;
    out[rel] = m[2];
  }
  if (Object.keys(out).length === 0 && defaultFile) {
    const fb = String(text || '').match(/```(?:html|gdscript|csharp)?\n([\s\S]*?)```/i);
    if (fb) out[defaultFile] = fb[1];
  }
  return out;
}

export function writeFileBlocks(outDir, files) {
  const abs = resolve(outDir);
  mkdirSync(abs, { recursive: true });
  const written = [];
  for (const [rel, content] of Object.entries(files)) {
    const dst = resolve(abs, rel);
    if (!dst.startsWith(abs)) continue;
    mkdirSync(dirname(dst), { recursive: true });
    writeFileSync(dst, content, 'utf8');
    written.push(rel);
  }
  return written;
}

async function generateWithOllama({ prompt, engine, model, baseUrl, outDir, doubtKitCli, godotPath }) {
  const url = `${baseUrl.replace(/\/+$/, '')}/api/chat`;
  const userMsg = `Engine: ${engine}\nRequest: ${prompt}\nOutput all required complete project files using FILE: <path> blocks.`;
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model,
      stream: false,
      options: { temperature: 0.2, num_ctx: 8192, num_predict: 3072 },
      messages: [
        { role: 'system', content: SYSTEM_PROMPT },
        { role: 'user', content: userMsg },
      ],
    }),
  });
  if (!res.ok) throw new Error(`Ollama HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const data = await res.json();
  const content = (data?.message?.content || '').replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
  const files = parseFileBlocks(content, engine === 'web' ? 'index.html' : null);
  const written = writeFileBlocks(outDir, files);
  if (!written.length) throw new Error('Model returned zero parseable FILE blocks.');

  console.log(`GENERATED ${written.length} file(s) -> ${resolve(outDir)} (${written.join(', ')})`);
  if (doubtKitCli && existsSync(doubtKitCli)) {
    const healArgs = [doubtKitCli, 'heal', resolve(outDir), '--tier', godotPath ? 'full' : 'fast'];
    if (godotPath) healArgs.push('--godot', godotPath);
    const hr = spawnSync(process.execPath, healArgs, { stdio: 'inherit' });
    return { ok: hr.status === 0, written };
  }
  return { ok: true, written };
}

function runSelfTest() {
  const sample = [
    'FILE: index.html',
    '```html',
    '<!doctype html><html><body><canvas id="c" width="960" height="540"></canvas></body></html>',
    '```',
    'FILE: ../escape.txt',
    '```',
    'blocked',
    '```',
  ].join('\n');
  const parsed = parseFileBlocks(sample);
  if (Object.keys(parsed).length !== 1 || !parsed['index.html']) {
    throw new Error(`parseFileBlocks failed: ${JSON.stringify(Object.keys(parsed))}`);
  }
  const tmp = mkdtempSync(join(tmpdir(), 'ws-gc-create-'));
  try {
    const w = writeFileBlocks(tmp, parsed);
    if (w.length !== 1 || !existsSync(join(tmp, 'index.html'))) throw new Error('writeFileBlocks failed');
    console.log(`WISHSMITH_CREATE_SELFTEST ok parsed=${w.length} path_traversal_blocked=true`);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url))) {
  const args = process.argv.slice(2);
  if (args.includes('--self-test')) {
    runSelfTest();
    process.exit(0);
  }
  const getArg = (f) => {
    const i = args.indexOf(f);
    return i !== -1 && args[i + 1] ? args[i + 1] : null;
  };
  const prompt = getArg('--prompt');
  const outDir = getArg('--out');
  if (!prompt || !outDir) {
    console.error('Usage: node scripts/wishsmith_create.mjs --prompt "<wish>" --out <dir> [--engine web|godot4|unity] [--model wishsmith-gamecoder:14b] [--base-url http://127.0.0.1:11434] [--doubt-kit /path/to/wishsmith.mjs] [--godot /path/to/godot]');
    process.exit(2);
  }
  generateWithOllama({
    prompt,
    outDir,
    engine: getArg('--engine') || 'web',
    model: getArg('--model') || 'wishsmith-gamecoder:14b',
    baseUrl: getArg('--base-url') || 'http://127.0.0.1:11434',
    doubtKitCli: getArg('--doubt-kit') || null,
    godotPath: getArg('--godot') || process.env.GODOT || null,
  })
    .then((r) => process.exit(r.ok ? 0 : 1))
    .catch((e) => {
      console.error(`WISHSMITH_CREATE error: ${e.message}`);
      process.exit(1);
    });
}
