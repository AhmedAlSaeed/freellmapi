import { describe, it, expect, beforeAll, beforeEach, afterEach, vi } from 'vitest';
import type { Express } from 'express';
import { createApp } from '../../app.js';
import { initDb, getDb, getUnifiedApiKey } from '../../db/index.js';
import { mintDashboardToken } from '../helpers/auth.js';

// FREELLMAPI_ECHO_REQUESTED_MODEL: agent harnesses key session identity off
// the response `model` string, so the proxy must be able to echo back exactly
// the id the client requested ('auto' included) instead of the upstream
// provider's model id — on the non-stream body AND every stream frame that
// carries a `model` field. Off by default: these tests pin both behaviors.

async function request(app: Express, path: string, body: any, extraHeaders: Record<string, string> = {}) {
  const server = app.listen(0);
  const addr = server.address() as any;
  const res = await fetch(`http://127.0.0.1:${addr.port}${path}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${getUnifiedApiKey()}`,
      ...extraHeaders,
    },
    body: JSON.stringify(body),
  });
  const text = await res.text();
  server.close();
  let json: any = null;
  try { json = JSON.parse(text); } catch { /* SSE body */ }
  return { status: res.status, headers: res.headers, text, body: json };
}

/** Parse an SSE response body into JSON frames (excluding [DONE]). */
function frames(text: string): any[] {
  return text.split('\n')
    .filter(l => l.startsWith('data: ') && l.trim() !== 'data: [DONE]')
    .map(l => JSON.parse(l.slice(6)));
}

const sse = (...payloads: (object | string)[]) =>
  payloads.map(p => `data: ${typeof p === 'string' ? p : JSON.stringify(p)}\n\n`).join('');

// Upstream frames deliberately carry a model id no client ever requested, so
// any leak of the upstream id into the response is unambiguous.
const UPSTREAM_MODEL = 'upstream-internal-model-id';
const roleChunk = { id: 'c1', object: 'chat.completion.chunk', created: 1, model: UPSTREAM_MODEL, choices: [{ index: 0, delta: { role: 'assistant', content: null }, finish_reason: null }] };
const textChunk = (s: string) => ({ id: 'c1', object: 'chat.completion.chunk', created: 1, model: UPSTREAM_MODEL, choices: [{ index: 0, delta: { content: s }, finish_reason: null }] });
const finishChunk = (reason: string) => ({ id: 'c1', object: 'chat.completion.chunk', created: 1, model: UPSTREAM_MODEL, choices: [{ index: 0, delta: {}, finish_reason: reason }] });
const usageChunk = { id: 'c1', object: 'chat.completion.chunk', created: 1, model: UPSTREAM_MODEL, choices: [], usage: { prompt_tokens: 2, completion_tokens: 3, total_tokens: 5 } };

function mockUpstream(kind: 'stream' | 'json') {
  const origFetch = global.fetch;
  vi.spyOn(global, 'fetch').mockImplementation(async (url, init) => {
    const urlStr = typeof url === 'string' ? url : url.toString();
    if (!urlStr.includes('api.groq.com')) return origFetch(url as any, init);
    if (kind === 'stream') {
      return new Response(
        sse(roleChunk, textChunk('hello from upstream'), finishChunk('stop'), usageChunk, '[DONE]'),
        { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
      );
    }
    return new Response(JSON.stringify({
      id: 'chatcmpl-echo', object: 'chat.completion', created: 1, model: UPSTREAM_MODEL,
      choices: [{ index: 0, message: { role: 'assistant', content: 'hi' }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 },
    }), { status: 200, headers: { 'Content-Type': 'application/json' } });
  });
}

describe('FREELLMAPI_ECHO_REQUESTED_MODEL', () => {
  let app: Express;
  let dashToken = '';

  beforeAll(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    app = createApp();
    dashToken = mintDashboardToken();
  });

  beforeEach(async () => {
    const db = getDb();
    db.prepare('DELETE FROM api_keys').run();
    db.prepare('DELETE FROM requests').run();
    db.prepare('DELETE FROM rate_limit_cooldowns').run();
    db.prepare('DELETE FROM rate_limit_usage').run();
    const { status } = await request(app, '/api/keys',
      { platform: 'groq', key: 'gsk_echo_model_test', label: 'echo-model' },
      { Authorization: `Bearer ${dashToken}` });
    expect(status).toBe(201);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    delete process.env.FREELLMAPI_ECHO_REQUESTED_MODEL;
  });

  it('non-stream, flag ON: response model is the requested label, not the upstream id', async () => {
    process.env.FREELLMAPI_ECHO_REQUESTED_MODEL = '1';
    mockUpstream('json');
    const r = await request(app, '/v1/chat/completions', {
      model: 'auto',
      messages: [{ role: 'user', content: 'echo test' }],
    });
    expect(r.status).toBe(200);
    expect(r.body.model).toBe('auto');
    // Real route stays observable out-of-band.
    expect(r.headers.get('x-routed-via')).toMatch(/^groq\//);
  });

  it('non-stream, flag ON, model omitted: echoes the "auto" label', async () => {
    process.env.FREELLMAPI_ECHO_REQUESTED_MODEL = '1';
    mockUpstream('json');
    const r = await request(app, '/v1/chat/completions', {
      messages: [{ role: 'user', content: 'echo test no model' }],
    });
    expect(r.status).toBe(200);
    expect(r.body.model).toBe('auto');
  });

  it('non-stream, flag OFF (default): upstream model id passes through unchanged', async () => {
    mockUpstream('json');
    const r = await request(app, '/v1/chat/completions', {
      model: 'auto',
      messages: [{ role: 'user', content: 'default behavior test' }],
    });
    expect(r.status).toBe(200);
    expect(r.body.model).toBe(UPSTREAM_MODEL);
  });

  it('stream, flag ON: every frame carrying a model field is stamped, [DONE] untouched', async () => {
    process.env.FREELLMAPI_ECHO_REQUESTED_MODEL = '1';
    mockUpstream('stream');
    const r = await request(app, '/v1/chat/completions', {
      model: 'auto', stream: true,
      messages: [{ role: 'user', content: 'stream echo test' }],
    });
    expect(r.status).toBe(200);
    const fs = frames(r.text);
    const withModel = fs.filter(f => 'model' in f);
    expect(withModel.length).toBeGreaterThan(0);
    for (const f of withModel) expect(f.model).toBe('auto');
    // Content delivered intact and the held usage frame was re-emitted (stamped).
    expect(fs.some(f => f.choices?.[0]?.delta?.content?.includes('hello from upstream'))).toBe(true);
    expect(fs.some(f => f.usage?.total_tokens === 5)).toBe(true);
    expect(r.text.trim().endsWith('data: [DONE]')).toBe(true);
    expect(r.headers.get('x-routed-via')).toMatch(/^groq\//);
  });

  it('stream, flag OFF (default): upstream model id passes through in frames', async () => {
    mockUpstream('stream');
    const r = await request(app, '/v1/chat/completions', {
      model: 'auto', stream: true,
      messages: [{ role: 'user', content: 'stream default test' }],
    });
    expect(r.status).toBe(200);
    const fs = frames(r.text);
    expect(fs.some(f => f.model === UPSTREAM_MODEL)).toBe(true);
    expect(fs.some(f => f.model === 'auto')).toBe(false);
  });

  it('flag ON, pinned model: echoes exactly the id the client sent', async () => {
    process.env.FREELLMAPI_ECHO_REQUESTED_MODEL = '1';
    // Pin an enabled groq model from the seeded catalog; upstream still answers
    // with its own internal id, which must not leak.
    const pinned = (getDb().prepare(`
      SELECT m.model_id FROM models m
      JOIN fallback_config fc ON fc.model_db_id = m.id
      WHERE m.platform = 'groq' AND m.enabled = 1
      ORDER BY fc.priority LIMIT 1
    `).get() as { model_id: string }).model_id;
    mockUpstream('json');
    const r = await request(app, '/v1/chat/completions', {
      model: pinned,
      messages: [{ role: 'user', content: 'pinned echo test' }],
    });
    expect(r.status).toBe(200);
    expect(r.body.model).toBe(pinned);
  });
});
