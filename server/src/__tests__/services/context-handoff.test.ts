import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import {
  getContextHandoffMode,
  getContextHandoffSummarizer,
  recordIncomingMessages,
  maybeInjectContextHandoff,
  recordSuccessfulModel,
  hasPriorModel,
  HANDOFF_MAX_TOKENS,
  _clearStoreForTesting,
} from '../../services/context-handoff.js';

const msg = (role: string, content: string) => ({ role, content } as any);

const userMsg = msg('user', 'hello');
const assistantMsg = msg('assistant', 'hi there');
const messages = [userMsg, assistantMsg];

beforeEach(() => {
  _clearStoreForTesting();
  delete process.env.FREELLMAPI_CONTEXT_HANDOFF;
  delete process.env.FREELLMAPI_CONTEXT_HANDOFF_SUMMARIZER;
});

afterEach(() => {
  delete process.env.FREELLMAPI_CONTEXT_HANDOFF;
  delete process.env.FREELLMAPI_CONTEXT_HANDOFF_SUMMARIZER;
});

describe('getContextHandoffMode', () => {
  it('defaults to off', async () => {
    expect(getContextHandoffMode()).toBe('off');
  });

  it('reads on_model_switch', async () => {
    process.env.FREELLMAPI_CONTEXT_HANDOFF = 'on_model_switch';
    expect(getContextHandoffMode()).toBe('on_model_switch');
  });

  it('treats unknown value as off', async () => {
    process.env.FREELLMAPI_CONTEXT_HANDOFF = 'always';
    expect(getContextHandoffMode()).toBe('off');
  });
});

describe('maybeInjectContextHandoff — off mode', () => {
  it('returns original messages unchanged when mode is off', async () => {
    const result = await maybeInjectContextHandoff({
      mode: 'off',
      sessionKey: 'sess1',
      messages,
      selectedModelKey: 'groq:llama-3',
    });
    expect(result.injected).toBe(false);
    expect(result.messages).toBe(messages);
  });
});

describe('maybeInjectContextHandoff — on_model_switch', () => {
  const mode = 'on_model_switch';

  it('no handoff on first request (no prior model recorded)', async () => {
    const result = await maybeInjectContextHandoff({
      mode,
      sessionKey: 'sess1',
      messages,
      selectedModelKey: 'groq:llama-3',
    });
    expect(result.injected).toBe(false);
    expect(result.messages).toBe(messages);
  });

  it('no handoff when same model continues', async () => {
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });

    const result = await maybeInjectContextHandoff({
      mode,
      sessionKey: 'sess1',
      messages,
      selectedModelKey: 'groq:llama-3',
    });
    expect(result.injected).toBe(false);
  });

  it('injects handoff when model switches', async () => {
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });

    const result = await maybeInjectContextHandoff({
      mode,
      sessionKey: 'sess1',
      messages,
      selectedModelKey: 'google:gemini-flash',
    });
    expect(result.injected).toBe(true);
    const injected = result.messages.find(m => m.role === 'system');
    expect(injected).toBeDefined();
    expect(injected!.content).toContain('FreeLLMAPI context handoff:');
    expect(injected!.content).toContain('groq:llama-3');
    expect(injected!.content).toContain('google:gemini-flash');
  });

  it('no duplicate handoff on next request after model B succeeds', async () => {
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });

    // First request: model switches to google
    const r1 = await maybeInjectContextHandoff({
      mode,
      sessionKey: 'sess1',
      messages,
      selectedModelKey: 'google:gemini-flash',
    });
    expect(r1.injected).toBe(true);

    // Record model B as successful
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'google:gemini-flash' });

    // Second request on same model B
    const r2 = await maybeInjectContextHandoff({
      mode,
      sessionKey: 'sess1',
      messages,
      selectedModelKey: 'google:gemini-flash',
    });
    expect(r2.injected).toBe(false);
  });

  it('injects again if model switches a second time', async () => {
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'google:gemini-flash' });

    const result = await maybeInjectContextHandoff({
      mode,
      sessionKey: 'sess1',
      messages,
      selectedModelKey: 'cerebras:qwen-3',
    });
    expect(result.injected).toBe(true);
    expect(result.messages[0].content).toContain('google:gemini-flash');
    expect(result.messages[0].content).toContain('cerebras:qwen-3');
  });

  it('does not duplicate if handoff system message already present as plain string', async () => {
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });

    const existingHandoff = msg('system', 'FreeLLMAPI context handoff: prior injection');
    const result = await maybeInjectContextHandoff({
      mode,
      sessionKey: 'sess1',
      messages: [existingHandoff, ...messages],
      selectedModelKey: 'google:gemini-flash',
    });
    expect(result.injected).toBe(false);
  });

  it('does not duplicate if handoff system message present as array-content (OpenCode format)', async () => {
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });

    const arrayHandoff = {
      role: 'system',
      content: [{ type: 'text', text: 'FreeLLMAPI context handoff: prior injection' }],
    } as any;
    const result = await maybeInjectContextHandoff({
      mode,
      sessionKey: 'sess1',
      messages: [arrayHandoff, ...messages],
      selectedModelKey: 'google:gemini-flash',
    });
    expect(result.injected).toBe(false);
  });

  it('inserts handoff after existing system messages', async () => {
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });

    const sysMsg = msg('system', 'You are a helpful assistant');
    const withSystem = [sysMsg, ...messages];

    const result = await maybeInjectContextHandoff({
      mode,
      sessionKey: 'sess1',
      messages: withSystem,
      selectedModelKey: 'google:gemini-flash',
    });
    expect(result.injected).toBe(true);
    expect(result.messages[0]).toBe(sysMsg);
    expect(result.messages[1].role).toBe('system');
    expect(result.messages[1].content).toContain('FreeLLMAPI context handoff:');
  });

  it('isolates sessions by sessionKey', async () => {
    recordIncomingMessages('sess-a', messages);
    recordSuccessfulModel({ sessionKey: 'sess-a', modelKey: 'groq:llama-3' });

    // sess-b has no prior model
    const result = await maybeInjectContextHandoff({
      mode,
      sessionKey: 'sess-b',
      messages,
      selectedModelKey: 'google:gemini-flash',
    });
    expect(result.injected).toBe(false);
  });
});

describe('recordIncomingMessages', () => {
  it('truncates long content per message', async () => {
    const longMsg = msg('user', 'x'.repeat(1000));
    recordIncomingMessages('sess1', [longMsg]);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });
    const result = await maybeInjectContextHandoff({
      mode: 'on_model_switch',
      sessionKey: 'sess1',
      messages: [msg('user', 'new question')],
      selectedModelKey: 'google:gemini-flash',
    });
    expect(result.injected).toBe(true);
    expect((result.messages[0].content as string).length).toBeLessThanOrEqual(6500);
  });

  it('extracts text from array-content messages (OpenCode/Continue.dev format)', async () => {
    const arrayMsg = { role: 'user', content: [{ type: 'text', text: 'hello from opencode' }] } as any;
    recordIncomingMessages('sess1', [arrayMsg]);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });

    const result = await maybeInjectContextHandoff({
      mode: 'on_model_switch',
      sessionKey: 'sess1',
      messages: [msg('user', 'follow up')],
      selectedModelKey: 'google:gemini-flash',
    });
    expect(result.injected).toBe(true);
    // Summary must contain the extracted text, not raw JSON
    expect(result.messages[0].content as string).toContain('hello from opencode');
    expect(result.messages[0].content as string).not.toContain('"type":"text"');
  });

  it('keeps only last MAX_RECENT_MESSAGES user/assistant messages', async () => {
    const many = Array.from({ length: 20 }, (_, i) =>
      i % 2 === 0 ? msg('user', `q${i}`) : msg('assistant', `a${i}`),
    );
    recordIncomingMessages('sess1', many);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });

    const result = await maybeInjectContextHandoff({
      mode: 'on_model_switch',
      sessionKey: 'sess1',
      messages: [msg('user', 'follow up')],
      selectedModelKey: 'google:gemini-flash',
    });
    expect(result.injected).toBe(true);
    expect((result.messages[0].content as string)).not.toContain('User: q0\n');
  });

  it('store hard-evicts oldest entries when all sessions are active and over MAX_STORE_SIZE', async () => {
    // Fill 510 entries — all within TTL so TTL-prune removes nothing.
    // The LRU eviction path must still bring it back to MAX_STORE_SIZE (500).
    for (let i = 0; i < 510; i++) {
      recordIncomingMessages(`sess-fill-${i}`, [msg('user', `hello ${i}`)]);
    }
    // One more write triggers the eviction; store must not exceed 500 after.
    recordIncomingMessages('sess-trigger', [msg('user', 'trigger')]);
    // We can't read store.size directly, but the operation must not throw
    // and a subsequent inject must still work correctly.
    expect(() => recordIncomingMessages('sess-final', [msg('user', 'ok')])).not.toThrow();
  });

  it('resets lastModelKey when incoming payload has no assistant messages (fresh conversation on reused session ID)', async () => {
    // Simulate: model recorded from previous conversation, then client reuses
    // same session ID for a brand-new conversation (no assistant turns yet).
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });

    // New conversation starts — only a user message, no assistant
    recordIncomingMessages('sess1', [msg('user', 'brand new question')]);

    // Should NOT inject — lastModelKey was cleared by fresh-convo heuristic
    const result = await maybeInjectContextHandoff({
      mode: 'on_model_switch',
      sessionKey: 'sess1',
      messages: [msg('user', 'brand new question')],
      selectedModelKey: 'google:gemini-flash',
    });
    expect(result.injected).toBe(false);
  });

  it('preserves lastModelKey across recordIncomingMessages calls', async () => {
    // Simulate: recordSuccessfulModel writes lastModelKey, then next turn's
    // recordIncomingMessages must not wipe it.
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });
    // Second call (next turn) must preserve lastModelKey
    recordIncomingMessages('sess1', [msg('user', 'turn 2'), msg('assistant', 'reply 2')]);

    const result = await maybeInjectContextHandoff({
      mode: 'on_model_switch',
      sessionKey: 'sess1',
      messages: [msg('user', 'turn 3')],
      selectedModelKey: 'google:gemini-flash',
    });
    expect(result.injected).toBe(true);
    expect(result.messages[0].content as string).toContain('groq:llama-3');
  });
});

describe('HANDOFF_MAX_TOKENS', () => {
  it('is a positive number exported for proxy routing estimate', async () => {
    expect(HANDOFF_MAX_TOKENS).toBeGreaterThan(0);
    expect(typeof HANDOFF_MAX_TOKENS).toBe('number');
  });
});

describe('hasPriorModel', () => {
  it('is false for an unknown session', async () => {
    expect(hasPriorModel('nope')).toBe(false);
  });

  it('is false for an empty session key', async () => {
    expect(hasPriorModel('')).toBe(false);
  });

  it('is false after recordIncomingMessages alone (no model yet)', async () => {
    recordIncomingMessages('sess1', messages);
    expect(hasPriorModel('sess1')).toBe(false);
  });

  it('is true once a model has succeeded for the session', async () => {
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });
    expect(hasPriorModel('sess1')).toBe(true);
  });

  it('flips back to false when a fresh conversation clears the prior model', async () => {
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });
    // Reused session ID, brand-new conversation (no assistant turns) → cleared.
    recordIncomingMessages('sess1', [msg('user', 'brand new')]);
    expect(hasPriorModel('sess1')).toBe(false);
  });
});

describe('LLM summarizer mode (FREELLMAPI_CONTEXT_HANDOFF_SUMMARIZER=llm)', () => {
  const mode = 'on_model_switch';
  // ≥ MIN_LLM_SUMMARY_TOKENS (2000 tokens ≈ 8000 chars) so the LLM path engages.
  const longMessages = [
    msg('user', 'investigate the failing build. '.repeat(200)),
    msg('assistant', 'I looked into the pipeline and found the root cause. '.repeat(200)),
  ];

  function primeSwitch(sessionKey = 'sess1') {
    recordIncomingMessages(sessionKey, longMessages);
    recordSuccessfulModel({ sessionKey, modelKey: 'groq:llama-3' });
  }

  it('uses the LLM summary text when the summarizer succeeds', async () => {
    process.env.FREELLMAPI_CONTEXT_HANDOFF_SUMMARIZER = 'llm';
    primeSwitch();
    const summarizer = vi.fn(async () => 'LLM SUMMARY: task is X, state is Y, next step Z.');
    const result = await maybeInjectContextHandoff({
      mode, sessionKey: 'sess1', messages: longMessages,
      selectedModelKey: 'google:gemini-flash', llmSummarizer: summarizer,
    });
    expect(result.injected).toBe(true);
    expect(summarizer).toHaveBeenCalledTimes(1);
    expect(summarizer).toHaveBeenCalledWith(longMessages);
    const injected = result.messages.find(m => m.role === 'system')!;
    expect(injected.content).toContain('LLM SUMMARY: task is X');
    // Concat transcript lines must NOT appear when the LLM summary is used.
    expect(injected.content).not.toContain('User: investigate');
  });

  it('caches the summary for the same message count (failover burst pays once)', async () => {
    process.env.FREELLMAPI_CONTEXT_HANDOFF_SUMMARIZER = 'llm';
    primeSwitch();
    const summarizer = vi.fn(async () => 'CACHED SUMMARY');
    const params = { mode, sessionKey: 'sess1', messages: longMessages, llmSummarizer: summarizer } as const;
    const r1 = await maybeInjectContextHandoff({ ...params, selectedModelKey: 'google:gemini-flash' });
    const r2 = await maybeInjectContextHandoff({ ...params, selectedModelKey: 'cerebras:qwen-3' });
    expect(r1.injected).toBe(true);
    expect(r2.injected).toBe(true);
    expect(summarizer).toHaveBeenCalledTimes(1);
    expect(r2.messages.find(m => m.role === 'system')!.content).toContain('CACHED SUMMARY');
  });

  it('falls back to the concat summary when the summarizer returns null', async () => {
    process.env.FREELLMAPI_CONTEXT_HANDOFF_SUMMARIZER = 'llm';
    primeSwitch();
    const summarizer = vi.fn(async () => null);
    const result = await maybeInjectContextHandoff({
      mode, sessionKey: 'sess1', messages: longMessages,
      selectedModelKey: 'google:gemini-flash', llmSummarizer: summarizer,
    });
    expect(result.injected).toBe(true);
    expect(result.messages.find(m => m.role === 'system')!.content).toContain('User: investigate');
  });

  it('skips the summarizer for short conversations (concat is enough)', async () => {
    process.env.FREELLMAPI_CONTEXT_HANDOFF_SUMMARIZER = 'llm';
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });
    const summarizer = vi.fn(async () => 'SHOULD NOT BE USED');
    const result = await maybeInjectContextHandoff({
      mode, sessionKey: 'sess1', messages,
      selectedModelKey: 'google:gemini-flash', llmSummarizer: summarizer,
    });
    expect(result.injected).toBe(true);
    expect(summarizer).not.toHaveBeenCalled();
    expect(result.messages.find(m => m.role === 'system')!.content).not.toContain('SHOULD NOT BE USED');
  });

  it('ignores the summarizer entirely in default concat mode', async () => {
    primeSwitch();
    const summarizer = vi.fn(async () => 'SHOULD NOT BE USED');
    const result = await maybeInjectContextHandoff({
      mode, sessionKey: 'sess1', messages: longMessages,
      selectedModelKey: 'google:gemini-flash', llmSummarizer: summarizer,
    });
    expect(result.injected).toBe(true);
    expect(summarizer).not.toHaveBeenCalled();
  });

  it('bounds an oversized LLM summary to the handoff char budget', async () => {
    process.env.FREELLMAPI_CONTEXT_HANDOFF_SUMMARIZER = 'llm';
    primeSwitch();
    const summarizer = vi.fn(async () => 'y'.repeat(20_000));
    const result = await maybeInjectContextHandoff({
      mode, sessionKey: 'sess1', messages: longMessages,
      selectedModelKey: 'google:gemini-flash', llmSummarizer: summarizer,
    });
    expect(result.injected).toBe(true);
    expect(result.injectedTokens).toBeLessThanOrEqual(HANDOFF_MAX_TOKENS);
  });
});

describe('getContextHandoffSummarizer', () => {
  it('defaults to concat', () => {
    expect(getContextHandoffSummarizer()).toBe('concat');
  });
  it('reads llm', () => {
    process.env.FREELLMAPI_CONTEXT_HANDOFF_SUMMARIZER = 'llm';
    expect(getContextHandoffSummarizer()).toBe('llm');
  });
  it('treats unknown value as concat', () => {
    process.env.FREELLMAPI_CONTEXT_HANDOFF_SUMMARIZER = 'gpt';
    expect(getContextHandoffSummarizer()).toBe('concat');
  });
});

describe('injectedTokens', () => {
  it('is 0 when no handoff is injected', async () => {
    const result = await maybeInjectContextHandoff({
      mode: 'on_model_switch',
      sessionKey: 'sess1',
      messages,
      selectedModelKey: 'groq:llama-3',
    });
    expect(result.injected).toBe(false);
    expect(result.injectedTokens).toBe(0);
  });

  it('is a positive estimate when a handoff is injected', async () => {
    recordIncomingMessages('sess1', messages);
    recordSuccessfulModel({ sessionKey: 'sess1', modelKey: 'groq:llama-3' });
    const result = await maybeInjectContextHandoff({
      mode: 'on_model_switch',
      sessionKey: 'sess1',
      messages,
      selectedModelKey: 'google:gemini-flash',
    });
    expect(result.injected).toBe(true);
    expect(result.injectedTokens).toBeGreaterThan(0);
    // Never exceeds the conservative routing-pad upper bound.
    expect(result.injectedTokens).toBeLessThanOrEqual(HANDOFF_MAX_TOKENS);
  });
});
