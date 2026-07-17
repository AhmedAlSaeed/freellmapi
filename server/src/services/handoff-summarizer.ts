import type { ChatMessage } from '@freellmapi/shared/types.js';
import { routeRequest } from './router.js';
import { runModelCall } from './fusion.js';
import { contentToString } from '../lib/content.js';

// LLM-generated context-handoff summaries (FREELLMAPI_CONTEXT_HANDOFF_SUMMARIZER=llm).
// The mechanical concat summary in context-handoff.ts is cheap and deterministic
// but reads like a chat log; when a session hops to a different model mid-task,
// a dense factual briefing carries far more of the working state across. The
// summarizer call auto-routes through the normal chain — cooldowns, quotas and
// the request log all apply — tagged so its traffic is attributable.

export const HANDOFF_SUMMARY_TAG = 'handoff-summary';

const SUMMARY_MAX_TOKENS = 800;
// One turn of user-visible latency is the budget: a summary that takes longer
// than this is worth less than the concat fallback delivered now.
const SUMMARY_TIMEOUT_MS = 10_000;
// Cap what we feed the summarizer so its own call can't blow a small model's
// context window; most recent messages win.
const MAX_TRANSCRIPT_CHARS = 24_000;
const MAX_SUMMARY_ATTEMPTS = 3;

const SUMMARIZER_SYSTEM_PROMPT = [
  'You are producing a handoff summary for another AI model that is taking over an ongoing conversation mid-task.',
  'Summarize: the task and its goal, key decisions made so far, the current state of the work, tools/files/entities involved, and what should happen next.',
  'Be dense and factual. Use plain prose or terse bullets. Do not address the user, do not add preamble or closing remarks.',
].join(' ');

// Most recent user/assistant turns that fit the char budget, oldest-first.
// System messages are excluded: harness system prompts are huge, static, and
// already present verbatim in the request the new model receives.
function buildTranscript(messages: ChatMessage[]): string {
  const lines: string[] = [];
  let used = 0;
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m.role !== 'user' && m.role !== 'assistant') continue;
    const text = contentToString(m.content);
    if (!text) continue;
    const line = `${m.role === 'user' ? 'User' : 'Assistant'}: ${text}`;
    if (used + line.length > MAX_TRANSCRIPT_CHARS && lines.length > 0) break;
    lines.push(line.length > MAX_TRANSCRIPT_CHARS ? line.slice(0, MAX_TRANSCRIPT_CHARS) : line);
    used += line.length;
  }
  return lines.reverse().join('\n');
}

/**
 * Summarize a conversation with an auto-routed LLM call. Returns null when no
 * model is available, the call fails/times out, or the answer is empty — the
 * caller falls back to the mechanical concat summary.
 */
export async function summarizeForHandoff(messages: ChatMessage[]): Promise<string | null> {
  const transcript = buildTranscript(messages);
  if (!transcript) return null;

  const summaryMessages: ChatMessage[] = [
    { role: 'system', content: SUMMARIZER_SYSTEM_PROMPT },
    { role: 'user', content: `Conversation to summarize:\n\n${transcript}` },
  ];
  const estimatedTokens = Math.ceil((SUMMARIZER_SYSTEM_PROMPT.length + transcript.length) / 4) + SUMMARY_MAX_TOKENS;

  try {
    const outcome = await runModelCall(
      (skipKeys, skipModels) => routeRequest(
        estimatedTokens, skipKeys.size ? skipKeys : undefined, undefined, false, false,
        skipModels.size ? skipModels : undefined, undefined, false,
      ),
      summaryMessages,
      { temperature: 0.2, max_tokens: SUMMARY_MAX_TOKENS, timeoutMs: SUMMARY_TIMEOUT_MS },
      estimatedTokens,
      MAX_SUMMARY_ATTEMPTS,
      HANDOFF_SUMMARY_TAG,
    );
    const text = outcome.ok ? (outcome.text ?? '').trim() : '';
    if (!outcome.ok) console.warn(`[ContextHandoff] LLM summarizer failed (${'error' in outcome ? outcome.error : 'unknown'}) — falling back to concat summary`);
    return text.length > 0 ? text : null;
  } catch (err: any) {
    console.warn(`[ContextHandoff] LLM summarizer threw (${err?.message}) — falling back to concat summary`);
    return null;
  }
}
