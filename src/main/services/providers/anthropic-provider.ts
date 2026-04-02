/**
 * Anthropic Provider — Adapts the Anthropic SDK to the LLMProviderBackend interface.
 *
 * Handles Anthropic-specific features:
 * - Prompt caching via cache_control: { type: "ephemeral" }
 * - Extended thinking via thinking: { type: "enabled", budget_tokens: N }
 * - Web search via web_search_20250305 tool
 * - Streaming via client.messages.stream()
 * - Error classification for retry (RateLimitError, etc.)
 */
import Anthropic from "@anthropic-ai/sdk";
import type { MessageCreateParamsNonStreaming } from "@anthropic-ai/sdk/resources/messages";
import type {
  LLMProviderBackend,
  LLMCreateParams,
  LLMCallOptions,
  LLMTextResponse,
  RetryCategory,
} from "../llm-types";
import { createLogger } from "../logger";

const log = createLogger("anthropic-provider");

// Approximate pricing per million tokens. Last updated: 2026-03-29.
export const ANTHROPIC_PRICING: Record<
  string,
  { input: number; output: number; cacheRead: number; cacheWrite: number }
> = {
  "claude-opus-4-20250514": { input: 15.0, output: 75.0, cacheRead: 1.5, cacheWrite: 18.75 },
  "claude-opus-4-6": { input: 15.0, output: 75.0, cacheRead: 1.5, cacheWrite: 18.75 },
  "claude-sonnet-4-20250514": { input: 3.0, output: 15.0, cacheRead: 0.3, cacheWrite: 3.75 },
  "claude-sonnet-4-5-20250929": { input: 3.0, output: 15.0, cacheRead: 0.3, cacheWrite: 3.75 },
  "claude-haiku-4-5-20251001": { input: 0.8, output: 4.0, cacheRead: 0.08, cacheWrite: 1.0 },
  "claude-3-5-sonnet-20241022": { input: 3.0, output: 15.0, cacheRead: 0.3, cacheWrite: 3.75 },
  "claude-3-5-haiku-20241022": { input: 0.8, output: 4.0, cacheRead: 0.08, cacheWrite: 1.0 },
};

const DEFAULT_ANTHROPIC_PRICING = { input: 3.0, output: 15.0, cacheRead: 0.3, cacheWrite: 3.75 };

// Singleton Anthropic client
let _client: Anthropic | null = null;
let _testClient: Anthropic | null = null;

/** Replace the client for testing. Pass null to reset. */
export function _setClientForTesting(client: unknown): void {
  _testClient = client as Anthropic;
}

function getClient(): Anthropic {
  if (_testClient) return _testClient;
  if (!_client) _client = new Anthropic();
  return _client;
}

/** Build Anthropic-format params from provider-neutral params. */
function buildParams(params: LLMCreateParams): MessageCreateParamsNonStreaming {
  const anthropicParams: MessageCreateParamsNonStreaming = {
    model: params.model,
    max_tokens: params.maxTokens,
    messages: params.messages.map((m) => ({
      role: m.role,
      content: m.content,
    })),
  };

  // System prompt — with optional prompt caching
  if (params.system) {
    if (params.enablePromptCaching) {
      anthropicParams.system = [
        {
          type: "text" as const,
          text: params.system,
          cache_control: { type: "ephemeral" as const },
        },
      ];
    } else {
      anthropicParams.system = params.system;
    }
  }

  // Web search tool
  if (params.webSearch) {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (anthropicParams as Record<string, any>).tools = [
      {
        type: "web_search_20250305",
        name: "web_search",
        max_uses: params.webSearch.maxUses ?? 3,
      },
    ];
  }

  return anthropicParams;
}

/** Extract text, thinking, and usage from an Anthropic Message response. */
function extractResponse(
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  response: Record<string, any>,
): LLMTextResponse {
  const content = response.content as Array<{ type: string; text?: string; thinking?: string }>;

  // Extract first text block
  const textBlock = content?.find((b) => b.type === "text");
  const text = textBlock?.text ?? "";

  // Extract thinking block if present
  const thinkingBlock = content?.find((b) => b.type === "thinking");
  const thinkingText = thinkingBlock?.thinking ?? null;

  // Extract usage
  const usage = (response.usage ?? {}) as Record<string, number>;

  return {
    text,
    thinkingText,
    usage: {
      inputTokens: usage.input_tokens ?? 0,
      outputTokens: usage.output_tokens ?? 0,
      cacheReadTokens: usage.cache_read_input_tokens ?? 0,
      cacheCreateTokens: usage.cache_creation_input_tokens ?? 0,
    },
    raw: response,
  };
}

export class AnthropicProvider implements LLMProviderBackend {
  readonly name = "anthropic" as const;

  async createMessage(params: LLMCreateParams, options: LLMCallOptions): Promise<LLMTextResponse> {
    const client = getClient();
    const anthropicParams = buildParams(params);

    let abortController: AbortController | undefined;
    let timeoutHandle: ReturnType<typeof setTimeout> | undefined;
    if (options.timeoutMs) {
      abortController = new AbortController();
      timeoutHandle = setTimeout(() => abortController!.abort(), options.timeoutMs);
    }

    try {
      const response = await client.messages.create(anthropicParams, {
        signal: abortController?.signal,
      });
      return extractResponse(response as unknown as Record<string, unknown>);
    } finally {
      if (timeoutHandle) clearTimeout(timeoutHandle);
    }
  }

  async createStreamingMessage(
    params: LLMCreateParams,
    _options: LLMCallOptions,
  ): Promise<LLMTextResponse> {
    const client = getClient();

    // Build streaming params — includes thinking config
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const streamParams: Record<string, any> = {
      model: params.model,
      max_tokens: params.maxTokens,
      messages: params.messages.map((m) => ({
        role: m.role,
        content: m.content,
      })),
    };

    if (params.system) {
      streamParams.system = params.system;
    }

    if (params.thinking) {
      streamParams.thinking = {
        type: "enabled",
        budget_tokens: params.thinking.budgetTokens,
      };
    }

    const stream = client.messages.stream(streamParams);
    const response = await stream.finalMessage();
    return extractResponse(response as unknown as Record<string, unknown>);
  }

  async validateApiKey(apiKey: string, model: string): Promise<{ valid: boolean; error?: string }> {
    try {
      const client = new Anthropic({ apiKey, timeout: 10_000 });
      await client.messages.create({
        model,
        max_tokens: 1,
        messages: [{ role: "user", content: "hi" }],
      });
      return { valid: true };
    } catch (error) {
      if (error instanceof Anthropic.AuthenticationError) {
        return { valid: false, error: "Invalid API key. Please check and try again." };
      }
      // Rate limiting / overload means the key itself is valid
      if (
        error instanceof Anthropic.RateLimitError ||
        error instanceof Anthropic.PermissionDeniedError ||
        (error instanceof Anthropic.APIError && error.status === 529)
      ) {
        return { valid: true };
      }
      const msg = error instanceof Error ? error.message : "Unknown error";
      return { valid: false, error: `API key validation failed: ${msg}` };
    }
  }

  classifyError(error: unknown): RetryCategory | null {
    if (error instanceof Anthropic.RateLimitError) return "rate_limit";
    if (error instanceof Anthropic.InternalServerError) return "server_error";
    if (error instanceof Anthropic.APIConnectionError) return "connection";
    if (error instanceof Anthropic.APIError && error.status === 529) return "server_error";
    return null;
  }

  resetClient(): void {
    _client = null;
  }
}

/** Calculate cost in cents for an Anthropic call. */
export function calculateAnthropicCost(
  model: string,
  inputTokens: number,
  outputTokens: number,
  cacheReadTokens: number,
  cacheCreateTokens: number,
): number {
  const pricing = ANTHROPIC_PRICING[model] ?? DEFAULT_ANTHROPIC_PRICING;
  const inputCost = (inputTokens * pricing.input) / 1_000_000;
  const outputCost = (outputTokens * pricing.output) / 1_000_000;
  const cacheReadCost = (cacheReadTokens * pricing.cacheRead) / 1_000_000;
  const cacheWriteCost = (cacheCreateTokens * pricing.cacheWrite) / 1_000_000;
  return (inputCost + outputCost + cacheReadCost + cacheWriteCost) * 100;
}

// Re-export getClient for backward compat with draft-edit-learner
// (which needs direct SDK access for streaming with thinking)
export { getClient as getAnthropicClient };

// Re-export for backward compat with agent system
export { log };
