/**
 * LLM Provider Abstraction Types
 *
 * Provider-neutral types for making LLM calls. Both Anthropic and Gemini
 * providers implement these interfaces, so callers don't need to know
 * which provider is active.
 */
import { z } from "zod";

// Provider selection
export const LLM_PROVIDERS = ["anthropic", "gemini"] as const;
export const LLMProviderSchema = z.enum(LLM_PROVIDERS);
export type LLMProvider = z.infer<typeof LLMProviderSchema>;

/** Provider-neutral response that all callers work with. */
export interface LLMTextResponse {
  /** Extracted text from the first text content block. */
  text: string;
  /** Extracted thinking/reasoning content, if the model supports it. Null otherwise. */
  thinkingText: string | null;
  /** Token usage for cost tracking. */
  usage: {
    inputTokens: number;
    outputTokens: number;
    cacheReadTokens: number;
    cacheCreateTokens: number;
  };
  /** Raw provider-specific response for escape-hatch access. */
  raw: unknown;
}

/** Provider-neutral message format. */
export interface LLMMessage {
  role: "user" | "assistant";
  content: string;
}

/** Provider-neutral params for createMessage. */
export interface LLMCreateParams {
  model: string;
  maxTokens: number;
  system?: string;
  messages: LLMMessage[];
  /** Enable web search tool. Provider maps to its native web search implementation. */
  webSearch?: { maxUses?: number };
  /** Enable extended thinking. Provider maps to its native thinking implementation. */
  thinking?: { budgetTokens: number };
  /** Anthropic-specific: enable ephemeral prompt caching on system prompt. Ignored by other providers. */
  enablePromptCaching?: boolean;
}

/** Options for call attribution and tracking. */
export interface LLMCallOptions {
  /** Which service is making this call, for cost attribution. */
  caller: string;
  /** Optional email ID for tracing. */
  emailId?: string;
  /** Optional account ID for attribution. */
  accountId?: string;
  /** Timeout in milliseconds. */
  timeoutMs?: number;
}

/** Retry category for transient errors. */
export type RetryCategory = "rate_limit" | "server_error" | "connection";

/**
 * Interface that each provider backend must implement.
 * The llm-service router delegates to the active provider's implementation.
 */
export interface LLMProviderBackend {
  readonly name: LLMProvider;

  /** Make a non-streaming LLM call. Returns a normalized response. */
  createMessage(params: LLMCreateParams, options: LLMCallOptions): Promise<LLMTextResponse>;

  /**
   * Make a streaming LLM call, collecting the full response.
   * Used for long-running calls (e.g., draft-edit-learner with thinking).
   * Falls back to createMessage() if the provider doesn't distinguish streaming.
   */
  createStreamingMessage(
    params: LLMCreateParams,
    options: LLMCallOptions,
  ): Promise<LLMTextResponse>;

  /** Validate an API key for this provider. */
  validateApiKey(apiKey: string, model: string): Promise<{ valid: boolean; error?: string }>;

  /** Classify an error into a retry category, or null if non-retryable. */
  classifyError(error: unknown): RetryCategory | null;

  /** Reset any cached client state (e.g., when API key changes). */
  resetClient(): void;
}
