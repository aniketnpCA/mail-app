/**
 * Gemini Provider — Adapts the Google GenAI SDK to the LLMProviderBackend interface.
 *
 * Handles Gemini-specific features:
 * - Web search via googleSearch tool
 * - Extended thinking via thinkingConfig
 * - Streaming via generateContentStream()
 * - No prompt caching (ignored)
 */
import { GoogleGenAI } from "@google/genai";
import type { GenerateContentConfig, GenerateContentResponse, Part } from "@google/genai";
import type {
  LLMProviderBackend,
  LLMCreateParams,
  LLMCallOptions,
  LLMTextResponse,
  RetryCategory,
} from "../llm-types";
// Approximate pricing per million tokens. Last updated: 2026-04-01.
export const GEMINI_PRICING: Record<string, { input: number; output: number }> = {
  "gemini-2.5-pro": { input: 1.25, output: 10.0 },
  "gemini-2.5-flash": { input: 0.15, output: 0.6 },
  "gemini-2.0-flash": { input: 0.1, output: 0.4 },
  "gemini-2.0-flash-lite": { input: 0.075, output: 0.3 },
};

const DEFAULT_GEMINI_PRICING = { input: 0.15, output: 0.6 };

// Singleton client
let _client: GoogleGenAI | null = null;

function getClient(): GoogleGenAI {
  if (!_client) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      throw new Error("GEMINI_API_KEY environment variable is not set");
    }
    _client = new GoogleGenAI({ apiKey });
  }
  return _client;
}

/** Build Gemini config from provider-neutral params. */
function buildConfig(params: LLMCreateParams): GenerateContentConfig {
  const config: GenerateContentConfig = {
    maxOutputTokens: params.maxTokens,
  };

  // System instruction
  if (params.system) {
    config.systemInstruction = params.system;
  }

  // Web search grounding
  if (params.webSearch) {
    config.tools = [{ googleSearch: {} }];
  }

  // Extended thinking
  if (params.thinking) {
    config.thinkingConfig = {
      includeThoughts: true,
      thinkingBudget: params.thinking.budgetTokens,
    };
  }

  return config;
}

/** Extract text, thinking, and usage from a Gemini response. */
function extractResponse(response: GenerateContentResponse): LLMTextResponse {
  // The SDK's .text getter already excludes thought parts
  const text = response.text ?? "";

  // Extract thinking text from thought parts
  let thinkingText: string | null = null;
  const parts = response.candidates?.[0]?.content?.parts;
  if (parts) {
    const thoughtParts = parts.filter((p: Part) => p.thought === true && p.text);
    if (thoughtParts.length > 0) {
      thinkingText = thoughtParts.map((p: Part) => p.text).join("\n");
    }
  }

  // Extract usage metadata
  const usage = response.usageMetadata;

  return {
    text,
    thinkingText,
    usage: {
      inputTokens: usage?.promptTokenCount ?? 0,
      outputTokens: usage?.candidatesTokenCount ?? 0,
      cacheReadTokens: 0,
      cacheCreateTokens: 0,
    },
    raw: response,
  };
}

export class GeminiProvider implements LLMProviderBackend {
  readonly name = "gemini" as const;

  async createMessage(params: LLMCreateParams, _options: LLMCallOptions): Promise<LLMTextResponse> {
    const client = getClient();
    const config = buildConfig(params);

    // Build contents from messages
    const contents = params.messages.map((m) => ({
      role: m.role === "assistant" ? "model" : "user",
      parts: [{ text: m.content }],
    }));

    const response = await client.models.generateContent({
      model: params.model,
      contents,
      config,
    });

    return extractResponse(response);
  }

  async createStreamingMessage(
    params: LLMCreateParams,
    _options: LLMCallOptions,
  ): Promise<LLMTextResponse> {
    const client = getClient();
    const config = buildConfig(params);

    const contents = params.messages.map((m) => ({
      role: m.role === "assistant" ? "model" : "user",
      parts: [{ text: m.content }],
    }));

    // Collect all chunks into the final response
    const stream = await client.models.generateContentStream({
      model: params.model,
      contents,
      config,
    });

    let fullText = "";
    let thinkingText = "";
    let lastUsage: GenerateContentResponse["usageMetadata"] = undefined;

    for await (const chunk of stream) {
      const parts = chunk.candidates?.[0]?.content?.parts;
      if (parts) {
        for (const part of parts) {
          if (part.thought && part.text) {
            thinkingText += part.text;
          } else if (part.text) {
            fullText += part.text;
          }
        }
      }
      if (chunk.usageMetadata) {
        lastUsage = chunk.usageMetadata;
      }
    }

    return {
      text: fullText,
      thinkingText: thinkingText || null,
      usage: {
        inputTokens: lastUsage?.promptTokenCount ?? 0,
        outputTokens: lastUsage?.candidatesTokenCount ?? 0,
        cacheReadTokens: 0,
        cacheCreateTokens: 0,
      },
      raw: null,
    };
  }

  async validateApiKey(apiKey: string, model: string): Promise<{ valid: boolean; error?: string }> {
    try {
      const client = new GoogleGenAI({ apiKey });
      await client.models.generateContent({
        model,
        contents: "hi",
        config: { maxOutputTokens: 1 },
      });
      return { valid: true };
    } catch (error) {
      const status = (error as { status?: number }).status;
      // 429 = rate limited (key is valid), 403 = auth error
      if (status === 429) return { valid: true };
      if (status === 401 || status === 403) {
        return { valid: false, error: "Invalid API key. Please check and try again." };
      }
      const msg = error instanceof Error ? error.message : "Unknown error";
      return { valid: false, error: `API key validation failed: ${msg}` };
    }
  }

  classifyError(error: unknown): RetryCategory | null {
    const status = (error as { status?: number }).status;
    if (status === 429) return "rate_limit";
    if (status === 503 || status === 500) return "server_error";

    // Check for network-level errors
    const msg = error instanceof Error ? error.message : "";
    if (msg.includes("ECONNREFUSED") || msg.includes("ETIMEDOUT") || msg.includes("fetch failed")) {
      return "connection";
    }
    return null;
  }

  resetClient(): void {
    _client = null;
  }
}

/** Calculate cost in cents for a Gemini call. */
export function calculateGeminiCost(
  model: string,
  inputTokens: number,
  outputTokens: number,
): number {
  const pricing = GEMINI_PRICING[model] ?? DEFAULT_GEMINI_PRICING;
  const inputCost = (inputTokens * pricing.input) / 1_000_000;
  const outputCost = (outputTokens * pricing.output) / 1_000_000;
  return (inputCost + outputCost) * 100;
}
