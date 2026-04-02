/**
 * LLM Service — Provider-neutral router for all LLM calls.
 *
 * Three responsibilities:
 * 1. ROUTE — Delegates to the active provider (Anthropic or Gemini)
 * 2. RETRY — Exponential backoff on transient errors
 * 3. RECORD — Every call logged to llm_calls table for cost tracking
 *
 * Replaces direct usage of anthropic-service.ts by callers.
 * The old anthropic-service.ts is kept for backward compat with the agent system.
 */
import { randomUUID } from "crypto";
import type {
  LLMProviderBackend,
  LLMCreateParams,
  LLMCallOptions,
  LLMTextResponse,
  LLMProvider,
} from "./llm-types";
import { AnthropicProvider, calculateAnthropicCost } from "./providers/anthropic-provider";
import { GeminiProvider, calculateGeminiCost } from "./providers/gemini-provider";
import { createLogger } from "./logger";

const log = createLogger("llm-service");

// ─── Retry configuration ──────────────────────────────────────────────────

interface RetryConfig {
  maxRetries: number;
  initialDelayMs: number;
  maxDelayMs: number;
}

const RETRY_CONFIGS: Record<string, RetryConfig> = {
  rate_limit: { maxRetries: 5, initialDelayMs: 1000, maxDelayMs: 30000 },
  server_error: { maxRetries: 3, initialDelayMs: 2000, maxDelayMs: 30000 },
  connection: { maxRetries: 3, initialDelayMs: 1000, maxDelayMs: 10000 },
};

// ─── Database recording ──────────────────────────────────────────────────

type DatabaseInstance = {
  prepare: (sql: string) => {
    run: (...args: unknown[]) => void;
    get: (...args: unknown[]) => unknown;
    all: (...args: unknown[]) => unknown[];
  };
  exec: (sql: string) => void;
};

let _db: DatabaseInstance | null = null;
let _insertStmt: ReturnType<DatabaseInstance["prepare"]> | null = null;

/**
 * Set the database handle for recording LLM calls.
 * Must be called after initDatabase() during app startup.
 */
export function setLLMServiceDb(db: DatabaseInstance): void {
  _db = db;
  db.exec(`
    CREATE TABLE IF NOT EXISTS llm_calls (
      id TEXT PRIMARY KEY,
      created_at TEXT NOT NULL DEFAULT (datetime('now')),
      model TEXT NOT NULL,
      caller TEXT NOT NULL,
      email_id TEXT,
      account_id TEXT,
      input_tokens INTEGER NOT NULL,
      output_tokens INTEGER NOT NULL,
      cache_read_tokens INTEGER DEFAULT 0,
      cache_create_tokens INTEGER DEFAULT 0,
      cost_cents REAL NOT NULL,
      duration_ms INTEGER NOT NULL,
      success INTEGER NOT NULL DEFAULT 1,
      error_message TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_llm_calls_created ON llm_calls(created_at);
    CREATE INDEX IF NOT EXISTS idx_llm_calls_caller ON llm_calls(caller);
  `);
  _insertStmt = db.prepare(`
    INSERT INTO llm_calls (id, model, caller, email_id, account_id,
      input_tokens, output_tokens, cache_read_tokens, cache_create_tokens,
      cost_cents, duration_ms, success, error_message)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);
}

// ─── Cost calculation ─────────────────────────────────────────────────────

function calculateCostCents(
  provider: LLMProvider,
  model: string,
  inputTokens: number,
  outputTokens: number,
  cacheReadTokens: number,
  cacheCreateTokens: number,
): number {
  if (provider === "gemini") {
    return calculateGeminiCost(model, inputTokens, outputTokens);
  }
  return calculateAnthropicCost(
    model,
    inputTokens,
    outputTokens,
    cacheReadTokens,
    cacheCreateTokens,
  );
}

function recordCall(
  provider: LLMProvider,
  model: string,
  caller: string,
  emailId: string | null,
  accountId: string | null,
  usage: LLMTextResponse["usage"],
  durationMs: number,
  success: boolean,
  errorMessage: string | null,
): void {
  if (!_insertStmt) {
    log.warn("LLMService: database not initialized, skipping call recording");
    return;
  }

  const costCents = calculateCostCents(
    provider,
    model,
    usage.inputTokens,
    usage.outputTokens,
    usage.cacheReadTokens,
    usage.cacheCreateTokens,
  );

  try {
    _insertStmt.run(
      randomUUID(),
      model,
      caller,
      emailId,
      accountId,
      usage.inputTokens,
      usage.outputTokens,
      usage.cacheReadTokens,
      usage.cacheCreateTokens,
      costCents,
      durationMs,
      success ? 1 : 0,
      errorMessage,
    );
  } catch (err) {
    log.error({ err }, "Failed to record LLM call to database");
  }
}

// ─── Provider management ──────────────────────────────────────────────────

let _activeProvider: LLMProvider = "anthropic";
const _providers: Record<LLMProvider, LLMProviderBackend> = {
  anthropic: new AnthropicProvider(),
  gemini: new GeminiProvider(),
};

/** Get the currently active provider name. */
export function getActiveProvider(): LLMProvider {
  return _activeProvider;
}

/** Set the active provider. Resets client state on the new provider. */
export function setActiveProvider(provider: LLMProvider): void {
  if (provider !== _activeProvider) {
    log.info(`Switching LLM provider from ${_activeProvider} to ${provider}`);
    _activeProvider = provider;
  }
}

function getProvider(): LLMProviderBackend {
  return _providers[_activeProvider];
}

/** Reset cached client state for the active provider. */
export function resetClient(): void {
  getProvider().resetClient();
}

// ─── Retry helper ─────────────────────────────────────────────────────────

function asyncSleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function callWithRetry(
  fn: () => Promise<LLMTextResponse>,
  provider: LLMProviderBackend,
  caller: string,
  model: string,
): Promise<LLMTextResponse> {
  const maxPossibleRetries = Math.max(...Object.values(RETRY_CONFIGS).map((c) => c.maxRetries));
  let lastError: unknown = null;

  for (let attempt = 0; attempt <= maxPossibleRetries; attempt++) {
    try {
      const response = await fn();
      if (attempt > 0) {
        log.info({ caller, model, attempts: attempt + 1 }, "LLM call succeeded after retries");
      }
      return response;
    } catch (error) {
      lastError = error;
      const category = provider.classifyError(error);

      if (!category) break; // Non-retryable

      const config = RETRY_CONFIGS[category];
      if (attempt >= config.maxRetries) break; // Exhausted

      const baseDelay = Math.min(config.initialDelayMs * Math.pow(2, attempt), config.maxDelayMs);
      const jitter = baseDelay * 0.1 * Math.random();
      const delay = baseDelay + jitter;

      log.warn(
        {
          caller,
          model,
          attempt: attempt + 1,
          maxRetries: config.maxRetries,
          category,
          delayMs: Math.round(delay),
        },
        "LLM call failed, retrying",
      );
      await asyncSleep(delay);
    }
  }

  throw lastError;
}

// ─── Public API ───────────────────────────────────────────────────────────

/**
 * Create a message using the active LLM provider with retry and cost tracking.
 */
export async function createMessage(
  params: LLMCreateParams,
  options: LLMCallOptions,
): Promise<LLMTextResponse> {
  const provider = getProvider();
  const { caller, emailId, accountId } = options;
  const model = params.model;
  const startTime = Date.now();

  try {
    const response = await callWithRetry(
      () => provider.createMessage(params, options),
      provider,
      caller,
      model,
    );

    recordCall(
      _activeProvider,
      model,
      caller,
      emailId ?? null,
      accountId ?? null,
      response.usage,
      Date.now() - startTime,
      true,
      null,
    );

    return response;
  } catch (error) {
    const errMsg = error instanceof Error ? error.message : String(error);
    recordCall(
      _activeProvider,
      model,
      caller,
      emailId ?? null,
      accountId ?? null,
      { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheCreateTokens: 0 },
      Date.now() - startTime,
      false,
      errMsg,
    );
    throw error;
  }
}

/**
 * Create a streaming message (for calls needing thinking, etc.).
 * Collects the full response and returns it.
 */
export async function createStreamingMessage(
  params: LLMCreateParams,
  options: LLMCallOptions,
): Promise<LLMTextResponse> {
  const provider = getProvider();
  const { caller, emailId, accountId } = options;
  const model = params.model;
  const startTime = Date.now();

  try {
    const response = await callWithRetry(
      () => provider.createStreamingMessage(params, options),
      provider,
      caller,
      model,
    );

    recordCall(
      _activeProvider,
      model,
      caller,
      emailId ?? null,
      accountId ?? null,
      response.usage,
      Date.now() - startTime,
      true,
      null,
    );

    return response;
  } catch (error) {
    const errMsg = error instanceof Error ? error.message : String(error);
    recordCall(
      _activeProvider,
      model,
      caller,
      emailId ?? null,
      accountId ?? null,
      { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheCreateTokens: 0 },
      Date.now() - startTime,
      false,
      errMsg,
    );
    throw error;
  }
}

/**
 * Validate an API key for a specific provider.
 */
export async function validateApiKey(
  provider: LLMProvider,
  apiKey: string,
  model: string,
): Promise<{ valid: boolean; error?: string }> {
  return _providers[provider].validateApiKey(apiKey, model);
}

// ─── Usage stats (shared across providers) ────────────────────────────────

export interface LlmCallRecord {
  id: string;
  created_at: string;
  model: string;
  caller: string;
  email_id: string | null;
  account_id: string | null;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_create_tokens: number;
  cost_cents: number;
  duration_ms: number;
  success: number;
  error_message: string | null;
}

export interface UsageStats {
  today: { totalCostCents: number; totalCalls: number };
  thisWeek: { totalCostCents: number; totalCalls: number };
  thisMonth: { totalCostCents: number; totalCalls: number };
  byModel: Array<{ model: string; costCents: number; calls: number }>;
  byCaller: Array<{ caller: string; costCents: number; calls: number }>;
}

export function getUsageStats(): UsageStats {
  if (!_db) {
    return {
      today: { totalCostCents: 0, totalCalls: 0 },
      thisWeek: { totalCostCents: 0, totalCalls: 0 },
      thisMonth: { totalCostCents: 0, totalCalls: 0 },
      byModel: [],
      byCaller: [],
    };
  }

  const today = _db
    .prepare(
      "SELECT COALESCE(SUM(cost_cents), 0) as cost, COUNT(*) as calls FROM llm_calls WHERE date(created_at) = date('now')",
    )
    .get() as { cost: number; calls: number };

  const thisWeek = _db
    .prepare(
      "SELECT COALESCE(SUM(cost_cents), 0) as cost, COUNT(*) as calls FROM llm_calls WHERE created_at >= datetime('now', '-7 days')",
    )
    .get() as { cost: number; calls: number };

  const thisMonth = _db
    .prepare(
      "SELECT COALESCE(SUM(cost_cents), 0) as cost, COUNT(*) as calls FROM llm_calls WHERE created_at >= datetime('now', '-30 days')",
    )
    .get() as { cost: number; calls: number };

  const byModel = _db
    .prepare(
      "SELECT model, COALESCE(SUM(cost_cents), 0) as costCents, COUNT(*) as calls FROM llm_calls WHERE created_at >= datetime('now', '-30 days') GROUP BY model ORDER BY costCents DESC",
    )
    .all() as Array<{ model: string; costCents: number; calls: number }>;

  const byCaller = _db
    .prepare(
      "SELECT caller, COALESCE(SUM(cost_cents), 0) as costCents, COUNT(*) as calls FROM llm_calls WHERE created_at >= datetime('now', '-30 days') GROUP BY caller ORDER BY costCents DESC",
    )
    .all() as Array<{ caller: string; costCents: number; calls: number }>;

  return {
    today: { totalCostCents: today.cost, totalCalls: today.calls },
    thisWeek: { totalCostCents: thisWeek.cost, totalCalls: thisWeek.calls },
    thisMonth: { totalCostCents: thisMonth.cost, totalCalls: thisMonth.calls },
    byModel,
    byCaller,
  };
}

export function getCallHistory(limit: number = 50): LlmCallRecord[] {
  if (!_db) return [];
  return _db
    .prepare("SELECT * FROM llm_calls ORDER BY created_at DESC LIMIT ?")
    .all(limit) as LlmCallRecord[];
}

// Re-export for backward compat — old anthropic-service also exported these
export { setLLMServiceDb as setAnthropicServiceDb };
