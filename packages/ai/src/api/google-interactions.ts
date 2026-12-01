import { clampThinkingLevel } from "../models.ts";
import { registerSessionResourceCleanup } from "../session-resources.ts";
import type {
	AssistantMessage,
	ImageContent,
	JsonObject,
	Message,
	Model,
	SimpleStreamOptions,
	StreamFunction,
	StreamOptions,
	TextContent,
	TranscriptContext,
	Usage,
} from "../types.ts";
import { combineAbortSignals } from "../utils/abort-signals.ts";
import { appendAssistantMessageDiagnostic } from "../utils/diagnostics.ts";
import {
	formatProviderError,
	normalizeProviderError,
	truncateErrorText,
	withCauseDetail,
} from "../utils/error-body.ts";
import { AssistantMessageEventStream } from "../utils/event-stream.ts";
import { shortHash } from "../utils/hash.ts";
import { headersToRecord, providerHeadersToRecord } from "../utils/headers.ts";
import { getIdentityHeaders } from "../utils/identity.ts";
import { isContextOverflow } from "../utils/overflow.ts";
import { retryProviderRequest } from "../utils/provider-retry.ts";
import { sanitizeSurrogates } from "../utils/sanitize-unicode.ts";
import { getSystemMessageText } from "../utils/text.ts";
import {
	collapseSystemMessages,
	getCurrentTools,
	getInitialSystemMessage,
	withoutInitialSystemMessage,
} from "../utils/transcript.ts";
import { getJsonSchemaToolParameters, resolveJsonSchemaStrictSampling } from "./constrained-sampling.ts";
import { consumeInteractionStream, GoogleInteractionError } from "./google-interactions-stream.ts";
import {
	getGeminiMajorVersion,
	isValidThoughtSignature,
	resolveGoogleThinkingLevel,
	rewriteConstAsEnum,
	supportsGoogleStrictToolSampling,
} from "./google-model-compat.ts";
import type { GoogleApiThinkingLevel } from "./google-shared.ts";
import { buildBaseOptions } from "./simple-options.ts";
import { transformMessages } from "./transform-messages.ts";

export type GoogleInteractionsThinkingLevel = "minimal" | "low" | "medium" | "high" | "xhigh";
export type GoogleInteractionsServiceTier = "flex" | "standard" | "priority" | "deferred" | (string & {});

export interface GoogleInteractionsOptions extends StreamOptions {
	toolChoice?: "auto" | "none" | "any";
	thinking?: {
		enabled: boolean;
		level?: GoogleInteractionsThinkingLevel | GoogleApiThinkingLevel;
		/** Interactions accepts effort levels. Positive budgets select low, medium, or high effort. */
		budgetTokens?: number;
	};
	thinkingSummaries?: "auto" | "none";
	serviceTier?: GoogleInteractionsServiceTier;
	/** Allow Google to store this session's turns for continuation. Background agents require storage. */
	store?: boolean;
}

type InteractionModel = Model<"google-interactions">;
type TextPart = { type: "text"; text: string };
type ImagePart = { type: "image"; data: string; mime_type: string };

type Step =
	| { type: "user_input"; content: (TextPart | ImagePart)[] }
	| { type: "model_output"; content: TextPart[] }
	| { type: "thought"; signature: string; summary?: TextPart[] }
	| { type: "function_call"; id: string; name: string; arguments: JsonObject }
	| {
			type: "function_result";
			call_id: string;
			name: string;
			is_error?: true;
			result: string | (TextPart | ImagePart)[];
	  };

interface GenerationConfig {
	temperature?: number;
	max_output_tokens?: number;
	tool_choice?: "none" | "any" | "validated" | "auto";
	thinking_level?: GoogleInteractionsThinkingLevel;
	thinking_summaries?: "auto" | "none";
}

interface InteractionRequest<Input = Step[]> {
	model?: string;
	agent?: string;
	background?: true;
	agent_config?: { type: "deep-research"; thinking_summaries: "auto" | "none" };
	input: Input;
	system_instruction?: string;
	tools?: { type: "function"; name: string; description: string; parameters: unknown }[];
	generation_config?: GenerationConfig;
	service_tier?: GoogleInteractionsServiceTier;
	previous_interaction_id?: string;
	store: boolean;
	stream: true;
}

export const stream: StreamFunction<"google-interactions", GoogleInteractionsOptions> = (
	model,
	context,
	options = {},
) => {
	const events = new AssistantMessageEventStream();
	const output: AssistantMessage = {
		role: "assistant",
		api: model.api,
		model: model.id,
		provider: model.provider,
		content: [],
		usage: emptyUsage(),
		stopReason: "pending",
		timestamp: Date.now(),
	};

	(async () => {
		let session: ContinuationClaim | undefined;
		try {
			options.signal?.throwIfAborted();
			const headers = getRequestHeaders(model, options);
			const full = buildRequest(model, context, options);
			session = claimContinuation(model, full.input, options);
			const start = { started: false };
			let body: InteractionRequest<unknown> = { ...full, store: !!session || !!full.agent };
			if (session?.previous) {
				body.input = full.input.slice(session.previous.prefixLength);
				body.previous_interaction_id = session.previous.id;
			}

			for (;;) {
				// Hooks may edit nested arguments or replace the entire payload. Keep full history pristine for a resend.
				if (options.onPayload) {
					const editable = structuredClone(body);
					const replacement = await options.onPayload(editable, model);
					body = (replacement === undefined ? editable : replacement) as InteractionRequest<unknown>;
				}
				try {
					const reason = await sendInteraction(model, body, headers, output, events, start, options);
					options.signal?.throwIfAborted();
					output.stopReason = reason;
					if (session && (reason === "stop" || reason === "toolUse")) {
						recordReply(model, session, full, body, output);
					}
					events.push({ type: "done", reason, message: output });
					break;
				} catch (error) {
					if (
						!session?.previous ||
						!body.previous_interaction_id ||
						output.content.length ||
						options.signal?.aborted ||
						!(error instanceof GoogleInteractionError)
					) {
						throw error;
					}
					const fallback = continuationFallback(error, output);
					if (!fallback) throw error;

					appendAssistantMessageDiagnostic(output, {
						type: "google_interaction_fallback",
						timestamp: Date.now(),
						error: { message: error.message },
						details: { reason: fallback },
					});
					session.previous = undefined;
					if (fallback === "unsupported" && continuationState.get(session.id) === session) {
						setContinuationState(session.id, "off");
					}
					body = { ...full, store: fallback !== "unsupported" || !!full.agent };
					delete output.responseId;
					delete output.rawStopReason;
					output.usage = emptyUsage();
				}
			}
		} catch (error) {
			output.stopReason = options.signal?.aborted ? "aborted" : "error";
			output.errorMessage = formatProviderError(normalizeProviderError(error));
			events.push({ type: "error", reason: output.stopReason, error: output });
		} finally {
			if (session && continuationState.get(session.id) === session) continuationState.delete(session.id);
			events.end();
		}
	})();

	return events;
};

export const streamSimple: StreamFunction<"google-interactions", SimpleStreamOptions> = (model, context, options) => {
	getRequestHeaders(model, options);
	const base = { ...buildBaseOptions(model, context, options, options?.apiKey), toolChoice: options?.toolChoice };
	const level = clampThinkingLevel(model, options?.reasoning ?? "off");
	if (!options?.reasoning || level === "off") {
		return stream(model, context, { ...base, thinking: { enabled: false } });
	}

	const resolved = resolveGoogleThinkingLevel(model, level);
	if (getGeminiMajorVersion(model.id) === 2) {
		const budgetTokens = options.thinkingBudgets?.[resolved === "xhigh" ? "high" : resolved];
		if (budgetTokens !== undefined) {
			return stream(model, context, { ...base, thinking: { enabled: true, budgetTokens } });
		}
	}
	return stream(model, context, { ...base, thinking: { enabled: true, level: resolved } });
};

function getRequestHeaders(model: InteractionModel, options?: StreamOptions): Headers {
	const headers = new Headers(
		providerHeadersToRecord(
			getIdentityHeaders(model, options?.identity),
			{ "content-type": "application/json", accept: "text/event-stream", "x-goog-api-key": options?.apiKey ?? null },
			model.headers,
			options?.headers,
		),
	);
	if (!headers.get("x-goog-api-key")?.trim() && !headers.get("authorization")?.trim()) {
		throw new Error(`No API key for provider: ${model.provider}`);
	}
	return headers;
}

function emptyUsage(): Usage {
	return {
		input: 0,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 0,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function buildRequest(
	model: InteractionModel,
	context: TranscriptContext,
	options: GoogleInteractionsOptions,
): InteractionRequest {
	const normalized = collapseSystemMessages(context);
	const system = getInitialSystemMessage(normalized.messages);
	const conversation = withoutInitialSystemMessage(normalized.messages);
	const messages = transformMessages(conversation, model, createToolCallIdNormalizer(conversation));
	const body: InteractionRequest = { stream: true, store: false, input: toSteps(messages, model) };
	const systemText = system && getSystemMessageText(system);
	if (systemText) body.system_instruction = sanitizeSurrogates(systemText);

	const tier = options.serviceTier ?? options.samplingParams?.service_tier ?? model.samplingParams?.service_tier;
	if (typeof tier === "string") body.service_tier = tier;

	const tools = getCurrentTools(normalized.messages);
	let hasStrictTool = false;
	if (tools.length) {
		const supportsStrict = supportsGoogleStrictToolSampling(model);
		body.tools = tools.map((tool) => {
			const strict = resolveJsonSchemaStrictSampling(tool, supportsStrict);
			if (strict) hasStrictTool = true;
			return {
				type: "function",
				name: tool.name,
				description: tool.description,
				parameters: rewriteConstAsEnum(getJsonSchemaToolParameters(tool, strict)),
			};
		});
	}

	if (/^(deep-research-|antigravity-)/i.test(model.id)) {
		if (options.store === false || options.cacheRetention === "none") {
			throw new Error("Google Interactions background agents require store: true");
		}
		body.agent = model.id;
		body.background = true;
		body.store = true;
		if (/^deep-research-/i.test(model.id)) {
			body.agent_config = { type: "deep-research", thinking_summaries: options.thinkingSummaries ?? "auto" };
		}
		return body;
	}

	body.model = model.id;
	const config: GenerationConfig = {};
	if (options.temperature !== undefined) config.temperature = options.temperature;
	if (options.maxTokens !== undefined) config.max_output_tokens = options.maxTokens;
	if (options.toolChoice === "none" || options.toolChoice === "any") config.tool_choice = options.toolChoice;
	else if (hasStrictTool) config.tool_choice = "validated";
	else if (options.toolChoice) config.tool_choice = options.toolChoice;
	if (model.reasoning && options.thinking) {
		const thinking = options.thinking;
		const enabled = thinking.enabled && thinking.budgetTokens !== 0;
		const level = interactionThinkingLevel(model, thinking, enabled);
		if (level) config.thinking_level = level;
		config.thinking_summaries = enabled ? "auto" : "none";
	}
	if (options.thinkingSummaries) config.thinking_summaries = options.thinkingSummaries;
	if (Object.keys(config).length) body.generation_config = config;
	return body;
}

function interactionThinkingLevel(
	model: InteractionModel,
	thinking: NonNullable<GoogleInteractionsOptions["thinking"]>,
	enabled: boolean,
): GoogleInteractionsThinkingLevel | undefined {
	const major = getGeminiMajorVersion(model.id);
	if (!enabled) {
		// 2.5 Flash-Lite defaults to off. The other 2.5 models accept low as their lowest level.
		if (major === 2) return model.id.includes("flash-lite") ? undefined : "low";
		const lowest = clampThinkingLevel(model, major === 4 ? "low" : "minimal");
		return lowest === "off" ? undefined : resolveGoogleThinkingLevel(model, lowest);
	}

	let level: GoogleInteractionsThinkingLevel | undefined;
	if (thinking.level && thinking.level !== "THINKING_LEVEL_UNSPECIFIED") {
		level = thinking.level.toLowerCase() as GoogleInteractionsThinkingLevel;
	} else if (thinking.budgetTokens !== undefined && thinking.budgetTokens > 0) {
		if (thinking.budgetTokens <= 2048) level = "low";
		else if (thinking.budgetTokens <= 8192) level = "medium";
		else level = "high";
	}
	if ((major === 2 || major === 4) && level === "minimal") return "low";
	if (major === 2 && level === "xhigh") return "high";
	return level;
}

function createToolCallIdNormalizer(messages: Message[]): (id: string) => string {
	const valid = /^[a-zA-Z0-9_-]{1,64}$/;
	const replacements = new Map<string, string>();
	let reserved: Set<string> | undefined;
	return (id) => {
		if (valid.test(id)) return id;
		const previous = replacements.get(id);
		if (previous) return previous;
		// Reserve native IDs too. A foreign ID may otherwise hash to the ID of a later parallel call.
		if (!reserved) {
			reserved = new Set<string>();
			for (const message of messages) {
				if (message.role !== "assistant") continue;
				for (const block of message.content) {
					if (block.type === "toolCall") reserved.add(block.id);
				}
			}
		}
		const base = `call_${shortHash(id)}`;
		let candidate = base;
		for (let suffix = 1; reserved.has(candidate); suffix++) candidate = `${base}_${suffix}`;
		reserved.add(candidate);
		replacements.set(id, candidate);
		return candidate;
	};
}

function toSteps(messages: Message[], model: InteractionModel): Step[] {
	const steps: Step[] = [];
	const major = getGeminiMajorVersion(model.id);
	const deferImages = major !== undefined && major < 3;
	const images: ImagePart[] = [];

	for (const [index, message] of messages.entries()) {
		switch (message.role) {
			case "user": {
				const content =
					typeof message.content === "string"
						? [contentPart({ type: "text", text: message.content })]
						: message.content.map(contentPart);
				if (content.length) steps.push({ type: "user_input", content });
				break;
			}
			case "assistant":
				steps.push(...assistantSteps(message));
				break;
			case "toolResult": {
				const content = message.content.map(contentPart);
				const attached = content.filter((part) => part.type === "image");
				let result: string | (TextPart | ImagePart)[] = content;
				if (deferImages || !attached.length) {
					result = content
						.filter((part) => part.type === "text")
						.map((part) => part.text)
						.join("\n");
					if (!result.trim() && attached.length) result = "(see attached image)";
					images.push(...attached);
				}
				steps.push({
					type: "function_result",
					call_id: message.toolCallId,
					name: message.toolName,
					...(message.isError && { is_error: true }),
					result,
				});
				// Sibling results must all reach the model before a user turn can attach their images.
				if (images.length && messages[index + 1]?.role !== "toolResult") {
					steps.push({ type: "user_input", content: [{ type: "text", text: "Tool result image:" }, ...images] });
					images.length = 0;
				}
				break;
			}
		}
	}
	return steps;
}

function contentPart(block: TextContent | ImageContent): TextPart | ImagePart {
	if (block.type === "text") return { type: "text", text: sanitizeSurrogates(block.text) };
	return { type: "image", data: block.data, mime_type: block.mimeType };
}

function assistantSteps(message: AssistantMessage): Step[] {
	const steps: Step[] = [];
	for (const block of message.content) {
		switch (block.type) {
			case "text": {
				if (!block.text) break;
				const text: TextPart = { type: "text", text: sanitizeSurrogates(block.text) };
				const last = steps.at(-1);
				if (last?.type === "model_output") last.content.push(text);
				else steps.push({ type: "model_output", content: [text] });
				break;
			}
			case "thinking": {
				// transformMessages already dropped thinking produced by another model or API.
				if (!isValidThoughtSignature(block.thinkingSignature)) break;
				const thought: Step = { type: "thought", signature: block.thinkingSignature };
				if (block.thinking) thought.summary = [{ type: "text", text: sanitizeSurrogates(block.thinking) }];
				steps.push(thought);
				break;
			}
			case "toolCall":
				steps.push({ type: "function_call", id: block.id, name: block.name, arguments: block.arguments ?? {} });
				break;
		}
	}
	return steps;
}

interface StoredReply {
	kind: "ready";
	id: string;
	prefixLength: number;
	prefixHash: string;
}

interface ContinuationClaim {
	kind: "pending";
	id: string;
	previous?: StoredReply;
}

const MAX_CONTINUATION_ENTRIES = 10_000;
const continuationState = new Map<string, StoredReply | ContinuationClaim | "off">();

export function clearGoogleInteractionState(sessionId?: string): void {
	if (sessionId === undefined) continuationState.clear();
	else continuationState.delete(sessionId);
}
registerSessionResourceCleanup(clearGoogleInteractionState);

function setContinuationState(sessionId: string, state: StoredReply | ContinuationClaim | "off"): void {
	continuationState.delete(sessionId);
	continuationState.set(sessionId, state);
	if (continuationState.size > MAX_CONTINUATION_ENTRIES) {
		const oldest = continuationState.keys().next().value;
		if (oldest !== undefined) continuationState.delete(oldest);
	}
}

// Google retains only conversation turns. Settings and tool declarations belong to the new request.
function hashPrefix(model: InteractionModel, steps: readonly unknown[]): string {
	return shortHash(JSON.stringify([model.provider, model.baseUrl, model.id, steps]));
}

function claimContinuation(
	model: InteractionModel,
	input: Step[],
	options: GoogleInteractionsOptions,
): ContinuationClaim | undefined {
	const id = options.sessionId;
	if (!id || options.cacheRetention === "none" || options.disableContinuation || options.store === false) {
		return undefined;
	}
	const state = continuationState.get(id);
	if (state === "off") return undefined;

	const claim: ContinuationClaim = { kind: "pending", id };
	if (
		state?.kind === "ready" &&
		input.length > state.prefixLength &&
		hashPrefix(model, input.slice(0, state.prefixLength)) === state.prefixHash
	) {
		claim.previous = state;
	}
	// Claim before the first await. A concurrent turn cannot reuse this ID or overwrite a newer reply.
	setContinuationState(id, claim);
	return claim;
}

function recordReply(
	model: InteractionModel,
	session: ContinuationClaim,
	full: InteractionRequest,
	sent: InteractionRequest<unknown>,
	output: AssistantMessage,
): void {
	if (!output.responseId || continuationState.get(session.id) !== session || !sent.store) return;
	// A payload hook can replace the input with a string, select another model, or continue another conversation.
	if (
		!Array.isArray(sent.input) ||
		sent.previous_interaction_id !== session.previous?.id ||
		sent.model !== full.model ||
		sent.agent !== full.agent
	) {
		return;
	}
	const prefix = full.input.slice(0, session.previous?.prefixLength ?? 0);
	const steps = [...prefix, ...sent.input, ...assistantSteps(output)];
	setContinuationState(session.id, {
		kind: "ready",
		id: output.responseId,
		prefixLength: steps.length,
		prefixHash: hashPrefix(model, steps),
	});
}

function continuationFallback(
	error: GoogleInteractionError,
	output: AssistantMessage,
): "expired" | "unsupported" | undefined {
	if (error.status !== undefined && error.status !== 400 && error.status !== 404) return undefined;
	if (isContextOverflow({ ...output, stopReason: "error", errorMessage: error.message })) return undefined;

	const detail = `${error.code ?? ""} ${error.message}`;
	const accessError = /unauthenticated|authentication|unauthori[sz]ed|permission.denied|forbidden|api.key/i;
	const limitError = /rate.limit|resource.exhausted|too many requests|quota|context.length.exceeded|context.overflow/i;
	const missingModel = /model.not.found|models?\b.*(?:not found|does not exist)/i;
	if (accessError.test(detail) || limitError.test(detail) || missingModel.test(detail)) {
		return undefined;
	}
	const field = /previous[_\s-]?interaction[_\s-]?id|\bstore\b/i;
	const unknownField =
		/unknown (?:name|field|parameter)|unrecogni[sz]ed|not recogni[sz]ed|unsupported|not supported|extra inputs|cannot find field/i;
	if (field.test(error.message) && unknownField.test(error.message)) {
		return "unsupported";
	}
	const previous = /previous[_\s-]?interaction(?:[_\s-]?id)?|interaction[_\s-]?(?:id|not.found|expired)/i;
	const unavailable =
		/invalid|malformed|must be (?:a |an )?valid|expir|not.found|could not be found|does not exist|no longer|cannot (?:find|continue)/i;
	const rejection = error.code && previous.test(error.code) ? detail : error.message;
	if (previous.test(rejection) && unavailable.test(rejection)) {
		return "expired";
	}
	// AI Studio does not name the missing interaction in this particular 404.
	if (
		(error.status === 404 || error.code?.toLowerCase() === "not_found") &&
		/^requested entity was not found\.?$/i.test(error.message.trim())
	) {
		return "expired";
	}
	return undefined;
}

async function sendInteraction(
	model: InteractionModel,
	body: InteractionRequest<unknown>,
	headers: Headers,
	output: AssistantMessage,
	events: AssistantMessageEventStream,
	start: { started: boolean },
	options: GoogleInteractionsOptions,
) {
	const url = new URL(model.baseUrl || "https://generativelanguage.googleapis.com");
	if (url.hostname === "generativelanguage.googleapis.com" && url.pathname === "/") url.pathname = "/v1beta";
	url.pathname = `${url.pathname.replace(/\/+$/, "")}/interactions`;
	const data = JSON.stringify(body);
	const deadline = options.timeoutMs === undefined ? undefined : new AbortController();
	const combined = combineAbortSignals([options.signal, deadline?.signal]);

	try {
		const response = await retryProviderRequest(
			async () => {
				const timer = deadline && setTimeout(() => deadline.abort(), options.timeoutMs);
				let response: Response;
				try {
					response = await (options.fetch ?? globalThis.fetch)(url, {
						method: "POST",
						headers,
						body: data,
						signal: combined.signal,
					});
				} catch (error) {
					if (deadline?.signal.aborted && !options.signal?.aborted) {
						throw new Error(`Google Interactions response headers timed out after ${options.timeoutMs}ms`);
					}
					// Network failures have no HTTP status. Give the retry policy the same shape as an SDK connection error.
					if (error instanceof Error) throw new GoogleInteractionError({ message: withCauseDetail(error) });
					throw error;
				} finally {
					clearTimeout(timer);
				}
				if (!response.ok) throw await readHttpError(response);
				return response;
			},
			{
				maxRetries: options.maxRetries,
				maxRetryDelayMs: options.maxRetryDelayMs,
				signal: options.signal,
				onErrorResponse: (response) => options.onResponse?.(response, model),
			},
		);

		if (options.onResponse) {
			try {
				await options.onResponse({ status: response.status, headers: headersToRecord(response.headers) }, model);
			} catch (error) {
				await response.body?.cancel().catch(() => {});
				throw error;
			}
		}
		if (!response.body) throw new Error("Google Interactions response has no body");
		return await consumeInteractionStream(response.body, model, output, events, start, options);
	} finally {
		// The header timer is already disarmed. Keep caller cancellation connected until the body is consumed.
		combined.cleanup();
	}
}

async function readHttpError(response: Response): Promise<GoogleInteractionError> {
	const text = await response.text();
	let details: unknown;
	try {
		const parsed = JSON.parse(text) as { error?: unknown } | null;
		details = parsed?.error ?? parsed;
	} catch {
		// Proxies can return plain text or HTML instead of Google's error envelope.
	}
	const fallback =
		truncateErrorText(text, 4000) || response.statusText || `Google Interactions HTTP ${response.status}`;
	return new GoogleInteractionError(details, response, fallback);
}
