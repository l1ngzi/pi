import { afterEach, describe, expect, it, vi } from "vitest";
import { type GoogleInteractionsOptions, stream, streamSimple } from "../src/api/google-interactions.ts";
import { googleProvider } from "../src/providers/google.ts";
import { cleanupSessionResources } from "../src/session-resources.ts";
import type {
	AssistantMessage,
	AssistantMessageEvent,
	Context,
	JsonObject,
	Message,
	Model,
	ProviderResponse,
	ThinkingLevel,
	ThinkingLevelMap,
	Tool,
	ToolResultMessage,
	UserMessage,
} from "../src/types.ts";
import { shortHash } from "../src/utils/hash.ts";
import { isContextOverflow } from "../src/utils/overflow.ts";
import { normalizeContext } from "../src/utils/transcript.ts";

const model: Model<"google-interactions"> = {
	id: "gemini-4-hydrogen",
	name: "Gemini",
	api: "google-interactions",
	provider: "google",
	baseUrl: "https://generativelanguage.googleapis.com/v1beta",
	input: ["text", "image"],
	reasoning: true,
	cost: { input: 2, output: 4, cacheRead: 1, cacheWrite: 0 },
	contextWindow: 128_000,
	maxTokens: 8192,
};

function user(content: UserMessage["content"]): UserMessage {
	return { role: "user", content, timestamp: 0 };
}

function assistant(content: AssistantMessage["content"]): AssistantMessage {
	return {
		role: "assistant",
		api: model.api,
		provider: model.provider,
		model: model.id,
		content,
		stopReason: "stop",
		timestamp: 1,
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
	};
}

const context = normalizeContext({ messages: [user("Hello")] });

function textStep(text: string) {
	return { type: "model_output", content: [{ type: "text", text }] };
}

async function collectEvents(stream: AsyncIterable<AssistantMessageEvent>): Promise<AssistantMessageEvent[]> {
	const events: AssistantMessageEvent[] = [];
	for await (const event of stream) events.push(event);
	return events;
}

function completed(id = "reply", steps: unknown[] = [textStep("Hello!")], status = "completed") {
	return { event_type: "interaction.completed", interaction: { id, status, steps } };
}

function sse(...events: { event_type: string; [field: string]: unknown }[]): Response {
	const data = events.map((event) => `event: ${event.event_type}\ndata: ${JSON.stringify(event)}\n\n`).join("");
	return new Response(`${data}data: [DONE]\n\n`, { headers: { "content-type": "text/event-stream" } });
}

interface CapturedRequest {
	input: JsonObject[];
	previous_interaction_id?: string;
	generation_config?: JsonObject;
	[key: string]: unknown;
}

function endpoint(...responses: Response[]) {
	const requests: CapturedRequest[] = [];
	const fetch: typeof globalThis.fetch = async (url, init) => {
		const request = new Request(url, init);
		requests.push((await request.json()) as CapturedRequest);
		const response = responses.shift();
		if (!response) throw new Error(`Unexpected request ${requests.length}`);
		return response;
	};
	return { requests, fetch };
}

async function capture(input: Context, target = model, options: GoogleInteractionsOptions = {}) {
	const mock = endpoint(sse(completed()));
	const result = await stream(target, normalizeContext(input), {
		apiKey: "test",
		...options,
		fetch: mock.fetch,
	}).result();
	expect(result.stopReason, result.errorMessage).toBe("stop");
	return mock.requests[0];
}

function toolResult(id: string, content: ToolResultMessage["content"]): ToolResultMessage {
	return { role: "toolResult", toolName: "lookup", toolCallId: id, content, isError: false, timestamp: 0 };
}

const lookup: Tool = {
	name: "lookup",
	description: "Look up a value",
	parameters: { type: "object", properties: { action: { type: "string", const: "get" } }, required: ["action"] },
};

function conversation(...responses: Response[]) {
	const mock = endpoint(...responses);
	const messages: Message[] = [user("one")];
	const send = (options: GoogleInteractionsOptions = {}, target = model) =>
		stream(target, normalizeContext({ messages }), {
			apiKey: "test",
			sessionId: "session",
			fetch: mock.fetch,
			...options,
		});
	return { messages, send, requests: mock.requests };
}

afterEach(() => {
	cleanupSessionResources();
	vi.useRealTimers();
});

describe("Google Interactions requests", () => {
	it.each([
		["", "https://generativelanguage.googleapis.com/v1beta/interactions"],
		["https://generativelanguage.googleapis.com/", "https://generativelanguage.googleapis.com/v1beta/interactions"],
		["https://proxy.example/google/v1beta/", "https://proxy.example/google/v1beta/interactions"],
	])("posts a streaming request at the configured base URL %s", async (baseUrl, expected) => {
		const fetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(sse(completed()));
		const result = await stream({ ...model, baseUrl }, context, { apiKey: "test", fetch }).result();
		expect(result).toMatchObject({ api: model.api, stopReason: "stop" });
		const [url, init] = fetch.mock.calls[0];
		expect(String(url)).toBe(expected);
		expect(init?.method).toBe("POST");
		const headers = new Headers(init?.headers);
		expect(headers.get("accept")).toBe("text/event-stream");
		expect(headers.get("content-type")).toBe("application/json");
		expect(headers.get("x-goog-api-key")).toBe("test");
		expect(headers.get("user-agent")).toContain("pi/");
		expect(JSON.parse(String(init?.body))).toEqual({
			model: model.id,
			stream: true,
			store: false,
			input: [{ type: "user_input", content: [{ type: "text", text: "Hello" }] }],
		});
	});

	it("dispatches the built-in provider and honors header-only auth and null overrides", async () => {
		const google = googleProvider();
		const builtin = google.getModels().find((entry) => entry.id === "gemini-2.5-flash")!;
		expect(builtin.api).toBe("google-interactions");
		const fetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(sse(completed()));
		const result = await google
			.streamSimple({ ...builtin, headers: { "X-Goog-Api-Key": "model-key", "X-App": "model" } }, context, {
				fetch,
				headers: { Authorization: "Bearer proxy", "x-GOOG-api-key": null, "x-app": "request", "User-Agent": null },
			})
			.result();
		expect(result.stopReason, result.errorMessage).toBe("stop");
		const headers = new Headers(fetch.mock.calls[0][1]?.headers);
		expect(headers.get("authorization")).toBe("Bearer proxy");
		expect(headers.get("x-goog-api-key")).toBeNull();
		expect(headers.get("user-agent")).toBeNull();
		expect(headers.get("x-app")).toBe("request");
	});

	it("checks auth after merging all header sources", async () => {
		const keyed = { ...model, headers: { "X-Goog-Api-Key": "model-key" } };
		const fetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(sse(completed()));
		expect((await streamSimple(keyed, context, { fetch }).result()).stopReason).toBe("stop");
		const options = { apiKey: "suppressed", headers: { "X-GOOG-API-KEY": null }, fetch };
		expect(() => streamSimple(keyed, context, options)).toThrow("No API key for provider: google");
		const events = await collectEvents(stream(keyed, context, options));
		expect(events.map((event) => event.type)).toEqual(["error"]);
		expect(fetch).toHaveBeenCalledTimes(1);
	});

	it("selects the strict schema and tool choice independently", async () => {
		const strict: Tool = { ...lookup, constrainedSampling: { type: "json_schema", strict: "prefer" } };
		const input = { messages: [user("Look it up")], tools: [strict] };
		const body = await capture(input, model, {
			temperature: 0,
			maxTokens: 100,
			toolChoice: "auto",
			serviceTier: "priority",
			samplingParams: { service_tier: "flex" },
		});
		expect(body.generation_config).toEqual({ temperature: 0, max_output_tokens: 100, tool_choice: "validated" });
		expect(body.service_tier).toBe("priority");
		expect(body.tools).toEqual([
			{
				type: "function",
				name: lookup.name,
				description: lookup.description,
				parameters: {
					type: "object",
					properties: { action: { type: "string", enum: ["get"] } },
					required: ["action"],
					additionalProperties: false,
				},
			},
		]);
		for (const toolChoice of ["none", "any"] as const) {
			expect((await capture(input, model, { toolChoice })).generation_config?.tool_choice).toBe(toolChoice);
		}
		const overridden = await capture(
			input,
			{ ...model, compat: { supportsStrictMode: false } },
			{ toolChoice: "auto" },
		);
		expect(overridden.generation_config?.tool_choice).toBe("auto");
		expect((await capture(input, { ...model, id: "gemini-2.5-flash" })).generation_config).toBeUndefined();
	});

	it.each([
		["gemini-4-hydrogen", { xhigh: "xhigh" }, "xhigh", "xhigh"],
		["gemini-4-hydrogen", {}, undefined, "low"],
		["gemini-3.1-pro-preview", { off: null, minimal: null, low: "low" }, undefined, "low"],
		["gemma-4-31b-it", { off: null, minimal: "MINIMAL", low: null, medium: null, high: "HIGH" }, "medium", "high"],
		["gemma4-it", { off: null, minimal: "MINIMAL" }, undefined, "minimal"],
		["gemini-2.5-flash", {}, "minimal", "low"],
		["gemini-2.5-pro", {}, "medium", "medium"],
		["gemini-2.5-pro", { xhigh: "xhigh" }, "xhigh", "high"],
		["gemini-2.5-pro", {}, undefined, "low"],
		["gemini-2.5-flash-lite", {}, undefined, undefined],
	] satisfies [string, ThinkingLevelMap, ThinkingLevel | undefined, string | undefined][])(
		"maps %s at %s / %s",
		async (id, thinkingLevelMap, reasoning, expected) => {
			const mock = endpoint(sse(completed()));
			await streamSimple({ ...model, id, thinkingLevelMap }, context, {
				apiKey: "test",
				fetch: mock.fetch,
				reasoning,
				maxTokens: 1234,
				samplingParams: { service_tier: "flex" },
			}).result();
			expect(mock.requests[0].generation_config).toEqual({
				max_output_tokens: 1234,
				thinking_summaries: reasoning ? "auto" : "none",
				...(expected && { thinking_level: expected }),
			});
			expect(mock.requests[0].service_tier).toBe("flex");
		},
	);

	it("accepts a native level or a token budget and an explicit summary setting", async () => {
		const high = await capture(context, model, {
			thinking: { enabled: true, level: "XHIGH" },
			thinkingSummaries: "none",
		});
		expect(high.generation_config).toEqual({ thinking_level: "xhigh", thinking_summaries: "none" });
		const medium = await capture(
			context,
			{ ...model, id: "gemini-2.5-flash" },
			{ thinking: { enabled: true, budgetTokens: 8192 } },
		);
		expect(medium.generation_config).toEqual({ thinking_level: "medium", thinking_summaries: "auto" });
	});

	it.each(["deep-research-preview", "antigravity-preview"])("creates %s as a background agent", async (agent) => {
		const body = await capture(context, { ...model, id: agent }, { maxTokens: 200, thinkingSummaries: "none" });
		expect(body).toEqual({
			agent,
			background: true,
			store: true,
			stream: true,
			input: [{ type: "user_input", content: [{ type: "text", text: "Hello" }] }],
			...(agent.startsWith("deep-research") && {
				agent_config: { type: "deep-research", thinking_summaries: "none" },
			}),
		});
	});

	it.each([{ store: false }, { cacheRetention: "none" }] satisfies GoogleInteractionsOptions[])(
		"honors an explicit storage opt-out for a background agent %o",
		async (options) => {
			const fetch = vi.fn<typeof globalThis.fetch>();
			const result = await stream({ ...model, id: "deep-research-preview" }, context, {
				apiKey: "test",
				fetch,
				...options,
			}).result();
			expect(result).toMatchObject({
				stopReason: "error",
				errorMessage: "Google Interactions background agents require store: true",
			});
			expect(fetch).not.toHaveBeenCalled();
		},
	);
});

describe("Interactions transcript conversion", () => {
	// #12689: Gemini accepts URL-safe as well as standard base64 thought signatures.
	it("replays only signed thoughts from the same model, in their original order", async () => {
		const history = assistant([
			{ type: "thinking", thinking: "", thinkingSignature: "-_8=" },
			{ type: "text", text: "one", textSignature: "ignored" },
			{ type: "text", text: " two" },
			{ type: "thinking", thinking: "summary", thinkingSignature: "+/8=" },
			{ type: "thinking", thinking: "invalid", thinkingSignature: "bad" },
			{ type: "thinking", thinking: "unsigned" },
			{ type: "toolCall", id: "id", name: "lookup", arguments: {}, thoughtSignature: "ignored" },
			{ type: "text", text: "three" },
		]);
		const earlier: AssistantMessage = {
			...history,
			model: "other",
			content: [{ type: "thinking", thinking: "private", thinkingSignature: "YQ==" }],
		};
		const body = await capture({ systemPrompt: "A\ud800B", messages: [earlier, history, toolResult("id", [])] });
		expect(body.system_instruction).toBe("AB");
		expect(body.input).toEqual([
			{ type: "thought", signature: "-_8=" },
			{
				type: "model_output",
				content: [
					{ type: "text", text: "one" },
					{ type: "text", text: " two" },
				],
			},
			{ type: "thought", signature: "+/8=", summary: [{ type: "text", text: "summary" }] },
			{ type: "function_call", id: "id", name: "lookup", arguments: {} },
			textStep("three"),
			{ type: "function_result", call_id: "id", name: "lookup", result: "" },
		]);
	});

	it("keeps colliding foreign tool call IDs distinct and paired with their results", async () => {
		const prefix = "a".repeat(65);
		const ids = [`${prefix}|1`, `${prefix}:1`, `call_${shortHash(`${prefix}|1`)}`];
		const foreign = assistant(ids.map((id) => ({ type: "toolCall", id, name: "lookup", arguments: {} })));
		foreign.api = "openai-responses";
		const input = { messages: [foreign, ...ids.map((id) => toolResult(id, []))] };
		const body = await capture(input);
		const normalized = body.input.slice(0, 3).map((step) => step.id);
		for (const id of normalized) expect(id).toMatch(/^[a-zA-Z0-9_-]{1,64}$/);
		expect(new Set(normalized).size).toBe(3);
		expect(normalized[2]).toBe(ids[2]);
		expect(body.input.slice(3).map((step) => step.call_id)).toEqual(normalized);
		expect((await capture(input)).input).toEqual(body.input);
	});

	it.each(["gemini-2.5-flash", "gemini-3-pro", "gemma-4-31b-it", "custom-model"])(
		"routes sibling tool result images on %s",
		async (id) => {
			const image = { type: "image", mimeType: "image/png", data: "aQ==" } as const;
			const wire = { type: "image", mime_type: "image/png", data: "aQ==" };
			const caption = { type: "text", text: "caption" } as const;
			const body = await capture(
				{
					messages: [
						user([image]),
						{ ...toolResult("a", [image]), isError: true },
						toolResult("b", [caption, image]),
						user("next"),
					],
				},
				{ ...model, id },
			);
			expect(body.input[0]).toEqual({ type: "user_input", content: [wire] });
			const first = { type: "function_result", name: "lookup", call_id: "a", is_error: true };
			const second = { type: "function_result", name: "lookup", call_id: "b" };
			if (id === "gemini-2.5-flash") {
				expect(body.input.slice(1, -1)).toEqual([
					{ ...first, result: "(see attached image)" },
					{ ...second, result: "caption" },
					{ type: "user_input", content: [{ type: "text", text: "Tool result image:" }, wire, wire] },
				]);
			} else {
				expect(body.input.slice(1, -1)).toEqual([
					{ ...first, result: [wire] },
					{ ...second, result: [caption, wire] },
				]);
			}
		},
	);
});

describe("Interactions event stream", () => {
	it("streams initial content and deltas, then hydrates final signatures and arguments exactly once", async () => {
		const frame = (event_type: string, fields: object) => ({ event_type, ...fields });
		const finalCall = { type: "function_call", id: "tool", name: "lookup", arguments: { city: "Paris" } };
		const frames = [
			frame("interaction.created", { interaction: { id: "id", status: "in_progress" } }),
			frame("step.start", {
				index: 0,
				step: { type: "thought", signature: "YQ==", summary: [{ type: "text", text: "Look" }] },
			}),
			frame("step.delta", { index: 0, delta: { type: "thought_summary", content: { type: "text", text: " up" } } }),
			frame("step.delta", { index: 0, delta: { type: "thought_signature", signature: "YmJi" } }),
			frame("step.stop", { index: 0 }),
			frame("step.start", { index: 1, step: textStep("Calling") }),
			frame("step.delta", { index: 1, delta: { type: "text", text: " now" } }),
			frame("step.stop", { index: 1 }),
			frame("step.start", { index: 2, step: { ...finalCall, arguments: {} } }),
			frame("step.delta", { index: 2, delta: { type: "arguments_delta", arguments: '{"city":"Pa' } }),
			frame("step.stop", { index: 2 }),
			frame("interaction.status_update", { interaction_id: "id", status: "requires_action" }),
			frame("interaction.completed", {
				interaction: {
					id: "id",
					status: "requires_action",
					steps: [{ type: "thought", signature: "-_8=" }, textStep("Calling now"), finalCall],
					usage: {
						total_input_tokens: 20,
						total_cached_tokens: 6,
						total_output_tokens: 8,
						total_thought_tokens: 3,
						total_tokens: 36,
					},
				},
			}),
		];
		const observed: unknown[] = [];
		const resultStream = stream(model, context, {
			apiKey: "test",
			fetch: async () => sse(...frames),
			onProviderStreamEvent: (event) => {
				observed.push(event);
			},
		});
		const types: string[] = [];
		for await (const event of resultStream) {
			types.push(event.type);
			if (event.type === "toolcall_end") expect(event.toolCall.arguments).toEqual({ city: "Paris" });
		}
		const result = await resultStream.result();
		expect(types).toEqual([
			"start",
			"thinking_start",
			"thinking_delta",
			"thinking_delta",
			"thinking_end",
			"text_start",
			"text_delta",
			"text_delta",
			"text_end",
			"toolcall_start",
			"toolcall_delta",
			"toolcall_delta",
			"toolcall_end",
			"done",
		]);
		expect(observed).toEqual(frames);
		expect(result).toMatchObject({
			responseId: "id",
			rawStopReason: "requires_action",
			stopReason: "toolUse",
			content: [
				{ type: "thinking", thinking: "Look up", thinkingSignature: "-_8=" },
				{ type: "text", text: "Calling now" },
				{ type: "toolCall", id: "tool", name: "lookup", arguments: { city: "Paris" } },
			],
			usage: { input: 14, cacheRead: 6, output: 11, reasoning: 3, totalTokens: 36 },
		});
		expect(result.usage.cost.total).toBeCloseTo((14 * 2 + 6 + 11 * 4) / 1e6, 10);
	});

	it("materializes a whole response and clamps cached tokens to input", async () => {
		const response = sse({
			event_type: "interaction.completed",
			interaction: {
				status: "completed",
				id: "whole",
				steps: [
					{ type: "thought", summary: [{ type: "text", text: "summary" }], signature: "YQ==" },
					textStep("visible"),
					{ type: "function_call", name: "lookup", id: "t", arguments: { value: 42 } },
				],
				usage: { total_input_tokens: 4, total_cached_tokens: 8, total_output_tokens: 10, total_thought_tokens: 3 },
			},
		});
		const resultStream = stream(model, context, { apiKey: "test", fetch: async () => response });
		const events = await collectEvents(resultStream);
		expect(events.map((event) => event.type)).toEqual([
			"start",
			"thinking_start",
			"thinking_delta",
			"thinking_end",
			"text_start",
			"text_delta",
			"text_end",
			"toolcall_start",
			"toolcall_delta",
			"toolcall_end",
			"done",
		]);
		const result = await resultStream.result();
		expect(result).toMatchObject({
			stopReason: "toolUse",
			content: [
				{ type: "thinking", thinking: "summary", thinkingSignature: "YQ==" },
				{ type: "text", text: "visible" },
				{ type: "toolCall", arguments: { value: 42 } },
			],
			usage: { input: 0, cacheRead: 4, output: 13, reasoning: 3, totalTokens: 17 },
		});
	});

	it("rejects truncated streams and preserves errors before the first public start", async () => {
		const partial = await stream(model, context, {
			apiKey: "test",
			fetch: async () => sse({ event_type: "step.start", index: 0, step: textStep("partial") }),
		}).result();
		expect(partial).toMatchObject({ stopReason: "error", content: [{ type: "text", text: "partial" }] });
		const firstError = await collectEvents(
			stream(model, context, {
				apiKey: "test",
				fetch: async () => sse({ event_type: "error", error: { code: "invalid_request", message: "bad input" } }),
			}),
		);
		expect(firstError).toMatchObject([{ type: "error", error: { errorMessage: "bad input" } }]);
	});

	it("accepts SSE event names and a terminal status followed by [DONE]", async () => {
		const response = new Response(
			[
				'event: step.start\ndata: {"index":0,"step":{"type":"model_output","content":[{"type":"text","text":"done"}]}}',
				'event: interaction.status_update\ndata: {"interaction_id":"status-id","status":"completed"}',
				"data: [DONE]",
			].join("\n\n"),
		);
		const result = await stream(model, context, { apiKey: "test", fetch: async () => response }).result();
		expect(result).toMatchObject({
			stopReason: "stop",
			responseId: "status-id",
			content: [{ type: "text", text: "done" }],
		});
	});
});

describe("Interactions HTTP transport", () => {
	it("reports every response and observes successful headers before reading the body", async () => {
		const responses: ProviderResponse[] = [];
		const body = new ReadableStream<Uint8Array>(
			{
				pull(controller) {
					expect(responses.map((response) => response.status)).toEqual([400, 200]);
					controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(completed())}\n\n`));
					controller.close();
				},
			},
			{ highWaterMark: 0 },
		);
		const mock = endpoint(
			new Response("try again", { status: 400, headers: { "x-should-retry": "true", "retry-after-ms": "0" } }),
			new Response(body, { headers: { "x-request-id": "second" } }),
		);
		const result = await stream(model, context, {
			apiKey: "test",
			fetch: mock.fetch,
			maxRetries: 1,
			onResponse: (response) => {
				responses.push(response);
			},
		}).result();
		expect(result.stopReason, result.errorMessage).toBe("stop");
		expect(responses[0].headers["retry-after-ms"]).toBe("0");
		expect(responses[1].headers["x-request-id"]).toBe("second");
	});

	it("honors retry suppression and delay caps, and truncates non-JSON error pages", async () => {
		const mock = endpoint(new Response("x".repeat(5100), { status: 503, headers: { "x-should-retry": "false" } }));
		const result = await stream(model, context, { apiKey: "test", fetch: mock.fetch, maxRetries: 2 }).result();
		expect(result.errorMessage).toBe(`${"x".repeat(4000)}... [truncated 1100 chars]`);
		expect(mock.requests).toHaveLength(1);

		const limited = endpoint(new Response("busy", { status: 429, headers: { "retry-after": "9" } }));
		const capped = await stream(model, context, {
			apiKey: "test",
			fetch: limited.fetch,
			maxRetries: 1,
			maxRetryDelayMs: 1000,
		}).result();
		expect(capped.errorMessage).toContain("Server requested 9s retry delay");
		expect(limited.requests).toHaveLength(1);
	});

	it("times out only while waiting for headers", async () => {
		vi.useFakeTimers();
		const waiting = stream(model, context, {
			apiKey: "test",
			timeoutMs: 50,
			fetch: (_url, init) =>
				new Promise((_resolve, reject) => {
					init?.signal?.addEventListener("abort", () => reject(init.signal?.reason), { once: true });
				}),
		});
		await vi.advanceTimersByTimeAsync(50);
		expect(await waiting.result()).toMatchObject({
			stopReason: "error",
			errorMessage: "Google Interactions response headers timed out after 50ms",
		});

		const fetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(sse(completed()));
		const long = await stream(model, context, {
			apiKey: "test",
			timeoutMs: 50,
			fetch,
			onResponse: async () => {
				await vi.advanceTimersByTimeAsync(200);
			},
		}).result();
		expect(long.stopReason, long.errorMessage).toBe("stop");
		expect(fetch.mock.calls[0][1]?.signal?.aborted).toBe(false);
	});

	it("keeps caller cancellation attached while waiting for the next SSE frame", async () => {
		const readerStarted = Promise.withResolvers<void>();
		const cancel = vi.fn();
		const controller = new AbortController();
		let transportSignal: AbortSignal | null | undefined;
		const response = new Response(
			new ReadableStream({ pull: () => readerStarted.resolve(), cancel }, { highWaterMark: 0 }),
		);
		const pending = stream(model, context, {
			apiKey: "test",
			signal: controller.signal,
			timeoutMs: 1000,
			fetch: async (_url, init) => {
				transportSignal = init?.signal;
				return response;
			},
		});
		await readerStarted.promise;
		controller.abort();
		expect((await pending.result()).stopReason).toBe("aborted");
		expect(transportSignal?.aborted).toBe(true);
		expect(cancel).toHaveBeenCalledOnce();
	});
});

describe("Google interaction continuation", () => {
	it("sends just the new result and replays fresh instructions, tools and generation settings", async () => {
		const call = { type: "function_call", id: "t", name: "lookup", arguments: { action: "get" } };
		const chat = conversation(
			sse(completed("first", [{ type: "thought", signature: "YQ==" }, call], "requires_action")),
			sse(completed("second")),
		);
		chat.messages.unshift({ role: "system", content: "Initial", toolsAdded: [lookup], timestamp: 0 });
		const first = await chat.send({ temperature: 0.5 }).result();
		chat.messages.push(
			first,
			{ role: "system", content: "Update", toolsAdded: [{ ...lookup, name: "read" }], timestamp: 1 },
			toolResult("t", [{ type: "text", text: "found" }]),
		);
		expect((await chat.send({ temperature: 0 }).result()).stopReason).toBe("stop");
		expect(chat.requests[0].store).toBe(true);
		expect(chat.requests[1]).toMatchObject({
			previous_interaction_id: "first",
			store: true,
			system_instruction: "Initial\n\nUpdate",
			tools: [{ name: "lookup" }, { name: "read" }],
			generation_config: { temperature: 0 },
		});
		expect(chat.requests[1].input).toEqual([
			{ type: "function_result", call_id: "t", name: "lookup", result: "found" },
		]);
	});

	it.each([
		{ store: false },
		{ disableContinuation: true },
		{ cacheRetention: "none" },
		{ sessionId: undefined },
	] satisfies GoogleInteractionsOptions[])(
		"leaves the active continuation alone for a stateless request %o",
		async (options) => {
			const chat = conversation(sse(completed("active")), sse(completed("stateless")), sse(completed("next")));
			chat.messages.push(await chat.send().result(), user("two"));
			await chat.send(options).result();
			await chat.send().result();
			expect(chat.requests[1].store).toBe(false);
			expect(chat.requests[1].input).toHaveLength(3);
			expect(chat.requests[1].previous_interaction_id).toBeUndefined();
			expect(chat.requests[2].previous_interaction_id).toBe("active");
		},
	);

	it("claims the previous reply before awaiting hooks and keeps the newer concurrent turn", async () => {
		const chat = conversation(
			sse(completed("original")),
			sse(completed("newer")),
			sse(completed("older")),
			sse(completed("last")),
		);
		chat.messages.push(await chat.send().result(), user("two"));
		const release = Promise.withResolvers<void>();
		const older = chat.send({ onPayload: () => release.promise });
		const newer = await chat.send().result();
		release.resolve();
		await older.result();
		chat.messages.push(newer, user("three"));
		await chat.send().result();
		expect(chat.requests.map((body) => body.previous_interaction_id)).toEqual([
			undefined,
			undefined,
			"original",
			"newer",
		]);
	});

	it.each(["history", "endpoint", "model", "provider", "cleanup"])(
		"starts over after a change to %s",
		async (change) => {
			const chat = conversation(sse(completed("first")), sse(completed("next")));
			chat.messages.push(await chat.send().result(), user("two"));
			const target = { ...model };
			if (change === "history") chat.messages[0] = user("edited");
			if (change === "endpoint") target.baseUrl += "/other";
			if (change === "model") target.id += "-other";
			if (change === "provider") target.provider = "other";
			if (change === "cleanup") cleanupSessionResources("session");
			await chat.send({}, target).result();
			expect(chat.requests[1].previous_interaction_id).toBeUndefined();
			expect(chat.requests[1].input).toHaveLength(3);
		},
	);

	it("recovers from Google's missing-entity 404 with pristine full history and reruns the payload hook", async () => {
		const missing = Response.json(
			{ error: { code: "not_found", message: "Requested entity was not found." } },
			{ status: 404 },
		);
		const chat = conversation(sse(completed("old")), missing, sse(completed("fresh")), sse(completed("last")));
		chat.messages.push(await chat.send().result(), user("two"));
		const seen: number[] = [];
		const result = await chat
			.send({
				onPayload: (raw) => {
					const payload = raw as CapturedRequest;
					seen.push(payload.input.length);
					if (payload.previous_interaction_id)
						payload.input[0].content = [{ type: "text", text: "changed by hook" }];
				},
			})
			.result();
		expect(seen).toEqual([1, 3]);
		expect(chat.requests[2].input[2]).toEqual({ type: "user_input", content: [{ type: "text", text: "two" }] });
		expect(chat.requests[2]).toMatchObject({ store: true });
		expect(chat.requests[2].previous_interaction_id).toBeUndefined();
		expect(result).toMatchObject({
			stopReason: "stop",
			responseId: "fresh",
			diagnostics: [{ type: "google_interaction_fallback" }],
		});
		chat.messages.push(result, user("three"));
		await chat.send().result();
		expect(chat.requests[3].previous_interaction_id).toBe("fresh");
	});

	it.each(["previous_interaction_id", "store"])(
		"disables continuation for the session after an unknown %s field",
		async (field) => {
			const rejected = sse(
				{
					event_type: "interaction.created",
					interaction: { id: "rejected", usage: { total_input_tokens: 99, total_thought_tokens: 8 } },
				},
				{ event_type: "error", error: { code: "invalid_argument", message: `Unknown field "${field}".` } },
			);
			const chat = conversation(sse(completed("old")), rejected, sse(completed("fallback")), sse(completed("next")));
			chat.messages.push(await chat.send().result(), user("two"));
			const followup = chat.send();
			const events = await collectEvents(followup);
			expect(events.map((event) => event.type)).toEqual(["start", "text_start", "text_delta", "text_end", "done"]);
			const result = await followup.result();
			expect(result).toMatchObject({ responseId: "fallback", usage: { input: 0, output: 0, totalTokens: 0 } });
			chat.messages.push(result, user("three"));
			await chat.send().result();
			expect(chat.requests.map((body) => body.store)).toEqual([true, true, false, false]);
			expect(chat.requests.map((body) => body.previous_interaction_id)).toEqual([
				undefined,
				"old",
				undefined,
				undefined,
			]);
		},
	);

	it("recovers from a continuation-specific SSE error before start", async () => {
		const rejected = sse({
			event_type: "error",
			error: { code: "interaction_expired", message: "Start a new turn." },
		});
		const chat = conversation(sse(completed("old")), rejected, sse(completed("fresh")));
		chat.messages.push(await chat.send().result(), user("two"));
		const followup = chat.send();
		const events = await collectEvents(followup);
		expect(events.map((event) => event.type)).toEqual(["start", "text_start", "text_delta", "text_end", "done"]);
		expect(await followup.result()).toMatchObject({
			responseId: "fresh",
			diagnostics: [{ type: "google_interaction_fallback" }],
		});
	});

	it("preserves a streamed authentication error even when it mentions the previous ID", async () => {
		const error = { code: "authentication_error", message: "Invalid credentials for previous_interaction_id." };
		const chat = conversation(sse(completed("old")), sse({ event_type: "error", error }));
		chat.messages.push(await chat.send().result(), user("two"));
		const result = await chat.send().result();
		expect(result.errorMessage).toBe(error.message);
		expect(result.diagnostics).toBeUndefined();
		expect(chat.requests).toHaveLength(2);
	});

	it("only attempts one full resend", async () => {
		const reject = () => Response.json({ error: { message: "Invalid previous_interaction_id" } }, { status: 400 });
		const chat = conversation(sse(completed("old")), reject(), reject());
		chat.messages.push(await chat.send().result(), user("two"));
		const result = await chat.send().result();
		expect(result.stopReason).toBe("error");
		expect(result.diagnostics).toHaveLength(1);
		expect(chat.requests).toHaveLength(3);
	});

	it.each([
		[404, "not_found", "Model gemini-missing was not found."],
		[401, "unauthenticated", "Invalid previous_interaction_id"],
		[429, "resource_exhausted", "Too many requests"],
		[
			400,
			"invalid_argument",
			"The input token count (200000) exceeds the maximum allowed for previous_interaction_id.",
		],
		[400, "invalid_argument", "Invalid tools[0].parameters"],
	] as const)("preserves %s %s errors verbatim without resending", async (status, code, message) => {
		const chat = conversation(sse(completed("old")), Response.json({ error: { code, message } }, { status }));
		chat.messages.push(await chat.send().result(), user("two"));
		const result = await chat.send().result();
		expect(result).toMatchObject({ stopReason: "error", errorMessage: message });
		expect(result.diagnostics).toBeUndefined();
		expect(isContextOverflow(result)).toBe(message.startsWith("The input token count"));
		expect(chat.requests).toHaveLength(2);
	});

	it("keeps partial output and never retries a continuation after content", async () => {
		const chat = conversation(
			sse(completed("old")),
			sse(
				{ event_type: "step.start", index: 0, step: textStep("partial") },
				{ event_type: "error", error: { code: "invalid_argument", message: "Expired previous_interaction_id" } },
			),
		);
		chat.messages.push(await chat.send().result(), user("two"));
		const result = await chat.send().result();
		expect(result).toMatchObject({ stopReason: "error", content: [{ type: "text", text: "partial" }] });
		expect(result.diagnostics).toBeUndefined();
		expect(chat.requests).toHaveLength(2);
	});

	it("does not record a limited turn or one without a response ID", async () => {
		const chat = conversation(
			sse(completed("limited", [textStep("partial")], "incomplete")),
			sse({ event_type: "interaction.completed", interaction: { status: "completed", steps: [textStep("No ID")] } }),
			sse(completed()),
		);
		const limited = await chat.send().result();
		expect(limited.stopReason).toBe("length");
		chat.messages.push(limited, user("two"));
		chat.messages.push(await chat.send().result(), user("three"));
		await chat.send().result();
		expect(chat.requests.map((body) => body.previous_interaction_id)).toEqual([undefined, undefined, undefined]);
	});
});
