// Translate Google's indexed SSE steps into pi content blocks and stream events.
import { calculateCost } from "../models.ts";
import type {
	AssistantMessage,
	JsonObject,
	Model,
	StreamOptions,
	TextContent,
	ThinkingContent,
	ToolCall,
} from "../types.ts";
import type { AssistantMessageEventStream } from "../utils/event-stream.ts";
import { type ServerSentEvent, SseDecoder } from "../utils/sse.ts";
import { ToolCallArgumentsStream } from "../utils/streaming-json.ts";

type ContentPart = { type: "text"; text: string } | { type: "image" | "audio" | "video" | "document" };
type OutputStep =
	| { type: "model_output"; content?: ContentPart[]; error?: unknown }
	| { type: "thought"; summary?: ContentPart[]; signature?: string }
	| { type: "function_call"; id: string; name: string; arguments?: JsonObject | string };

type StepDelta =
	| { type: "text"; text: string }
	| { type: "thought_summary"; content?: ContentPart }
	| { type: "thought_signature"; signature?: string }
	| { type: "arguments_delta"; arguments?: string };

interface InteractionUsage {
	total_input_tokens?: number;
	total_cached_tokens?: number;
	total_output_tokens?: number;
	total_thought_tokens?: number;
	total_tokens?: number;
}

interface Interaction {
	id?: string;
	status?: string;
	steps?: OutputStep[];
	usage?: InteractionUsage;
	errors?: unknown[];
}

type InteractionEvent =
	| { event_type: "interaction.created" | "interaction.completed"; interaction: Interaction }
	| { event_type: "interaction.status_update"; interaction_id: string; status: string; usage?: InteractionUsage }
	| { event_type: "step.start"; index: number; step: OutputStep }
	| { event_type: "step.delta"; index: number; delta: StepDelta }
	| { event_type: "step.stop"; index: number; usage?: InteractionUsage }
	| { event_type: "error"; error?: unknown };

/** HTTP and streamed rejections use the same Google error envelope. */
export class GoogleInteractionError extends Error {
	readonly code?: string;
	readonly status?: number;
	readonly headers?: Headers;

	constructor(details: unknown, response?: Response, fallback?: string) {
		const error = details as { code?: unknown; status?: unknown; message?: unknown } | null;
		const message = typeof details === "string" ? details : error?.message;
		super(typeof message === "string" ? message : (fallback ?? "Google Interactions request failed"));
		this.code = typeof error?.code === "string" ? error.code : undefined;
		if (typeof error?.status === "string") this.code ??= error.status;
		this.status = response?.status ?? (typeof error?.code === "number" ? error.code : undefined);
		this.headers = response?.headers;
	}
}

export async function consumeInteractionStream(
	body: ReadableStream<Uint8Array>,
	model: Model<"google-interactions">,
	output: AssistantMessage,
	events: AssistantMessageEventStream,
	start: { started: boolean },
	options: StreamOptions,
): Promise<"stop" | "toolUse" | "length"> {
	const steps = new StreamedSteps(output, events);
	for await (const frame of readFrames(body, options.signal)) {
		if (frame.data.trim() === "[DONE]") {
			if (output.rawStopReason) {
				steps.finish();
				return stopReason(output.rawStopReason, output);
			}
			break;
		}
		if (!frame.data) continue;
		const event = parseEvent(frame);
		await options.onProviderStreamEvent?.(event, model);
		options.signal?.throwIfAborted();
		if (event.event_type === "error") throw new GoogleInteractionError(event.error);
		if (!start.started) {
			events.push({ type: "start", partial: output });
			start.started = true;
		}

		switch (event.event_type) {
			case "interaction.created":
				output.responseId = event.interaction.id;
				updateUsage(model, output, event.interaction.usage);
				break;
			case "step.start":
				steps.snapshot(event.index, event.step, "start");
				break;
			case "step.delta":
				steps.delta(event.index, event.delta);
				break;
			case "step.stop":
				steps.stop(event.index);
				updateUsage(model, output, event.usage);
				break;
			case "interaction.status_update":
				output.responseId ||= event.interaction_id;
				output.rawStopReason = event.status;
				updateUsage(model, output, event.usage);
				break;
			case "interaction.completed": {
				const interaction = event.interaction;
				output.responseId = interaction.id ?? output.responseId;
				output.rawStopReason = interaction.status ?? output.rawStopReason ?? "completed";
				updateUsage(model, output, interaction.usage);
				if (interaction.errors?.length && output.rawStopReason === "failed") {
					throw new GoogleInteractionError(interaction.errors[0]);
				}
				steps.finish(interaction.steps);
				return stopReason(output.rawStopReason, output);
			}
		}
	}
	throw new Error("Google Interactions stream ended before interaction.completed");
}

function parseEvent(frame: ServerSentEvent): InteractionEvent {
	const data = JSON.parse(frame.data) as { event_type?: string } | null;
	if (data?.event_type) return data as InteractionEvent;
	// Some relays send the discriminator only in the SSE event field.
	if (data && frame.event) return { ...data, event_type: frame.event } as InteractionEvent;
	throw new Error("Google Interactions SSE event has no event type");
}

async function* readFrames(body: ReadableStream<Uint8Array>, signal?: AbortSignal): AsyncGenerator<ServerSentEvent> {
	const reader = body.getReader();
	const decoder = new SseDecoder();
	const cancel = () => reader.cancel().catch(() => {});
	signal?.addEventListener("abort", cancel, { once: true });
	try {
		for (;;) {
			signal?.throwIfAborted();
			const { done, value } = await reader.read();
			signal?.throwIfAborted();
			if (done) {
				yield* decoder.end();
				return;
			}
			yield* decoder.push(value);
		}
	} finally {
		signal?.removeEventListener("abort", cancel);
		await cancel();
		reader.releaseLock();
	}
}

function updateUsage(model: Model<"google-interactions">, output: AssistantMessage, tokens?: InteractionUsage): void {
	if (!tokens) return;
	const usage = output.usage;
	const totalInput = tokens.total_input_tokens ?? usage.input + usage.cacheRead;
	usage.cacheRead = Math.max(0, Math.min(tokens.total_cached_tokens ?? usage.cacheRead, totalInput));
	usage.input = Math.max(0, totalInput - usage.cacheRead);
	const previousOutput = usage.output - (usage.reasoning ?? 0);
	usage.reasoning = tokens.total_thought_tokens ?? usage.reasoning ?? 0;
	usage.output = (tokens.total_output_tokens ?? previousOutput) + usage.reasoning;
	usage.totalTokens = tokens.total_tokens ?? totalInput + usage.output;
	calculateCost(model, usage);
}

function stopReason(status: string, output: AssistantMessage): "stop" | "toolUse" | "length" {
	switch (status) {
		case "requires_action":
			return "toolUse";
		case "completed":
			return output.content.some((block) => block.type === "toolCall") ? "toolUse" : "stop";
		case "incomplete":
		case "requires_continuation":
		case "budget_exceeded":
			return "length";
		default:
			throw new Error(`Google Interactions stopped with status: ${status}`);
	}
}

type StreamedStep = { contentIndex: number; closed: boolean } & (
	| { kind: "text"; block: TextContent }
	| { kind: "thinking"; block: ThinkingContent }
	| { kind: "toolCall"; block: ToolCall; arguments: ToolCallArgumentsStream }
);

class StreamedSteps {
	private readonly output: AssistantMessage;
	private readonly events: AssistantMessageEventStream;
	private readonly byIndex = new Map<number, StreamedStep>();

	constructor(output: AssistantMessage, events: AssistantMessageEventStream) {
		this.output = output;
		this.events = events;
	}

	/** Both step.start and interaction.completed can carry materialized content. */
	snapshot(index: number, step: OutputStep, phase: "start" | "completed"): void {
		if (step.type === "model_output" && step.error) throw new GoogleInteractionError(step.error);
		const current = this.byIndex.get(index) ?? this.open(index, step);
		if (!current) return;
		if (step.type === "model_output" && current.kind === "text") {
			this.completeText(current, step.content);
		} else if (step.type === "thought" && current.kind === "thinking") {
			if (step.signature) current.block.thinkingSignature = step.signature;
			this.completeText(current, step.summary);
		} else if (step.type === "function_call" && current.kind === "toolCall") {
			current.block.id = step.id || current.block.id;
			current.block.name = step.name || current.block.name;
			const args = step.arguments;
			// The usual start carries {} before the real argument deltas.
			if (args === undefined || (phase === "start" && typeof args !== "string" && Object.keys(args).length === 0)) {
				return;
			}
			const text = typeof args === "string" ? args : JSON.stringify(args);
			const result = current.arguments.replace(text);
			current.block.arguments = result.arguments;
			if (result.delta) {
				this.events.push({
					type: "toolcall_delta",
					contentIndex: current.contentIndex,
					delta: result.delta,
					partial: this.output,
				});
			}
		}
	}

	delta(index: number, delta: StepDelta): void {
		const current = this.byIndex.get(index);
		if (!current || current.closed) return;
		switch (delta.type) {
			case "text":
				if (current.kind === "text") this.appendText(current, delta.text);
				break;
			case "thought_summary":
				if (current.kind === "thinking" && delta.content?.type === "text") {
					this.appendText(current, delta.content.text);
				}
				break;
			case "thought_signature":
				if (current.kind === "thinking" && delta.signature) current.block.thinkingSignature = delta.signature;
				break;
			case "arguments_delta":
				if (current.kind === "toolCall" && delta.arguments) {
					current.block.arguments = current.arguments.append(delta.arguments);
					this.events.push({
						type: "toolcall_delta",
						contentIndex: current.contentIndex,
						delta: delta.arguments,
						partial: this.output,
					});
				}
				break;
		}
	}

	stop(index: number): void {
		const current = this.byIndex.get(index);
		// A completed snapshot can supply the arguments even after step.stop. Tool execution starts at toolcall_end.
		if (current?.kind === "text" && current.block.text) this.close(current);
		if (current?.kind === "thinking" && (current.block.thinking || current.block.thinkingSignature)) {
			this.close(current);
		}
	}

	finish(snapshots: OutputStep[] = []): void {
		for (const [index, step] of snapshots.entries()) {
			this.snapshot(index, step, "completed");
			const current = this.byIndex.get(index);
			if (current) this.close(current);
		}
		for (const current of this.byIndex.values()) this.close(current);
	}

	private open(index: number, step: OutputStep): StreamedStep | undefined {
		const contentIndex = this.output.content.length;
		let current: StreamedStep;
		let eventType: "text_start" | "thinking_start" | "toolcall_start";
		switch (step.type) {
			case "model_output":
				eventType = "text_start";
				current = { kind: "text", block: { type: "text", text: "" }, contentIndex, closed: false };
				break;
			case "thought":
				eventType = "thinking_start";
				current = { kind: "thinking", block: { type: "thinking", thinking: "" }, contentIndex, closed: false };
				break;
			case "function_call":
				eventType = "toolcall_start";
				current = {
					kind: "toolCall",
					block: { type: "toolCall", id: step.id, name: step.name, arguments: {} },
					contentIndex,
					closed: false,
					arguments: new ToolCallArgumentsStream(),
				};
				break;
			default:
				// Input steps and server-side tool steps do not produce assistant blocks.
				return undefined;
		}
		this.byIndex.set(index, current);
		this.output.content.push(current.block);
		this.events.push({ type: eventType, contentIndex, partial: this.output });
		return current;
	}

	private completeText(current: Extract<StreamedStep, { kind: "text" | "thinking" }>, parts?: ContentPart[]): void {
		if (current.closed || !parts?.length) return;
		const text = parts
			.filter((part) => part.type === "text")
			.map((part) => part.text)
			.join("");
		const received = current.kind === "text" ? current.block.text : current.block.thinking;
		if (text.startsWith(received)) this.appendText(current, text.slice(received.length));
	}

	private appendText(current: Extract<StreamedStep, { kind: "text" | "thinking" }>, delta: string): void {
		if (!delta) return;
		const { contentIndex } = current;
		if (current.kind === "text") {
			current.block.text += delta;
			this.events.push({ type: "text_delta", contentIndex, delta, partial: this.output });
		} else {
			current.block.thinking += delta;
			this.events.push({ type: "thinking_delta", contentIndex, delta, partial: this.output });
		}
	}

	private close(current: StreamedStep): void {
		if (current.closed) return;
		current.closed = true;
		const { contentIndex } = current;
		switch (current.kind) {
			case "text":
				this.events.push({ type: "text_end", contentIndex, content: current.block.text, partial: this.output });
				break;
			case "thinking":
				this.events.push({
					type: "thinking_end",
					contentIndex,
					content: current.block.thinking,
					partial: this.output,
				});
				break;
			case "toolCall":
				if (current.arguments.text) Object.assign(current.block, current.arguments.finish());
				this.events.push({ type: "toolcall_end", contentIndex, toolCall: current.block, partial: this.output });
				break;
		}
	}
}
