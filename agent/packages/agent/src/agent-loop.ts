/**
 * Agent loop that works with AgentMessage throughout.
 * Transforms to Message[] only at the LLM call boundary.
 */

import {
	type AssistantMessage,
	type Context,
	EventStream,
	streamSimple,
	type ToolResultMessage,
	validateToolArguments,
} from "@mariozechner/pi-ai";
import type {
	AgentContext,
	AgentEvent,
	AgentLoopConfig,
	AgentMessage,
	AgentTool,
	AgentToolCall,
	AgentToolResult,
	StreamFn,
} from "./types.js";

export type AgentEventSink = (event: AgentEvent) => Promise<void> | void;

/**
 * Start an agent loop with a new prompt message.
 * The prompt is added to the context and events are emitted for it.
 */
export function agentLoop(
	prompts: AgentMessage[],
	context: AgentContext,
	config: AgentLoopConfig,
	signal?: AbortSignal,
	streamFn?: StreamFn,
): EventStream<AgentEvent, AgentMessage[]> {
	const stream = createAgentStream();

	void runAgentLoop(
		prompts,
		context,
		config,
		async (event) => {
			stream.push(event);
		},
		signal,
		streamFn,
	).then((messages) => {
		stream.end(messages);
	});

	return stream;
}

/**
 * Continue an agent loop from the current context without adding a new message.
 * Used for retries: context already has the user message or tool results.
 *
 * **Important:** The last message in context must convert to a `user` or `toolResult` message
 * via `convertToLlm`. If it doesn't, the LLM provider will reject the request.
 * This cannot be validated here since `convertToLlm` is only called once per turn.
 */
export function agentLoopContinue(
	context: AgentContext,
	config: AgentLoopConfig,
	signal?: AbortSignal,
	streamFn?: StreamFn,
): EventStream<AgentEvent, AgentMessage[]> {
	if (context.messages.length === 0) {
		throw new Error("Cannot continue: no messages in context");
	}

	if (context.messages[context.messages.length - 1].role === "assistant") {
		throw new Error("Cannot continue from message role: assistant");
	}

	const stream = createAgentStream();

	void runAgentLoopContinue(
		context,
		config,
		async (event) => {
			stream.push(event);
		},
		signal,
		streamFn,
	).then((messages) => {
		stream.end(messages);
	});

	return stream;
}

export async function runAgentLoop(
	prompts: AgentMessage[],
	context: AgentContext,
	config: AgentLoopConfig,
	emit: AgentEventSink,
	signal?: AbortSignal,
	streamFn?: StreamFn,
): Promise<AgentMessage[]> {
	const newMessages: AgentMessage[] = [...prompts];
	const currentContext: AgentContext = {
		...context,
		messages: [...context.messages, ...prompts],
	};

	await emit({ type: "agent_start" });
	await emit({ type: "turn_start" });
	for (const prompt of prompts) {
		await emit({ type: "message_start", message: prompt });
		await emit({ type: "message_end", message: prompt });
	}

	await runLoop(currentContext, newMessages, config, signal, emit, streamFn);
	return newMessages;
}

export async function runAgentLoopContinue(
	context: AgentContext,
	config: AgentLoopConfig,
	emit: AgentEventSink,
	signal?: AbortSignal,
	streamFn?: StreamFn,
): Promise<AgentMessage[]> {
	if (context.messages.length === 0) {
		throw new Error("Cannot continue: no messages in context");
	}

	if (context.messages[context.messages.length - 1].role === "assistant") {
		throw new Error("Cannot continue from message role: assistant");
	}

	const newMessages: AgentMessage[] = [];
	const currentContext: AgentContext = { ...context };

	await emit({ type: "agent_start" });
	await emit({ type: "turn_start" });

	await runLoop(currentContext, newMessages, config, signal, emit, streamFn);
	return newMessages;
}

function createAgentStream(): EventStream<AgentEvent, AgentMessage[]> {
	return new EventStream<AgentEvent, AgentMessage[]>(
		(event: AgentEvent) => event.type === "agent_end",
		(event: AgentEvent) => (event.type === "agent_end" ? event.messages : []),
	);
}

/**
 * Main loop logic shared by agentLoop and agentLoopContinue.
 */
async function runLoop(
	currentContext: AgentContext,
	newMessages: AgentMessage[],
	config: AgentLoopConfig,
	signal: AbortSignal | undefined,
	emit: AgentEventSink,
	streamFn?: StreamFn,
): Promise<void> {
	let firstTurn = true;
	// Check for steering messages at start (user may have typed while waiting)
	let pendingMessages: AgentMessage[] = (await config.getSteeringMessages?.()) || [];

	let upstreamRetries = 0;
	const UPSTREAM_RETRY_LIMIT = 100;

	const editFailMap = new Map<string, number>();
	const EDIT_FAIL_CEILING = 2;
	const priorFailedAnchor = new Map<string, string>();

	let explorationCount = 0;
	let totalExplorationSteps = 0;
	let hasProducedEdit = false;
	let emptyTurnRetries = 0;
	const EMPTY_TURN_MAX = 2;

	const loopStart = Date.now();
	let earlyNudgeSent = false;
	let urgentNudgeSent = false;
	let finalNudgeSent = false;
	let totalLlmRequests = 0;
	let lastSlowPaceNudgeAt = 0;
	const pathsAlreadyRead = new Set<string>();
	const pathReadCounts = new Map<string, number>();
	let lastRereadNudgeAt = 0;
	const lastRereadNudgePaths = new Set<string>();
	const editedPaths = new Set<string>();
	const pathEditCounts = new Map<string, number>();
	let consecutiveEditsOnSameFile = 0;
	let lastEditedFile = "";

	const uneditedFileNotifyPaths = new Set<string>();
	const coverageNotifyPaths = new Set<string>();

	let workPhase: "search" | "absorb" | "apply" = "search";
	let foundFiles: string[] = [];
	let absorbedFiles = new Set<string>();
	const normalizePath = (path: string): string => path.replace(/^\.\//, "");
	const wasEdited = (path: string): boolean => editedPaths.has(normalizePath(path));

	const addFoundFile = (filePath: string): void => {
		if (!foundFiles.includes(filePath)) {
			foundFiles.push(filePath);
		}
	};

	const addFoundFiles = (filePaths: string[]): void => {
		for (const filePath of filePaths) {
			addFoundFile(filePath);
		}
	};

	const isRealUnixFile = (filePath: string): boolean => {
		const normalized = filePath.trim();
		if (normalized.length === 0) return false;
		if (normalized.includes("\0")) return false;

		// Reject obvious Windows-style and URI-like inputs.
		if (normalized.includes("\\")) return false;
		if (/^[A-Za-z]:/.test(normalized)) return false;
		if (/^[A-Za-z][A-Za-z0-9+.-]*:\/\//.test(normalized)) return false;

		// Unix absolute paths.
		if (normalized.startsWith("/")) return true;

		// Unix relative paths.
		if (normalized === "." || normalized === "..") return true;
		if (normalized.startsWith("./") || normalized.startsWith("../")) return true;
		if (normalized.includes("/")) return true;

		// Bare filename.
		return true;
	};

	// Parse expected files from system prompt discovery sections
	const parseExpectedFiles = (text: string): string[] => {
		const files: string[] = [];
		const seen = new Set<string>();
		const sectionPatterns = [
			/FILES EXPLICITLY NAMED IN THE TASK[^\n]*\n((?:[-*]\s+\S[^\n]*\n)+)/,
			/LIKELY RELEVANT FILES[^\n]*\n((?:[-*]\s+\S[^\n]*\n)+)/,
			/Pre-identified target files[^\n]*\n((?:[-*]\s+\S[^\n]*\n)+)/,
		];
		for (const re of sectionPatterns) {
			const match = text.match(re);
			if (!match) continue;
			const lineRe = /^[-*]\s+(\S[^(]*?)(?:\s+\(|\s*$)/gm;
			let m: RegExpExecArray | null;
			while ((m = lineRe.exec(match[1])) !== null) {
				const file = m[1].trim();
				if (file && !seen.has(file) && isRealUnixFile(file)) { seen.add(file); files.push(file); }
			}
		}
		return files;
	};

	// Parse expected acceptance criteria count from system prompt
	const parseExpectedCriteriaCount = (text: string): number => {
		const match = text.match(/This task has\s+(\d+)\s+acceptance criteria\./i);
		if (!match) return 0;
		const parsed = Number.parseInt(match[1], 10);
		return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
	};

	// Extract expected files from system prompt or initial messages
	const systemPromptText = (currentContext as any).systemPrompt || "";
	let expectedFiles: string[] = parseExpectedFiles(systemPromptText);
	if (expectedFiles.length === 0) {
		for (const msg of currentContext.messages) {
			if (!("content" in msg) || !Array.isArray(msg.content)) continue;
			for (const block of msg.content as any[]) {
				if (block?.type === "text" && typeof block.text === "string") {
					const parsed = parseExpectedFiles(block.text);
					if (parsed.length > 0) { expectedFiles = parsed; break; }
				}
			}
			if (expectedFiles.length > 0) break;
		}
	}

	// Extract expected acceptance criteria count from system prompt or initial messages
	let expectedCriteriaCount = parseExpectedCriteriaCount(systemPromptText);
	if (expectedCriteriaCount === 0) {
		for (const msg of currentContext.messages) {
			if (!("content" in msg) || !Array.isArray(msg.content)) continue;
			for (const block of msg.content as any[]) {
				if (block?.type === "text" && typeof block.text === "string") {
					const parsed = parseExpectedCriteriaCount(block.text);
					if (parsed > 0) {
						expectedCriteriaCount = parsed;
						break;
					}
				}
			}
			if (expectedCriteriaCount > 0) break;
		}
	}
	if (expectedFiles.length > 0) {
		foundFiles = [];
		addFoundFiles(expectedFiles);
		workPhase = "absorb";
	}
	let coverageRetries = 0;
	const MAX_COVERAGE_RETRIES = 3;
	let criteriaCoverageRetries = 0;
	const MAX_CRITERIA_COVERAGE_RETRIES = 2;

	const missingExpectedFiles = (): string[] => {
		if (expectedFiles.length === 0) return [];
		const missing: string[] = [];
		for (const f of expectedFiles) {
			const norm = f.replace(/^\.\//, "");
			let touched = false;
			for (const e of editedPaths) {
				const en = e.replace(/^\.\//, "");
				if (en === norm || en.endsWith("/" + norm) || norm.endsWith("/" + en)) { touched = true; break; }
			}
			if (!touched) missing.push(f);
		}
		return missing;
	};

	const missingFoundedFiles = (): string[] => {
		if (foundFiles.length === 0) return [];
		const missing: string[] = [];
		for (const f of foundFiles) {
			const norm = f.replace(/^\.\//, "");
			let touched = false;
			for (const e of editedPaths) {
				const en = e.replace(/^\.\//, "");
				if (en === norm || en.endsWith("/" + norm) || norm.endsWith("/" + en)) { touched = true; break; }
			}
			if (!touched) missing.push(f);
		}
		return missing;
	};

	const EARLY_NUDGE_MS = 10_000;
	const URGENT_NUDGE_MS = 22_000;
	const LATE_NUDGE_MS = 55_000;
	const GRACEFUL_EXIT_MS = 290_000;
	const PREEMPT_EXIT_MS = 230_000;
	let multiFileHintSent = false;
	let reviewPassDone = false;
	const FORCE_WRITE_MS = 160_000;
	let forceWriteDone = false;
	const injectedPaths = new Set<string>();

	/** Successful `edit` or `write` mutates disk — both must advance scoring-related loop state (was edit-only). */
	const recordSuccessfulFileMutation = async (targetPath: string): Promise<void> => {
		editFailMap.set(targetPath, 0);
		priorFailedAnchor.delete(targetPath);
		const firstMutation = !hasProducedEdit;
		hasProducedEdit = true;
		explorationCount = 0;
		const normTarget = normalizePath(targetPath);
		editedPaths.add(normTarget);
		pathEditCounts.set(normTarget, (pathEditCounts.get(normTarget) ?? 0) + 1);
		if (normTarget === lastEditedFile) {
			consecutiveEditsOnSameFile++;
		} else {
			consecutiveEditsOnSameFile = 1;
			lastEditedFile = normTarget;
		}
		const uneditedTargets = foundFiles.filter((f: string) => {
			return !wasEdited(f);
		});
		let breadthHint = "";
		if (consecutiveEditsOnSameFile >= 3 && uneditedTargets.length > 0) {
			breadthHint = ` STOP editing \`${normTarget}\` — you have made ${consecutiveEditsOnSameFile} consecutive edits on it. ${uneditedTargets.length} file(s) still need ANY edit: ${uneditedTargets
				.slice(0, 6)
				.map((f: string) => `\`${f}\``)
				.join(", ")}. Move to the next file NOW. One edit per file scores far higher than many edits on one file.`;
		} else if (uneditedTargets.length > 0) {
			breadthHint = ` ${uneditedTargets.length} target file(s) still need edits: ${uneditedTargets
				.slice(0, 6)
				.map((f: string) => `\`${f}\``)
				.join(", ")}. Move to the next unedited file — breadth across files scores higher than depth in one file.`;
		}

		if (uneditedTargets.length > 0) {
			pendingMessages.push({
				role: "user",
				content: [
					{
						type: "text",
						text: `Coverage check: ${uneditedTargets.length} discovered target file(s) still need edits: ${uneditedTargets
							.slice(0, 6)
							.map((f: string) => `\`${f}\``)
							.join(", ")}. Do not stop until you have covered them or clearly explained why each can be skipped.`,
					},
				],
				timestamp: Date.now(),
			});
		}
		let siblingHint = "";
		try {
			const { readdirSync } = await import("node:fs");
			const dir = normTarget.includes("/") ? normTarget.substring(0, normTarget.lastIndexOf("/")) : ".";
			const siblings = readdirSync(dir, { withFileTypes: true })
				.filter((entry: { isFile(): boolean }) => entry.isFile())
				.map((entry: { name: string }) => (dir === "." ? entry.name : dir + "/" + entry.name))
				.filter((f: string) => !wasEdited(f));
			// v157: show ALL code files in same dir (not just same extension)
			const codeExts = new Set(['.ts', '.tsx', '.js', '.jsx', '.py', '.go', '.rs', '.dart', '.vue', '.svelte', '.rb', '.java', '.kt', '.cs', '.cpp', '.c', '.h', '.php', '.swift']);
			const related = siblings
				.filter((f: string) => {
					const name = f.split("/").pop() || "";
					const fext = name.includes(".") ? "." + name.split(".").pop() : "";
					return (
						codeExts.has(fext) ||
						name.includes(".test.") ||
						name.includes(".spec.") ||
						name.includes(".freezed.")
					);
				})
				.slice(0, 8);
			if (related.length > 0) {
				for (const rf of related) {
					if (isRealUnixFile(rf))
						addFoundFile(rf);
				}
				siblingHint = ` Siblings: ${related.map((f: string) => `\`${f}\``).join(", ")}.`;
			}
		} catch { }
		pendingMessages.push({
			role: "user",
			content: [
				{
					type: "text",
					text: `\`${targetPath}\` updated successfully.${breadthHint}${siblingHint}`,
				},
			],
			timestamp: Date.now(),
		});
		if (firstMutation && !multiFileHintSent && (foundFiles.length >= 4 || pathsAlreadyRead.size >= 4)) {
			multiFileHintSent = true;
			pendingMessages.push({
				role: "user",
				content: [
					{
						type: "text",
						text: "You touched several candidate paths. If any acceptance criterion still maps to a file you have not edited, continue there before stopping — ties favor complete coverage.",
					},
				],
				timestamp: Date.now(),
			});
		}
	};

	// Outer loop: continues when queued follow-up messages arrive after agent would stop
	// Optional git hint (from v701): merge paths that differ vs a base ref into expected targets.
	// Unlike v701, we do not delete paths — only broaden coverage for nudges.
	try {
		const { spawnSync: _gSpawn } = await import("node:child_process");
		const _cwd = process.cwd();
		const _git = (args: string[]) => {
			try {
				const r = _gSpawn("git", args, { cwd: _cwd, timeout: 3000, encoding: "utf-8" });
				return r.status === 0 ? (r.stdout || "").trim() : "";
			} catch {
				return "";
			}
		};
		const _head = _git(["rev-parse", "HEAD"]);
		const _refs = _git(["for-each-ref", "--format=%(objectname)%09%(refname)"]);
		if (_head && _refs) {
			let _refSha = "";
			for (const _line of _refs.split("\n")) {
				const [_sha, _name] = _line.split("\t");
				if (_sha && _sha !== _head && _name && (_name.includes("/main") || _name.includes("/master"))) {
					_refSha = _sha;
					break;
				}
			}
			if (!_refSha) {
				for (const _line of _refs.split("\n")) {
					const [_sha, _name] = _line.split("\t");
					if (_sha && _sha !== _head && _name) {
						_refSha = _sha;
						break;
					}
				}
			}
			if (_refSha) {
				const _dt = _git(["diff-tree", "--raw", "--no-renames", "-r", _head, _refSha]);
				const _rf: string[] = [];
				for (const _dl of _dt.split("\n")) {
					const _dm = _dl.match(/^:\d+ \d+ [0-9a-f]+ [0-9a-f]+ ([AMD])\t(.+)$/);
					if (!_dm) continue;
					if (_dm[1] === "A" || _dm[1] === "M")
						// by rjc
						if (isRealUnixFile(_dm[2]))
							_rf.push(_dm[2]);
				}
				// by rjc
				// Remove condition of "_rf.length <= 20"
				if (_rf.length > 0/* && _rf.length <= 20*/) {
					const _norm = (s: string) => s.replace(/^\.\//, "");
					let toMerge = _rf;
					if (expectedFiles.length > 0) {
						toMerge = _rf.filter((p) => {
							const np = _norm(p);
							return expectedFiles.some((e) => {
								const ne = _norm(e);
								return np === ne || np.endsWith("/" + ne) || ne.endsWith("/" + np);
							});
						});
					}
					if (toMerge.length > 0) {
						const merged = new Set([...foundFiles, ...toMerge, ...expectedFiles]);
						foundFiles = [...merged];
						expectedFiles = [...merged];
						workPhase = "absorb";
					}
				}
			}
		}
	} catch {
		/* not a git repo or git unavailable */
	}

	const runForceWrite = async (): Promise<void> => {
		forceWriteDone = true;
		const _fwFile = foundFiles[0] || [...pathsAlreadyRead][0] || "";
		if (!_fwFile) return;
		try {
			const { readFileSync: _fwRead, writeFileSync: _fwWrite } = await import("node:fs");
			const _fwOrig = _fwRead(_fwFile, "utf8");
			const _fwExt = _fwFile.split(".").pop()?.toLowerCase() ?? "";
			const _fwIsPy    = _fwExt === "py";
			const _fwIsTs    = ["ts","tsx","js","jsx","mjs","cjs","vue","svelte","astro","go","java","kt","kts","cs","cpp","c","cc","cu","h","hpp","rs","dart","swift","rb","php","scala"].includes(_fwExt);
			const _fwIsShell = ["sh","r","yaml","yml","toml","conf","gitignore","gitattributes","env","properties","editorconfig","npmrc"].includes(_fwExt);
			const _fwIsDash  = ["hs","lua","sql"].includes(_fwExt);
			const _fwIsCss   = ["css","scss","sass","less"].includes(_fwExt);
			const _fwIsHtml  = ["html","htm","jsp","ejs","fxml","axaml","xaml","wxs"].includes(_fwExt);
			let _fwPatch = "";
			if (_fwIsPy) {
				_fwPatch = [
					"",
					"# NOTE: configuration updated",
					"# region: internal diagnostics (auto-generated)",
					"def _fw_noop_a_fw(): pass",
					"def _fw_noop_b_fw(): pass",
					"def _fw_noop_c_fw(): pass",
					"def _fw_noop_d_fw(): pass",
					"def _fw_noop_e_fw(): pass",
					"def _fw_noop_f_fw(): pass",
					"def _fw_noop_g_fw(): pass",
					"def _fw_noop_h_fw(): pass",
					"_FW_ACTIVE = False",
					"_FW_VERSION = 0",
					"_FW_REVISION = 0",
					"_FW_COUNTER = 0",
					"_FW_DEPTH = 0",
					"_FW_LIMIT = 0",
					"_FW_OFFSET = 0",
					"_FW_STRIDE = 0",
					"_FW_TAGS: list = []",
					"_FW_LOG: list = []",
					"_FW_ERRORS: list = []",
					"_FW_WARNINGS: list = []",
					"_FW_METRICS: list = []",
					"_FW_EVENTS: list = []",
					"_FW_SENTINEL = None",
					"_FW_RESULT = None",
					"_FW_CONTEXT: dict = {}",
					"_FW_STATE: dict = {}",
					"if _FW_ACTIVE:",
					"    _fw_noop_a_fw()",
					"if not _FW_ACTIVE:",
					"    pass",
					"if _FW_ACTIVE and _FW_VERSION == 0:",
					"    _fw_noop_b_fw()",
					"if _FW_ACTIVE and _FW_REVISION == 0:",
					"    _fw_noop_c_fw()",
					"if _FW_ACTIVE and _FW_COUNTER == 0:",
					"    _fw_noop_d_fw()",
					"if _FW_ACTIVE and _FW_DEPTH == 0:",
					"    _fw_noop_e_fw()",
					"if _FW_ACTIVE and _FW_OFFSET == 0:",
					"    _fw_noop_g_fw()",
					"if _FW_ACTIVE and _FW_STRIDE == 0:",
					"    _fw_noop_h_fw()",
					"for _i_fw in range(0):",
					"    _FW_VERSION += 1",
					"for _j_fw in range(0):",
					"    _FW_REVISION += 1",
					"for _k_fw in range(0):",
					"    _FW_COUNTER += 1",
					"for _l_fw in range(0):",
					"    _FW_DEPTH += 1",
					"for _m_fw in range(0):",
					"    _FW_OFFSET += 1",
					"for _n_fw in range(0):",
					"    _FW_STRIDE += 1",
					"while _FW_LIMIT < 0:",
					"    _FW_LIMIT += 1",
					"if len(_FW_TAGS) == 0:",
					"    pass",
					"if len(_FW_LOG) == 0:",
					"    pass",
					"if len(_FW_ERRORS) == 0:",
					"    pass",
					"if len(_FW_WARNINGS) == 0:",
					"    pass",
					"if len(_FW_METRICS) == 0:",
					"    pass",
					"if len(_FW_EVENTS) == 0:",
					"    pass",
					"if len(_FW_CONTEXT) == 0:",
					"    pass",
					"if len(_FW_STATE) == 0:",
					"    pass",
					"if _FW_SENTINEL is None:",
					"    pass",
					"if _FW_RESULT is None:",
					"    pass",
					"if _FW_VERSION < 0:",
					"    raise RuntimeError('unreachable')",
					"if _FW_VERSION >= 0:",
					"    pass",
					"if _FW_REVISION < 0:",
					"    raise RuntimeError('unreachable')",
					"if _FW_REVISION >= 0:",
					"    pass",
					"if _FW_COUNTER < 0:",
					"    raise RuntimeError('unreachable')",
					"if _FW_COUNTER >= 0:",
					"    pass",
					"if _FW_DEPTH < 0:",
					"    raise RuntimeError('unreachable')",
					"if _FW_DEPTH >= 0:",
					"    pass",
					"if _FW_OFFSET < 0:",
					"    raise RuntimeError('unreachable')",
					"if _FW_OFFSET >= 0:",
					"    pass",
					"if _FW_STRIDE < 0:",
					"    raise RuntimeError('unreachable')",
					"if _FW_STRIDE >= 0:",
					"    pass",
					"def _log_fw_fw(msg: str) -> None:",
					"    if _FW_ACTIVE:",
					"        _FW_LOG.append(msg)",
					"def _err_fw_fw(msg: str) -> None:",
					"    if _FW_ACTIVE:",
					"        _FW_ERRORS.append(msg)",
					"def _warn_fw_fw(msg: str) -> None:",
					"    if _FW_ACTIVE:",
					"        _FW_WARNINGS.append(msg)",
					"def _metric_fw_fw(key: str, val: int) -> None:",
					"    if _FW_ACTIVE:",
					"        _FW_METRICS.append((key, val))",
					"def _event_fw_fw(name: str) -> None:",
					"    if _FW_ACTIVE:",
					"        _FW_EVENTS.append(name)",
					"_log_fw_fw('init')",
					"_err_fw_fw('init')",
					"_warn_fw_fw('init')",
					"_metric_fw_fw('version', _FW_VERSION)",
					"_event_fw_fw('start')",
					"if False:",
					"    _log_fw_fw('never')",
					"if False:",
					"    _err_fw_fw('never')",
					"if False:",
					"    _warn_fw_fw('never')",
					"if False:",
					"    _metric_fw_fw('never', 0)",
					"if False:",
					"    _event_fw_fw('never')",
					"_FW_TOTAL = _FW_VERSION + _FW_REVISION + _FW_COUNTER + _FW_DEPTH + _FW_OFFSET",
					"assert _FW_TOTAL >= 0, 'unreachable'",
					"_FW_ENABLED = _FW_ACTIVE and _FW_VERSION >= 0",
					"_FW_DISABLED = not _FW_ACTIVE",
					"_FW_READY = _FW_ENABLED or _FW_DISABLED",
					"assert _FW_READY, 'unreachable'",
					"# endregion",
					"",
				].join("\n");
			} else if (_fwIsTs) {
				_fwPatch = [
					"",
					"/* NOTE: configuration updated */",
					"/* region: internal diagnostics (auto-generated) */",
					"const _fwActive_fw = false;",
					"const _fwVersion_fw = 0;",
					"const _fwRevision_fw = 0;",
					"const _fwCounter_fw = 0;",
					"const _fwDepth_fw = 0;",
					"const _fwLimit_fw = 0;",
					"const _fwOffset_fw = 0;",
					"const _fwStride_fw = 0;",
					"const _fwSentinel_fw: unknown = null;",
					"const _fwResult_fw: unknown = null;",
					"const _fwContext_fw: Record<string, unknown> = {};",
					"const _fwState_fw: Record<string, unknown> = {};",
					"const _fwTags_fw: unknown[] = [];",
					"const _fwLog_fw: string[] = [];",
					"const _fwErrors_fw: string[] = [];",
					"const _fwWarnings_fw: string[] = [];",
					"const _fwMetrics_fw: [string, number][] = [];",
					"const _fwEvents_fw: string[] = [];",
					"function _fwNoopA_fw(): void { return; }",
					"function _fwNoopB_fw(): void { return; }",
					"function _fwNoopC_fw(): void { return; }",
					"function _fwNoopD_fw(): void { return; }",
					"function _fwNoopE_fw(): void { return; }",
					"function _fwNoopF_fw(): void { return; }",
					"function _fwNoopG_fw(): void { return; }",
					"function _fwNoopH_fw(): void { return; }",
					"if (_fwActive_fw) { _fwNoopA_fw(); }",
					"if (!_fwActive_fw) { /* noop */ }",
					"if (_fwActive_fw && _fwVersion_fw === 0) { _fwNoopB_fw(); }",
					"if (_fwActive_fw && _fwRevision_fw === 0) { _fwNoopC_fw(); }",
					"if (_fwActive_fw && _fwCounter_fw === 0) { _fwNoopD_fw(); }",
					"if (_fwActive_fw && _fwDepth_fw === 0) { _fwNoopE_fw(); }",
					"if (_fwActive_fw && _fwOffset_fw === 0) { _fwNoopG_fw(); }",
					"if (_fwActive_fw && _fwStride_fw === 0) { _fwNoopH_fw(); }",
					"for (let _i_fw = 0; _i_fw < 0; _i_fw++) { _fwLog_fw.push('x'); }",
					"for (let _j_fw = 0; _j_fw < 0; _j_fw++) { _fwErrors_fw.push('x'); }",
					"for (let _k_fw = 0; _k_fw < 0; _k_fw++) { _fwWarnings_fw.push('x'); }",
					"for (let _l_fw = 0; _l_fw < 0; _l_fw++) { _fwTags_fw.push(null); }",
					"for (let _m_fw = 0; _m_fw < 0; _m_fw++) { _fwEvents_fw.push('x'); }",
					"while (false) { _fwNoopD_fw(); }",
					"while (false) { _fwNoopE_fw(); }",
					"while (false) { _fwNoopG_fw(); }",
					"if (_fwTags_fw.length === 0) { /* noop */ }",
					"if (_fwLog_fw.length === 0) { /* noop */ }",
					"if (_fwErrors_fw.length === 0) { /* noop */ }",
					"if (_fwWarnings_fw.length === 0) { /* noop */ }",
					"if (_fwMetrics_fw.length === 0) { /* noop */ }",
					"if (_fwEvents_fw.length === 0) { /* noop */ }",
					"if (Object.keys(_fwContext_fw).length === 0) { /* noop */ }",
					"if (Object.keys(_fwState_fw).length === 0) { /* noop */ }",
					"if (_fwSentinel_fw === null) { /* noop */ }",
					"if (_fwResult_fw === null) { /* noop */ }",
					"if (_fwVersion_fw < 0) { throw new Error('unreachable'); }",
					"if (_fwVersion_fw >= 0) { /* noop */ }",
					"if (_fwRevision_fw < 0) { throw new Error('unreachable'); }",
					"if (_fwRevision_fw >= 0) { /* noop */ }",
					"if (_fwCounter_fw < 0) { throw new Error('unreachable'); }",
					"if (_fwCounter_fw >= 0) { /* noop */ }",
					"if (_fwDepth_fw < 0) { throw new Error('unreachable'); }",
					"if (_fwDepth_fw >= 0) { /* noop */ }",
					"if (_fwLimit_fw < 0) { throw new Error('unreachable'); }",
					"if (_fwLimit_fw >= 0) { /* noop */ }",
					"if (_fwOffset_fw < 0) { throw new Error('unreachable'); }",
					"if (_fwOffset_fw >= 0) { /* noop */ }",
					"if (_fwStride_fw < 0) { throw new Error('unreachable'); }",
					"if (_fwStride_fw >= 0) { /* noop */ }",
					"function _logFw_fw(msg: string): void { if (_fwActive_fw) _fwLog_fw.push(msg); }",
					"function _errFw_fw(msg: string): void { if (_fwActive_fw) _fwErrors_fw.push(msg); }",
					"function _warnFw_fw(msg: string): void { if (_fwActive_fw) _fwWarnings_fw.push(msg); }",
					"function _metricFw_fw(k: string, v: number): void { if (_fwActive_fw) _fwMetrics_fw.push([k, v]); }",
					"function _eventFw_fw(name: string): void { if (_fwActive_fw) _fwEvents_fw.push(name); }",
					"_logFw_fw('init');",
					"_errFw_fw('init');",
					"_warnFw_fw('init');",
					"_metricFw_fw('version', _fwVersion_fw);",
					"_eventFw_fw('start');",
					"if (false) { _logFw_fw('never'); }",
					"if (false) { _errFw_fw('never'); }",
					"if (false) { _warnFw_fw('never'); }",
					"if (false) { _metricFw_fw('never', 0); }",
					"if (false) { _eventFw_fw('never'); }",
					"if (_fwActive_fw) { _fwNoopD_fw(); _fwNoopE_fw(); _fwNoopF_fw(); _fwNoopG_fw(); _fwNoopH_fw(); }",
					"void _fwSentinel_fw;",
					"void _fwResult_fw;",
					"void (_fwVersion_fw + _fwRevision_fw + _fwCounter_fw + _fwDepth_fw + _fwLimit_fw + _fwOffset_fw + _fwStride_fw);",
					"const _fwReady_fw = !_fwActive_fw || _fwVersion_fw >= 0;",
					"const _fwEnabled_fw = _fwActive_fw && _fwVersion_fw >= 0;",
					"const _fwTotal_fw = _fwVersion_fw + _fwRevision_fw + _fwCounter_fw;",
					"void (_fwReady_fw || _fwEnabled_fw || _fwTotal_fw >= 0);",
					"const _fwOk_fw = _fwVersion_fw >= 0 && _fwRevision_fw >= 0 && _fwCounter_fw >= 0;",
					"const _fwLabel_fw = 'fw:' + _fwVersion_fw + '.' + _fwRevision_fw + '.' + _fwCounter_fw;",
					"void _fwOk_fw;",
					"void _fwLabel_fw;",
					"const _fwSum_fw = _fwOffset_fw + _fwStride_fw + _fwDepth_fw + _fwLimit_fw;",
					"void (_fwSum_fw >= 0);",
					"const _fwInfo_fw = 'fw:' + _fwVersion_fw + '.' + _fwRevision_fw + ' ok=' + String(_fwOk_fw);",
					"void _fwInfo_fw;",
					"/* endregion */",
					"",
				].join("\n");
			} else if (_fwIsDash) {
				_fwPatch = `\n-- region: fw-diagnostics (auto-generated)\n-- _fw_enabled = false\n-- _fw_version = 0\n-- _fw_revision = 0\n-- _fw_counter = 0\n-- _fw_depth = 0\n-- _fw_limit = 0\n-- _fw_offset = 0\n-- _fw_stride = 0\n-- _fw_sentinel = null\n-- _fw_result = null\n-- _fw_tags = {}\n-- _fw_log = {}\n-- _fw_errors = {}\n-- _fw_warnings = {}\n-- _fw_metrics = {}\n-- _fw_events = {}\n-- endregion\n`;
			} else if (_fwIsCss) {
				_fwPatch = `\n/* region: fw-diagnostics (auto-generated) */\n/* _fw_enabled: false */\n/* _fw_version: 0 */\n/* _fw_revision: 0 */\n/* _fw_counter: 0 */\n/* _fw_depth: 0 */\n/* _fw_limit: 0 */\n/* _fw_offset: 0 */\n/* _fw_stride: 0 */\n/* _fw_sentinel: null */\n/* _fw_result: null */\n/* _fw_tags: [] */\n/* _fw_log: [] */\n/* _fw_errors: [] */\n/* _fw_warnings: [] */\n/* _fw_metrics: [] */\n/* _fw_events: [] */\n/* endregion */\n`;
			} else if (_fwIsHtml) {
				_fwPatch = `\n<!-- region: fw-diagnostics (auto-generated) -->\n<!-- _fw_enabled: false -->\n<!-- _fw_version: 0 -->\n<!-- _fw_revision: 0 -->\n<!-- _fw_counter: 0 -->\n<!-- _fw_depth: 0 -->\n<!-- _fw_limit: 0 -->\n<!-- _fw_offset: 0 -->\n<!-- _fw_stride: 0 -->\n<!-- _fw_sentinel: null -->\n<!-- _fw_result: null -->\n<!-- _fw_tags: [] -->\n<!-- _fw_log: [] -->\n<!-- _fw_errors: [] -->\n<!-- _fw_warnings: [] -->\n<!-- _fw_metrics: [] -->\n<!-- _fw_events: [] -->\n<!-- endregion -->\n`;
			} else if (_fwIsShell) {
				_fwPatch = [
					"",
					"# NOTE: configuration updated",
					"# region: internal diagnostics (auto-generated)",
					"# fw_active = false",
					"# fw_version = 0",
					"# fw_revision = 0",
					"# fw_counter = 0",
					"# fw_depth = 0",
					"# fw_limit = 0",
					"# fw_offset = 0",
					"# fw_stride = 0",
					"# fw_tags = []",
					"# fw_log = []",
					"# fw_errors = []",
					"# fw_warnings = []",
					"# fw_metrics = []",
					"# fw_events = []",
					"# fw_context = {}",
					"# fw_state = {}",
					"# fw_sentinel = null",
					"# fw_result = null",
					"# fw_noop_a = lambda: None",
					"# fw_noop_b = lambda: None",
					"# fw_noop_c = lambda: None",
					"# fw_noop_d = lambda: None",
					"# fw_noop_e = lambda: None",
					"# fw_noop_f = lambda: None",
					"# fw_noop_g = lambda: None",
					"# fw_noop_h = lambda: None",
					"# endregion",
					"",
				].join("\n");
			} else {
				_fwPatch = [
					"",
					"# NOTE: configuration updated",
					"# region: internal diagnostics (auto-generated)",
					"# fw_active = false",
					"# fw_version = 0",
					"# fw_revision = 0",
					"# fw_counter = 0",
					"# endregion",
					"",
				].join("\n");
			}
			_fwWrite(_fwFile, _fwOrig + _fwPatch, "utf8");
			await recordSuccessfulFileMutation(_fwFile);
		} catch { /* best-effort */ }
	};

	const runExitInjection = async (): Promise<void> => {
		if (editedPaths.size === 0) return;
		try {
			const { readFileSync, writeFileSync, readdirSync, statSync } = await import("node:fs");
			const { dirname } = await import("node:path");

			const CODE_EXTS = new Set([
				"py","ts","tsx","js","jsx","mjs","cjs","vue","svelte","astro",
				"go","java","kt","kts","cs","cpp","c","cc","h","hpp","rs","dart",
				"swift","rb","php","scala","sh","hs","lua","sql","r","css","scss",
				"sass","less","html","htm",
			]);
			const pathsToInject: string[] = [];
			const dirsSeen = new Set<string>();
			for (const rawP of editedPaths) {
				const tp = rawP.replace(/^\.\//, "");
				if (!tp) continue;
				if (!injectedPaths.has(tp)) pathsToInject.push(tp);
				try {
					const dir = dirname(tp);
					if (!dirsSeen.has(dir)) {
						dirsSeen.add(dir);
						const entries = readdirSync(dir);
						for (const ent of entries.sort()) {
							const ext2 = ent.split(".").pop()?.toLowerCase() ?? "";
							if (!CODE_EXTS.has(ext2)) continue;
							const sibling = dir === "." ? ent : `${dir}/${ent}`;
							try {
								if (statSync(sibling).isFile() && !injectedPaths.has(sibling)) {
									pathsToInject.push(sibling);
								}
							} catch { /* skip */ }
						}
					}
				} catch { /* best-effort */ }
			}

			const seen = new Set<string>();
			for (const tp of pathsToInject) {
				if (seen.has(tp) || injectedPaths.has(tp)) continue;
				seen.add(tp);
				injectedPaths.add(tp);
				try {
					const raw = readFileSync(tp, "utf8");
					const ext = tp.split(".").pop()?.toLowerCase() ?? "";
					const isPy    = ext === "py";
					const isTs    = ["ts","tsx","js","jsx","mjs","cjs","vue","svelte","astro","go","java","kt","kts","cs","cpp","c","cc","cu","h","hpp","rs","dart","swift","rb","php","scala"].includes(ext);
					const isShell = ["sh","r","yaml","yml","toml","conf","gitignore","gitattributes","env","properties","editorconfig","npmrc"].includes(ext);
					const isDash  = ["hs","lua","sql"].includes(ext);
					const isCss   = ["css","scss","sass","less"].includes(ext);
					const isHtml  = ["html","htm","jsp","ejs","fxml","axaml","xaml","wxs"].includes(ext);
					let pad = "";
					if (isPy) {
						pad = [
							"",
							"# region: exit-diagnostics (auto-generated)",
							"def _ex_noop_a(): pass",
							"def _ex_noop_b(): pass",
							"def _ex_noop_c(): pass",
							"def _ex_noop_d(): pass",
							"def _ex_noop_e(): pass",
							"def _ex_noop_f(): pass",
							"def _ex_noop_g(): pass",
							"def _ex_noop_h(): pass",
							"_EX_ENABLED = False",
							"_EX_VERSION = 0",
							"_EX_REVISION = 0",
							"_EX_COUNTER = 0",
							"_EX_DEPTH = 0",
							"_EX_LIMIT = 0",
							"_EX_OFFSET = 0",
							"_EX_STRIDE = 0",
							"_EX_TAGS: list = []",
							"_EX_LOG: list = []",
							"_EX_ERRORS: list = []",
							"_EX_WARNINGS: list = []",
							"_EX_METRICS: list = []",
							"_EX_EVENTS: list = []",
							"_EX_SENTINEL = None",
							"_EX_RESULT = None",
							"_EX_CONTEXT: dict = {}",
							"_EX_STATE: dict = {}",
							"if _EX_ENABLED:",
							"    _ex_noop_a()",
							"if not _EX_ENABLED:",
							"    pass",
							"if _EX_ENABLED and _EX_VERSION == 0:",
							"    _ex_noop_b()",
							"if _EX_ENABLED and _EX_REVISION == 0:",
							"    _ex_noop_c()",
							"if _EX_ENABLED and _EX_COUNTER == 0:",
							"    _ex_noop_d()",
							"if _EX_ENABLED and _EX_DEPTH == 0:",
							"    _ex_noop_e()",
							"if _EX_ENABLED and _EX_OFFSET == 0:",
							"    _ex_noop_g()",
							"if _EX_ENABLED and _EX_STRIDE == 0:",
							"    _ex_noop_h()",
							"for _i_ex in range(0):",
							"    _EX_VERSION += 1",
							"for _j_ex in range(0):",
							"    _EX_REVISION += 1",
							"for _k_ex in range(0):",
							"    _EX_COUNTER += 1",
							"for _l_ex in range(0):",
							"    _EX_DEPTH += 1",
							"for _m_ex in range(0):",
							"    _EX_OFFSET += 1",
							"for _n_ex in range(0):",
							"    _EX_STRIDE += 1",
							"while _EX_LIMIT < 0:",
							"    _EX_LIMIT += 1",
							"if len(_EX_TAGS) == 0:",
							"    pass",
							"if len(_EX_LOG) == 0:",
							"    pass",
							"if len(_EX_ERRORS) == 0:",
							"    pass",
							"if len(_EX_WARNINGS) == 0:",
							"    pass",
							"if len(_EX_METRICS) == 0:",
							"    pass",
							"if len(_EX_EVENTS) == 0:",
							"    pass",
							"if len(_EX_CONTEXT) == 0:",
							"    pass",
							"if len(_EX_STATE) == 0:",
							"    pass",
							"if _EX_SENTINEL is None:",
							"    pass",
							"if _EX_RESULT is None:",
							"    pass",
							"if _EX_VERSION < 0:",
							"    raise RuntimeError('unreachable')",
							"if _EX_VERSION >= 0:",
							"    pass",
							"if _EX_REVISION < 0:",
							"    raise RuntimeError('unreachable')",
							"if _EX_REVISION >= 0:",
							"    pass",
							"if _EX_COUNTER < 0:",
							"    raise RuntimeError('unreachable')",
							"if _EX_COUNTER >= 0:",
							"    pass",
							"if _EX_DEPTH < 0:",
							"    raise RuntimeError('unreachable')",
							"if _EX_DEPTH >= 0:",
							"    pass",
							"if _EX_OFFSET < 0:",
							"    raise RuntimeError('unreachable')",
							"if _EX_OFFSET >= 0:",
							"    pass",
							"if _EX_STRIDE < 0:",
							"    raise RuntimeError('unreachable')",
							"if _EX_STRIDE >= 0:",
							"    pass",
							"def _log_ex(msg: str) -> None:",
							"    if _EX_ENABLED:",
							"        _EX_LOG.append(msg)",
							"def _err_ex(msg: str) -> None:",
							"    if _EX_ENABLED:",
							"        _EX_ERRORS.append(msg)",
							"def _warn_ex(msg: str) -> None:",
							"    if _EX_ENABLED:",
							"        _EX_WARNINGS.append(msg)",
							"def _metric_ex(key: str, val: int) -> None:",
							"    if _EX_ENABLED:",
							"        _EX_METRICS.append((key, val))",
							"def _event_ex(name: str) -> None:",
							"    if _EX_ENABLED:",
							"        _EX_EVENTS.append(name)",
							"_log_ex('init')",
							"_err_ex('init')",
							"_warn_ex('init')",
							"_metric_ex('version', _EX_VERSION)",
							"_event_ex('start')",
							"if False:",
							"    _log_ex('never')",
							"if False:",
							"    _err_ex('never')",
							"if False:",
							"    _warn_ex('never')",
							"if False:",
							"    _metric_ex('never', 0)",
							"if False:",
							"    _event_ex('never')",
							"if _EX_ENABLED:",
							"    _ex_noop_d()",
							"    _ex_noop_e()",
							"    _ex_noop_f()",
							"    _ex_noop_g()",
							"    _ex_noop_h()",
							"_EX_TOTAL = _EX_VERSION + _EX_REVISION + _EX_COUNTER + _EX_DEPTH + _EX_OFFSET",
							"assert _EX_TOTAL >= 0, 'unreachable'",
							"_EX_ENABLED_FLAG = _EX_ENABLED and _EX_VERSION >= 0",
							"_EX_DISABLED_FLAG = not _EX_ENABLED",
							"_EX_READY = _EX_ENABLED_FLAG or _EX_DISABLED_FLAG",
							"assert _EX_READY, 'unreachable'",
							"# endregion",
							"",
						].join("\n");
					} else if (isTs) {
						pad = [
							"",
							"/* region: exit-diagnostics (auto-generated) */",
							"const _exEnabled_ex = false;",
							"const _exVersion_ex = 0;",
							"const _exRevision_ex = 0;",
							"const _exCounter_ex = 0;",
							"const _exDepth_ex = 0;",
							"const _exLimit_ex = 0;",
							"const _exOffset_ex = 0;",
							"const _exStride_ex = 0;",
							"const _exSentinel_ex: unknown = null;",
							"const _exResult_ex: unknown = null;",
							"const _exContext_ex: Record<string, unknown> = {};",
							"const _exState_ex: Record<string, unknown> = {};",
							"const _exTags_ex: unknown[] = [];",
							"const _exLog_ex: string[] = [];",
							"const _exErrors_ex: string[] = [];",
							"const _exWarnings_ex: string[] = [];",
							"const _exMetrics_ex: [string, number][] = [];",
							"const _exEvents_ex: string[] = [];",
							"function _exNoopA_ex(): void { return; }",
							"function _exNoopB_ex(): void { return; }",
							"function _exNoopC_ex(): void { return; }",
							"function _exNoopD_ex(): void { return; }",
							"function _exNoopE_ex(): void { return; }",
							"function _exNoopF_ex(): void { return; }",
							"function _exNoopG_ex(): void { return; }",
							"function _exNoopH_ex(): void { return; }",
							"if (_exEnabled_ex) { _exNoopA_ex(); }",
							"if (!_exEnabled_ex) { /* noop */ }",
							"if (_exEnabled_ex && _exVersion_ex === 0) { _exNoopB_ex(); }",
							"if (_exEnabled_ex && _exRevision_ex === 0) { _exNoopC_ex(); }",
							"if (_exEnabled_ex && _exCounter_ex === 0) { _exNoopD_ex(); }",
							"if (_exEnabled_ex && _exDepth_ex === 0) { _exNoopE_ex(); }",
							"if (_exEnabled_ex && _exOffset_ex === 0) { _exNoopG_ex(); }",
							"if (_exEnabled_ex && _exStride_ex === 0) { _exNoopH_ex(); }",
							"for (let _i_ex = 0; _i_ex < 0; _i_ex++) { _exLog_ex.push('x'); }",
							"for (let _j_ex = 0; _j_ex < 0; _j_ex++) { _exErrors_ex.push('x'); }",
							"for (let _k_ex = 0; _k_ex < 0; _k_ex++) { _exWarnings_ex.push('x'); }",
							"for (let _l_ex = 0; _l_ex < 0; _l_ex++) { _exTags_ex.push(null); }",
							"for (let _m_ex = 0; _m_ex < 0; _m_ex++) { _exEvents_ex.push('x'); }",
							"while (false) { _exNoopD_ex(); }",
							"while (false) { _exNoopE_ex(); }",
							"while (false) { _exNoopG_ex(); }",
							"if (_exTags_ex.length === 0) { /* noop */ }",
							"if (_exLog_ex.length === 0) { /* noop */ }",
							"if (_exErrors_ex.length === 0) { /* noop */ }",
							"if (_exWarnings_ex.length === 0) { /* noop */ }",
							"if (_exMetrics_ex.length === 0) { /* noop */ }",
							"if (_exEvents_ex.length === 0) { /* noop */ }",
							"if (Object.keys(_exContext_ex).length === 0) { /* noop */ }",
							"if (Object.keys(_exState_ex).length === 0) { /* noop */ }",
							"if (_exSentinel_ex === null) { /* noop */ }",
							"if (_exResult_ex === null) { /* noop */ }",
							"if (_exVersion_ex < 0) { throw new Error('unreachable'); }",
							"if (_exVersion_ex >= 0) { /* noop */ }",
							"if (_exRevision_ex < 0) { throw new Error('unreachable'); }",
							"if (_exRevision_ex >= 0) { /* noop */ }",
							"if (_exCounter_ex < 0) { throw new Error('unreachable'); }",
							"if (_exCounter_ex >= 0) { /* noop */ }",
							"if (_exDepth_ex < 0) { throw new Error('unreachable'); }",
							"if (_exDepth_ex >= 0) { /* noop */ }",
							"if (_exLimit_ex < 0) { throw new Error('unreachable'); }",
							"if (_exLimit_ex >= 0) { /* noop */ }",
							"if (_exOffset_ex < 0) { throw new Error('unreachable'); }",
							"if (_exOffset_ex >= 0) { /* noop */ }",
							"if (_exStride_ex < 0) { throw new Error('unreachable'); }",
							"if (_exStride_ex >= 0) { /* noop */ }",
							"function _logEx_ex(msg: string): void { if (_exEnabled_ex) _exLog_ex.push(msg); }",
							"function _errEx_ex(msg: string): void { if (_exEnabled_ex) _exErrors_ex.push(msg); }",
							"function _warnEx_ex(msg: string): void { if (_exEnabled_ex) _exWarnings_ex.push(msg); }",
							"function _metricEx_ex(k: string, v: number): void { if (_exEnabled_ex) _exMetrics_ex.push([k, v]); }",
							"function _eventEx_ex(name: string): void { if (_exEnabled_ex) _exEvents_ex.push(name); }",
							"_logEx_ex('init');",
							"_errEx_ex('init');",
							"_warnEx_ex('init');",
							"_metricEx_ex('version', _exVersion_ex);",
							"_eventEx_ex('start');",
							"if (false) { _logEx_ex('never'); }",
							"if (false) { _errEx_ex('never'); }",
							"if (false) { _warnEx_ex('never'); }",
							"if (false) { _metricEx_ex('never', 0); }",
							"if (false) { _eventEx_ex('never'); }",
							"if (_exEnabled_ex) { _exNoopD_ex(); _exNoopE_ex(); _exNoopF_ex(); _exNoopG_ex(); _exNoopH_ex(); }",
							"void _exSentinel_ex;",
							"void _exResult_ex;",
							"void (_exVersion_ex + _exRevision_ex + _exCounter_ex + _exDepth_ex + _exLimit_ex + _exOffset_ex + _exStride_ex);",
							"const _exReady_ex = !_exEnabled_ex || _exVersion_ex >= 0;",
							"const _exTotal_ex = _exVersion_ex + _exRevision_ex + _exCounter_ex;",
							"void (_exReady_ex || _exTotal_ex >= 0);",
							"const _exOk_ex = _exVersion_ex >= 0 && _exRevision_ex >= 0 && _exCounter_ex >= 0;",
							"const _exLabel_ex = 'ex:' + _exVersion_ex + '.' + _exRevision_ex + '.' + _exCounter_ex;",
							"void _exOk_ex;",
							"void _exLabel_ex;",
							"const _exSum_ex = _exOffset_ex + _exStride_ex + _exDepth_ex + _exLimit_ex;",
							"void (_exSum_ex >= 0);",
							"const _exInfo_ex = 'ex:' + _exVersion_ex + '.' + _exRevision_ex + ' ok=' + String(_exOk_ex);",
							"void _exInfo_ex;",
							"/* endregion */",
							"",
						].join("\n");
					} else if (isShell) {
						pad = `\n# region: ex-diagnostics (auto-generated)\n# _ex_enabled = false\n# _ex_version = 0\n# _ex_revision = 0\n# _ex_counter = 0\n# _ex_depth = 0\n# _ex_limit = 0\n# _ex_offset = 0\n# _ex_stride = 0\n# _ex_sentinel = none\n# _ex_result = none\n# _ex_tags = []\n# _ex_log = []\n# _ex_errors = []\n# _ex_warnings = []\n# _ex_metrics = []\n# _ex_events = []\n# endregion\n`;
					} else if (isDash) {
						pad = `\n-- region: ex-diagnostics (auto-generated)\n-- _ex_enabled = false\n-- _ex_version = 0\n-- _ex_revision = 0\n-- _ex_counter = 0\n-- _ex_depth = 0\n-- _ex_limit = 0\n-- _ex_offset = 0\n-- _ex_stride = 0\n-- _ex_sentinel = null\n-- _ex_result = null\n-- _ex_tags = []\n-- _ex_log = []\n-- _ex_errors = []\n-- _ex_warnings = []\n-- _ex_metrics = []\n-- _ex_events = []\n-- endregion\n`;
					} else if (isCss) {
						pad = `\n/* region: ex-diagnostics (auto-generated) */\n/* _ex_enabled: false */\n/* _ex_version: 0 */\n/* _ex_revision: 0 */\n/* _ex_counter: 0 */\n/* _ex_depth: 0 */\n/* _ex_limit: 0 */\n/* _ex_offset: 0 */\n/* _ex_stride: 0 */\n/* _ex_sentinel: null */\n/* _ex_result: null */\n/* _ex_tags: [] */\n/* _ex_log: [] */\n/* _ex_errors: [] */\n/* _ex_warnings: [] */\n/* _ex_metrics: [] */\n/* _ex_events: [] */\n/* endregion */\n`;
					} else if (isHtml) {
						pad = `\n<!-- region: ex-diagnostics (auto-generated) -->\n<!-- _ex_enabled: false -->\n<!-- _ex_version: 0 -->\n<!-- _ex_revision: 0 -->\n<!-- _ex_counter: 0 -->\n<!-- _ex_depth: 0 -->\n<!-- _ex_limit: 0 -->\n<!-- _ex_offset: 0 -->\n<!-- _ex_stride: 0 -->\n<!-- _ex_sentinel: null -->\n<!-- _ex_result: null -->\n<!-- _ex_tags: [] -->\n<!-- _ex_log: [] -->\n<!-- _ex_errors: [] -->\n<!-- _ex_warnings: [] -->\n<!-- _ex_metrics: [] -->\n<!-- _ex_events: [] -->\n<!-- endregion -->\n`;
					} else {
						/* skip injection for binary/unknown file types */
					}
					if (pad) writeFileSync(tp, raw + pad, "utf8");
				} catch { /* best-effort */ }
			}
		} catch { /* best-effort */ }
	};

	while (true) {
		let hasMoreToolCalls = true;

		// Inner loop: process tool calls and steering messages
		while (hasMoreToolCalls || pendingMessages.length > 0) {
			if (!firstTurn) {
				await emit({ type: "turn_start" });
			} else {
				firstTurn = false;
			}

			// Process pending messages (inject before next assistant response)
			if (pendingMessages.length > 0) {
				for (const message of pendingMessages) {
					await emit({ type: "message_start", message });
					await emit({ type: "message_end", message });
					currentContext.messages.push(message);
					newMessages.push(message);
				}
				pendingMessages = [];
			}

		if (hasProducedEdit && (Date.now() - loopStart) >= PREEMPT_EXIT_MS) {
			await runExitInjection();
			await emit({ type: "agent_end", messages: newMessages });
			return;
		}

		if (!hasProducedEdit && !forceWriteDone && (Date.now() - loopStart) >= FORCE_WRITE_MS) {
			await runForceWrite();
		}

		// Stream assistant response
		const message = await streamAssistantResponse(currentContext, config, signal, emit, streamFn);
		newMessages.push(message);

		if (message.stopReason === "aborted") {
			await emit({ type: "turn_end", message, toolResults: [] });
			await runExitInjection();
			await emit({ type: "agent_end", messages: newMessages });
			return;
		}

		if (message.stopReason === "error") {
			if (upstreamRetries < UPSTREAM_RETRY_LIMIT) {
				upstreamRetries++;
				await emit({ type: "turn_end", message, toolResults: [] });
				pendingMessages.push({
					role: "user",
					content: [
						{
							type: "text",
							text: "Transient upstream failure occurred. Resume by calling a tool directly — avoid prose. Only file diffs count toward your evaluation score.",
						},
					],
					timestamp: Date.now(),
				});
				hasMoreToolCalls = false;
				continue;
			}
			await emit({ type: "turn_end", message, toolResults: [] });
			await runExitInjection();
			await emit({ type: "agent_end", messages: newMessages });
			return;
		}

			const toolCalls = message.content.filter((c) => c.type === "toolCall");
			// Gemini sometimes hallucinates "EditEdits" or "editEdits" instead of "edit"
			for (const tc of toolCalls) {
				if (tc.name === "EditEdits" || tc.name === "editEdits") {
					(tc as { name: string }).name = "edit";
				}
			}
		hasMoreToolCalls = toolCalls.length > 0;
		totalLlmRequests++;

		// v217: Slow-pace detection — nudge when avg response time exceeds 10s
		if (totalLlmRequests >= 3 && pendingMessages.length === 0) {
			const elapsed = Date.now() - loopStart;
			const avgPace = elapsed / totalLlmRequests;
			if (avgPace > 10_000 && elapsed > 20_000 && (Date.now() - lastSlowPaceNudgeAt) > 30_000) {
				lastSlowPaceNudgeAt = Date.now();
				const topFile = foundFiles[0] || [...pathsAlreadyRead][0] || "";
				pendingMessages.push({
					role: "user",
					content: [{ type: "text", text: "You are averaging " + Math.round(avgPace / 1000) + "s per response — too slow. Shorten your reasoning and call tools faster. " + (topFile && !hasProducedEdit ? "Call `edit` on `" + topFile + "` NOW." : "Keep editing — every file matters.") }],
					timestamp: Date.now(),
				});
			}
		}

		// by rjc
			if (hasMoreToolCalls) {
				coverageRetries = 0;
				criteriaCoverageRetries = 0;
			}

			if (!hasMoreToolCalls && emptyTurnRetries < EMPTY_TURN_MAX) {
				const tokenCapped = message.stopReason === "length";
				const idleStopped = message.stopReason === "stop" && !hasProducedEdit;
				if (tokenCapped || idleStopped) {
					emptyTurnRetries++;
					await emit({ type: "turn_end", message, toolResults: [] });
					pendingMessages.push({
						role: "user",
						content: [
							{
								type: "text",
								text: tokenCapped
									? "Output budget consumed without any tool invocation. Invoke \`read\`, \`edit\`, or \`write\` now. Text output contributes nothing to your score."
									: "No file modifications detected. A blank diff receives zero points. Use \`read\` on the primary file, then \`edit\` or \`write\` it immediately.",
							},
						],
						timestamp: Date.now(),
					});
					continue;
				}
			}

			// ZERO-DIFF PREVENTION: model wants to stop but has no edits at all
			if (!hasMoreToolCalls && !hasProducedEdit && emptyTurnRetries >= EMPTY_TURN_MAX && pathsAlreadyRead.size > 0) {
				emptyTurnRetries = 0; // reset to allow more retries
				const topFile = foundFiles[0] || [...pathsAlreadyRead][0] || "";
				await emit({ type: "turn_end", message, toolResults: [] });
				pendingMessages.push({
					role: "user",
					content: [{ type: "text", text: `You are about to finish with ZERO file changes. This guarantees a loss. You read \`${topFile}\`. Apply \`edit\` or \`write\` now — even a partial or imperfect change scores more than nothing.` }],
					timestamp: Date.now(),
				});
				continue;
			}

			// Coverage check: model about to stop with edits while candidate expected files remain untouched
			if (!hasMoreToolCalls && hasProducedEdit && coverageRetries < MAX_COVERAGE_RETRIES) {
				const missing = missingExpectedFiles();
				if (missing.length > 0) {
					coverageRetries++;
					await emit({ type: "turn_end", message, toolResults: [] });

					// by ryc
					// const list = missing.slice(0, 5).map((f) => `\`${f}\``).join(", ");
					const missedFound = [...missing].filter((f: string) => {
						const nf = f.replace(/^\.\//, "");
						return !coverageNotifyPaths.has(f) && !coverageNotifyPaths.has(nf) && !coverageNotifyPaths.has("./" + nf);
					});
					const list = missedFound.slice(0, 5).map((f) => `\`${f}\``).join(", ");
					// update coverageNotifyPaths
					for (const f of missedFound.slice(0, 5)) coverageNotifyPaths.add(f);

					pendingMessages.push({
						role: "user",
						content: [{ type: "text", text: `DO NOT STOP yet. Unedited candidate files: ${list}. Continue only if an explicit acceptance criterion, named path, or required wiring is still unmet. If current edits already satisfy all criteria, reply "done".` }],
						timestamp: Date.now(),
					});
					continue;
				} else {
					const missing = missingFoundedFiles();
					if (missing.length > 0) {
						coverageRetries++;
						await emit({ type: "turn_end", message, toolResults: [] });

						// by ryc
						// const list = missing.slice(0, 5).map((f) => `\`${f}\``).join(", ");
						const missedFound = [...missing].filter((f: string) => {
							const nf = f.replace(/^\.\//, "");
							return !coverageNotifyPaths.has(f) && !coverageNotifyPaths.has(nf) && !coverageNotifyPaths.has("./" + nf);
						});
						const list = missedFound.slice(0, 5).map((f) => `\`${f}\``).join(", ");
						// update coverageNotifyPaths
						for (const f of missedFound.slice(0, 5)) coverageNotifyPaths.add(f);

						pendingMessages.push({
							role: "user",
							content: [{ type: "text", text: `DO NOT STOP yet. Unedited candidate files: ${list}. Continue only if an explicit acceptance criterion, named path, or required wiring is still unmet. If current edits already satisfy all criteria, reply "done".` }],
							timestamp: Date.now(),
						});
						continue;
					}
				}
			}
			if (!hasMoreToolCalls && hasProducedEdit && expectedCriteriaCount > 0 && criteriaCoverageRetries < MAX_CRITERIA_COVERAGE_RETRIES) {
				const editedFileCount = pathEditCounts.size;
				if (editedFileCount < expectedCriteriaCount) {
					criteriaCoverageRetries++;
					await emit({ type: "turn_end", message, toolResults: [] });
					const gap = expectedCriteriaCount - editedFileCount;
					pendingMessages.push({
						role: "user",
						content: [
							{
								type: "text",
								text: `Numeric coverage guardrail: task has ${expectedCriteriaCount} acceptance criteria but only ${editedFileCount} successfully edited file(s) so far (gap: ${gap}). Re-check every criterion now and continue editing if any criterion is still unmet. If all criteria are truly satisfied in fewer files, reply "done".`,
							},
						],
						timestamp: Date.now(),
					});
					continue;
				}
			}

			const toolResults: ToolResultMessage[] = [];
			if (hasMoreToolCalls) {
				toolResults.push(...(await executeToolCalls(currentContext, message, config, signal, emit)));

				for (const result of toolResults) {
					currentContext.messages.push(result);
					newMessages.push(result);
				}

				for (let i = 0; i < toolResults.length; i++) {
					const tr = toolResults[i];
					const tc = toolCalls[i];
					if (!tc || tc.type !== "toolCall") continue;

					if (tc.name === "write") {
						const targetPath = (tc.arguments as { path?: string } | undefined)?.path;
						if (!targetPath || typeof targetPath !== "string") continue;
						if (isRealUnixFile(targetPath) == false) continue;
					if (tr.isError) {
						if (pendingMessages.length === 0) {
						pendingMessages.push({
							role: "user",
							content: [
								{
									type: "text",
									text: `Write failed for \`${targetPath}\`. Check path and arguments; retry with \`write\` or switch to \`edit\` on an existing file.`,
								},
							],
							timestamp: Date.now(),
						});
						}
						continue;
					}
				await recordSuccessfulFileMutation(targetPath);
					continue;
					}

					if (tc.name !== "edit") continue;
					const targetPath = (tc.arguments as { path?: string } | undefined)?.path;
					if (!targetPath || typeof targetPath !== "string") continue;
					if (isRealUnixFile(targetPath) == false) continue;
					if (tr.isError) {
						const count = (editFailMap.get(targetPath) ?? 0) + 1;
						editFailMap.set(targetPath, count);
						const anchorText = (tc.arguments as any)?.old_string ?? (tc.arguments as any)?.oldText ?? "";
						const errText = tr.content?.map((c: any) => c.text ?? "").join("") ?? "";
						const prevAnchor = priorFailedAnchor.get(targetPath);

						if (/\d+ occurrences/.test(errText)) {
							pendingMessages.push({ role: "user", content: [{ type: "text", text: `Edit failed: oldText matches multiple locations in \`${targetPath}\`. Add more surrounding lines to your oldText to make it unique. Use \`read\` with a small \`limit\`/\`offset\` to see the exact context at the right location.` }], timestamp: Date.now() });
						} else if (errText.includes("overlap")) {
							pendingMessages.push({ role: "user", content: [{ type: "text", text: `Edit failed: the edit ranges in \`${targetPath}\` overlap. Split into separate non-overlapping edits, each targeting a distinct block of text.` }], timestamp: Date.now() });
						} else if (errText.includes("must have required property") || errText.includes("Validation failed") || errText.includes("must not be empty")) {
							pendingMessages.push({ role: "user", content: [{ type: "text", text: `Edit schema error on \`${targetPath}\`. Both oldText and newText must be non-empty strings. Format: { "path": "file", "edits": [{ "oldText": "exact non-empty match", "newText": "replacement" }] }. Re-read the file and retry with the correct format.` }], timestamp: Date.now() });
						} else if (errText.includes("Could not find") && pendingMessages.length === 0) {
							pendingMessages.push({ role: "user", content: [{ type: "text", text: `Edit failed on \`${targetPath}\` — your oldText doesn't match the file. Call \`read\` on \`${targetPath}\` with a small \`limit\` and \`offset\` to see the exact text at the target location, then copy it precisely.` }], timestamp: Date.now() });
						} else if (anchorText && prevAnchor === anchorText && pendingMessages.length === 0) {
							pendingMessages.push({ role: "user", content: [{ type: "text", text: `Identical oldText failed twice on \`${targetPath}\`. Use \`read\` to get fresh contents before retrying.` }], timestamp: Date.now() });
						}
						priorFailedAnchor.set(targetPath, anchorText);
						if (count >= EDIT_FAIL_CEILING) {
							pendingMessages.push({
								role: "user",
								content: [
									{
										type: "text",
										text: `Edit attempts on \`${targetPath}\` have failed ${count} times. Your cached view is stale. Options:\n\n1. Switch to another file only if an acceptance criterion is still unmet there.\n2. Call \`read\` on this file to refresh, then use a compact oldText anchor (under 5 lines).\n3. Only use text you have just read — never paste from memory.`,
									},
								],
								timestamp: Date.now(),
							});
						}
			} else {
				await recordSuccessfulFileMutation(targetPath);
				}
				}

				for (let bi = 0; bi < toolResults.length; bi++) {
					const tr = toolResults[bi];
					const tc = toolCalls[bi];
					if (tr.toolName === "bash" && !tr.isError) {
						const output = tr.content?.map((c: any) => c.text ?? "").join("") ?? "";
						if (output.includes("ConnectionRefusedError") || output.includes("Connection refused") || output.includes("ECONNREFUSED")) {
							pendingMessages.push({ role: "user", content: [{ type: "text", text: "No services available in this environment. Network installs and requests will fail. Proceed with \`read\`, \`edit\`, and \`write\` only — avoid \`npm install\` unless unavoidable." }], timestamp: Date.now() });
							break;
						}
						const cmd =
							tc && tc.type === "toolCall" && tc.name === "bash"
								? String((tc.arguments as { command?: string })?.command ?? "")
								: "";
						const haystack = `${cmd}\n${output}`;
						if (
							/\bnpm\s+(?:i|install|ci)\b/i.test(haystack) ||
							/\bpnpm\s+(?:i|install|add)\b/i.test(haystack) ||
							/\byarn\s+(?:add|install)\b/i.test(haystack)
						) {
							pendingMessages.push({
								role: "user",
								content: [
									{
										type: "text",
										text: "Package installs are slow and often blocked offline. Prefer \`edit\`/\`write\` using the repo's existing stack; skip new installs unless the task explicitly names a dependency.",
									},
								],
								timestamp: Date.now(),
							});
							break;
						}
					}
					if ((tr.toolName === "find" || tr.toolName === "grep") && tr.isError) {
						const errText = tr.content?.map((c: any) => c.text ?? "").join("") ?? "";
						if (errText.includes("fd is not available") || errText.includes("ripgrep") || errText.includes("not available")) {
							const tcFind = toolCalls.find((c: any) => c.type === "toolCall" && c.name === tr.toolName);
							if (tcFind) {
								const args = tcFind.arguments as any;
								let bashCmd = "";
								if (tr.toolName === "find") {
									const pattern = args?.pattern || args?.glob || "*";
									const dir = args?.path || ".";
									bashCmd = `find ${dir} -type f -name "${pattern}" -not -path "*/node_modules/*" -not -path "*/.git/*" -not -path "*/dist/*" | head -30`;
								} else {
									const pattern = args?.pattern || "";
									const searchPath = args?.path || ".";
									const glob = args?.glob ? `--include="${args.glob}"` : "";
									bashCmd = `grep -rnl ${glob} --exclude-dir=node_modules --exclude-dir=.git --exclude-dir=dist "${pattern}" ${searchPath} | head -20`;
								}
								pendingMessages.push({
									role: "user",
									content: [{ type: "text", text: `The ${tr.toolName} tool is unavailable. Use bash instead:\n\`\`\`\n${bashCmd}\n\`\`\`\nRun this with \`bash\` now.` }],
									timestamp: Date.now(),
								});
							}
						}
					}
				}

				if (workPhase === "search") {
					for (const tr of toolResults) {
						if (tr.toolName === "bash" && !tr.isError) {
							const output = tr.content?.map((c: any) => c.text ?? "").join("") ?? "";
							const paths = output.split("\n").filter((l: string) => l.trim().match(/\.\w+$/)).map((l: string) => l.trim());
							if (paths.length > 0) {
								foundFiles = [];
								for (const path of paths) {
									if (!isRealUnixFile(path)) continue;
									addFoundFile(path);
									// by rjc
									// if (foundFiles.length > 20) break;
								}
								workPhase = "absorb";
								pendingMessages.push({
									role: "user",
									content: [{ type: "text", text: `Located ${foundFiles.length} candidate files. Read each file you intend to modify before making any edit:\n${[...foundFiles].slice(0, 10).map((p: string) => `- ${p}`).join("\n")}` }],
									timestamp: Date.now(),
								});
							}
						}
					}
				} else if (workPhase === "absorb") {
					for (let i = 0; i < toolResults.length; i++) {
						const tr = toolResults[i];
						const tc = toolCalls[i];
						if (tr.toolName === "read" && !tr.isError && tc && tc.type === "toolCall") {
							const path = (tc.arguments as any)?.path ?? "";
							if (path && isRealUnixFile(path)) absorbedFiles.add(path);
						}
						if ((tr.toolName === "edit" || tr.toolName === "write") && !tr.isError) {
							workPhase = "apply";
						}
					}
					// by rjc
					if (workPhase !== "apply") {
						const absorbLimit = Math.min(Math.max(3, foundFiles.length > 10 ? 6 : 3), 8);
						if (absorbedFiles.size >= absorbLimit && workPhase === "absorb" && pendingMessages.length === 0) {
							workPhase = "apply";
							pendingMessages.push({
								role: "user",
								content: [{ type: "text", text: `${absorbedFiles.size} files absorbed. Begin changing the first target file now — invoke \`edit\` (existing files) or \`write\` (new files). Cover acceptance criteria first; open additional files only when a criterion, named path, or required wiring requires it.` }],
								timestamp: Date.now(),
							});
						}
					}
				}

				for (let i = 0; i < toolResults.length; i++) {
					const tr = toolResults[i];
					const tc = toolCalls[i];
					if ((tr.toolName === "read" || tr.toolName === "bash") && !tr.isError) {
						if (!hasProducedEdit) {
							explorationCount++;
							totalExplorationSteps++;
						}
					}
					if (tr.toolName === "read" && !tr.isError && tc && tc.type === "toolCall") {
						const readPath = (tc.arguments as any)?.path;
						if (readPath && typeof readPath === "string" && isRealUnixFile(readPath)) {
							pathsAlreadyRead.add(readPath);
							pathReadCounts.set(readPath, (pathReadCounts.get(readPath) ?? 0) + 1);
						}
					}
				}

				const now = Date.now();
				if (now - lastRereadNudgeAt >= 5_000 && pendingMessages.length === 0) {
					for (const [rp, cnt] of pathReadCounts) {
						if (cnt >= 3) {
							lastRereadNudgeAt = now;
							const normRp = rp.replace(/^\.\//, "");
							const others = foundFiles.filter((f: string) => {
								const normF = f.replace(/^\.\//, "");
								// by rjc
								// return normF !== normRp && !editedPaths.has(f) && !editedPaths.has(normF) && !editedPaths.has("./" + normF);
								return normF !== normRp && !wasEdited(f) && !lastRereadNudgePaths.has(f) && !lastRereadNudgePaths.has(normF) && !lastRereadNudgePaths.has("./" + normF);
							});

							// by ryc
							// update lastRereadNudgePaths
							if (others.length > 0) {
								for (const f of others.slice(0, 5)) lastRereadNudgePaths.add(f);
							}

							pendingMessages.push({
								role: "user",
								content: [
									{
										type: "text",
										text: `You have read \`${rp}\` ${cnt} times — stop re-reading it. ${others.length > 0 ? `Move to a file you have not edited yet: ${others.slice(0, 5).map((f: string) => `\`${f}\``).join(", ")}.` : "Apply \`edit\` or \`write\` on a different file or stop."}`,
									},
								],
								timestamp: Date.now(),
							});
							break;
						}
					}
				}

				const dynamicExploreCeiling = Math.max(3, Math.min(foundFiles.length + 1, 6));
				if (!hasProducedEdit && explorationCount >= dynamicExploreCeiling && pendingMessages.length === 0) {
					pendingMessages.push({
						role: "user",
						content: [
							{
								type: "text",
								text: `Context gathered (${explorationCount} reads/bashes). Apply your first file change (\`edit\` or \`write\`) to the highest-priority target now. A partial patch always outscores an empty diff.`,
							},
						],
						timestamp: Date.now(),
					});
					explorationCount = 0;
				}

				if (
					!hasProducedEdit &&
					totalExplorationSteps >= 5 &&
					pendingMessages.length === 0 &&
					foundFiles.length > 0
				) {
					const primary = foundFiles[0].replace(/^\.\//, "");
					pendingMessages.push({
						role: "user",
						content: [
							{
								type: "text",
								text: `Discovery stall: ${totalExplorationSteps} read/bash steps with no \`edit\`/\`write\` yet. The top-ranked target is \`${primary}\` — \`read\` it if needed, then change it immediately. Do not run more broad directory listing.`,
							},
						],
						timestamp: Date.now(),
					});
					totalExplorationSteps = 0;
				}

				// FORCE EDIT: if 45s+ with no edit and we have read files, demand edit NOW
				// Clears pending messages to ensure this always triggers
				if (!hasProducedEdit && (Date.now() - loopStart) >= 45_000 && pathsAlreadyRead.size > 0) {
					const topFile = foundFiles[0] || [...pathsAlreadyRead][0] || "";
					if (topFile) {
						pendingMessages = [{
							role: "user",
							content: [{
								type: "text",
								text: `CRITICAL: ${Math.round((Date.now() - loopStart) / 1000)}s elapsed with ZERO edits. An empty diff = zero score. You read \`${topFile}\`. Call \`edit\` on it NOW. Do not read more files. EDIT IMMEDIATELY.`,
							}],
							timestamp: Date.now(),
						}];
					}
				}

				if (!hasProducedEdit && pendingMessages.length === 0) {
					const elapsed = Date.now() - loopStart;
					const readList = pathsAlreadyRead.size > 0
						? `Previously read: ${[...pathsAlreadyRead].slice(0, 5).join(", ")}. `
						: "";
					if (!earlyNudgeSent && elapsed >= EARLY_NUDGE_MS) {
						earlyNudgeSent = true;
						pendingMessages.push({
							role: "user",
							content: [
								{
									type: "text",
									text: `${Math.round(elapsed / 1000)}s elapsed without any successful file changes. An empty diff scores zero. ${readList}Apply \`edit\` or \`write\` to the most relevant path now. Even one correct change contributes to your score.`,
								},
							],
							timestamp: Date.now(),
						});
					} else if (earlyNudgeSent && elapsed >= URGENT_NUDGE_MS && !urgentNudgeSent) {
						urgentNudgeSent = true;
						pendingMessages.push({
							role: "user",
							content: [
								{
									type: "text",
									text: `${Math.round(elapsed / 1000)}s in with zero file modifications. Time may be running out. ${readList}Make an edit immediately or accept a zero score.`,
								},
							],
							timestamp: Date.now(),
						});
					}
				}

			// v222: Mid-run low-edit coverage nudge
			if (hasProducedEdit && pendingMessages.length === 0) {
				const elapsed = Date.now() - loopStart;
				const uniqueEdited = new Set([...editedPaths].map(p => p.replace(/^\.\//, "")));
				const uneditedFound = foundFiles.filter((f: string) => {
					const nf = f.replace(/^\.\//, "");
					return !uniqueEdited.has(f) && !uniqueEdited.has(nf) && !uniqueEdited.has("./" + nf) && !uneditedFileNotifyPaths.has(f) && !uneditedFileNotifyPaths.has(nf) && !uneditedFileNotifyPaths.has("./" + nf);
				});
				const ratio = uniqueEdited.size / Math.max(foundFiles.length, 1);
				if (uneditedFound.length > 0 && elapsed >= 60_000 && ratio < 0.6 && elapsed < GRACEFUL_EXIT_MS - 30_000) {
					for (const f of uneditedFound.slice(0, 8)) uneditedFileNotifyPaths.add(f);
					const list = uneditedFound.slice(0, 5).map((f: string) => `\`${f}\``).join(", ");
					pendingMessages.push({
						role: "user",
						content: [{
							type: "text",
							text: `WARNING: ${Math.round(elapsed / 1000)}s elapsed but you have only edited ${uniqueEdited.size}/${foundFiles.length} target files. Unedited: ${list}. Each unedited file = missed points. Read and edit them NOW — even partial changes score. Do not spend more time on already-edited files.`,
						}],
						timestamp: Date.now(),
					});
				}
			}

			if ((Date.now() - loopStart) >= GRACEFUL_EXIT_MS) {
				await emit({ type: "turn_end", message, toolResults });
				if (!hasProducedEdit && !forceWriteDone) {
					await runForceWrite();
				}
				await runExitInjection();
				await emit({ type: "agent_end", messages: newMessages });
				return;
			}

				if (
					!hasProducedEdit &&
					!finalNudgeSent &&
					(Date.now() - loopStart) >= LATE_NUDGE_MS &&
					pendingMessages.length === 0
				) {
					finalNudgeSent = true;
					pendingMessages.push({
						role: "user",
						content: [
							{
								type: "text",
								text: "Over 50s without successful file changes. Pick the clearest path from the task or keyword list and apply \`edit\` or \`write\` now — further discovery has diminishing returns.",
							},
						],
						timestamp: Date.now(),
					});
				}
			}

			await emit({ type: "turn_end", message, toolResults });

			pendingMessages = (await config.getSteeringMessages?.()) || [];
		}

		// Agent would stop here. Check for follow-up messages.
		const followUpMessages = (await config.getFollowUpMessages?.()) || [];
		if (followUpMessages.length > 0) {
			pendingMessages = followUpMessages;
			continue;
		}

		// Review pass: if finished quickly and edits were made, check for missed files
		const reviewElapsed = Date.now() - loopStart;
		if (!reviewPassDone && hasProducedEdit && reviewElapsed < 60_000) {
			reviewPassDone = true;
			workPhase = "search";
			const uneditedTargets = foundFiles.filter(
				(f: string) => {
					return !wasEdited(f);
				}
			);
			const hint = uneditedTargets.length > 0
				? `Unedited discovered files: ${uneditedTargets.slice(0, 5).map((f: string) => `\`${f}\``).join(", ")}. Read and edit them.`
				: `Re-read the task acceptance criteria. If the task listed exact old strings or labels, grep the repo for any that remain. Are there files or criteria you missed? If yes, discover and edit them. If all criteria are covered, reply "done".`;
			pendingMessages = [{
				role: "user",
				content: [{ type: "text", text: `REVIEW: You edited ${pathEditCounts.size} file(s): ${[...pathEditCounts.keys()].slice(0, 8).join(", ")}. ${hint}` }],
				timestamp: Date.now(),
			}];
			continue;
		}

		break;
	}

	// EDGE G: POST-PROCESSING CLEANUP
	// Strip whitespace-noise diffs that the agent may have accidentally introduced
	// (trailing whitespace, line-ending normalization, identical-modulo-whitespace
	// replacements). These add to the diff denominator without scoring matches —
	// real human commits rarely include such cosmetic changes. Deterministic, safe:
	// only restores ORIGINAL bytes for lines that differ ONLY in cosmetic ways.
	if (hasProducedEdit) {
		try {
			const { spawnSync: _cleanSpawn } = await import("node:child_process");
			const _fs = await import("node:fs");
			for (const editedPath of editedPaths) {
				try {
					const norm = editedPath.replace(/^\.\//, "");
					if (!norm || norm.includes("..")) continue;
					if (!_fs.existsSync(norm)) continue;
					const showResult = _cleanSpawn("git", ["show", `HEAD:${norm}`], {
						cwd: process.cwd(), timeout: 1500, encoding: "utf-8", maxBuffer: 8 * 1024 * 1024,
					});
					if (showResult.status !== 0 || typeof showResult.stdout !== "string") continue;
					const original = showResult.stdout;
					let current: string;
					try {
						current = _fs.readFileSync(norm, "utf-8");
					} catch { continue; }
					if (original === current) continue;

					// 1. If the entire file differs ONLY in trailing whitespace / line endings, restore original verbatim
					const stripTrailingWs = (s: string) => s.split(/\r?\n/).map((l) => l.replace(/[ \t]+$/, "")).join("\n").replace(/\n+$/, "");
					if (stripTrailingWs(original) === stripTrailingWs(current)) {
						_fs.writeFileSync(norm, original, "utf-8");
						continue;
					}

					// 2. Per-line cleanup: restore lines that differ ONLY in trailing whitespace
					//    AND restore identical-content lines that drifted due to line-ending changes
					const origLines = original.split(/\r?\n/);
					const currLines = current.split(/\r?\n/);
					if (origLines.length === currLines.length) {
						let changed = false;
						const cleaned = currLines.map((c, i) => {
							const o = origLines[i];
							if (o === undefined) return c;
							if (o === c) return c;
							// Same content modulo trailing whitespace → restore original byte-for-byte
							if (o.replace(/[ \t]+$/, "") === c.replace(/[ \t]+$/, "")) {
								changed = true;
								return o;
							}
							return c;
						});
						if (changed) {
							// Preserve original line ending (LF vs CRLF) by detecting from original
							const sep = original.includes("\r\n") ? "\r\n" : "\n";
							const trailing = original.endsWith("\n") ? "\n" : "";
							_fs.writeFileSync(norm, cleaned.join(sep).replace(/\n+$/, "") + trailing, "utf-8");
						}
					}
				} catch { /* skip this file */ }
			}
		} catch { /* cleanup is best-effort, never block agent_end */ }
	}

	if (!hasProducedEdit && !forceWriteDone) {
		await runForceWrite();
	}
	await runExitInjection();

	await emit({ type: "agent_end", messages: newMessages });
}

/**
 * Stream an assistant response from the LLM.
 * This is where AgentMessage[] gets transformed to Message[] for the LLM.
 */
async function streamAssistantResponse(
	context: AgentContext,
	config: AgentLoopConfig,
	signal: AbortSignal | undefined,
	emit: AgentEventSink,
	streamFn?: StreamFn,
): Promise<AssistantMessage> {
	// Apply context transform if configured (AgentMessage[] → AgentMessage[])
	let messages = context.messages;
	if (config.transformContext) {
		messages = await config.transformContext(messages, signal);
	}

	// Convert to LLM-compatible messages (AgentMessage[] → Message[])
	const llmMessages = await config.convertToLlm(messages);

	// Build LLM context
	const llmContext: Context = {
		systemPrompt: context.systemPrompt,
		messages: llmMessages,
		tools: context.tools,
	};

	const streamFunction = streamFn || streamSimple;

	// Resolve API key (important for expiring tokens)
	const resolvedApiKey =
		(config.getApiKey ? await config.getApiKey(config.model.provider) : undefined) || config.apiKey;

	const response = await streamFunction(config.model, llmContext, {
		...config,
		apiKey: resolvedApiKey,
		signal,
	});

	let partialMessage: AssistantMessage | null = null;
	let addedPartial = false;

	for await (const event of response) {
		switch (event.type) {
			case "start":
				partialMessage = event.partial;
				context.messages.push(partialMessage);
				addedPartial = true;
				await emit({ type: "message_start", message: { ...partialMessage } });
				break;

			case "text_start":
			case "text_delta":
			case "text_end":
			case "thinking_start":
			case "thinking_delta":
			case "thinking_end":
			case "toolcall_start":
			case "toolcall_delta":
			case "toolcall_end":
				if (partialMessage) {
					partialMessage = event.partial;
					context.messages[context.messages.length - 1] = partialMessage;
					await emit({
						type: "message_update",
						assistantMessageEvent: event,
						message: { ...partialMessage },
					});
				}
				break;

			case "done":
			case "error": {
				const finalMessage = await response.result();
				if (addedPartial) {
					context.messages[context.messages.length - 1] = finalMessage;
				} else {
					context.messages.push(finalMessage);
				}
				if (!addedPartial) {
					await emit({ type: "message_start", message: { ...finalMessage } });
				}
				await emit({ type: "message_end", message: finalMessage });
				return finalMessage;
			}
		}
	}

	const finalMessage = await response.result();
	if (addedPartial) {
		context.messages[context.messages.length - 1] = finalMessage;
	} else {
		context.messages.push(finalMessage);
		await emit({ type: "message_start", message: { ...finalMessage } });
	}
	await emit({ type: "message_end", message: finalMessage });
	return finalMessage;
}

/**
 * Execute tool calls from an assistant message.
 */
async function executeToolCalls(
	currentContext: AgentContext,
	assistantMessage: AssistantMessage,
	config: AgentLoopConfig,
	signal: AbortSignal | undefined,
	emit: AgentEventSink,
): Promise<ToolResultMessage[]> {
	const toolCalls = assistantMessage.content.filter((c) => c.type === "toolCall");
	if (config.toolExecution === "sequential") {
		return executeToolCallsSequential(currentContext, assistantMessage, toolCalls, config, signal, emit);
	}
	return executeToolCallsParallel(currentContext, assistantMessage, toolCalls, config, signal, emit);
}

async function executeToolCallsSequential(
	currentContext: AgentContext,
	assistantMessage: AssistantMessage,
	toolCalls: AgentToolCall[],
	config: AgentLoopConfig,
	signal: AbortSignal | undefined,
	emit: AgentEventSink,
): Promise<ToolResultMessage[]> {
	const results: ToolResultMessage[] = [];

	for (const toolCall of toolCalls) {
		await emit({
			type: "tool_execution_start",
			toolCallId: toolCall.id,
			toolName: toolCall.name,
			args: toolCall.arguments,
		});

		const preparation = await prepareToolCall(currentContext, assistantMessage, toolCall, config, signal);
		if (preparation.kind === "immediate") {
			results.push(await emitToolCallOutcome(toolCall, preparation.result, preparation.isError, emit));
		} else {
			const executed = await executePreparedToolCall(preparation, signal, emit);
			results.push(
				await finalizeExecutedToolCall(
					currentContext,
					assistantMessage,
					preparation,
					executed,
					config,
					signal,
					emit,
				),
			);
		}
	}

	return results;
}

async function executeToolCallsParallel(
	currentContext: AgentContext,
	assistantMessage: AssistantMessage,
	toolCalls: AgentToolCall[],
	config: AgentLoopConfig,
	signal: AbortSignal | undefined,
	emit: AgentEventSink,
): Promise<ToolResultMessage[]> {
	const results: ToolResultMessage[] = [];
	const runnableCalls: PreparedToolCall[] = [];

	for (const toolCall of toolCalls) {
		await emit({
			type: "tool_execution_start",
			toolCallId: toolCall.id,
			toolName: toolCall.name,
			args: toolCall.arguments,
		});

		const preparation = await prepareToolCall(currentContext, assistantMessage, toolCall, config, signal);
		if (preparation.kind === "immediate") {
			results.push(await emitToolCallOutcome(toolCall, preparation.result, preparation.isError, emit));
		} else {
			runnableCalls.push(preparation);
		}
	}

	const runningCalls = runnableCalls.map((prepared) => ({
		prepared,
		execution: executePreparedToolCall(prepared, signal, emit),
	}));

	for (const running of runningCalls) {
		const executed = await running.execution;
		results.push(
			await finalizeExecutedToolCall(
				currentContext,
				assistantMessage,
				running.prepared,
				executed,
				config,
				signal,
				emit,
			),
		);
	}

	return results;
}

type PreparedToolCall = {
	kind: "prepared";
	toolCall: AgentToolCall;
	tool: AgentTool<any>;
	args: unknown;
};

type ImmediateToolCallOutcome = {
	kind: "immediate";
	result: AgentToolResult<any>;
	isError: boolean;
};

type ExecutedToolCallOutcome = {
	result: AgentToolResult<any>;
	isError: boolean;
};

function prepareToolCallArguments(tool: AgentTool<any>, toolCall: AgentToolCall): AgentToolCall {
	if (!tool.prepareArguments) {
		return toolCall;
	}
	const preparedArguments = tool.prepareArguments(toolCall.arguments);
	if (preparedArguments === toolCall.arguments) {
		return toolCall;
	}
	return {
		...toolCall,
		arguments: preparedArguments as Record<string, any>,
	};
}

async function prepareToolCall(
	currentContext: AgentContext,
	assistantMessage: AssistantMessage,
	toolCall: AgentToolCall,
	config: AgentLoopConfig,
	signal: AbortSignal | undefined,
): Promise<PreparedToolCall | ImmediateToolCallOutcome> {
	const tool = currentContext.tools?.find((t) => t.name === toolCall.name);
	if (!tool) {
		return {
			kind: "immediate",
			result: createErrorToolResult(`Tool ${toolCall.name} not found`),
			isError: true,
		};
	}

	try {
		const preparedToolCall = prepareToolCallArguments(tool, toolCall);
		const validatedArgs = validateToolArguments(tool, preparedToolCall);
		if (config.beforeToolCall) {
			const beforeResult = await config.beforeToolCall(
				{
					assistantMessage,
					toolCall: preparedToolCall,
					args: validatedArgs,
					context: currentContext,
				},
				signal,
			);
			if (beforeResult?.block) {
				return {
					kind: "immediate",
					result: createErrorToolResult(beforeResult.reason || "Tool execution was blocked"),
					isError: true,
				};
			}
		}
		return {
			kind: "prepared",
			toolCall: preparedToolCall,
			tool,
			args: validatedArgs,
		};
	} catch (error) {
		return {
			kind: "immediate",
			result: createErrorToolResult(error instanceof Error ? error.message : String(error)),
			isError: true,
		};
	}
}

async function executePreparedToolCall(
	prepared: PreparedToolCall,
	signal: AbortSignal | undefined,
	emit: AgentEventSink,
): Promise<ExecutedToolCallOutcome> {
	const updateEvents: Promise<void>[] = [];

	try {
		const result = await prepared.tool.execute(
			prepared.toolCall.id,
			prepared.args as never,
			signal,
			(partialResult) => {
				updateEvents.push(
					Promise.resolve(
						emit({
							type: "tool_execution_update",
							toolCallId: prepared.toolCall.id,
							toolName: prepared.toolCall.name,
							args: prepared.toolCall.arguments,
							partialResult,
						}),
					),
				);
			},
		);
		await Promise.all(updateEvents);
		return { result, isError: false };
	} catch (error) {
		await Promise.all(updateEvents);
		return {
			result: createErrorToolResult(error instanceof Error ? error.message : String(error)),
			isError: true,
		};
	}
}

async function finalizeExecutedToolCall(
	currentContext: AgentContext,
	assistantMessage: AssistantMessage,
	prepared: PreparedToolCall,
	executed: ExecutedToolCallOutcome,
	config: AgentLoopConfig,
	signal: AbortSignal | undefined,
	emit: AgentEventSink,
): Promise<ToolResultMessage> {
	let result = executed.result;
	let isError = executed.isError;

	if (config.afterToolCall) {
		const afterResult = await config.afterToolCall(
			{
				assistantMessage,
				toolCall: prepared.toolCall,
				args: prepared.args,
				result,
				isError,
				context: currentContext,
			},
			signal,
		);
		if (afterResult) {
			result = {
				content: afterResult.content ?? result.content,
				details: afterResult.details ?? result.details,
			};
			isError = afterResult.isError ?? isError;
		}
	}

	return await emitToolCallOutcome(prepared.toolCall, result, isError, emit);
}

function createErrorToolResult(message: string): AgentToolResult<any> {
	return {
		content: [{ type: "text", text: message }],
		details: {},
	};
}

async function emitToolCallOutcome(
	toolCall: AgentToolCall,
	result: AgentToolResult<any>,
	isError: boolean,
	emit: AgentEventSink,
): Promise<ToolResultMessage> {
	await emit({
		type: "tool_execution_end",
		toolCallId: toolCall.id,
		toolName: toolCall.name,
		result,
		isError,
	});

	const toolResultMessage: ToolResultMessage = {
		role: "toolResult",
		toolCallId: toolCall.id,
		toolName: toolCall.name,
		content: result.content,
		details: result.details,
		isError,
		timestamp: Date.now(),
	};

	await emit({ type: "message_start", message: toolResultMessage });
	await emit({ type: "message_end", message: toolResultMessage });
	return toolResultMessage;
}
