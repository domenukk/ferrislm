// Strongly-typed protocol constants, wire interfaces, and request classifiers for the ferrisLM
// Dedicated Web Worker (`app/web/flm_worker.ts`, `L181.C`).

export interface FlmWorkerRequest {
  _event_seq?: number;
  request_id?: number;
  target_request_id?: number;
  turn_id?: string;
  session_id?: string;
  origin_id?: string;
  type?: string;
  control_op?: string;
  op?: string;
  text?: string;
  [key: string]: unknown;
}

export interface FlmTrajectoryWakeupPumpResponse {
  type?: string;
  has_session_wakeups?: boolean;
  enqueued_turns?: unknown[];
}

export interface FlmWorkerResponse {
  _event_seq?: number;
  type?: string;
  request_id?: number;
  turn_id?: string;
  paused?: boolean;
  reason?: string;
  error?: string;
  success?: boolean;
  model_name?: string;
  [key: string]: unknown;
}

export const JS_TYPE = {
  STRING: "string",
  NUMBER: "number",
  OBJECT: "object",
  FUNCTION: "function",
  UNDEFINED: "undefined",
} as const;

export type JsTypeTag = (typeof JS_TYPE)[keyof typeof JS_TYPE];

export type LeaderCoordMessage =
  | { kind: typeof COORD_KIND_ELECTION_PROBE; worker_id: string }
  | {
      kind: typeof COORD_KIND_LEADER_HEARTBEAT;
      leader_id: string;
      next_event_seq: number;
      failover?: boolean;
    }
  | {
      kind: typeof COORD_KIND_FORWARD_REQUEST;
      origin_worker_id: string;
      raw_request_json: string;
    }
  | {
      kind: typeof COORD_KIND_FORWARD_RESPONSE;
      leader_id?: string;
      target_worker_id: string;
      raw_response_json: string;
    };

export interface WasmModulePortHandshake {
  kind: typeof WASM_MODULE_PORT_HANDSHAKE_KIND;
}

export interface WasmModulePortReady {
  kind: typeof WASM_MODULE_PORT_READY_KIND;
}

export type ResponseSink = (payloadWithSeq: string) => void;
export type StructuredResponseSink = (record: FlmWorkerResponse) => void;

export interface ActiveOriginRequest {
  originKey: string;
  clientRequestId: number;
  internalRequestId: number;
  isStreaming: boolean;
  dispatchedToRust: boolean;
  abortedBeforeStart: boolean;
}

export interface PendingForwardedEntry {
  reqId: number;
  type: string | undefined;
}

export interface PreparedLeaderDispatch {
  shouldDrop: boolean;
  rewrittenJson: string;
  parsedObj: FlmWorkerRequest | null;
  internalReqId: number;
  activeEntry: ActiveOriginRequest | null;
  scopedSink: ResponseSink;
  emitStructured: StructuredResponseSink;
  cleanupOnSettle: () => void;
}

export const WORKER_LOG_PREFIX = "[flm_worker]";
export const LEADER_LOCK_NAME = "ferrislm_gpu_engine_leader";
export const BROADCAST_CHANNEL_NAME = "ferrislm_engine_rpc_bus";
export const COORDINATION_CHANNEL_NAME = "ferrislm_engine_leader_coord";
export const WASM_BINARY_PATH = "./pkg/flm_web_bg.wasm";
export const WASM_META_PATH = "./pkg/flm_web_meta.json";
export const WASM_CACHE_NAME = "flm-wasm-v1";
export const WASM_CACHE_KEY_PREFIX = "./pkg/flm_web_bg.wasm?v=";
export const WASM_MODULE_PORT_HANDSHAKE_KIND = "__flm_bind_wasm_module_port";
export const WASM_MODULE_PORT_READY_KIND = "__flm_wasm_module_ready";
export const UI_BRIDGE_READY_TIMEOUT_MS = 1000;
export const LOCK_MODE_EXCLUSIVE: LockMode = "exclusive";

export const COORD_KIND_ELECTION_PROBE = "election_probe" as const;
export const COORD_KIND_LEADER_HEARTBEAT = "leader_heartbeat" as const;
export const COORD_KIND_FORWARD_REQUEST = "forward_request" as const;
export const COORD_KIND_FORWARD_RESPONSE = "forward_response" as const;

export const ORIGIN_LOCAL = "local";
export const ORIGIN_BUS = "bus";
export const FOLLOWER_ORIGIN_PREFIX = "follower:";
export const ORIGIN_KEY_SEPARATOR = "\0";
export const SESSION_NAMESPACE_SEPARATOR = ":";
export const ORIGIN_TURN_NAMESPACE_PREFIX = "__flm_origin_turn__:";
export const TURN_ID_NUMERIC_PREFIX = "turn_";
export const WORKER_FALLBACK_ID_PREFIX = "w-";
export const LEADER_FAILOVER_ORPHAN_ERROR_MESSAGE =
  "Leader tab closed during active request; please retry.";

export const DIAGNOSTIC_REQUEST_ID = 0;
export const INITIAL_INTERNAL_REQUEST_ID = 1;
export const EVENT_SEQ_EPOCH_MULTIPLIER = 1000;
export const MIN_INITIAL_EVENT_SEQ = 1;
export const EVENT_SEQ_SAFE_HEADROOM = 1_000_000_000;
export const MAX_PENDING_FORWARDED_REQUESTS = 256;
export const MAX_PRE_CONTROL_ENTRIES = 128;
export const SYNTHETIC_REQUESTLESS_KEY_INIT = -1;
export const SYNTHETIC_REQUESTLESS_KEY_PROBE = -2;

export const FALLBACK_ELECTION_WINDOW_MS = 40;
export const FALLBACK_HEARTBEAT_INTERVAL_MS = 1500;
export const FALLBACK_LEADER_STALE_MS = 4500;

const HEX_RADIX = 16;
const HEX_PAD_CHAR = "0";
const TIMESTAMP_HEX_PAD_LEN = 12;
const RANDOM_HEX_PAD_LEN = 8;
const RANDOM_UINT32_RANGE = 0xffffffff;
const NUMERIC_TURN_ID_PATTERN = /^turn_(\d+)$/;
export const EMPTY_STRING = "";

export const REQ_TYPE_INITIALIZE = "initialize";
export const REQ_TYPE_GENERATE = "generate";
export const REQ_TYPE_ABORT = "abort";
export const REQ_TYPE_PROBE = "probe";
export const REQ_TYPE_DOWNLOAD_HF_MODEL = "download_hf_model";
export const REQ_TYPE_LIST_CACHED_OPFS_MODELS = "list_cached_opfs_models";
export const REQ_TYPE_DELETE_OPFS_MODEL = "delete_opfs_model";
export const REQ_TYPE_RENDER_MARKDOWN = "render_markdown";
export const REQ_TYPE_RENDER_MARKDOWN_AST = "render_markdown_ast";
export const REQ_TYPE_RENDER_HIGHLIGHTED_CODE = "render_highlighted_code";
export const REQ_TYPE_CONFIG_SNAPSHOT = "config_snapshot";
export const REQ_TYPE_CONFIG_APPLY_KEY_VALUES = "config_apply_key_values";
export const REQ_TYPE_SEARCH_HUB_MODELS = "search_hub_models";

export const REQ_TYPE_PARSE_DEEPLINK = "parse_deeplink";
export const REQ_TYPE_PARSE_TURN_ROUTING_DIRECTIVE = "parse_turn_routing_directive";
export const REQ_TYPE_SLASH_COMMAND = "slash_command";
export const REQ_TYPE_EVALUATE_MODEL_FITNESS = "evaluate_model_fitness";
export const REQ_TYPE_RECOMMEND_MODELS_FOR_RAM_BYTES = "recommend_models_for_ram_bytes";
export const REQ_TYPE_INSPECT_CONTEXT_REPORT = "inspect_context_report";
export const REQ_TYPE_INSPECT_CONTEXT_DRILLDOWN = "inspect_context_drilldown";
export const REQ_TYPE_TOOL_CALL = "tool_call";
export const REQ_TYPE_RUN_SCRIPT = "run_script";
export const REQ_TYPE_TERMINAL_EXEC = "terminal_exec";
export const REQ_TYPE_COUNT_TOKENS = "count_tokens";
export const REQ_TYPE_WORKSPACE_ROOTS = "workspace_roots";
export const REQ_TYPE_WORKSPACE_LIST_DIR = "workspace_list_dir";
export const REQ_TYPE_WORKSPACE_READ_FILE = "workspace_read_file";
export const REQ_TYPE_WORKSPACE_WRITE_FILE = "workspace_write_file";

export const CONTROL_OP_PAUSE_TURN = "pause_turn";
export const CONTROL_OP_RESUME_TURN = "resume_turn";
export const CONTROL_OP_QUERY_TURN_PAUSED = "query_turn_paused";

export const CHAT_STORE_OP_LOAD = "chat_store_load";
export const CHAT_STORE_OP_LOAD_LEGACY = "load_chat_store_snapshot";
export const CHAT_STORE_OP_SAVE = "chat_store_save";
export const CHAT_STORE_OP_SAVE_LEGACY = "save_chat_store_snapshot";
export const CHAT_STORE_OP_UPSERT = "chat_store_upsert";
export const CHAT_STORE_OP_UPSERT_LEGACY = "upsert_conversation";
export const CHAT_STORE_OP_DELETE = "chat_store_delete";
export const CHAT_STORE_OP_DELETE_LEGACY = "delete_conversation";
export const CHAT_STORE_OP_LIST = "chat_store_list";
export const CHAT_STORE_OP_GET = "chat_store_get";
export const CHAT_STORE_OP_PUT_SESSION = "chat_store_put_session";
export const CHAT_STORE_OP_ENQUEUE_TURN = "chat_store_enqueue_turn";
export const CHAT_STORE_OP_DEQUEUE_TURN = "chat_store_dequeue_turn";

export const RESP_TYPE_TOKEN_CHUNK = "token_chunk";
export const RESP_TYPE_TOOL_CALLS = "tool_calls";
export const RESP_TYPE_DOWNLOAD_PROGRESS = "download_progress";
export const RESP_TYPE_TURN_PAUSE_STATE = "turn_pause_state";
export const RESP_TYPE_FINISH = "finish";
export const RESP_TYPE_ERROR = "error";
export const RESP_TYPE_INIT_RESULT = "init_result";
export const RESP_TYPE_PROBE_RESULT = "probe_result";
export const RESP_TYPE_TRAJECTORY_WAKEUP_ENQUEUED = "trajectory_wakeup_enqueued";
export const FINISH_REASON_ABORT = "abort";

export const OUT_OF_BAND_REQUEST_TYPES = [
  REQ_TYPE_ABORT,
  REQ_TYPE_PARSE_DEEPLINK,
  REQ_TYPE_PARSE_TURN_ROUTING_DIRECTIVE,
  REQ_TYPE_SLASH_COMMAND,
  REQ_TYPE_EVALUATE_MODEL_FITNESS,
  REQ_TYPE_RECOMMEND_MODELS_FOR_RAM_BYTES,
  REQ_TYPE_INSPECT_CONTEXT_REPORT,
  REQ_TYPE_INSPECT_CONTEXT_DRILLDOWN,
  REQ_TYPE_TOOL_CALL,
  REQ_TYPE_RUN_SCRIPT,
  REQ_TYPE_TERMINAL_EXEC,
  REQ_TYPE_COUNT_TOKENS,
  REQ_TYPE_WORKSPACE_ROOTS,
  REQ_TYPE_WORKSPACE_LIST_DIR,
  REQ_TYPE_WORKSPACE_READ_FILE,
  REQ_TYPE_WORKSPACE_WRITE_FILE,
] as const;

export type OutOfBandRequestType = (typeof OUT_OF_BAND_REQUEST_TYPES)[number];

export const OUT_OF_BAND_CONTROL_OPS = [
  CONTROL_OP_PAUSE_TURN,
  CONTROL_OP_RESUME_TURN,
  CONTROL_OP_QUERY_TURN_PAUSED,
] as const;

export type ControlOp = (typeof OUT_OF_BAND_CONTROL_OPS)[number];
export type PauseOrResumeControlOp = typeof CONTROL_OP_PAUSE_TURN | typeof CONTROL_OP_RESUME_TURN;

export const CHAT_STORE_ASYNC_OPS = [
  CHAT_STORE_OP_LOAD,
  CHAT_STORE_OP_LOAD_LEGACY,
  CHAT_STORE_OP_SAVE,
  CHAT_STORE_OP_SAVE_LEGACY,
  CHAT_STORE_OP_UPSERT,
  CHAT_STORE_OP_UPSERT_LEGACY,
  CHAT_STORE_OP_DELETE,
  CHAT_STORE_OP_DELETE_LEGACY,
  CHAT_STORE_OP_LIST,
  CHAT_STORE_OP_GET,
  CHAT_STORE_OP_PUT_SESSION,
  CHAT_STORE_OP_ENQUEUE_TURN,
  CHAT_STORE_OP_DEQUEUE_TURN,
] as const;

export type ChatStoreAsyncOp = (typeof CHAT_STORE_ASYNC_OPS)[number];

export const BUS_FORWARDED_REQUEST_TYPES = [
  REQ_TYPE_INITIALIZE,
  REQ_TYPE_GENERATE,
  REQ_TYPE_PROBE,
  REQ_TYPE_DOWNLOAD_HF_MODEL,
  REQ_TYPE_LIST_CACHED_OPFS_MODELS,
  REQ_TYPE_DELETE_OPFS_MODEL,
  REQ_TYPE_RENDER_MARKDOWN,
  REQ_TYPE_RENDER_MARKDOWN_AST,
  REQ_TYPE_RENDER_HIGHLIGHTED_CODE,
  REQ_TYPE_CONFIG_SNAPSHOT,
  REQ_TYPE_CONFIG_APPLY_KEY_VALUES,
  REQ_TYPE_SEARCH_HUB_MODELS,
  ...CHAT_STORE_ASYNC_OPS,
  ...OUT_OF_BAND_REQUEST_TYPES,
] as const;

export type BusForwardedRequestType = (typeof BUS_FORWARDED_REQUEST_TYPES)[number];

const OUT_OF_BAND_REQUEST_TYPE_SET: ReadonlySet<string> = new Set(OUT_OF_BAND_REQUEST_TYPES);
const OUT_OF_BAND_CONTROL_OP_SET: ReadonlySet<string> = new Set(OUT_OF_BAND_CONTROL_OPS);
const CHAT_STORE_ASYNC_OP_SET: ReadonlySet<string> = new Set(CHAT_STORE_ASYNC_OPS);
const BUS_FORWARDED_REQUEST_TYPE_SET: ReadonlySet<string> = new Set(BUS_FORWARDED_REQUEST_TYPES);

export function isString(value: unknown): value is string {
  return typeof value === JS_TYPE.STRING;
}

export function isNumber(value: unknown): value is number {
  return typeof value === JS_TYPE.NUMBER;
}

export function isRecordObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === JS_TYPE.OBJECT && !Array.isArray(value);
}

export function isFunction(value: unknown): boolean {
  return typeof value === JS_TYPE.FUNCTION;
}

export function asOptionalString(value: unknown): string | undefined {
  return isString(value) ? value : undefined;
}

export function isControlOp(value: unknown): value is ControlOp {
  return isString(value) && OUT_OF_BAND_CONTROL_OP_SET.has(value);
}

export function createWorkerInstanceId(): string {
  if (typeof crypto !== JS_TYPE.UNDEFINED && isFunction(crypto.randomUUID)) {
    return crypto.randomUUID();
  }
  const ts = Date.now().toString(HEX_RADIX).padStart(TIMESTAMP_HEX_PAD_LEN, HEX_PAD_CHAR);
  const rand = Math.floor(Math.random() * RANDOM_UINT32_RANGE)
    .toString(HEX_RADIX)
    .padStart(RANDOM_HEX_PAD_LEN, HEX_PAD_CHAR);
  return `${WORKER_FALLBACK_ID_PREFIX}${ts}-${rand}`;
}

export function computeInitialEventSeq(): number {
  const candidate = Math.trunc(Date.now() * EVENT_SEQ_EPOCH_MULTIPLIER);
  if (
    Number.isSafeInteger(candidate) &&
    candidate >= MIN_INITIAL_EVENT_SEQ &&
    candidate < Number.MAX_SAFE_INTEGER - EVENT_SEQ_SAFE_HEADROOM
  ) {
    return candidate;
  }
  return MIN_INITIAL_EVENT_SEQ;
}

export function parsePositiveRequestId(val: unknown): number {
  return isNumber(val) && Number.isInteger(val) && val > 0 ? val : DIAGNOSTIC_REQUEST_ID;
}

export function parseNumericTurnId(turnId: unknown): number | null {
  if (!isString(turnId)) {
    return null;
  }
  const match = NUMERIC_TURN_ID_PATTERN.exec(turnId.trim());
  const parsed = match ? Number(match[1]) : DIAGNOSTIC_REQUEST_ID;
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : null;
}

export function formatErrorDetail(err: unknown): string {
  return err instanceof Error ? `${err.message}\n${err.stack ?? EMPTY_STRING}` : String(err);
}

export function tryParseJsonObject<T extends object>(rawJson: string, context: string): T | null {
  try {
    const parsed: unknown = JSON.parse(rawJson);
    if (isRecordObject(parsed)) {
      return parsed as T;
    }
  } catch (err: unknown) {
    console.warn(`${WORKER_LOG_PREFIX} ${context}:`, err);
  }
  return null;
}

export function isWasmModulePortHandshake(data: unknown): data is WasmModulePortHandshake {
  return isRecordObject(data) && data.kind === WASM_MODULE_PORT_HANDSHAKE_KIND;
}

export function isWasmModulePortReady(data: unknown): data is WasmModulePortReady {
  return isRecordObject(data) && data.kind === WASM_MODULE_PORT_READY_KIND;
}

export function isStreamingRequestType(reqType: string | undefined): boolean {
  return reqType === REQ_TYPE_GENERATE || reqType === REQ_TYPE_DOWNLOAD_HF_MODEL;
}

export function isOutOfBandControlOrTerminalRequest(parsed: FlmWorkerRequest | null): boolean {
  if (parsed === null) {
    return false;
  }
  const typeTag = asOptionalString(parsed.type) ?? asOptionalString(parsed.op);
  if (typeTag !== undefined && OUT_OF_BAND_REQUEST_TYPE_SET.has(typeTag)) {
    return true;
  }
  const controlTag = asOptionalString(parsed.control_op) ?? asOptionalString(parsed.type);
  return isControlOp(controlTag);
}

export function isChatStoreAsyncRequest(parsed: FlmWorkerRequest | null): boolean {
  if (parsed === null) {
    return false;
  }
  const tag = asOptionalString(parsed.type) ?? asOptionalString(parsed.control_op);
  return tag !== undefined && CHAT_STORE_ASYNC_OP_SET.has(tag);
}

export function isHubSearchRequest(parsed: FlmWorkerRequest | null): boolean {
  if (parsed === null) {
    return false;
  }
  const tag = asOptionalString(parsed.type) ?? asOptionalString(parsed.control_op);
  return tag === REQ_TYPE_SEARCH_HUB_MODELS;
}

export function isBusForwardedRequest(parsed: FlmWorkerRequest | null): boolean {
  if (parsed === null) {
    return false;
  }
  return (
    (isString(parsed.type) && BUS_FORWARDED_REQUEST_TYPE_SET.has(parsed.type)) ||
    isString(parsed.control_op)
  );
}
