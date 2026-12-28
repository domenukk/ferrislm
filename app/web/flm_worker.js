// Dedicated Web Worker entrypoint for ferrisLM in-browser inference, OPFS storage & chat store (`L66.5`, `L181.C`).
// Delegates multi-tab leader election to `flm_worker_election.ts` and per-origin request isolation
// to `flm_worker_origin_router.ts`, shares the compiled `WebAssembly.Module` over a private
// `MessagePort` so the UI thread never re-downloads or re-compiles `flm_web_bg.wasm`, and routes
// out-of-band controls, `OpfsChatStore` RPCs, and engine streams through `flm-web`.
import init, {
  BrowserWorkerRuntime,
  flm_chat_store_dispatch_json,
  flm_hub_search_dispatch_json,
  flm_pump_shared_terminal_wakeups_json,
  flm_tick_shared_terminal_timers,
  flm_worker_control_signal_json,
} from "./pkg/flm_web.js";
import { WorkerLeaderCoordinator } from "./flm_worker_election.js";
import { OriginRequestRouter } from "./flm_worker_origin_router.js";
import {
  BROADCAST_CHANNEL_NAME,
  COORDINATION_CHANNEL_NAME,
  COORD_KIND_ELECTION_PROBE,
  COORD_KIND_FORWARD_REQUEST,
  COORD_KIND_FORWARD_RESPONSE,
  COORD_KIND_LEADER_HEARTBEAT,
  DIAGNOSTIC_REQUEST_ID,
  FINISH_REASON_ABORT,
  FOLLOWER_ORIGIN_PREFIX,
  JS_TYPE,
  ORIGIN_BUS,
  ORIGIN_LOCAL,
  REQ_TYPE_ABORT,
  RESP_TYPE_FINISH,
  RESP_TYPE_INIT_RESULT,
  RESP_TYPE_TRAJECTORY_WAKEUP_ENQUEUED,
  UI_BRIDGE_READY_TIMEOUT_MS,
  WASM_BINARY_PATH,
  WASM_CACHE_KEY_PREFIX,
  WASM_CACHE_NAME,
  WASM_META_PATH,
  WORKER_LOG_PREFIX,
  createWorkerInstanceId,
  formatErrorDetail,
  isBusForwardedRequest,
  isChatStoreAsyncRequest,
  isFunction,
  isHubSearchRequest,
  isOutOfBandControlOrTerminalRequest,
  isRecordObject,
  isString,
  isWasmModulePortHandshake,
  isWasmModulePortReady,
  tryParseJsonObject,
} from "./flm_worker_protocol.js";
const WORKER_EVENT = {
  ERROR: "error",
  UNHANDLED_REJECTION: "unhandledrejection",
};
const UNCAUGHT_FAILURE_LABEL = {
  ERROR: "uncaught error",
  UNHANDLED_REJECTION: "unhandled rejection",
};
const INIT_BROADCAST = {
  ALL_FOLLOWERS: "*",
  EXCLUDE_PREFIX: "*!:",
};
const WORKER_ID = createWorkerInstanceId();
const bus = new BroadcastChannel(BROADCAST_CHANNEL_NAME);
const coordBus = new BroadcastChannel(COORDINATION_CHANNEL_NAME);
let runtime = null;
let initPromise = null;
let compiledWasmModule = null;
let compiledModulePromise = null;
const pendingModulePorts = [];
const pendingUiBridgeAcks = [];
function sendCompiledModuleAndTrackAck(port, mod) {
  const ackPromise = new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) {
        return;
      }
      settled = true;
      globalThis.clearTimeout(timer);
      port.onmessage = null;
      port.close();
      resolve();
    };
    const timer = globalThis.setTimeout(finish, UI_BRIDGE_READY_TIMEOUT_MS);
    port.onmessage = (ev) => {
      if (isWasmModulePortReady(ev.data)) {
        finish();
      }
    };
    try {
      port.postMessage({ module: mod });
    } catch (err) {
      console.warn(
        `${WORKER_LOG_PREFIX} Failed posting compiled WebAssembly.Module to UI port:`,
        err,
      );
      finish();
    }
  });
  const tracked = ackPromise.finally(() => {
    const idx = pendingUiBridgeAcks.indexOf(tracked);
    if (idx >= 0) {
      pendingUiBridgeAcks.splice(idx, 1);
    }
  });
  pendingUiBridgeAcks.push(tracked);
}
async function waitForBoundUiBridgesReady() {
  while (pendingUiBridgeAcks.length > 0) {
    await Promise.all([...pendingUiBridgeAcks]);
  }
}
let dispatchChain = Promise.resolve();
let chatStoreChain = Promise.resolve();
let activeInternalRequestId = DIAGNOSTIC_REQUEST_ID;
const directMainThreadSink = (payloadWithSeq) => {
  self.postMessage(payloadWithSeq);
};
const broadcastBusSink = (payloadWithSeq) => {
  bus.postMessage(payloadWithSeq);
};
let activeSink = directMainThreadSink;
function flushCompiledModulePorts(mod) {
  while (pendingModulePorts.length > 0) {
    const port = pendingModulePorts.shift();
    if (port === undefined) {
      continue;
    }
    sendCompiledModuleAndTrackAck(port, mod);
  }
}
function failPendingModulePorts(err) {
  const detail = formatErrorDetail(err);
  while (pendingModulePorts.length > 0) {
    const port = pendingModulePorts.shift();
    if (port === undefined) {
      continue;
    }
    try {
      port.postMessage({ error: detail });
    } catch (postErr) {
      console.warn(`${WORKER_LOG_PREFIX} Failed posting WASM compile error to UI port:`, postErr);
    } finally {
      port.close();
    }
  }
}
const SHA256_HEX_PATTERN = /^[0-9a-f]{64}$/i;
async function fetchWasmSha256() {
  try {
    const resp = await fetch(WASM_META_PATH, { cache: "no-cache" });
    if (!resp.ok) {
      return null;
    }
    const parsed = await resp.json();
    if (!isRecordObject(parsed) || !isString(parsed.wasm_sha256)) {
      return null;
    }
    const sha = parsed.wasm_sha256.trim().toLowerCase();
    return SHA256_HEX_PATTERN.test(sha) ? sha : null;
  } catch (err) {
    console.debug(`${WORKER_LOG_PREFIX} Skipping ${WASM_META_PATH} cache lookup:`, err);
    return null;
  }
}
async function openWasmCache() {
  if (typeof caches === JS_TYPE.UNDEFINED || !isFunction(caches.open)) {
    return null;
  }
  try {
    return await caches.open(WASM_CACHE_NAME);
  } catch (err) {
    console.warn(`${WORKER_LOG_PREFIX} Unable to open WASM CacheStorage:`, err);
    return null;
  }
}
async function storeAndPruneWasmCache(cache, cacheKey, responseClone) {
  try {
    await cache.put(cacheKey, responseClone);
    const keepUrl = new URL(cacheKey, self.location.href).href;
    const keys = await cache.keys();
    for (const req of keys) {
      if (req.url !== keepUrl) {
        await cache.delete(req);
      }
    }
  } catch (err) {
    console.warn(`${WORKER_LOG_PREFIX} Failed caching WASM binary:`, err);
  }
}
async function fetchWasmResponse() {
  const sha = await fetchWasmSha256();
  const cache = sha !== null ? await openWasmCache() : null;
  const cacheKey = sha !== null ? `${WASM_CACHE_KEY_PREFIX}${sha}` : null;
  if (cache !== null && cacheKey !== null) {
    try {
      const cached = await cache.match(cacheKey);
      if (cached !== undefined && cached.ok) {
        return cached;
      }
    } catch (err) {
      console.warn(`${WORKER_LOG_PREFIX} WASM CacheStorage read failed:`, err);
    }
  }
  const resp =
    sha !== null
      ? await fetch(WASM_BINARY_PATH, { cache: "no-cache" })
      : await fetch(WASM_BINARY_PATH);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${WASM_BINARY_PATH}: HTTP ${resp.status}`);
  }
  if (cache !== null && cacheKey !== null) {
    void storeAndPruneWasmCache(cache, cacheKey, resp.clone());
  }
  return resp;
}
async function loadAndCompileWasmModule() {
  if (compiledWasmModule !== null) {
    return compiledWasmModule;
  }
  if (typeof fetch !== JS_TYPE.FUNCTION || typeof WebAssembly === JS_TYPE.UNDEFINED) {
    return null;
  }
  if (compiledModulePromise === null) {
    compiledModulePromise = (async () => {
      const resp = await fetchWasmResponse();
      const fallbackResp = isFunction(WebAssembly.compileStreaming) ? resp.clone() : null;
      if (isFunction(WebAssembly.compileStreaming)) {
        try {
          const streamed = await WebAssembly.compileStreaming(Promise.resolve(resp));
          void fallbackResp?.body?.cancel().catch((cancelErr) => {
            console.debug(`${WORKER_LOG_PREFIX} Fallback WASM stream cancel warning:`, cancelErr);
          });
          compiledWasmModule = streamed;
          flushCompiledModulePorts(streamed);
          return streamed;
        } catch (streamErr) {
          console.warn(
            `${WORKER_LOG_PREFIX} compileStreaming failed, retrying with ArrayBuffer compile:`,
            streamErr,
          );
        }
      }
      const bytes = await (fallbackResp ?? resp).arrayBuffer();
      const compiled = await WebAssembly.compile(bytes);
      compiledWasmModule = compiled;
      flushCompiledModulePorts(compiled);
      return compiled;
    })().catch((err) => {
      compiledModulePromise = null;
      throw err;
    });
  }
  return compiledModulePromise;
}
async function ensureRuntimeInitialized() {
  if (runtime !== null) {
    return runtime;
  }
  if (initPromise === null) {
    initPromise = (async () => {
      const precompiled = await loadAndCompileWasmModule();
      await init({ module_or_path: precompiled ?? WASM_BINARY_PATH });
      runtime = new BrowserWorkerRuntime();
      return runtime;
    })().catch((err) => {
      initPromise = null;
      throw err;
    });
  }
  return initPromise;
}
function handleWasmModulePortBind(port) {
  if (compiledWasmModule !== null) {
    sendCompiledModuleAndTrackAck(port, compiledWasmModule);
    return;
  }
  pendingModulePorts.push(port);
  loadAndCompileWasmModule().catch((err) => {
    console.warn(`${WORKER_LOG_PREFIX} Background WASM compilation for UI bridge failed:`, err);
    failPendingModulePorts(err);
  });
}
const coordinator = new WorkerLeaderCoordinator(
  WORKER_ID,
  coordBus,
  directMainThreadSink,
  ensureRuntimeInitialized,
);
const originRouter = new OriginRequestRouter(
  WORKER_ID,
  (payload) => coordinator.attachEventSeq(payload),
  directMainThreadSink,
);
function makeForwardedFollowerSink(targetWorkerId) {
  return (payloadWithSeq) => {
    const relayMsg = {
      kind: COORD_KIND_FORWARD_RESPONSE,
      leader_id: WORKER_ID,
      target_worker_id: targetWorkerId,
      raw_response_json: payloadWithSeq,
    };
    coordBus.postMessage(relayMsg);
  };
}
function broadcastEngineInitialized(originKey, modelName) {
  const notifyPayload = coordinator.attachEventSeq({
    type: RESP_TYPE_INIT_RESULT,
    success: true,
    ...(modelName !== undefined ? { model_name: modelName } : {}),
  });
  if (originKey !== ORIGIN_LOCAL) {
    directMainThreadSink(notifyPayload);
  }
  const targetWorkerId = originKey.startsWith(FOLLOWER_ORIGIN_PREFIX)
    ? `${INIT_BROADCAST.EXCLUDE_PREFIX}${originKey.slice(FOLLOWER_ORIGIN_PREFIX.length)}`
    : INIT_BROADCAST.ALL_FOLLOWERS;
  const relayMsg = {
    kind: COORD_KIND_FORWARD_RESPONSE,
    leader_id: WORKER_ID,
    target_worker_id: targetWorkerId,
    raw_response_json: notifyPayload,
  };
  coordBus.postMessage(relayMsg);
}
function wrapSinkWithInitBroadcast(originKey, baseSink) {
  return (payloadWithSeq) => {
    baseSink(payloadWithSeq);
    if (!payloadWithSeq.includes(RESP_TYPE_INIT_RESULT)) {
      return;
    }
    const parsed = tryParseJsonObject(
      payloadWithSeq,
      "Failed to inspect worker response for init_result broadcast",
    );
    if (parsed !== null && parsed.type === RESP_TYPE_INIT_RESULT && parsed.success === true) {
      const modelName =
        isString(parsed.model_name) && parsed.model_name.length > 0 ? parsed.model_name : undefined;
      broadcastEngineInitialized(originKey, modelName);
    }
  };
}
function reportUncaughtWorkerFailure(label, msg) {
  console.error(`${WORKER_LOG_PREFIX} ${label}:`, msg);
  if (activeInternalRequestId !== DIAGNOSTIC_REQUEST_ID) {
    coordinator.emitDiagnosticErrorToSink(
      activeInternalRequestId,
      `Worker ${label}: ${msg}`,
      activeSink,
    );
  }
}
self.addEventListener(WORKER_EVENT.ERROR, (event) => {
  const errObj = event.error;
  const msg = errObj instanceof Error ? formatErrorDetail(errObj) : event.message;
  reportUncaughtWorkerFailure(UNCAUGHT_FAILURE_LABEL.ERROR, msg);
});
self.addEventListener(WORKER_EVENT.UNHANDLED_REJECTION, (event) => {
  reportUncaughtWorkerFailure(
    UNCAUGHT_FAILURE_LABEL.UNHANDLED_REJECTION,
    formatErrorDetail(event.reason),
  );
});
function enqueueHubSearchDispatch(prepared) {
  if (prepared.activeEntry !== null) {
    prepared.activeEntry.dispatchedToRust = true;
  }
  void (async () => {
    try {
      await ensureRuntimeInitialized();
      if (prepared.activeEntry?.abortedBeforeStart) {
        return;
      }
      const respJson = await flm_hub_search_dispatch_json(prepared.rewrittenJson);
      await waitForBoundUiBridgesReady();
      if (respJson.length > 0) {
        prepared.scopedSink(respJson);
      }
    } catch (err) {
      coordinator.emitDiagnosticErrorToSink(
        prepared.internalReqId,
        formatErrorDetail(err),
        prepared.scopedSink,
      );
    } finally {
      prepared.cleanupOnSettle();
    }
  })();
}
function enqueueChatStoreDispatch(prepared) {
  chatStoreChain = chatStoreChain.then(async () => {
    try {
      await ensureRuntimeInitialized();
      const respJson = await flm_chat_store_dispatch_json(prepared.rewrittenJson);
      await waitForBoundUiBridgesReady();
      if (respJson.length > 0) {
        prepared.scopedSink(respJson);
      }
    } catch (err) {
      coordinator.emitDiagnosticErrorToSink(
        prepared.internalReqId,
        formatErrorDetail(err),
        prepared.scopedSink,
      );
    } finally {
      prepared.cleanupOnSettle();
    }
  });
}
function enqueueOnDispatchChain(prepared) {
  dispatchChain = dispatchChain.then(async () => {
    if (prepared.activeEntry?.abortedBeforeStart) {
      prepared.cleanupOnSettle();
      return;
    }
    activeInternalRequestId = prepared.internalReqId;
    activeSink = prepared.scopedSink;
    try {
      const rt = await ensureRuntimeInitialized();
      if (prepared.activeEntry?.abortedBeforeStart) {
        return;
      }
      if (prepared.activeEntry !== null) {
        prepared.activeEntry.dispatchedToRust = true;
      }
      await rt.handle_message_json(prepared.rewrittenJson, prepared.scopedSink);
    } catch (err) {
      coordinator.emitDiagnosticErrorToSink(
        prepared.internalReqId,
        formatErrorDetail(err),
        prepared.scopedSink,
      );
    } finally {
      activeInternalRequestId = DIAGNOSTIC_REQUEST_ID;
      prepared.cleanupOnSettle();
    }
  });
}
function enqueueLeaderRequest(reqJson, originKey, baseSink, preParsed) {
  const prepared = originRouter.prepareDispatch(
    reqJson,
    originKey,
    wrapSinkWithInitBroadcast(originKey, baseSink),
    preParsed,
  );
  if (prepared.shouldDrop) {
    return;
  }
  if (
    prepared.parsedObj?.type === REQ_TYPE_ABORT &&
    prepared.activeEntry !== null &&
    !prepared.activeEntry.dispatchedToRust
  ) {
    const target = prepared.activeEntry;
    target.abortedBeforeStart = true;
    prepared.emitStructured({
      type: RESP_TYPE_FINISH,
      request_id: target.internalRequestId,
      reason: FINISH_REASON_ABORT,
    });
    originRouter.removeActiveEntry(target);
    return;
  }
  if (isOutOfBandControlOrTerminalRequest(prepared.parsedObj)) {
    ensureRuntimeInitialized()
      .then(() => {
        if (isFunction(flm_worker_control_signal_json)) {
          const syncResp = flm_worker_control_signal_json(prepared.rewrittenJson);
          if (isString(syncResp)) {
            if (syncResp.length > 0) {
              prepared.scopedSink(syncResp);
            }
            if (prepared.parsedObj?.type !== REQ_TYPE_ABORT) {
              prepared.cleanupOnSettle();
            }
            return;
          }
        }
        enqueueOnDispatchChain(prepared);
      })
      .catch((err) => {
        coordinator.emitDiagnosticErrorToSink(
          prepared.internalReqId,
          formatErrorDetail(err),
          prepared.scopedSink,
        );
        prepared.cleanupOnSettle();
      });
    return;
  }
  if (isHubSearchRequest(prepared.parsedObj) && isFunction(flm_hub_search_dispatch_json)) {
    enqueueHubSearchDispatch(prepared);
    return;
  }
  if (isChatStoreAsyncRequest(prepared.parsedObj) && isFunction(flm_chat_store_dispatch_json)) {
    enqueueChatStoreDispatch(prepared);
    return;
  }
  enqueueOnDispatchChain(prepared);
}
self.onmessage = (event) => {
  if (isWasmModulePortHandshake(event.data)) {
    const modulePort = Array.isArray(event.ports) ? event.ports[0] : undefined;
    if (modulePort !== undefined) {
      handleWasmModulePortBind(modulePort);
      return;
    }
  }
  const raw = isString(event.data) ? event.data : JSON.stringify(event.data);
  coordinator
    .waitForElectionSettled()
    .then(() => {
      if (coordinator.isLeader) {
        enqueueLeaderRequest(raw, ORIGIN_LOCAL, directMainThreadSink);
      } else {
        coordinator.recordPendingForwardedRequest(raw);
        const forwardMsg = {
          kind: COORD_KIND_FORWARD_REQUEST,
          origin_worker_id: WORKER_ID,
          raw_request_json: raw,
        };
        coordBus.postMessage(forwardMsg);
      }
    })
    .catch((err) => {
      console.error(`${WORKER_LOG_PREFIX} Failed to route incoming worker message:`, err);
    });
};
coordBus.onmessage = (event) => {
  const data = event.data;
  if (!isRecordObject(data)) {
    return;
  }
  const msg = data;
  switch (msg.kind) {
    case COORD_KIND_ELECTION_PROBE: {
      if (isString(msg.worker_id)) {
        coordinator.handleElectionProbe(msg.worker_id);
      }
      break;
    }
    case COORD_KIND_LEADER_HEARTBEAT: {
      coordinator.handleLeaderHeartbeat(msg.leader_id, msg.next_event_seq, Boolean(msg.failover));
      break;
    }
    case COORD_KIND_FORWARD_REQUEST: {
      const originWorkerId = msg.origin_worker_id;
      const rawRequestJson = msg.raw_request_json;
      if (isString(originWorkerId) && isString(rawRequestJson)) {
        coordinator
          .waitForElectionSettled()
          .then(() => {
            if (coordinator.isLeader) {
              enqueueLeaderRequest(
                rawRequestJson,
                `${FOLLOWER_ORIGIN_PREFIX}${originWorkerId}`,
                makeForwardedFollowerSink(originWorkerId),
              );
            }
          })
          .catch((err) => {
            console.error(
              `${WORKER_LOG_PREFIX} Failed to dispatch forwarded follower request:`,
              err,
            );
          });
      }
      break;
    }
    case COORD_KIND_FORWARD_RESPONSE: {
      if (isString(msg.raw_response_json) && isString(msg.target_worker_id)) {
        coordinator.handleForwardedResponse(
          msg.raw_response_json,
          msg.leader_id,
          msg.target_worker_id,
        );
        if (!coordinator.isLeader) {
          const isBroadcastForFollower =
            msg.target_worker_id === INIT_BROADCAST.ALL_FOLLOWERS ||
            (msg.target_worker_id.startsWith(INIT_BROADCAST.EXCLUDE_PREFIX) &&
              msg.target_worker_id.slice(INIT_BROADCAST.EXCLUDE_PREFIX.length) !== WORKER_ID);
          if (isBroadcastForFollower) {
            directMainThreadSink(msg.raw_response_json);
          }
        }
      }
      break;
    }
    default:
      break;
  }
};
bus.onmessage = (event) => {
  const raw = isString(event.data) ? event.data : JSON.stringify(event.data);
  const parsed = tryParseJsonObject(raw, "Ignoring non-JSON BroadcastChannel payload");
  if (parsed === null) {
    return;
  }
  coordinator.observeEventSeq(parsed._event_seq);
  if (!isBusForwardedRequest(parsed)) {
    return;
  }
  coordinator
    .waitForElectionSettled()
    .then(() => {
      if (coordinator.isLeader) {
        enqueueLeaderRequest(raw, ORIGIN_BUS, broadcastBusSink, parsed);
      }
    })
    .catch((err) => {
      console.error(`${WORKER_LOG_PREFIX} BroadcastChannel dispatch failure:`, err);
    });
};
function broadcastTrajectoryWakeup(enqueuedTurns) {
  const leaderPayload = coordinator.attachEventSeq({
    type: RESP_TYPE_TRAJECTORY_WAKEUP_ENQUEUED,
    is_leader: true,
    enqueued_turns: enqueuedTurns,
  });
  directMainThreadSink(leaderPayload);
  const followerPayload = coordinator.attachEventSeq({
    type: RESP_TYPE_TRAJECTORY_WAKEUP_ENQUEUED,
    is_leader: false,
    enqueued_turns: enqueuedTurns,
  });
  const relayMsg = {
    kind: COORD_KIND_FORWARD_RESPONSE,
    leader_id: WORKER_ID,
    target_worker_id: INIT_BROADCAST.ALL_FOLLOWERS,
    raw_response_json: followerPayload,
  };
  coordBus.postMessage(relayMsg);
}
const IDLE_TIMER_POLL_INTERVAL_MS = 1000;
let idleWakeupPumpInFlight = false;
globalThis.setInterval(() => {
  if (
    runtime === null ||
    !coordinator.isLeader ||
    activeInternalRequestId !== DIAGNOSTIC_REQUEST_ID ||
    idleWakeupPumpInFlight
  ) {
    return;
  }
  if (isFunction(flm_pump_shared_terminal_wakeups_json)) {
    idleWakeupPumpInFlight = true;
    flm_pump_shared_terminal_wakeups_json()
      .then((rawJson) => {
        const parsed = tryParseJsonObject(
          rawJson,
          "Failed to decode trajectory wakeup pump response",
        );
        if (
          parsed !== null &&
          parsed.type === RESP_TYPE_TRAJECTORY_WAKEUP_ENQUEUED &&
          Array.isArray(parsed.enqueued_turns) &&
          parsed.enqueued_turns.length > 0
        ) {
          broadcastTrajectoryWakeup(parsed.enqueued_turns);
        }
      })
      .catch((err) => {
        console.warn(`${WORKER_LOG_PREFIX} Idle trajectory wakeup pump failed:`, err);
      })
      .finally(() => {
        idleWakeupPumpInFlight = false;
      });
    return;
  }
  if (!isFunction(flm_tick_shared_terminal_timers)) {
    return;
  }
  try {
    flm_tick_shared_terminal_timers();
  } catch (err) {
    console.warn(`${WORKER_LOG_PREFIX} Idle timer tick failed:`, err);
  }
}, IDLE_TIMER_POLL_INTERVAL_MS);
coordinator.startElection();
