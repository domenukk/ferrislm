// Leader-side per-origin `request_id`, `turn_id`, and `session_id` isolation router (`L181.C`).
// Preserves raw JSON without re-serializing when no envelope field requires origin rewriting,
// and restores client identifiers on outgoing responses without redundant stringify/parse bounces.

import {
  CONTROL_OP_PAUSE_TURN,
  CONTROL_OP_QUERY_TURN_PAUSED,
  CONTROL_OP_RESUME_TURN,
  DIAGNOSTIC_REQUEST_ID,
  EMPTY_STRING,
  FOLLOWER_ORIGIN_PREFIX,
  INITIAL_INTERNAL_REQUEST_ID,
  MAX_PRE_CONTROL_ENTRIES,
  ORIGIN_KEY_SEPARATOR,
  ORIGIN_LOCAL,
  ORIGIN_TURN_NAMESPACE_PREFIX,
  REQ_TYPE_ABORT,
  REQ_TYPE_GENERATE,
  REQ_TYPE_RENDER_MARKDOWN,
  REQ_TYPE_RENDER_MARKDOWN_AST,
  RESP_TYPE_DOWNLOAD_PROGRESS,
  RESP_TYPE_TOKEN_CHUNK,
  RESP_TYPE_TOOL_CALLS,
  RESP_TYPE_TURN_PAUSE_STATE,
  SESSION_NAMESPACE_SEPARATOR,
  TURN_ID_NUMERIC_PREFIX,
  asOptionalString,
  isControlOp,
  isNumber,
  isStreamingRequestType,
  isString,
  parseNumericTurnId,
  parsePositiveRequestId,
  tryParseJsonObject,
  type ActiveOriginRequest,
  type FlmWorkerRequest,
  type FlmWorkerResponse,
  type PauseOrResumeControlOp,
  type PreparedLeaderDispatch,
  type ResponseSink,
  type StructuredResponseSink,
} from "./flm_worker_protocol.js";

const NOOP_CLEANUP = (): void => {};

function makeOriginReqKey(originKey: string, clientRequestId: number): string {
  return `${originKey}${ORIGIN_KEY_SEPARATOR}${clientRequestId}`;
}

function createOriginRequest(
  originKey: string,
  clientRequestId: number,
  internalRequestId: number,
  isStreaming: boolean,
): ActiveOriginRequest {
  return {
    originKey,
    clientRequestId,
    internalRequestId,
    isStreaming,
    dispatchedToRust: false,
    abortedBeforeStart: false,
  };
}

export class OriginRequestRouter {
  private readonly workerId: string;
  private readonly attachEventSeq: (payload: string | FlmWorkerResponse) => string;
  private readonly fallbackSink: ResponseSink;

  private nextInternalRequestId: number = INITIAL_INTERNAL_REQUEST_ID;
  private readonly activeOriginToInternal = new Map<string, ActiveOriginRequest>();
  private readonly activeInternalToOrigin = new Map<number, ActiveOriginRequest>();
  private readonly preControlOriginToInternal = new Map<string, ActiveOriginRequest>();

  public constructor(
    workerId: string,
    attachEventSeq: (payload: string | FlmWorkerResponse) => string,
    fallbackSink: ResponseSink,
  ) {
    this.workerId = workerId;
    this.attachEventSeq = attachEventSeq;
    this.fallbackSink = fallbackSink;
  }

  public removeActiveEntry(entry: ActiveOriginRequest): void {
    const key = makeOriginReqKey(entry.originKey, entry.clientRequestId);
    if (this.activeOriginToInternal.get(key)?.internalRequestId === entry.internalRequestId) {
      this.activeOriginToInternal.delete(key);
    }
    this.activeInternalToOrigin.delete(entry.internalRequestId);
  }

  public prepareDispatch(
    reqJson: string,
    originKey: string,
    baseSink: ResponseSink,
    preParsed?: FlmWorkerRequest | null,
  ): PreparedLeaderDispatch {
    const parsedObj =
      preParsed !== undefined
        ? preParsed
        : tryParseJsonObject<FlmWorkerRequest>(reqJson, "Failed to parse incoming JSON request");
    if (parsedObj === null) {
      return this.makePassthroughDispatch(reqJson, baseSink);
    }

    const reqType = asOptionalString(parsedObj.type);
    const controlOp = isString(parsedObj.control_op)
      ? parsedObj.control_op
      : isControlOp(reqType)
        ? reqType
        : undefined;
    const clientReqId = parsePositiveRequestId(parsedObj.request_id);
    const turnRestoreMap = new Map<number, number>();
    let mutated = false;

    if (reqType === REQ_TYPE_ABORT) {
      if (clientReqId <= 0) {
        return this.makeDroppedDispatch(reqJson, parsedObj);
      }
      const key = makeOriginReqKey(originKey, clientReqId);
      const target = this.activeOriginToInternal.get(key);
      if (target === undefined) {
        this.preControlOriginToInternal.delete(key);
        return this.makeDroppedDispatch(reqJson, parsedObj);
      }
      if (parsedObj.request_id !== target.internalRequestId) {
        parsedObj.request_id = target.internalRequestId;
        mutated = true;
      }
      return this.makeReadyDispatch(reqJson, parsedObj, mutated, originKey, baseSink, target, null);
    }

    if (controlOp === CONTROL_OP_PAUSE_TURN || controlOp === CONTROL_OP_RESUME_TURN) {
      return this.preparePauseOrResume(
        reqJson,
        parsedObj,
        controlOp,
        originKey,
        clientReqId,
        turnRestoreMap,
        baseSink,
      );
    }

    if (controlOp === CONTROL_OP_QUERY_TURN_PAUSED) {
      return this.prepareQueryTurnPaused(
        reqJson,
        parsedObj,
        originKey,
        clientReqId,
        turnRestoreMap,
        baseSink,
      );
    }

    if (reqType === REQ_TYPE_GENERATE) {
      mutated = this.scopeGenerateSessionId(parsedObj, originKey) || mutated;
    } else if (reqType === REQ_TYPE_RENDER_MARKDOWN_AST) {
      parsedObj.type = REQ_TYPE_RENDER_MARKDOWN;
      if (parsedObj.request_id === undefined) {
        parsedObj.request_id = DIAGNOSTIC_REQUEST_ID;
      }
      parsedObj.text = String(parsedObj.text ?? EMPTY_STRING);
      mutated = true;
    }

    const isStreaming = isStreamingRequestType(reqType);
    let activeEntry: ActiveOriginRequest | null = null;
    if (clientReqId > 0) {
      const key = makeOriginReqKey(originKey, clientReqId);
      const promotedPre = this.preControlOriginToInternal.get(key);
      if (promotedPre !== undefined) {
        this.preControlOriginToInternal.delete(key);
      }
      const internalId =
        promotedPre !== undefined ? promotedPre.internalRequestId : this.nextInternalRequestId++;
      activeEntry = createOriginRequest(originKey, clientReqId, internalId, isStreaming);
      this.activeOriginToInternal.set(key, activeEntry);
      this.activeInternalToOrigin.set(internalId, activeEntry);
      if (parsedObj.request_id !== internalId) {
        parsedObj.request_id = internalId;
        mutated = true;
      }
    }

    const turnRemapped = this.remapOutgoingTurnId(parsedObj, originKey, turnRestoreMap, (num) => {
      if (activeEntry !== null && num === clientReqId) {
        return activeEntry.internalRequestId;
      }
      return (
        this.lookupOriginEntry(originKey, num)?.internalRequestId ?? this.nextInternalRequestId++
      );
    });
    mutated = turnRemapped.didRewrite || mutated;

    return this.makeReadyDispatch(
      reqJson,
      parsedObj,
      mutated,
      originKey,
      baseSink,
      activeEntry,
      turnRestoreMap.size > 0 ? turnRestoreMap : null,
      undefined,
      () => {
        if (activeEntry !== null) {
          this.removeActiveEntry(activeEntry);
        }
      },
    );
  }

  private preparePauseOrResume(
    reqJson: string,
    parsedObj: FlmWorkerRequest,
    controlOp: PauseOrResumeControlOp,
    originKey: string,
    clientReqId: number,
    turnRestoreMap: Map<number, number>,
    baseSink: ResponseSink,
  ): PreparedLeaderDispatch {
    const turnClientNum = parseNumericTurnId(parsedObj.turn_id);
    const primaryClientId =
      clientReqId > 0 ? clientReqId : (turnClientNum ?? DIAGNOSTIC_REQUEST_ID);
    let resolvedEntry: ActiveOriginRequest | null = null;
    let mutated = false;

    if (primaryClientId > 0) {
      resolvedEntry =
        controlOp === CONTROL_OP_PAUSE_TURN
          ? this.getOrCreatePreControlEntry(originKey, primaryClientId)
          : (this.lookupOriginEntry(originKey, primaryClientId) ??
            this.makeEphemeralEntry(originKey, primaryClientId));
      if (clientReqId > 0 && parsedObj.request_id !== resolvedEntry.internalRequestId) {
        parsedObj.request_id = resolvedEntry.internalRequestId;
        mutated = true;
      }
    }

    const turnResult = this.remapOutgoingTurnId(parsedObj, originKey, turnRestoreMap, (num) => {
      if (num === primaryClientId && resolvedEntry !== null) {
        return resolvedEntry.internalRequestId;
      }
      const entry =
        controlOp === CONTROL_OP_PAUSE_TURN
          ? this.getOrCreatePreControlEntry(originKey, num)
          : (this.lookupOriginEntry(originKey, num) ?? this.makeEphemeralEntry(originKey, num));
      return entry.internalRequestId;
    });
    mutated = turnResult.didRewrite || mutated;

    const onAck =
      controlOp === CONTROL_OP_RESUME_TURN
        ? () => {
            if (primaryClientId > 0) {
              this.preControlOriginToInternal.delete(makeOriginReqKey(originKey, primaryClientId));
            }
            if (turnClientNum !== null) {
              this.preControlOriginToInternal.delete(makeOriginReqKey(originKey, turnClientNum));
            }
          }
        : undefined;

    return this.makeReadyDispatch(
      reqJson,
      parsedObj,
      mutated,
      originKey,
      baseSink,
      resolvedEntry,
      turnRestoreMap.size > 0 ? turnRestoreMap : null,
      onAck,
    );
  }

  private prepareQueryTurnPaused(
    reqJson: string,
    parsedObj: FlmWorkerRequest,
    originKey: string,
    clientReqId: number,
    turnRestoreMap: Map<number, number>,
    baseSink: ResponseSink,
  ): PreparedLeaderDispatch {
    let mutated = false;
    const envelopeEntry = clientReqId > 0 ? this.makeEphemeralEntry(originKey, clientReqId) : null;
    if (envelopeEntry !== null && parsedObj.request_id !== envelopeEntry.internalRequestId) {
      parsedObj.request_id = envelopeEntry.internalRequestId;
      mutated = true;
    }
    if (isNumber(parsedObj.target_request_id) && parsedObj.target_request_id > 0) {
      const targetEntry = this.lookupOriginEntry(originKey, parsedObj.target_request_id);
      const mappedTarget =
        targetEntry !== undefined ? targetEntry.internalRequestId : this.nextInternalRequestId++;
      if (parsedObj.target_request_id !== mappedTarget) {
        parsedObj.target_request_id = mappedTarget;
        mutated = true;
      }
    }
    const turnResult = this.remapOutgoingTurnId(
      parsedObj,
      originKey,
      turnRestoreMap,
      (num) =>
        this.lookupOriginEntry(originKey, num)?.internalRequestId ?? this.nextInternalRequestId++,
    );
    mutated = turnResult.didRewrite || mutated;
    return this.makeReadyDispatch(
      reqJson,
      parsedObj,
      mutated,
      originKey,
      baseSink,
      envelopeEntry,
      turnRestoreMap.size > 0 ? turnRestoreMap : null,
    );
  }

  private getOrCreatePreControlEntry(
    originKey: string,
    clientRequestId: number,
  ): ActiveOriginRequest {
    const key = makeOriginReqKey(originKey, clientRequestId);
    const existing =
      this.activeOriginToInternal.get(key) ?? this.preControlOriginToInternal.get(key);
    if (existing !== undefined) {
      return existing;
    }
    if (this.preControlOriginToInternal.size >= MAX_PRE_CONTROL_ENTRIES) {
      const oldestKey = this.preControlOriginToInternal.keys().next().value;
      if (isString(oldestKey)) {
        this.preControlOriginToInternal.delete(oldestKey);
      }
    }
    const entry = createOriginRequest(
      originKey,
      clientRequestId,
      this.nextInternalRequestId++,
      false,
    );
    this.preControlOriginToInternal.set(key, entry);
    return entry;
  }

  private lookupOriginEntry(
    originKey: string,
    clientRequestId: number,
  ): ActiveOriginRequest | undefined {
    const key = makeOriginReqKey(originKey, clientRequestId);
    return this.activeOriginToInternal.get(key) ?? this.preControlOriginToInternal.get(key);
  }

  private makeEphemeralEntry(originKey: string, clientRequestId: number): ActiveOriginRequest {
    return createOriginRequest(originKey, clientRequestId, this.nextInternalRequestId++, false);
  }

  private resolveOriginSessionNamespace(originKey: string, explicitOriginId: unknown): string {
    if (isString(explicitOriginId) && explicitOriginId.trim().length > 0) {
      return explicitOriginId.trim();
    }
    if (originKey === ORIGIN_LOCAL) {
      return this.workerId;
    }
    return originKey.startsWith(FOLLOWER_ORIGIN_PREFIX)
      ? originKey.slice(FOLLOWER_ORIGIN_PREFIX.length)
      : originKey.trim();
  }

  private scopeGenerateSessionId(parsedObj: FlmWorkerRequest, originKey: string): boolean {
    let changed = false;
    const originId = this.resolveOriginSessionNamespace(originKey, parsedObj.origin_id);
    if (parsedObj.origin_id !== undefined) {
      delete parsedObj.origin_id;
      changed = true;
    }
    if (!isString(parsedObj.session_id)) {
      return changed;
    }
    const rawSessionId = parsedObj.session_id.trim();
    if (originId.length > 0 && rawSessionId.length > 0) {
      parsedObj.session_id = `${originId}${SESSION_NAMESPACE_SEPARATOR}${rawSessionId}`;
    } else {
      delete parsedObj.session_id;
    }
    return true;
  }

  private remapOutgoingTurnId(
    parsedObj: FlmWorkerRequest,
    originKey: string,
    turnRestoreMap: Map<number, number>,
    resolveNumericTurn: (turnClientNum: number) => number,
  ): { didRewrite: boolean } {
    if (!isString(parsedObj.turn_id)) {
      return { didRewrite: false };
    }
    const turnClientNum = parseNumericTurnId(parsedObj.turn_id);
    if (turnClientNum !== null) {
      const mappedId = resolveNumericTurn(turnClientNum);
      turnRestoreMap.set(mappedId, turnClientNum);
      const nextTurnId = `${TURN_ID_NUMERIC_PREFIX}${mappedId}`;
      const didRewrite = parsedObj.turn_id !== nextTurnId;
      parsedObj.turn_id = nextTurnId;
      return { didRewrite };
    }
    parsedObj.turn_id = `${ORIGIN_TURN_NAMESPACE_PREFIX}${originKey}${SESSION_NAMESPACE_SEPARATOR}${parsedObj.turn_id}`;
    return { didRewrite: true };
  }

  private createRestoringSinks(
    originKey: string,
    baseSink: ResponseSink,
    localEntry: ActiveOriginRequest | null,
    localTurnRestoreMap: ReadonlyMap<number, number> | null,
    onResponseHook?: (resp: FlmWorkerResponse) => void,
  ): { scopedSink: ResponseSink; emitStructured: StructuredResponseSink } {
    const customTurnPrefix = `${ORIGIN_TURN_NAMESPACE_PREFIX}${originKey}${SESSION_NAMESPACE_SEPARATOR}`;
    const emitStructured: StructuredResponseSink = (record: FlmWorkerResponse) => {
      let matchedActive: ActiveOriginRequest | undefined;
      if (isNumber(record.request_id) && record.request_id > 0) {
        matchedActive = this.activeInternalToOrigin.get(record.request_id);
        if (matchedActive !== undefined && matchedActive.originKey === originKey) {
          record.request_id = matchedActive.clientRequestId;
        } else if (localEntry !== null && record.request_id === localEntry.internalRequestId) {
          record.request_id = localEntry.clientRequestId;
        }
      } else if (
        (record.request_id === undefined || record.request_id === DIAGNOSTIC_REQUEST_ID) &&
        localEntry !== null &&
        !localEntry.isStreaming
      ) {
        record.request_id = localEntry.clientRequestId;
      }

      if (isString(record.turn_id)) {
        if (record.turn_id.startsWith(customTurnPrefix)) {
          record.turn_id = record.turn_id.slice(customTurnPrefix.length);
        } else {
          const internalTurnNum = parseNumericTurnId(record.turn_id);
          if (internalTurnNum !== null) {
            const localMapped = localTurnRestoreMap?.get(internalTurnNum);
            const activeMapped = this.activeInternalToOrigin.get(internalTurnNum);
            const restoredNum =
              localMapped ??
              (activeMapped?.originKey === originKey ? activeMapped.clientRequestId : undefined) ??
              (localEntry?.internalRequestId === internalTurnNum
                ? localEntry.clientRequestId
                : undefined);
            if (restoredNum !== undefined) {
              record.turn_id = `${TURN_ID_NUMERIC_PREFIX}${restoredNum}`;
            }
          }
        }
      }

      const respType = asOptionalString(record.type);
      const targetEntry = matchedActive ?? localEntry ?? undefined;
      if (
        targetEntry !== undefined &&
        this.activeInternalToOrigin.has(targetEntry.internalRequestId)
      ) {
        const keepAliveForStream =
          respType === RESP_TYPE_TOKEN_CHUNK ||
          respType === RESP_TYPE_TOOL_CALLS ||
          respType === RESP_TYPE_DOWNLOAD_PROGRESS ||
          (respType === RESP_TYPE_TURN_PAUSE_STATE && targetEntry.isStreaming);
        if (!keepAliveForStream) {
          this.removeActiveEntry(targetEntry);
        }
      }

      if (onResponseHook !== undefined) {
        onResponseHook(record);
      }
      baseSink(this.attachEventSeq(record));
    };

    const scopedSink: ResponseSink = (rawOrSequencedJson: string) => {
      const record = tryParseJsonObject<FlmWorkerResponse>(
        rawOrSequencedJson,
        "Failed to restore client request_id on worker response",
      );
      if (record === null) {
        baseSink(this.attachEventSeq(rawOrSequencedJson));
        return;
      }
      emitStructured(record);
    };

    return { scopedSink, emitStructured };
  }

  private makeDroppedDispatch(
    reqJson: string,
    parsedObj: FlmWorkerRequest,
  ): PreparedLeaderDispatch {
    return {
      shouldDrop: true,
      rewrittenJson: reqJson,
      parsedObj,
      internalReqId: DIAGNOSTIC_REQUEST_ID,
      activeEntry: null,
      scopedSink: this.fallbackSink,
      emitStructured: NOOP_CLEANUP,
      cleanupOnSettle: NOOP_CLEANUP,
    };
  }

  private makePassthroughDispatch(reqJson: string, baseSink: ResponseSink): PreparedLeaderDispatch {
    return {
      shouldDrop: false,
      rewrittenJson: reqJson,
      parsedObj: null,
      internalReqId: DIAGNOSTIC_REQUEST_ID,
      activeEntry: null,
      scopedSink: (payload: string) => baseSink(this.attachEventSeq(payload)),
      emitStructured: (record: FlmWorkerResponse) => baseSink(this.attachEventSeq(record)),
      cleanupOnSettle: NOOP_CLEANUP,
    };
  }

  private makeReadyDispatch(
    originalJson: string,
    parsedObj: FlmWorkerRequest,
    mutated: boolean,
    originKey: string,
    baseSink: ResponseSink,
    entry: ActiveOriginRequest | null,
    turnRestoreMap: ReadonlyMap<number, number> | null,
    onAck?: (resp: FlmWorkerResponse) => void,
    cleanupOnSettle: () => void = NOOP_CLEANUP,
  ): PreparedLeaderDispatch {
    const { scopedSink, emitStructured } = this.createRestoringSinks(
      originKey,
      baseSink,
      entry,
      turnRestoreMap,
      onAck,
    );
    return {
      shouldDrop: false,
      rewrittenJson: mutated ? JSON.stringify(parsedObj) : originalJson,
      parsedObj,
      internalReqId: entry?.internalRequestId ?? DIAGNOSTIC_REQUEST_ID,
      activeEntry: entry,
      scopedSink,
      emitStructured,
      cleanupOnSettle,
    };
  }
}
