// Multi-tab leader election (`navigator.locks` + deterministic `BroadcastChannel` fallback),
// monotonic `_event_seq` sequencing, and follower orphan-request recovery (`L181.C`).
import {
  COORD_KIND_ELECTION_PROBE,
  COORD_KIND_LEADER_HEARTBEAT,
  DIAGNOSTIC_REQUEST_ID,
  FALLBACK_ELECTION_WINDOW_MS,
  FALLBACK_HEARTBEAT_INTERVAL_MS,
  FALLBACK_LEADER_STALE_MS,
  JS_TYPE,
  LEADER_FAILOVER_ORPHAN_ERROR_MESSAGE,
  LEADER_LOCK_NAME,
  LOCK_MODE_EXCLUSIVE,
  MAX_PENDING_FORWARDED_REQUESTS,
  REQ_TYPE_ABORT,
  REQ_TYPE_INITIALIZE,
  REQ_TYPE_PROBE,
  RESP_TYPE_ERROR,
  RESP_TYPE_FINISH,
  RESP_TYPE_INIT_RESULT,
  RESP_TYPE_PROBE_RESULT,
  SYNTHETIC_REQUESTLESS_KEY_INIT,
  SYNTHETIC_REQUESTLESS_KEY_PROBE,
  WORKER_LOG_PREFIX,
  asOptionalString,
  computeInitialEventSeq,
  isFunction,
  isNumber,
  isRecordObject,
  isStreamingRequestType,
  isString,
  parsePositiveRequestId,
  tryParseJsonObject,
} from "./flm_worker_protocol.js";
export class WorkerLeaderCoordinator {
  workerId;
  coordBus;
  directMainThreadSink;
  onLeaderPromoted;
  leaderActive = false;
  nextEventSeq = computeInitialEventSeq();
  observedLeaderId = null;
  pendingForwardedRequests = new Map();
  resolveElectionReady = null;
  electionReady;
  activeFallbackElectionPromise = null;
  fallbackCandidates = new Set();
  fallbackLastHeartbeatMs = 0;
  fallbackHeartbeatTimer = null;
  fallbackWatchdogTimer = null;
  fallbackElectionInFlight = false;
  constructor(workerId, coordBus, directMainThreadSink, onLeaderPromoted) {
    this.workerId = workerId;
    this.coordBus = coordBus;
    this.directMainThreadSink = directMainThreadSink;
    this.onLeaderPromoted = onLeaderPromoted;
    this.fallbackCandidates.add(workerId);
    this.electionReady = new Promise((resolve) => {
      this.resolveElectionReady = resolve;
    });
  }
  get isLeader() {
    return this.leaderActive;
  }
  async waitForElectionSettled() {
    await this.electionReady;
    while (this.activeFallbackElectionPromise !== null) {
      await this.activeFallbackElectionPromise;
    }
  }
  observeEventSeq(observedSeq) {
    if (isNumber(observedSeq) && Number.isFinite(observedSeq)) {
      const candidate = Math.trunc(observedSeq) + 1;
      if (candidate > this.nextEventSeq && candidate <= Number.MAX_SAFE_INTEGER) {
        this.nextEventSeq = candidate;
      }
    }
  }
  attachEventSeq(respJson) {
    const seq = this.nextEventSeq++;
    try {
      const parsed = isString(respJson) ? JSON.parse(respJson) : respJson;
      if (isRecordObject(parsed)) {
        const record = parsed;
        if (!isNumber(record._event_seq)) {
          record._event_seq = seq;
        } else {
          this.observeEventSeq(record._event_seq);
        }
        return JSON.stringify(record);
      }
    } catch (err) {
      console.warn(`${WORKER_LOG_PREFIX} Failed to attach _event_seq to worker payload:`, err);
    }
    return isString(respJson) ? respJson : JSON.stringify(respJson);
  }
  emitDiagnosticErrorToSink(requestId, errorMessage, sink) {
    sink(
      this.attachEventSeq({
        type: RESP_TYPE_ERROR,
        request_id: isNumber(requestId) ? requestId : DIAGNOSTIC_REQUEST_ID,
        error: String(errorMessage),
      }),
    );
  }
  recordPendingForwardedRequest(rawJson) {
    const parsed = tryParseJsonObject(rawJson, "Malformed JSON in follower forward_request");
    if (parsed === null) {
      return;
    }
    const reqType = asOptionalString(parsed.type);
    if (reqType === REQ_TYPE_ABORT) {
      return;
    }
    const reqId = parsePositiveRequestId(parsed.request_id);
    let mapKey = null;
    if (reqId > 0) {
      const existing = this.pendingForwardedRequests.get(reqId);
      if (existing !== undefined) {
        if (isStreamingRequestType(reqType)) {
          existing.type = reqType;
        }
        return;
      }
      mapKey = reqId;
    } else if (reqType === REQ_TYPE_INITIALIZE) {
      mapKey = SYNTHETIC_REQUESTLESS_KEY_INIT;
    } else if (reqType === REQ_TYPE_PROBE) {
      mapKey = SYNTHETIC_REQUESTLESS_KEY_PROBE;
    }
    if (mapKey === null) {
      return;
    }
    if (
      !this.pendingForwardedRequests.has(mapKey) &&
      this.pendingForwardedRequests.size >= MAX_PENDING_FORWARDED_REQUESTS
    ) {
      const oldestKey = this.pendingForwardedRequests.keys().next().value;
      if (isNumber(oldestKey)) {
        this.pendingForwardedRequests.delete(oldestKey);
      }
    }
    this.pendingForwardedRequests.set(mapKey, { reqId, type: reqType });
  }
  handleForwardedResponse(rawResponseJson, leaderId, targetWorkerId) {
    const parsed = tryParseJsonObject(
      rawResponseJson,
      "Ignoring non-JSON forward_response payload",
    );
    if (parsed !== null) {
      this.observeEventSeq(parsed._event_seq);
    }
    if (!this.leaderActive && isString(leaderId) && this.observedLeaderId === null) {
      this.observedLeaderId = leaderId;
    }
    if (!this.leaderActive && targetWorkerId === this.workerId) {
      if (parsed !== null) {
        this.settlePendingForwardedRecord(parsed);
      }
      this.directMainThreadSink(rawResponseJson);
    }
  }
  handleElectionProbe(candidateWorkerId) {
    this.fallbackCandidates.add(candidateWorkerId);
    if (this.leaderActive) {
      this.broadcastLeaderHeartbeat(false);
    }
  }
  handleLeaderHeartbeat(leaderId, observedNextSeq, isFailover) {
    if (isNumber(observedNextSeq)) {
      this.observeEventSeq(observedNextSeq);
    }
    if (!isString(leaderId) || leaderId === this.workerId) {
      return;
    }
    if (this.leaderActive && this.workerId > leaderId) {
      this.leaderActive = false;
      if (this.fallbackHeartbeatTimer !== null) {
        clearInterval(this.fallbackHeartbeatTimer);
        this.fallbackHeartbeatTimer = null;
      }
      this.startFallbackFollowerWatchdog();
    }
    if (!this.leaderActive) {
      const leaderChanged =
        (this.observedLeaderId !== null && this.observedLeaderId !== leaderId) || isFailover;
      this.observedLeaderId = leaderId;
      this.fallbackLastHeartbeatMs = Date.now();
      if (leaderChanged) {
        this.failOrphanedForwardedRequests();
      }
    }
  }
  startElection() {
    if (
      typeof navigator !== JS_TYPE.UNDEFINED &&
      navigator.locks &&
      isFunction(navigator.locks.request)
    ) {
      const locks = navigator.locks;
      locks
        .request(
          LEADER_LOCK_NAME,
          { mode: LOCK_MODE_EXCLUSIVE, ifAvailable: true },
          async (lock) => {
            if (lock !== null) {
              this.leaderActive = true;
              this.observedLeaderId = this.workerId;
              this.markElectionSettled();
              this.broadcastLeaderHeartbeat(false);
              await this.onLeaderPromoted();
              await new Promise(() => {});
              return;
            }
            this.leaderActive = false;
            this.markElectionSettled();
            this.sendElectionProbe();
            this.acquireStandbyFailoverLock(locks);
          },
        )
        .catch((err) => {
          console.error(
            `${WORKER_LOG_PREFIX} Leader lock coordination error, falling back to bus election:`,
            err,
          );
          this.runFallbackBroadcastElection(false);
        });
    } else {
      this.runFallbackBroadcastElection(false);
    }
  }
  markElectionSettled() {
    if (this.resolveElectionReady !== null) {
      const done = this.resolveElectionReady;
      this.resolveElectionReady = null;
      done();
    }
  }
  advanceEventSeqToEpochFloor() {
    const floor = computeInitialEventSeq();
    if (floor > this.nextEventSeq) {
      this.nextEventSeq = floor;
    }
  }
  broadcastLeaderHeartbeat(isFailover) {
    if (!this.leaderActive) {
      return;
    }
    const msg = {
      kind: COORD_KIND_LEADER_HEARTBEAT,
      leader_id: this.workerId,
      next_event_seq: this.nextEventSeq,
      ...(isFailover ? { failover: true } : {}),
    };
    this.coordBus.postMessage(msg);
  }
  sendElectionProbe() {
    const probeMsg = {
      kind: COORD_KIND_ELECTION_PROBE,
      worker_id: this.workerId,
    };
    this.coordBus.postMessage(probeMsg);
  }
  promoteToFallbackLeader(isFailover) {
    this.leaderActive = true;
    this.observedLeaderId = this.workerId;
    this.advanceEventSeqToEpochFloor();
    if (isFailover) {
      this.failOrphanedForwardedRequests();
    }
    this.broadcastLeaderHeartbeat(isFailover);
    if (this.fallbackHeartbeatTimer === null) {
      this.fallbackHeartbeatTimer = setInterval(() => {
        this.broadcastLeaderHeartbeat(false);
      }, FALLBACK_HEARTBEAT_INTERVAL_MS);
    }
    if (this.fallbackWatchdogTimer !== null) {
      clearInterval(this.fallbackWatchdogTimer);
      this.fallbackWatchdogTimer = null;
    }
  }
  startFallbackFollowerWatchdog() {
    if (this.fallbackWatchdogTimer !== null) {
      return;
    }
    this.fallbackWatchdogTimer = setInterval(() => {
      if (this.leaderActive || this.fallbackElectionInFlight) {
        return;
      }
      if (Date.now() - this.fallbackLastHeartbeatMs > FALLBACK_LEADER_STALE_MS) {
        this.observedLeaderId = null;
        this.runFallbackBroadcastElection(true);
      }
    }, FALLBACK_HEARTBEAT_INTERVAL_MS);
  }
  runFallbackBroadcastElection(isFailover) {
    if (this.leaderActive || this.fallbackElectionInFlight) {
      return;
    }
    this.fallbackElectionInFlight = true;
    this.fallbackCandidates.clear();
    this.fallbackCandidates.add(this.workerId);
    let settleFallbackWindow = () => {};
    const windowPromise = new Promise((resolve) => {
      settleFallbackWindow = resolve;
    });
    this.activeFallbackElectionPromise = windowPromise;
    this.sendElectionProbe();
    setTimeout(() => {
      this.fallbackElectionInFlight = false;
      if (this.activeFallbackElectionPromise === windowPromise) {
        this.activeFallbackElectionPromise = null;
      }
      if (this.observedLeaderId !== null && this.observedLeaderId !== this.workerId) {
        this.leaderActive = false;
        this.startFallbackFollowerWatchdog();
        settleFallbackWindow();
        this.markElectionSettled();
        return;
      }
      const ordered = Array.from(this.fallbackCandidates).sort();
      if (ordered[0] === this.workerId) {
        this.promoteToFallbackLeader(isFailover);
      } else {
        this.leaderActive = false;
        this.fallbackLastHeartbeatMs = Date.now();
        this.startFallbackFollowerWatchdog();
      }
      settleFallbackWindow();
      this.markElectionSettled();
    }, FALLBACK_ELECTION_WINDOW_MS);
  }
  acquireStandbyFailoverLock(locks) {
    locks
      .request(LEADER_LOCK_NAME, { mode: LOCK_MODE_EXCLUSIVE }, async () => {
        this.leaderActive = true;
        this.observedLeaderId = this.workerId;
        this.advanceEventSeqToEpochFloor();
        this.failOrphanedForwardedRequests();
        this.broadcastLeaderHeartbeat(true);
        await this.onLeaderPromoted();
        await new Promise(() => {});
      })
      .catch((err) => {
        console.error(`${WORKER_LOG_PREFIX} Standby leader lock failover error:`, err);
        this.runFallbackBroadcastElection(true);
      });
  }
  settlePendingForwardedRecord(parsed) {
    const respType = asOptionalString(parsed.type);
    const respReqId = parsePositiveRequestId(parsed.request_id);
    if (respReqId > 0) {
      const entry = this.pendingForwardedRequests.get(respReqId);
      if (
        entry !== undefined &&
        (!isStreamingRequestType(entry.type) ||
          respType === RESP_TYPE_FINISH ||
          respType === RESP_TYPE_ERROR)
      ) {
        this.pendingForwardedRequests.delete(respReqId);
      }
      return;
    }
    if (respType === RESP_TYPE_INIT_RESULT || respType === RESP_TYPE_ERROR) {
      this.pendingForwardedRequests.delete(SYNTHETIC_REQUESTLESS_KEY_INIT);
    }
    if (respType === RESP_TYPE_PROBE_RESULT || respType === RESP_TYPE_ERROR) {
      this.pendingForwardedRequests.delete(SYNTHETIC_REQUESTLESS_KEY_PROBE);
    }
  }
  failOrphanedForwardedRequests() {
    if (this.pendingForwardedRequests.size === 0) {
      return;
    }
    const entries = Array.from(this.pendingForwardedRequests.values());
    this.pendingForwardedRequests.clear();
    for (const entry of entries) {
      this.emitDiagnosticErrorToSink(
        entry.reqId,
        LEADER_FAILOVER_ORPHAN_ERROR_MESSAGE,
        this.directMainThreadSink,
      );
    }
  }
}
