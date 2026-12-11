// Shared multi-tab Dedicated Web Worker simulation harness for `app/web/flm_worker.ts`.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import vm from "node:vm";

export const RPC_BUS_CHANNEL = "ferrislm_engine_rpc_bus";
export const EXPECTED_ORPHAN_ERROR = "Leader tab closed during active request; please retry.";
export const INITIAL_FAKE_EPOCH_MS = 1_795_000_000_000;
export const STARTUP_LOCK_DELAY_MS = 25;
export const ASYNC_SETTLE_TICKS = 12;

export interface WorkerJsonEnvelope {
  _event_seq?: number;
  type?: string;
  control_op?: string;
  request_id?: number;
  target_request_id?: number;
  turn_id?: string;
  paused?: boolean;
  reason?: string;
  error?: string;
  text?: string;
  [key: string]: unknown;
}

export interface DeferredGate {
  promise: Promise<void>;
  resolve: () => void;
}

export function createDeferredGate(): DeferredGate {
  let resolveFn: () => void = () => {};
  const promise = new Promise<void>((res) => {
    resolveFn = res;
  });
  return { promise, resolve: resolveFn };
}

export function sleepMs(ms: number): Promise<void> {
  return new Promise<void>((resolve) => {
    setTimeout(resolve, ms);
  });
}

export async function flushAsyncTurns(ticks: number = ASYNC_SETTLE_TICKS): Promise<void> {
  for (let i = 0; i < ticks; i += 1) {
    await new Promise<void>((resolve) => {
      setImmediate(resolve);
    });
  }
}

export class SimulatedBroadcastHub {
  private readonly channelsByName = new Map<string, Set<SimulatedBroadcastChannel>>();

  public createChannelConstructor(ownerClosedRef: { closed: boolean }): typeof BroadcastChannel {
    const hub = this;
    class TabBroadcastChannel {
      public readonly name: string;
      public onmessage: ((ev: MessageEvent<unknown>) => void) | null = null;
      public onmessageerror: ((ev: MessageEvent<unknown>) => void) | null = null;
      private isClosed = false;

      public constructor(name: string) {
        this.name = name;
        hub.register(this);
      }

      public postMessage(message: unknown): void {
        if (this.isClosed || ownerClosedRef.closed) {
          return;
        }
        hub.deliver(this, structuredClone(message));
      }

      public close(): void {
        this.isClosed = true;
        hub.unregister(this);
      }

      public receiveFromHub(payload: unknown): void {
        if (this.isClosed || ownerClosedRef.closed) {
          return;
        }
        const ev = { data: structuredClone(payload) } as MessageEvent<unknown>;
        if (this.onmessage !== null) {
          this.onmessage(ev);
        }
      }
    }
    return TabBroadcastChannel as unknown as typeof BroadcastChannel;
  }

  private register(ch: SimulatedBroadcastChannel): void {
    let set = this.channelsByName.get(ch.name);
    if (!set) {
      set = new Set<SimulatedBroadcastChannel>();
      this.channelsByName.set(ch.name, set);
    }
    set.add(ch);
  }

  public unregister(ch: SimulatedBroadcastChannel): void {
    const set = this.channelsByName.get(ch.name);
    if (set) {
      set.delete(ch);
    }
  }

  private deliver(sender: SimulatedBroadcastChannel, payload: unknown): void {
    const peers = this.channelsByName.get(sender.name);
    if (!peers) {
      return;
    }
    const targets = Array.from(peers).filter((peer) => peer !== sender);
    setImmediate(() => {
      for (const target of targets) {
        target.receiveFromHub(payload);
      }
    });
  }
}

interface SimulatedBroadcastChannel {
  readonly name: string;
  close(): void;
  receiveFromHub(payload: unknown): void;
}

interface LockWaiter {
  ownerId: string;
  ownerClosedRef: { closed: boolean };
  callback: (lock: Lock | null) => Promise<unknown>;
  resolveOuter: (val: unknown) => void;
  rejectOuter: (err: unknown) => void;
}

export class SimulatedWebLockManager {
  private readonly heldByResource = new Map<string, string>();
  private readonly releaseHookByOwner = new Map<string, Array<() => void>>();
  private readonly waitersByResource = new Map<string, LockWaiter[]>();
  public startupAcquireDelayMs = 0;

  public createForTab(ownerId: string, ownerClosedRef: { closed: boolean }): LockManager {
    const mgr = this;
    return {
      query: async () => ({ held: [], pending: [] }),
      request: (
        name: string,
        optionsOrCallback: LockOptions | LockGrantedCallback<unknown>,
        maybeCallback?: LockGrantedCallback<unknown>,
      ): Promise<unknown> => {
        const options: LockOptions =
          typeof optionsOrCallback === "function" ? {} : optionsOrCallback;
        const callback: LockGrantedCallback<unknown> | undefined =
          typeof optionsOrCallback === "function" ? optionsOrCallback : maybeCallback;
        if (!callback) {
          return Promise.reject(new Error("Missing LockGrantedCallback"));
        }
        return mgr.handleRequest(
          ownerId,
          ownerClosedRef,
          name,
          Boolean(options.ifAvailable),
          callback as (lock: Lock | null) => Promise<unknown>,
        );
      },
    } as LockManager;
  }

  public releaseAllForOwner(ownerId: string): void {
    for (const [resource, waiters] of this.waitersByResource.entries()) {
      this.waitersByResource.set(
        resource,
        waiters.filter((w) => w.ownerId !== ownerId),
      );
    }
    const hooks = this.releaseHookByOwner.get(ownerId) ?? [];
    this.releaseHookByOwner.delete(ownerId);
    for (const hook of hooks) {
      hook();
    }
  }

  private async handleRequest(
    ownerId: string,
    ownerClosedRef: { closed: boolean },
    resource: string,
    ifAvailable: boolean,
    callback: (lock: Lock | null) => Promise<unknown>,
  ): Promise<unknown> {
    const currentHolder = this.heldByResource.get(resource);
    if (currentHolder === undefined) {
      this.heldByResource.set(resource, ownerId);
      if (this.startupAcquireDelayMs > 0) {
        await sleepMs(this.startupAcquireDelayMs);
      }
      if (ownerClosedRef.closed) {
        this.releaseResource(resource, ownerId);
        return undefined;
      }
      return this.runHoldingLock(resource, ownerId, callback);
    }

    if (ifAvailable) {
      return callback(null);
    }

    return new Promise<unknown>((resolveOuter, rejectOuter) => {
      let queue = this.waitersByResource.get(resource);
      if (!queue) {
        queue = [];
        this.waitersByResource.set(resource, queue);
      }
      queue.push({
        ownerId,
        ownerClosedRef,
        callback,
        resolveOuter,
        rejectOuter,
      });
    });
  }

  private runHoldingLock(
    resource: string,
    ownerId: string,
    callback: (lock: Lock | null) => Promise<unknown>,
  ): Promise<unknown> {
    let released = false;
    const releaseNow = () => {
      if (released) {
        return;
      }
      released = true;
      this.releaseResource(resource, ownerId);
    };
    const ownerHooks = this.releaseHookByOwner.get(ownerId) ?? [];
    ownerHooks.push(releaseNow);
    this.releaseHookByOwner.set(ownerId, ownerHooks);

    const fakeLock = { name: resource, mode: "exclusive" } as Lock;
    return Promise.resolve(callback(fakeLock)).finally(releaseNow);
  }

  private releaseResource(resource: string, expectedOwner: string): void {
    if (this.heldByResource.get(resource) !== expectedOwner) {
      return;
    }
    this.heldByResource.delete(resource);
    const queue = this.waitersByResource.get(resource);
    while (queue && queue.length > 0) {
      const next = queue.shift();
      if (!next || next.ownerClosedRef.closed) {
        continue;
      }
      this.heldByResource.set(resource, next.ownerId);
      this.runHoldingLock(resource, next.ownerId, next.callback).then(
        next.resolveOuter,
        next.rejectOuter,
      );
      return;
    }
  }
}

export interface ActiveStreamRecord {
  aborted: boolean;
  paused: boolean;
  finishGate: DeferredGate;
}

function parseTurnSuffix(turnId: string): number | null {
  const match = /^turn_(\d+)$/.exec(turnId.trim());
  if (!match) {
    return null;
  }
  return Number(match[1]);
}

export class MockRustWorkerBackend {
  public readonly receivedInternalRequests: WorkerJsonEnvelope[] = [];
  public readonly activeStreams = new Map<number, ActiveStreamRecord>();
  private readonly pausedRequests = new Set<number>();
  private readonly pausedTurns = new Set<string>();
  public holdGenerateUntilReleased = false;
  public planModeEnabled = false;
  private readonly streamGates = new Map<number, DeferredGate>();

  public waitForActiveStreamCount(expected: number, timeoutMs: number = 1500): Promise<void> {
    const deadline = Date.now() + timeoutMs;
    return (async () => {
      while (this.activeStreams.size < expected) {
        if (Date.now() > deadline) {
          throw new Error(
            `Timed out waiting for ${expected} active stream(s); have ${this.activeStreams.size}`,
          );
        }
        await sleepMs(5);
      }
    })();
  }

  public releaseAllHeldStreams(): void {
    for (const gate of this.streamGates.values()) {
      gate.resolve();
    }
    this.streamGates.clear();
  }

  public controlSignalJson(reqJson: string): string | undefined {
    const parsed = JSON.parse(reqJson) as WorkerJsonEnvelope;
    if (parsed.type === "abort" && typeof parsed.request_id === "number") {
      const stream = this.activeStreams.get(parsed.request_id);
      if (stream) {
        stream.aborted = true;
        stream.paused = false;
        stream.finishGate.resolve();
        return "";
      }
      return undefined;
    }

    if (parsed.control_op === "pause_turn") {
      this.receivedInternalRequests.push(parsed);
      const reqId = typeof parsed.request_id === "number" ? parsed.request_id : 0;
      if (reqId > 0) {
        this.pausedRequests.add(reqId);
        const stream = this.activeStreams.get(reqId);
        if (stream) {
          stream.paused = true;
        }
      }
      if (typeof parsed.turn_id === "string") {
        this.pausedTurns.add(parsed.turn_id);
        const turnNum = parseTurnSuffix(parsed.turn_id);
        if (turnNum !== null) {
          this.pausedRequests.add(turnNum);
          const stream = this.activeStreams.get(turnNum);
          if (stream) {
            stream.paused = true;
          }
        }
      }
      return JSON.stringify({
        type: "turn_pause_state",
        request_id: reqId,
        ...(typeof parsed.turn_id === "string" ? { turn_id: parsed.turn_id } : {}),
        paused: true,
      });
    }

    if (parsed.control_op === "resume_turn") {
      this.receivedInternalRequests.push(parsed);
      const reqId = typeof parsed.request_id === "number" ? parsed.request_id : 0;
      if (reqId > 0) {
        this.pausedRequests.delete(reqId);
        this.pausedTurns.delete(`turn_${reqId}`);
        const stream = this.activeStreams.get(reqId);
        if (stream) {
          stream.paused = false;
        }
      }
      if (typeof parsed.turn_id === "string") {
        this.pausedTurns.delete(parsed.turn_id);
        const turnNum = parseTurnSuffix(parsed.turn_id);
        if (turnNum !== null) {
          this.pausedRequests.delete(turnNum);
          const stream = this.activeStreams.get(turnNum);
          if (stream) {
            stream.paused = false;
          }
        }
      }
      return JSON.stringify({
        type: "turn_pause_state",
        request_id: reqId,
        ...(typeof parsed.turn_id === "string" ? { turn_id: parsed.turn_id } : {}),
        paused: false,
      });
    }

    if (parsed.control_op === "query_turn_paused") {
      this.receivedInternalRequests.push(parsed);
      const reqId = typeof parsed.request_id === "number" ? parsed.request_id : 0;
      const targetId =
        typeof parsed.target_request_id === "number" ? parsed.target_request_id : null;
      const turnId = typeof parsed.turn_id === "string" ? parsed.turn_id : undefined;
      let isPaused = false;
      if (targetId !== null && this.pausedRequests.has(targetId)) {
        isPaused = true;
      }
      if (turnId !== undefined) {
        if (this.pausedTurns.has(turnId)) {
          isPaused = true;
        }
        const turnNum = parseTurnSuffix(turnId);
        if (turnNum !== null && this.pausedRequests.has(turnNum)) {
          isPaused = true;
        }
      }
      return JSON.stringify({
        type: "turn_pause_state",
        request_id: reqId,
        ...(turnId !== undefined ? { turn_id: turnId } : {}),
        paused: isPaused,
      });
    }

    if (parsed.type === "slash_command") {
      this.receivedInternalRequests.push(parsed);
      const rawCmd = String(parsed.command ?? parsed.cmd ?? "").trim();
      if (rawCmd === "/plan" || rawCmd === "/plan on" || rawCmd === "/plan true") {
        this.planModeEnabled = true;
        return JSON.stringify({
          kind: "plan_mode_changed",
          enabled: true,
          approved: false,
        });
      }
      if (rawCmd === "/plan off" || rawCmd === "/plan false") {
        this.planModeEnabled = false;
        return JSON.stringify({
          kind: "plan_mode_changed",
          enabled: false,
          approved: false,
        });
      }
      if (rawCmd === "/plan approve") {
        this.planModeEnabled = false;
        return JSON.stringify({
          kind: "plan_mode_changed",
          enabled: false,
          approved: true,
        });
      }
      if (rawCmd.startsWith("/btw")) {
        return JSON.stringify({
          ok: false,
          error: "`/btw` side-question execution requires an active model inference backend",
        });
      }
      return JSON.stringify({
        ok: false,
        error: `unknown slash command \`${rawCmd}\``,
      });
    }

    return undefined;
  }

  public async handleMessageJson(reqJson: string, emit: (respJson: string) => void): Promise<void> {
    const parsed = JSON.parse(reqJson) as WorkerJsonEnvelope;
    this.receivedInternalRequests.push(parsed);
    const reqId = typeof parsed.request_id === "number" ? parsed.request_id : 0;

    if (parsed.type === "render_markdown") {
      emit(
        JSON.stringify({
          type: "markdown_document",
          request_id: reqId,
          document: { blocks: [{ text: String(parsed.text ?? "") }] },
        }),
      );
      return;
    }

    if (parsed.type === "abort") {
      const stream = this.activeStreams.get(reqId);
      if (stream) {
        stream.aborted = true;
        stream.finishGate.resolve();
      }
      return;
    }

    if (parsed.type === "generate") {
      const finishGate = createDeferredGate();
      const record: ActiveStreamRecord = {
        aborted: false,
        paused: this.pausedRequests.has(reqId) || this.pausedTurns.has(`turn_${reqId}`),
        finishGate,
      };
      this.activeStreams.set(reqId, record);
      emit(
        JSON.stringify({
          type: "token_chunk",
          request_id: reqId,
          text: "tok-1",
          is_reasoning: false,
        }),
      );
      if (this.holdGenerateUntilReleased) {
        this.streamGates.set(reqId, finishGate);
        await finishGate.promise;
      }
      while (record.paused && !record.aborted && !closedOrReleased(this.streamGates, reqId)) {
        await sleepMs(5);
      }
      this.activeStreams.delete(reqId);
      this.pausedRequests.delete(reqId);
      this.pausedTurns.delete(`turn_${reqId}`);
      if (record.aborted) {
        emit(
          JSON.stringify({
            type: "finish",
            request_id: reqId,
            reason: "abort",
          }),
        );
        return;
      }
      emit(
        JSON.stringify({
          type: "token_chunk",
          request_id: reqId,
          text: "tok-2",
          is_reasoning: false,
        }),
      );
      emit(
        JSON.stringify({
          type: "finish",
          request_id: reqId,
          reason: "stop",
        }),
      );
      return;
    }

    emit(
      JSON.stringify({
        type: "cached_models_list",
        request_id: reqId,
        models: [],
      }),
    );
  }
}

function closedOrReleased(streamGates: ReadonlyMap<number, DeferredGate>, reqId: number): boolean {
  return !streamGates.has(reqId) && streamGates.size === 0 && reqId < 0;
}

export interface SimulatedWorkerTab {
  readonly tabId: string;
  readonly workerId: string;
  readonly backend: MockRustWorkerBackend;
  readonly mainThreadEvents: WorkerJsonEnvelope[];
  readonly deduplicatedEvents: WorkerJsonEnvelope[];
  readonly seenEventSeqs: Set<number>;
  readonly droppedDuplicateSeqs: number[];
  sendFromMainThread(payload: Record<string, unknown>): void;
  waitForEvent(
    predicate: (ev: WorkerJsonEnvelope) => boolean,
    timeoutMs?: number,
  ): Promise<WorkerJsonEnvelope>;
  close(): void;
}

export type CompiledWorkerBundle = Readonly<Record<string, string>>;

const SERIALIZED_BUNDLE_PREFIX = "__FLM_WORKER_MODULE_BUNDLE_V1__:";
const DEFAULT_ENTRY_MODULE = "flm_worker.js";

function unpackCompiledWorkerModules(
  compiledWorker: string | CompiledWorkerBundle,
): CompiledWorkerBundle {
  if (typeof compiledWorker !== "string") {
    return compiledWorker;
  }
  if (compiledWorker.startsWith(SERIALIZED_BUNDLE_PREFIX)) {
    const parsed: unknown = JSON.parse(compiledWorker.slice(SERIALIZED_BUNDLE_PREFIX.length));
    if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as CompiledWorkerBundle;
    }
  }
  return { [DEFAULT_ENTRY_MODULE]: compiledWorker };
}

export class MultiTabWorkerHarness {
  public readonly hub = new SimulatedBroadcastHub();
  public readonly lockManager = new SimulatedWebLockManager();
  private readonly compiledModules: CompiledWorkerBundle;
  private readonly activeTimers = new Set<ReturnType<typeof setTimeout>>();
  public fakeNowMs: number | null = null;
  public enableWebLocks = true;

  public constructor(compiledWorker: string | CompiledWorkerBundle) {
    this.compiledModules = unpackCompiledWorkerModules(compiledWorker);
  }

  public spawnTab(tabId: string, deterministicWorkerUuid: string): SimulatedWorkerTab {
    const closedRef = { closed: false };
    const backend = new MockRustWorkerBackend();
    const mainThreadEvents: WorkerJsonEnvelope[] = [];
    const deduplicatedEvents: WorkerJsonEnvelope[] = [];
    const seenEventSeqs = new Set<number>();
    const droppedDuplicateSeqs: number[] = [];
    const tabIntervals = new Set<ReturnType<typeof setInterval>>();
    const tabTimeouts = new Set<ReturnType<typeof setTimeout>>();
    const createdChannels = new Set<SimulatedBroadcastChannel>();

    const BaseBroadcastChannel = this.hub.createChannelConstructor(closedRef);
    class TrackedBroadcastChannel extends BaseBroadcastChannel {
      public constructor(name: string) {
        super(name);
        createdChannels.add(this as unknown as SimulatedBroadcastChannel);
      }
    }

    const selfObj: {
      onmessage: ((ev: MessageEvent<unknown>) => void) | null;
      postMessage: (data: unknown) => void;
      addEventListener: (type: string, listener: unknown) => void;
    } = {
      onmessage: null,
      postMessage: (data: unknown) => {
        if (closedRef.closed) {
          return;
        }
        const raw = typeof data === "string" ? data : JSON.stringify(data);
        const decoded = JSON.parse(raw) as WorkerJsonEnvelope;
        mainThreadEvents.push(decoded);
        const seq = decoded._event_seq;
        if (typeof seq === "number" && seq > 0) {
          if (seenEventSeqs.has(seq)) {
            droppedDuplicateSeqs.push(seq);
            return;
          }
          seenEventSeqs.add(seq);
        }
        deduplicatedEvents.push(decoded);
      },
      addEventListener: () => {},
    };

    const harness = this;
    const DateProxy = new Proxy(Date, {
      get(target, prop, receiver) {
        if (prop === "now" && harness.fakeNowMs !== null) {
          return () => harness.fakeNowMs;
        }
        return Reflect.get(target, prop, receiver);
      },
    });

    const mockFlmWebModule = {
      __esModule: true,
      default: async () => ({}),
      BrowserWorkerRuntime: class {
        public async handle_message_json(
          reqJson: string,
          cb: (resp: string) => void,
        ): Promise<void> {
          await backend.handleMessageJson(reqJson, cb);
        }
      },
      flm_worker_control_signal_json: (reqJson: string): string | undefined =>
        backend.controlSignalJson(reqJson),
      flm_chat_store_dispatch_json: undefined,
    };

    const evaluatedSiblings = new Map<string, Record<string, unknown>>();
    const loadWorkerModule = (moduleFile: string): Record<string, unknown> => {
      const cached = evaluatedSiblings.get(moduleFile);
      if (cached !== undefined) {
        return cached;
      }
      const source = this.compiledModules[moduleFile];
      if (typeof source !== "string") {
        throw new Error(`Missing compiled worker module: ${moduleFile}`);
      }
      const modExports: Record<string, unknown> = {};
      const modRecord: { exports: Record<string, unknown> } = { exports: modExports };
      evaluatedSiblings.set(moduleFile, modExports);
      const modSandbox: Record<string, unknown> = {
        ...baseGlobals,
        exports: modExports,
        module: modRecord,
      };
      vm.runInNewContext(source, modSandbox, {
        filename: `${moduleFile.replace(/\.js$/, "")}_${tabId}.cjs`,
      });
      evaluatedSiblings.set(moduleFile, modRecord.exports);
      return modRecord.exports;
    };

    const baseGlobals: Record<string, unknown> = {
      require: (specifier: string) => {
        if (specifier === "./pkg/flm_web.js") {
          return mockFlmWebModule;
        }
        if (specifier.startsWith("./flm_worker_") && specifier.endsWith(".js")) {
          return loadWorkerModule(specifier.slice(2));
        }
        throw new Error(`Unexpected require specifier in worker: ${specifier}`);
      },
      self: selfObj,
      BroadcastChannel: TrackedBroadcastChannel,
      navigator: this.enableWebLocks
        ? { locks: this.lockManager.createForTab(tabId, closedRef) }
        : {},
      crypto: {
        randomUUID: () => deterministicWorkerUuid,
      },
      Date: DateProxy,
      console: {
        warn: () => {},
        error: () => {},
      },
      setTimeout: (fn: () => void, ms?: number) => {
        const handle = setTimeout(() => {
          tabTimeouts.delete(handle);
          harness.activeTimers.delete(handle);
          if (!closedRef.closed) {
            fn();
          }
        }, ms);
        tabTimeouts.add(handle);
        harness.activeTimers.add(handle);
        return handle;
      },
      clearTimeout: (handle: ReturnType<typeof setTimeout>) => {
        tabTimeouts.delete(handle);
        harness.activeTimers.delete(handle);
        clearTimeout(handle);
      },
      setInterval: (fn: () => void, ms?: number) => {
        const handle = setInterval(() => {
          if (!closedRef.closed) {
            fn();
          }
        }, ms);
        tabIntervals.add(handle);
        return handle;
      },
      clearInterval: (handle: ReturnType<typeof setInterval>) => {
        tabIntervals.delete(handle);
        clearInterval(handle);
      },
    };

    loadWorkerModule("flm_worker.js");

    return {
      tabId,
      workerId: deterministicWorkerUuid,
      backend,
      mainThreadEvents,
      deduplicatedEvents,
      seenEventSeqs,
      droppedDuplicateSeqs,
      sendFromMainThread: (payload: Record<string, unknown>) => {
        if (selfObj.onmessage === null) {
          throw new Error(`Tab ${tabId} worker did not install self.onmessage`);
        }
        selfObj.onmessage({ data: JSON.stringify(payload) } as MessageEvent<unknown>);
      },
      waitForEvent: async (
        predicate: (ev: WorkerJsonEnvelope) => boolean,
        timeoutMs: number = 2000,
      ): Promise<WorkerJsonEnvelope> => {
        const deadline = Date.now() + timeoutMs;
        while (true) {
          const found = mainThreadEvents.find(predicate);
          if (found) {
            return found;
          }
          if (Date.now() > deadline) {
            throw new Error(
              `Timed out on ${tabId} waiting for worker event; observed=${JSON.stringify(mainThreadEvents)}`,
            );
          }
          await sleepMs(5);
        }
      },
      close: () => {
        closedRef.closed = true;
        for (const interval of tabIntervals) {
          clearInterval(interval);
        }
        tabIntervals.clear();
        for (const timeout of tabTimeouts) {
          clearTimeout(timeout);
          harness.activeTimers.delete(timeout);
        }
        tabTimeouts.clear();
        for (const record of backend.activeStreams.values()) {
          record.aborted = true;
          record.paused = false;
          record.finishGate.resolve();
        }
        backend.releaseAllHeldStreams();
        for (const ch of createdChannels) {
          ch.close();
        }
        createdChannels.clear();
        this.lockManager.releaseAllForOwner(tabId);
      },
    };
  }

  public disposeAll(): void {
    for (const timer of this.activeTimers) {
      clearTimeout(timer);
    }
    this.activeTimers.clear();
  }
}

export function resolveTscBinary(repoRoot: string): string {
  const envBin = process.env.FLM_TSC_BIN;
  if (envBin && envBin.length > 0 && fs.existsSync(envBin)) {
    return envBin;
  }
  const localTsc = path.join(repoRoot, "tests", "web_e2e", "node_modules", ".bin", "tsc");
  if (fs.existsSync(localTsc)) {
    return localTsc;
  }
  return "tsc";
}

export function compileProductionWorkerToCommonJs(repoRoot: string): string {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "flm-worker-cjs-"));
  try {
    const workerSrc = path.join(repoRoot, "app", "web", "flm_worker.ts");
    const tscBin = resolveTscBinary(repoRoot);
    execFileSync(
      tscBin,
      [
        "--strict",
        "--target",
        "ES2022",
        "--module",
        "CommonJS",
        "--moduleResolution",
        "bundler",
        "--lib",
        "ESNext,WebWorker",
        "--outDir",
        tmpDir,
        workerSrc,
      ],
      { stdio: "pipe" },
    );
    const bundle: Record<string, string> = {};
    for (const entry of fs.readdirSync(tmpDir)) {
      if (entry.startsWith("flm_worker") && entry.endsWith(".js")) {
        bundle[entry] = fs.readFileSync(path.join(tmpDir, entry), "utf-8");
      }
    }
    return `${SERIALIZED_BUNDLE_PREFIX}${JSON.stringify(bundle)}`;
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}
