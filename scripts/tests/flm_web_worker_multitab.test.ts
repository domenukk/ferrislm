// Multi-tab Dedicated Web Worker integration test suite for `app/web/flm_worker.ts`.
// Empirically exercises:
//   - Blocker 2: Post-failover strictly monotonic `_event_seq` across `WorkerEventDeduplicator`.
//   - Blocker 3: Per-origin `request_id` / `target_request_id` / `turn_<id>` remapping,
//                cross-tab abort & pause isolation, active map cleanup, and zero `bus` leak.
//   - Blocker 4: Startup/re-election `forward_request` gating and follower orphan error emission
//                on leader tab crash across 2-tab and 3-tab topologies.
//   - Fix 2: Queued follower `abort` while Leader holds `generate` open cancels immediately
//            without chaining `abort` behind `generate` or dispatching to Rust.
//   - Fix 3: Pre-paused follower streaming `generate` upgrades `pendingForwardedRequests` type so
//            `turn_pause_state` does not drop active tracking before a leader crash.

import assert from "node:assert/strict";
import path from "node:path";

import {
  EXPECTED_ORPHAN_ERROR,
  INITIAL_FAKE_EPOCH_MS,
  MultiTabWorkerHarness,
  RPC_BUS_CHANNEL,
  STARTUP_LOCK_DELAY_MS,
  compileProductionWorkerToCommonJs,
  flushAsyncTurns,
} from "./flm_web_worker_multitab_harness";

async function testBlocker2PostFailoverMonotonicEventSeq(compiledWorker: string): Promise<void> {
  const harness = new MultiTabWorkerHarness(compiledWorker);
  // Freeze Date.now() across both tabs so even simultaneous same-millisecond spawns
  // must advance `nextEventSeq` via observed `coordBus` / `bus` / `leader_heartbeat` sequences!
  harness.fakeNowMs = INITIAL_FAKE_EPOCH_MS;

  const tabA = harness.spawnTab("tab-a", "00000000-0000-4000-8000-000000000001");
  await flushAsyncTurns();
  const tabB = harness.spawnTab("tab-b", "00000000-0000-4000-8000-000000000002");
  await flushAsyncTurns();

  try {
    for (const reqId of [1, 2, 3]) {
      tabB.sendFromMainThread({
        type: "render_markdown",
        request_id: reqId,
        text: `# Heading ${reqId}`,
      });
      await tabB.waitForEvent((ev) => ev.type === "markdown_document" && ev.request_id === reqId);
    }

    assert.equal(tabB.deduplicatedEvents.length, 3);
    const preFailoverSeqs = tabB.deduplicatedEvents.map((ev) => {
      assert.equal(typeof ev._event_seq, "number");
      return ev._event_seq as number;
    });
    for (const seq of preFailoverSeqs) {
      assert.ok(
        seq >= INITIAL_FAKE_EPOCH_MS * 1000,
        `Expected epoch-seeded _event_seq, got ${seq}`,
      );
      assert.ok(seq < Number.MAX_SAFE_INTEGER, `_event_seq exceeded MAX_SAFE_INTEGER: ${seq}`);
    }
    const maxPreFailoverSeq = Math.max(...preFailoverSeqs);

    // Crash/close Leader Tab A while Date.now() is still frozen at the exact same millisecond.
    tabA.close();
    await flushAsyncTurns();

    // Tab B is now Leader; send post-failover requests and verify zero events are dropped by deduplicator!
    for (const reqId of [4, 5]) {
      tabB.sendFromMainThread({
        type: "render_markdown",
        request_id: reqId,
        text: `# Post failover ${reqId}`,
      });
      await tabB.waitForEvent((ev) => ev.type === "markdown_document" && ev.request_id === reqId);
    }

    assert.deepEqual(
      tabB.droppedDuplicateSeqs,
      [],
      `Post-failover WorkerEventDeduplicator dropped duplicate _event_seq: ${JSON.stringify(tabB.droppedDuplicateSeqs)}`,
    );
    assert.equal(tabB.deduplicatedEvents.length, 5);
    const postFailoverSeqs = tabB.deduplicatedEvents.slice(3).map((ev) => ev._event_seq as number);
    for (const postSeq of postFailoverSeqs) {
      assert.ok(
        postSeq > maxPreFailoverSeq,
        `Expected post-failover _event_seq (${postSeq}) > pre-failover max (${maxPreFailoverSeq})`,
      );
    }
  } finally {
    tabA.close();
    tabB.close();
    harness.disposeAll();
  }
}

async function testBlocker3RequestIdRemapAbortIsolationAndNoBusLeak(
  compiledWorker: string,
): Promise<void> {
  const harness = new MultiTabWorkerHarness(compiledWorker);
  const busObserverClosed = { closed: false };
  const BusChannelCtor = harness.hub.createChannelConstructor(busObserverClosed);
  const globalBusObserver = new BusChannelCtor(RPC_BUS_CHANNEL);
  const leakedBusPayloads: unknown[] = [];
  globalBusObserver.onmessage = (ev: MessageEvent<unknown>) => {
    leakedBusPayloads.push(ev.data);
  };

  const tabA = harness.spawnTab("tab-a", "00000000-0000-4000-8000-000000000011");
  await flushAsyncTurns();
  const tabB = harness.spawnTab("tab-b", "00000000-0000-4000-8000-000000000012");
  await flushAsyncTurns();

  try {
    // 1. Verify unicast follower response does NOT leak onto global `ferrislm_engine_rpc_bus`.
    tabB.sendFromMainThread({
      type: "render_markdown",
      request_id: 77,
      text: "unicast check",
    });
    await tabB.waitForEvent((ev) => ev.type === "markdown_document" && ev.request_id === 77);
    await flushAsyncTurns();
    assert.equal(
      leakedBusPayloads.length,
      0,
      `Follower response leaked onto global bus: ${JSON.stringify(leakedBusPayloads)}`,
    );
    assert.equal(tabA.mainThreadEvents.length, 0);

    // 2. Hold Tab A's streaming `generate(request_id: 1)` open in flight on Leader Tab A.
    tabA.backend.holdGenerateUntilReleased = true;
    tabA.sendFromMainThread({
      type: "generate",
      request_id: 1,
      messages: [],
      temperature: 0.0,
      top_p: 1.0,
    });
    await tabA.waitForEvent(
      (ev) => ev.type === "token_chunk" && ev.request_id === 1 && ev.text === "tok-1",
    );
    await tabA.backend.waitForActiveStreamCount(1);

    // 3. Tab B sends `abort(request_id: 1)` and `pause_turn(request_id: 1, turn_id: "turn_1")`!
    //    Tab B MUST NOT abort or pause Tab A's in-flight `request_id: 1`!
    tabB.sendFromMainThread({
      type: "abort",
      request_id: 1,
    });
    tabB.sendFromMainThread({
      control_op: "pause_turn",
      request_id: 1,
      turn_id: "turn_1",
    });
    const tabBPauseAck = await tabB.waitForEvent(
      (ev) => ev.type === "turn_pause_state" && ev.request_id === 1,
    );
    assert.equal(tabBPauseAck.turn_id, "turn_1");
    assert.equal(tabBPauseAck.paused, true);

    // Query Tab A's turn_1 pause state from Tab A: MUST still be false!
    tabA.sendFromMainThread({
      control_op: "query_turn_paused",
      request_id: 500,
      target_request_id: 1,
      turn_id: "turn_1",
    });
    const tabAPauseQuery = await tabA.waitForEvent(
      (ev) => ev.type === "turn_pause_state" && ev.request_id === 500,
    );
    assert.equal(tabAPauseQuery.turn_id, "turn_1");
    assert.equal(
      tabAPauseQuery.paused,
      false,
      "Tab B's pause_turn(request_id: 1) leaked across origins and paused Tab A's turn!",
    );

    // Clear Tab B's pre-pause via resume_turn.
    tabB.sendFromMainThread({
      control_op: "resume_turn",
      request_id: 1,
      turn_id: "turn_1",
    });
    const tabBResumeAck = await tabB.waitForEvent(
      (ev) => ev.type === "turn_pause_state" && ev.request_id === 1 && ev.paused === false,
    );
    assert.equal(tabBResumeAck.turn_id, "turn_1");

    // Release Tab A's held stream: Tab A must finish cleanly with `reason: "stop"` (NOT `"abort"`!)
    // and original client `request_id: 1`.
    tabA.backend.releaseAllHeldStreams();
    const tabAFinish = await tabA.waitForEvent((ev) => ev.type === "finish" && ev.request_id === 1);
    assert.equal(
      tabAFinish.reason,
      "stop",
      `Tab B's abort(1) killed Tab A's active stream! Got reason=${String(tabAFinish.reason)}`,
    );

    // 4. Now Tab B starts its OWN streaming `generate(request_id: 1)` and aborts it from Tab B.
    tabA.backend.holdGenerateUntilReleased = true;
    tabB.sendFromMainThread({
      type: "generate",
      request_id: 1,
      messages: [],
      temperature: 0.0,
      top_p: 1.0,
    });
    await tabB.waitForEvent(
      (ev) => ev.type === "token_chunk" && ev.request_id === 1 && ev.text === "tok-1",
    );
    tabB.sendFromMainThread({
      type: "abort",
      request_id: 1,
    });
    const tabBFinish = await tabB.waitForEvent((ev) => ev.type === "finish" && ev.request_id === 1);
    assert.equal(tabBFinish.reason, "abort");
  } finally {
    busObserverClosed.closed = true;
    globalBusObserver.close();
    tabA.close();
    tabB.close();
    harness.disposeAll();
  }
}

async function testBlocker4StartupForwardRequestRace(compiledWorker: string): Promise<void> {
  const harness = new MultiTabWorkerHarness(compiledWorker);
  harness.lockManager.startupAcquireDelayMs = STARTUP_LOCK_DELAY_MS;

  const tabA = harness.spawnTab("tab-a", "00000000-0000-4000-8000-000000000021");
  const tabB = harness.spawnTab("tab-b", "00000000-0000-4000-8000-000000000022");

  try {
    tabB.sendFromMainThread({
      type: "render_markdown",
      request_id: 42,
      text: "# Startup Race",
    });

    const reply = await tabB.waitForEvent(
      (ev) => ev.type === "markdown_document" && ev.request_id === 42,
      1500,
    );
    assert.equal(reply.request_id, 42);
  } finally {
    tabA.close();
    tabB.close();
    harness.disposeAll();
  }
}

async function testBlocker4OrphanedFollowerStreamsFailOnLeaderCrash(
  compiledWorker: string,
): Promise<void> {
  const harness = new MultiTabWorkerHarness(compiledWorker);
  const tabA = harness.spawnTab("tab-a", "00000000-0000-4000-8000-000000000031");
  await flushAsyncTurns();
  const tabB = harness.spawnTab("tab-b", "00000000-0000-4000-8000-000000000032");
  const tabC = harness.spawnTab("tab-c", "00000000-0000-4000-8000-000000000033");
  await flushAsyncTurns();

  try {
    tabB.sendFromMainThread({
      type: "render_markdown",
      request_id: 10,
      text: "# Done before crash",
    });
    await tabB.waitForEvent((ev) => ev.type === "markdown_document" && ev.request_id === 10);

    tabA.backend.holdGenerateUntilReleased = true;
    tabB.sendFromMainThread({
      type: "generate",
      request_id: 11,
      messages: [],
      temperature: 0.0,
      top_p: 1.0,
    });
    await tabB.waitForEvent((ev) => ev.type === "token_chunk" && ev.request_id === 11);

    tabC.sendFromMainThread({
      type: "generate",
      request_id: 21,
      messages: [],
      temperature: 0.0,
      top_p: 1.0,
    });
    await flushAsyncTurns();

    tabA.close();

    const orphanErrB = await tabB.waitForEvent(
      (ev) => ev.type === "error" && ev.request_id === 11,
      1500,
    );
    assert.equal(orphanErrB.error, EXPECTED_ORPHAN_ERROR);

    const orphanErrC = await tabC.waitForEvent(
      (ev) => ev.type === "error" && ev.request_id === 21,
      1500,
    );
    assert.equal(orphanErrC.error, EXPECTED_ORPHAN_ERROR);

    const bogusOrphan10 = tabB.mainThreadEvents.find(
      (ev) => ev.type === "error" && ev.request_id === 10,
    );
    assert.equal(bogusOrphan10, undefined, "Completed request 10 must not be marked orphaned");

    tabC.sendFromMainThread({
      type: "render_markdown",
      request_id: 22,
      text: "# Served by promoted Tab B",
    });
    const postRecoveryReply = await tabC.waitForEvent(
      (ev) => ev.type === "markdown_document" && ev.request_id === 22,
      1500,
    );
    assert.equal(postRecoveryReply.request_id, 22);
  } finally {
    tabA.close();
    tabB.close();
    tabC.close();
    harness.disposeAll();
  }
}

async function testBlocker4FallbackElectionAndCustomTurnIsolation(
  compiledWorker: string,
): Promise<void> {
  const harness = new MultiTabWorkerHarness(compiledWorker);
  harness.enableWebLocks = false;

  const tabA = harness.spawnTab("tab-a", "00000000-0000-4000-8000-000000000041");
  const tabB = harness.spawnTab("tab-b", "00000000-0000-4000-8000-000000000042");

  try {
    tabB.sendFromMainThread({
      type: "render_markdown_ast",
      request_id: 88,
      text: "# Fallback Election",
    });
    const reply = await tabB.waitForEvent(
      (ev) => ev.type === "markdown_document" && ev.request_id === 88,
      2000,
    );
    assert.equal(reply.request_id, 88);

    tabB.sendFromMainThread({
      control_op: "pause_turn",
      request_id: 91,
      turn_id: "conv-shared",
    });
    const pauseB = await tabB.waitForEvent(
      (ev) => ev.type === "turn_pause_state" && ev.request_id === 91,
    );
    assert.equal(pauseB.turn_id, "conv-shared");
    assert.equal(pauseB.paused, true);

    tabA.sendFromMainThread({
      control_op: "query_turn_paused",
      request_id: 92,
      turn_id: "conv-shared",
    });
    const queryA = await tabA.waitForEvent(
      (ev) => ev.type === "turn_pause_state" && ev.request_id === 92,
    );
    assert.equal(queryA.turn_id, "conv-shared");
    assert.equal(queryA.paused, false);
  } finally {
    tabA.close();
    tabB.close();
    harness.disposeAll();
  }
}

async function testFix2QueuedFollowerAbortCancelsBeforeRustDispatch(
  compiledWorker: string,
): Promise<void> {
  const harness = new MultiTabWorkerHarness(compiledWorker);
  const tabA = harness.spawnTab("tab-a", "00000000-0000-4000-8000-000000000051");
  await flushAsyncTurns();
  const tabB = harness.spawnTab("tab-b", "00000000-0000-4000-8000-000000000052");
  await flushAsyncTurns();

  try {
    // 1. Hold Leader Tab A's own `generate(request_id: 1)` open on `dispatchChain`.
    tabA.backend.holdGenerateUntilReleased = true;
    tabA.sendFromMainThread({
      type: "generate",
      request_id: 1,
      messages: [],
      temperature: 0.0,
      top_p: 1.0,
    });
    await tabA.waitForEvent(
      (ev) => ev.type === "token_chunk" && ev.request_id === 1 && ev.text === "tok-1",
    );
    await tabA.backend.waitForActiveStreamCount(1);

    // 2. Follower Tab B submits `generate(request_id: 1)` which queues behind Tab A's stream.
    tabB.sendFromMainThread({
      type: "generate",
      request_id: 1,
      messages: [],
      temperature: 0.0,
      top_p: 1.0,
    });
    await flushAsyncTurns();

    // 3. While Tab A's stream is STILL open in flight, Tab B aborts its queued `request_id: 1`.
    //    Tab B MUST immediately receive `finish(reason: "abort")` BEFORE Tab A releases!
    tabB.sendFromMainThread({
      type: "abort",
      request_id: 1,
    });
    const tabBAbortFinish = await tabB.waitForEvent(
      (ev) => ev.type === "finish" && ev.request_id === 1,
      400,
    );
    assert.equal(tabBAbortFinish.reason, "abort");

    // 4. Release Tab A's stream and verify Tab B's cancelled request was NEVER dispatched to Rust.
    tabA.backend.releaseAllHeldStreams();
    const tabAFinish = await tabA.waitForEvent((ev) => ev.type === "finish" && ev.request_id === 1);
    assert.equal(tabAFinish.reason, "stop");
    await flushAsyncTurns();

    const generateCallsInRust = tabA.backend.receivedInternalRequests.filter(
      (req) => req.type === "generate",
    );
    assert.equal(
      generateCallsInRust.length,
      1,
      `Expected only Tab A's generate to reach Rust, got ${JSON.stringify(generateCallsInRust)}`,
    );
    assert.equal(
      tabB.mainThreadEvents.filter((ev) => ev.type === "token_chunk").length,
      0,
      "Aborted queued request on Tab B must emit zero token_chunk events",
    );
    assert.equal(
      tabB.mainThreadEvents.filter((ev) => ev.type === "finish").length,
      1,
      "Aborted queued request on Tab B must emit exactly one finish event",
    );

    // 5. Subsequent `generate(request_id: 1)` on Tab B must run cleanly, and crashing Tab A later
    //    must NOT emit any bogus orphan error for settled `request_id: 1`.
    tabA.backend.holdGenerateUntilReleased = false;
    tabB.sendFromMainThread({
      type: "generate",
      request_id: 2,
      messages: [],
      temperature: 0.0,
      top_p: 1.0,
    });
    const tabBSecondFinish = await tabB.waitForEvent(
      (ev) => ev.type === "finish" && ev.request_id === 2,
    );
    assert.equal(tabBSecondFinish.reason, "stop");

    tabA.close();
    await flushAsyncTurns();
    const bogusErrors = tabB.mainThreadEvents.filter((ev) => ev.type === "error");
    assert.deepEqual(bogusErrors, []);
  } finally {
    tabA.close();
    tabB.close();
    harness.disposeAll();
  }
}

async function testFix3PrePausedFollowerStreamSurvivesTurnPauseStateAndFailsOnCrash(
  compiledWorker: string,
): Promise<void> {
  const harness = new MultiTabWorkerHarness(compiledWorker);
  const tabA = harness.spawnTab("tab-a", "00000000-0000-4000-8000-000000000061");
  await flushAsyncTurns();
  const tabB = harness.spawnTab("tab-b", "00000000-0000-4000-8000-000000000062");
  const tabC = harness.spawnTab("tab-c", "00000000-0000-4000-8000-000000000063");
  await flushAsyncTurns();

  try {
    tabA.backend.holdGenerateUntilReleased = true;

    // 1. Tab B sends `pause_turn(request_id: 31)` AND immediately sends `generate(request_id: 31)`
    //    back-to-back BEFORE `turn_pause_state` arrives back from Leader Tab A!
    tabB.sendFromMainThread({
      control_op: "pause_turn",
      request_id: 31,
      turn_id: "turn_31",
    });
    tabB.sendFromMainThread({
      type: "generate",
      request_id: 31,
      turn_id: "turn_31",
      messages: [],
      temperature: 0.0,
      top_p: 1.0,
    });

    const pauseAckB = await tabB.waitForEvent(
      (ev) => ev.type === "turn_pause_state" && ev.request_id === 31,
    );
    assert.equal(pauseAckB.paused, true);
    await tabB.waitForEvent((ev) => ev.type === "token_chunk" && ev.request_id === 31);

    // 2. Tab C starts `generate(request_id: 32)` queued behind Tab B, then sends `pause_turn(32)`.
    tabC.sendFromMainThread({
      type: "generate",
      request_id: 32,
      turn_id: "turn_32",
      messages: [],
      temperature: 0.0,
      top_p: 1.0,
    });
    tabC.sendFromMainThread({
      control_op: "pause_turn",
      request_id: 32,
      turn_id: "turn_32",
    });
    const pauseAckC = await tabC.waitForEvent(
      (ev) => ev.type === "turn_pause_state" && ev.request_id === 32,
    );
    assert.equal(pauseAckC.paused, true);
    await flushAsyncTurns();

    // 3. Crash Leader Tab A! Both Tab B (`request_id: 31`) and Tab C (`request_id: 32`) MUST
    //    still have active `pendingForwardedRequests` entries and emit orphan error diagnostics!
    tabA.close();

    const orphanErrB = await tabB.waitForEvent(
      (ev) => ev.type === "error" && ev.request_id === 31,
      800,
    );
    assert.equal(orphanErrB.error, EXPECTED_ORPHAN_ERROR);

    const orphanErrC = await tabC.waitForEvent(
      (ev) => ev.type === "error" && ev.request_id === 32,
      800,
    );
    assert.equal(orphanErrC.error, EXPECTED_ORPHAN_ERROR);
  } finally {
    tabA.close();
    tabB.close();
    tabC.close();
    harness.disposeAll();
  }
}

async function testFix4PerOriginGenerateSessionIdScopingAndOutOfBandSlashCommand(
  compiledWorker: string,
): Promise<void> {
  const harness = new MultiTabWorkerHarness(compiledWorker);
  const tabA = harness.spawnTab("tab-a", "00000000-0000-4000-8000-000000000071");
  await flushAsyncTurns();
  const tabB = harness.spawnTab("tab-b", "00000000-0000-4000-8000-000000000072");
  await flushAsyncTurns();

  try {
    // 1. Hold Tab A's `generate` open while Tab B both toggles `/plan` out-of-band AND queues a
    //    concurrent `generate` sharing the exact same fallback `session_id: "conv_webgpu_default"`.
    tabA.backend.holdGenerateUntilReleased = true;
    tabA.sendFromMainThread({
      type: "generate",
      request_id: 1,
      session_id: "conv_webgpu_default",
      messages: [],
      temperature: 0.0,
      top_p: 1.0,
    });
    await tabA.waitForEvent(
      (ev) => ev.type === "token_chunk" && ev.request_id === 1 && ev.text === "tok-1",
    );
    await tabA.backend.waitForActiveStreamCount(1);

    // 2. While `generate` is STILL held open on `dispatchChain`, Follower Tab B sends `/plan on`
    //    (requestless, matching `WebGpuWorkerSlashExecutor`) and `/plan off` (with `request_id: 99`).
    tabB.sendFromMainThread({
      type: "slash_command",
      conv_id: "conv_webgpu_default",
      command: "/plan on",
    });
    const planOnEv = await tabB.waitForEvent(
      (ev) => ev.kind === "plan_mode_changed" && ev.enabled === true,
      400,
    );
    assert.equal(planOnEv.approved, false);
    assert.equal(tabA.backend.planModeEnabled, true);

    tabB.sendFromMainThread({
      type: "slash_command",
      request_id: 99,
      conv_id: "conv_webgpu_default",
      command: "/plan off",
    });
    const planOffEv = await tabB.waitForEvent(
      (ev) => ev.kind === "plan_mode_changed" && ev.enabled === false && ev.request_id === 99,
      400,
    );
    assert.equal(planOffEv.approved, false);
    assert.equal(tabA.backend.planModeEnabled, false);

    // 3. Also verify `/btw` over worker RPC returns `{ok: false, error: ...}` out-of-band.
    tabA.sendFromMainThread({
      type: "slash_command",
      conv_id: "conv_webgpu_default",
      command: "/btw quick check?",
    });
    const btwErrEv = await tabA.waitForEvent(
      (ev) => ev.ok === false && typeof ev.error === "string" && ev.error.includes("/btw"),
      400,
    );
    assert.equal(btwErrEv.ok, false);

    // 4. Queue Follower Tab B's `generate` with the SAME `session_id: "conv_webgpu_default"` and
    //    release held streams so both Tab A and Tab B complete.
    tabB.sendFromMainThread({
      type: "generate",
      request_id: 1,
      session_id: "conv_webgpu_default",
      messages: [],
      temperature: 0.0,
      top_p: 1.0,
    });
    await flushAsyncTurns();
    tabA.backend.holdGenerateUntilReleased = false;
    tabA.backend.releaseAllHeldStreams();

    await tabA.waitForEvent((ev) => ev.type === "finish" && ev.request_id === 1);
    await tabB.waitForEvent((ev) => ev.type === "finish" && ev.request_id === 1);

    const generateReqs = tabA.backend.receivedInternalRequests.filter(
      (req) => req.type === "generate",
    );
    assert.equal(generateReqs.length, 2);
    assert.equal(generateReqs[0].session_id, `${tabA.workerId}:conv_webgpu_default`);
    assert.equal(generateReqs[1].session_id, `${tabB.workerId}:conv_webgpu_default`);
    assert.notEqual(generateReqs[0].session_id, generateReqs[1].session_id);

    // 5. Closing Leader Tab A must NOT emit any bogus orphan errors for settled `slash_command(99)`.
    tabA.close();
    await flushAsyncTurns();
    assert.deepEqual(
      tabB.mainThreadEvents.filter((ev) => ev.type === "error"),
      [],
    );
  } finally {
    tabA.close();
    tabB.close();
    harness.disposeAll();
  }
}

async function main(): Promise<void> {
  const repoRoot = process.env.FLM_REPO_ROOT
    ? path.resolve(process.env.FLM_REPO_ROOT)
    : path.resolve(__dirname, "..", "..");
  const compiledWorker = compileProductionWorkerToCommonJs(repoRoot);

  const suites: ReadonlyArray<{ name: string; fn: (code: string) => Promise<void> }> = [
    {
      name: "Blocker 2: post-failover monotonic _event_seq",
      fn: testBlocker2PostFailoverMonotonicEventSeq,
    },
    {
      name: "Blocker 3: per-origin request_id remap, abort/pause isolation, zero bus leak",
      fn: testBlocker3RequestIdRemapAbortIsolationAndNoBusLeak,
    },
    {
      name: "Blocker 4a: startup forward_request election race",
      fn: testBlocker4StartupForwardRequestRace,
    },
    {
      name: "Blocker 4b: orphaned follower streams emit diagnostic error on leader crash",
      fn: testBlocker4OrphanedFollowerStreamsFailOnLeaderCrash,
    },
    {
      name: "Blocker 3+4c: BroadcastChannel fallback election & custom turn_id isolation",
      fn: testBlocker4FallbackElectionAndCustomTurnIsolation,
    },
    {
      name: "Fix 2: queued follower abort cancels stream before Rust dispatch",
      fn: testFix2QueuedFollowerAbortCancelsBeforeRustDispatch,
    },
    {
      name: "Fix 3: pre-paused follower stream survives turn_pause_state and fails on crash",
      fn: testFix3PrePausedFollowerStreamSurvivesTurnPauseStateAndFailsOnCrash,
    },
    {
      name: "Fix 4: per-origin generate session_id scoping and out-of-band slash_command sync",
      fn: testFix4PerOriginGenerateSessionIdScopingAndOutOfBandSlashCommand,
    },
  ];

  const failures: string[] = [];
  for (const suite of suites) {
    try {
      await suite.fn(compiledWorker);
      process.stdout.write(`PASS: ${suite.name}\n`);
    } catch (err: unknown) {
      const detail = err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err);
      process.stderr.write(`FAIL: ${suite.name}: ${detail}\n`);
      failures.push(`${suite.name}: ${detail}`);
    }
  }

  if (failures.length > 0) {
    process.exitCode = 1;
    throw new Error(`${failures.length} multi-tab worker test suite(s) failed`);
  }
}

main().catch((err: unknown) => {
  const detail = err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err);
  process.stderr.write(`${detail}\n`);
  process.exitCode = 1;
});
