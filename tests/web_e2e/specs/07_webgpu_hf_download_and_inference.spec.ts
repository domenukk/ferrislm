import { test, expect } from '@playwright/test';
import { FlutterAppPage } from '../fixtures/flutter_page.js';

interface WorkerProtocolOutcome {
  progressCount: number;
  initSuccess: boolean;
  opfsSafetensorsSize: number;
  opfsTokenizerSize: number;
  cachedRepoIds: string[];
  generatedTokens: string[];
  englishAnswer: string;
  englishSecondTurnAnswer: string;
  englishPostReloadAnswer: string;
  englishSafetensorsSize: number;
  deletedRepoId: string;
  opfsSafetensorsExistsAfterDelete: boolean;
  downloadMs: number;
  initMs: number;
  generateMs: number;
  shellStdout: string;
  pythonStdout: string;
  toolReadContent: string;
  multieditStatus: string;
  grepStdout: string;
  pausedState: boolean;
  resumedState: boolean;
}

test.describe('HuggingFace Hub to OPFS Download and WebGPU Worker Inference (L66.7 / L67.7.2)', () => {
  test('serves HuggingFace tree/revision API and HTTP 206 Range slices from ranged_test_server', async ({
    request,
  }) => {
    const treeResp = await request.get(
      '/api/models/test-org/tiny-flm/tree/main?recursive=true',
    );
    expect(treeResp.status()).toBe(200);
    const treeJson = (await treeResp.json()) as Array<{
      type: string;
      path: string;
      size: number;
      lfs?: { oid: string; size: number };
    }>;
    expect(Array.isArray(treeJson)).toBe(true);
    const safetensorsEntry = treeJson.find((item) => item.path === 'model.safetensors');
    expect(safetensorsEntry).toBeDefined();
    expect(safetensorsEntry?.size).toBe(54589);
    expect(safetensorsEntry?.lfs?.oid).toHaveLength(64);

    const rangeResp = await request.get(
      '/test-org/tiny-flm/resolve/main/model.safetensors',
      {
        headers: { Range: 'bytes=0-63' },
      },
    );
    expect(rangeResp.status()).toBe(206);
    const body = await rangeResp.body();
    expect(body.byteLength).toBe(64);
  });

  test('downloads test-org/tiny-flm into real OPFS via Web Worker, streams tokens, and evicts cache', async ({
    page,
  }) => {
    test.setTimeout(150_000);
    const app = new FlutterAppPage(page);
    await app.gotoApp('/');

    const outcome = await page.evaluate(async (): Promise<WorkerProtocolOutcome> => {
      const origin = window.location.origin;
      const worker = new Worker(`${origin}/flm_worker.js`, { type: 'module' });

      const sendAndCollect = (
        msg: Record<string, unknown>,
        untilTypes: string[],
      ): Promise<Array<Record<string, unknown>>> =>
        new Promise((resolve, reject) => {
          const collected: Array<Record<string, unknown>> = [];
          const timeoutId = window.setTimeout(() => {
            worker.removeEventListener('message', onMsg);
            reject(
              new Error(
                `Timed out waiting for ${untilTypes.join(', ')} on req=${String(msg.type)} (collected=${JSON.stringify(collected)})`,
              ),
            );
          }, 60000);

          function onMsg(ev: MessageEvent): void {
            const raw = ev.data;
            const parsed: Record<string, unknown> =
              typeof raw === 'string' ? (JSON.parse(raw) as Record<string, unknown>) : raw;
            collected.push(parsed);
            const msgType = typeof parsed.type === 'string' ? parsed.type : '';
            if (msgType === 'error') {
              window.clearTimeout(timeoutId);
              worker.removeEventListener('message', onMsg);
              reject(new Error(`Worker returned error: ${JSON.stringify(parsed)}`));
              return;
            }
            if (untilTypes.includes(msgType)) {
              window.clearTimeout(timeoutId);
              worker.removeEventListener('message', onMsg);
              resolve(collected);
            }
          }

          worker.addEventListener('message', onMsg);
          worker.postMessage(JSON.stringify(msg));
        });

      await sendAndCollect({ type: 'probe' }, ['probe_result']);

      const dlStart = performance.now();
      const dlMessages = await sendAndCollect(
        {
          type: 'download_hf_model',
          request_id: 101,
          repo_id: 'test-org/tiny-flm',
          revision: 'main',
          hf_token: null,
          base_url: origin,
        },
        ['finish'],
      );
      const downloadMs = performance.now() - dlStart;
      const progressCount = dlMessages.filter((m) => m.type === 'download_progress').length;

      const initStart = performance.now();
      const initMessages = await sendAndCollect(
        {
          type: 'initialize',
          model_name: 'test-org/tiny-flm',
          max_context_length: 128,
        },
        ['init_result'],
      );
      const initMs = performance.now() - initStart;
      const initEvent = initMessages.find((m) => m.type === 'init_result');
      const initSuccess = Boolean(initEvent?.success);

      const rootDir = await navigator.storage.getDirectory();
      const stFileHandle = await rootDir.getFileHandle(
        'test-org__tiny-flm__model.safetensors',
        { create: false },
      );
      const stFile = await stFileHandle.getFile();
      const opfsSafetensorsSize = stFile.size;

      const tokFileHandle = await rootDir.getFileHandle(
        'test-org__tiny-flm__tokenizer.json',
        { create: false },
      );
      const tokFile = await tokFileHandle.getFile();
      const opfsTokenizerSize = tokFile.size;

      const listMessages = await sendAndCollect(
        { type: 'list_cached_opfs_models', request_id: 102 },
        ['cached_models_list'],
      );
      const listEvent = listMessages.find((m) => m.type === 'cached_models_list');
      const modelsArr = Array.isArray(listEvent?.models)
        ? (listEvent.models as Array<{ repo_id: string }>)
        : [];
      const cachedRepoIds = modelsArr.map((entry) => entry.repo_id);

      const genStart = performance.now();
      const genMessages = await sendAndCollect(
        {
          type: 'generate',
          request_id: 103,
          messages: [
            {
              id: 'pw-msg-1',
              role: 'User',
              content: [{ Text: 'Hello world from flm' }],
              meta: { timestamp_ms: null, token_count: null, model_id: null },
            },
          ],
          temperature: 0.0,
          top_p: 1.0,
          max_tokens: 4,
        },
        ['finish'],
      );
      const generateMs = performance.now() - genStart;
      const generatedTokens = genMessages
        .filter((m) => m.type === 'token_chunk')
        .map((m) => (typeof m.text === 'string' ? m.text : ''));

      await sendAndCollect(
        {
          type: 'workspace_write_file',
          request_id: 201,
          path: '/workspace/e2e_worker_notes.txt',
          content: 'line1\nline2\nline3\n',
        },
        ['workspace_write_file'],
      );
      const shellMessages = await sendAndCollect(
        {
          type: 'terminal_exec',
          request_id: 202,
          command: 'cat /workspace/e2e_worker_notes.txt | wc -l',
          engine: 'flm_box',
        },
        ['terminal_exec'],
      );
      const shellEvent = shellMessages.find((m) => m.type === 'terminal_exec');
      const shellStdout =
        typeof shellEvent?.stdout === 'string' ? shellEvent.stdout.trim() : '';

      const pyMessages = await sendAndCollect(
        {
          type: 'run_script',
          request_id: 203,
          code: 'val = 6 * 7\nprint(val)',
        },
        ['run_script'],
      );
      const pyEvent = pyMessages.find((m) => m.type === 'run_script');
      const pythonStdout =
        typeof pyEvent?.stdout === 'string' ? pyEvent.stdout.trim() : '';

      const toolMessages = await sendAndCollect(
        {
          type: 'tool_call',
          request_id: 204,
          tool_name: 'read_file',
          params: { path: '/workspace/e2e_worker_notes.txt' },
        },
        ['tool_call_result'],
      );
      const toolEvent = toolMessages.find((m) => m.type === 'tool_call_result');
      const toolResultObj = (toolEvent?.result ?? {}) as Record<string, unknown>;
      const toolReadContent =
        typeof toolResultObj.content === 'string' ? toolResultObj.content : '';

      const multieditMessages = await sendAndCollect(
        {
          type: 'tool_call',
          request_id: 205,
          tool: 'multiedit',
          params: {
            path: '/workspace/e2e_worker_notes.txt',
            edits: [
              { old_string: 'line2', new_string: 'line2_edited_by_agent' },
            ],
          },
        },
        ['tool_call_result'],
      );
      const multieditEvent = multieditMessages.find((m) => m.type === 'tool_call_result');
      const multieditStatus =
        typeof multieditEvent?.status === 'string' ? multieditEvent.status : '';

      const grepMessages = await sendAndCollect(
        {
          type: 'tool_call',
          request_id: 206,
          tool: 'grep',
          params: {
            pattern: 'line2_edited_by_agent',
            path: '/workspace',
          },
        },
        ['tool_call_result'],
      );
      const grepEvent = grepMessages.find((m) => m.type === 'tool_call_result');
      const grepResObj = (grepEvent?.result ?? {}) as Record<string, unknown>;
      const grepStdout =
        typeof grepResObj.stdout === 'string' ? grepResObj.stdout.trim() : '';

      const pauseMessages = await sendAndCollect(
        {
          control_op: 'pause_turn',
          request_id: 207,
          turn_id: 'turn_207',
        },
        ['turn_pause_state'],
      );
      const pauseEvent = pauseMessages.find((m) => m.type === 'turn_pause_state');
      const pausedState = Boolean(pauseEvent?.paused);

      const resumeMessages = await sendAndCollect(
        {
          control_op: 'resume_turn',
          request_id: 207,
          turn_id: 'turn_207',
        },
        ['turn_pause_state'],
      );
      const resumeEvent = resumeMessages.find((m) => m.type === 'turn_pause_state');
      const resumedState = Boolean(resumeEvent?.paused);

      const delMessages = await sendAndCollect(
        {
          type: 'delete_opfs_model',
          request_id: 104,
          repo_id: 'test-org/tiny-flm',
        },
        ['model_deleted'],
      );
      const delEvent = delMessages.find((m) => m.type === 'model_deleted');
      const deletedRepoId =
        typeof delEvent?.repo_id === 'string' ? delEvent.repo_id : '';

      let opfsSafetensorsExistsAfterDelete = true;
      try {
        const afterHandle = await rootDir.getFileHandle(
          'test-org__tiny-flm__model.safetensors',
          { create: false },
        );
        const afterFile = await afterHandle.getFile();
        opfsSafetensorsExistsAfterDelete = afterFile.size > 0;
      } catch {
        opfsSafetensorsExistsAfterDelete = false;
      }

      await sendAndCollect(
        {
          type: 'download_hf_model',
          request_id: 301,
          repo_id: 'test-org/flm-tiny-english',
          revision: 'main',
          hf_token: null,
          base_url: origin,
        },
        ['finish'],
      );
      const englishStHandle = await rootDir.getFileHandle(
        'test-org__flm-tiny-english__model.safetensors',
        { create: false },
      );
      const englishSafetensorsSize = (await englishStHandle.getFile()).size;
      await sendAndCollect(
        {
          type: 'initialize',
          model_name: 'test-org/flm-tiny-english',
          max_context_length: 1024,
        },
        ['init_result'],
      );
      const englishMessages = await sendAndCollect(
        {
          type: 'generate',
          request_id: 302,
          messages: [
            {
              id: 'pw-msg-france',
              role: 'User',
              content: [
                {
                  Text: 'What is the capital of France? Answer in one short sentence.',
                },
              ],
              meta: { timestamp_ms: null, token_count: null, model_id: null },
            },
          ],
          temperature: 0.0,
          top_p: 1.0,
          max_tokens: 16,
        },
        ['finish'],
      );
      const englishAnswer = englishMessages
        .filter((m) => m.type === 'token_chunk' && !m.is_reasoning)
        .map((m) => (typeof m.text === 'string' ? m.text : ''))
        .join('')
        .trim();

      // Second inference run on the same initialized worker (multi-turn KV prefix reuse)
      const secondTurnMessages = await sendAndCollect(
        {
          type: 'generate',
          request_id: 303,
          messages: [
            {
              id: 'pw-msg-france',
              role: 'User',
              content: [
                {
                  Text: 'What is the capital of France? Answer in one short sentence.',
                },
              ],
              meta: { timestamp_ms: null, token_count: null, model_id: null },
            },
            {
              id: 'pw-msg-france-ans',
              role: 'Assistant',
              content: [{ Text: englishAnswer }],
              meta: { timestamp_ms: null, token_count: null, model_id: null },
            },
            {
              id: 'pw-msg-france-2',
              role: 'User',
              content: [
                {
                  Text: 'What is the capital of France? Answer in one short sentence.',
                },
              ],
              meta: { timestamp_ms: null, token_count: null, model_id: null },
            },
          ],
          temperature: 0.0,
          top_p: 1.0,
          max_tokens: 16,
        },
        ['finish'],
      );
      const englishSecondTurnAnswer = secondTurnMessages
        .filter((m) => m.type === 'token_chunk' && !m.is_reasoning)
        .map((m) => (typeof m.text === 'string' ? m.text : ''))
        .join('')
        .trim();

      worker.terminate();

      // Simulate page/worker reload: spawn a fresh Worker against the persisted OPFS model without re-downloading
      const workerAfterReload = new Worker(`${origin}/flm_worker.js`, { type: 'module' });
      const sendAndCollectReloaded = (
        msg: Record<string, unknown>,
        untilTypes: string[],
      ): Promise<Array<Record<string, unknown>>> =>
        new Promise((resolve, reject) => {
          const collected: Array<Record<string, unknown>> = [];
          const timeoutId = window.setTimeout(() => {
            workerAfterReload.removeEventListener('message', onMsg);
            reject(new Error(`Timed out on reloaded worker req=${String(msg.type)}`));
          }, 90000);
          function onMsg(ev: MessageEvent): void {
            const raw = ev.data;
            const parsed: Record<string, unknown> =
              typeof raw === 'string' ? (JSON.parse(raw) as Record<string, unknown>) : raw;
            collected.push(parsed);
            const msgType = typeof parsed.type === 'string' ? parsed.type : '';
            if (msgType === 'error') {
              window.clearTimeout(timeoutId);
              workerAfterReload.removeEventListener('message', onMsg);
              reject(new Error(`Reloaded worker returned error: ${JSON.stringify(parsed)}`));
              return;
            }
            if (untilTypes.includes(msgType)) {
              window.clearTimeout(timeoutId);
              workerAfterReload.removeEventListener('message', onMsg);
              resolve(collected);
            }
          }
          workerAfterReload.addEventListener('message', onMsg);
          workerAfterReload.postMessage(JSON.stringify(msg));
        });

      await sendAndCollectReloaded(
        {
          type: 'initialize',
          model_name: 'test-org/flm-tiny-english',
          max_context_length: 1024,
        },
        ['init_result'],
      );
      const postReloadMessages = await sendAndCollectReloaded(
        {
          type: 'generate',
          request_id: 304,
          messages: [
            {
              id: 'pw-msg-france-reload',
              role: 'User',
              content: [
                {
                  Text: 'What is the capital of France? Answer in one short sentence.',
                },
              ],
              meta: { timestamp_ms: null, token_count: null, model_id: null },
            },
          ],
          temperature: 0.0,
          top_p: 1.0,
          max_tokens: 16,
        },
        ['finish'],
      );
      const englishPostReloadAnswer = postReloadMessages
        .filter((m) => m.type === 'token_chunk' && !m.is_reasoning)
        .map((m) => (typeof m.text === 'string' ? m.text : ''))
        .join('')
        .trim();
      workerAfterReload.terminate();

      return {
        progressCount,
        initSuccess,
        opfsSafetensorsSize,
        opfsTokenizerSize,
        cachedRepoIds,
        generatedTokens,
        englishAnswer,
        englishSecondTurnAnswer,
        englishPostReloadAnswer,
        englishSafetensorsSize,
        deletedRepoId,
        opfsSafetensorsExistsAfterDelete,
        downloadMs,
        initMs,
        generateMs,
        shellStdout,
        pythonStdout,
        toolReadContent,
        multieditStatus,
        grepStdout,
        pausedState,
        resumedState,
      };
    });

    console.info(
      `[WORKER_E2E_PERF] downloadMs=${outcome.downloadMs.toFixed(1)}ms, initMs=${outcome.initMs.toFixed(1)}ms, generateMs=${outcome.generateMs.toFixed(1)}ms, tokens=${outcome.generatedTokens.length}, englishAnswer=${outcome.englishAnswer}`,
    );

    expect(outcome.progressCount).toBeGreaterThan(0);
    expect(outcome.initSuccess).toBe(true);
    expect(outcome.opfsSafetensorsSize).toBe(54589);
    expect(outcome.opfsTokenizerSize).toBe(5879);
    expect(outcome.cachedRepoIds).toContain('test-org/tiny-flm');
    expect(outcome.generatedTokens.length).toBeGreaterThanOrEqual(1);
    expect(outcome.generatedTokens.join('').length).toBeGreaterThan(0);
    if (outcome.englishSafetensorsSize > 1_000_000) {
      expect(outcome.englishAnswer).toContain('Paris');
      expect(outcome.englishSecondTurnAnswer).toContain('Paris');
      expect(outcome.englishPostReloadAnswer).toContain('Paris');
    } else {
      // Clean CI runners serve the deterministic 54,589 B synthetic tiny fixture instead of a 625 MB checkpoint.
      expect(outcome.englishAnswer.length).toBeGreaterThan(0);
      expect(outcome.englishSecondTurnAnswer.length).toBeGreaterThan(0);
      expect(outcome.englishPostReloadAnswer).toBe(outcome.englishAnswer);
    }
    expect(outcome.deletedRepoId).toBe('test-org/tiny-flm');
    expect(outcome.opfsSafetensorsExistsAfterDelete).toBe(false);
    expect(outcome.downloadMs).toBeGreaterThan(0);
    expect(outcome.initMs).toBeGreaterThan(0);
    expect(outcome.generateMs).toBeGreaterThan(0);
    expect(outcome.shellStdout).toBe('3');
    expect(outcome.pythonStdout).toBe('42');
    expect(outcome.toolReadContent).toBe('line1\nline2\nline3\n');
    expect(outcome.multieditStatus).toBe('ok');
    expect(outcome.grepStdout).toContain('line2_edited_by_agent');
    expect(outcome.pausedState).toBe(true);
    expect(outcome.resumedState).toBe(false);

    // Reload Flutter UI so ModelManagerNotifier picks up `test-org/flm-tiny-english` written by the standalone worker.
    await app.gotoApp('/');
    await app.submitPromptViaEnter('Hello');
    const closeSetupDialogBtn = page.getByRole('button', { name: 'Close', exact: true });
    if (await closeSetupDialogBtn.isVisible()) {
      await closeSetupDialogBtn.click();
      await page.waitForTimeout(300);
    }
    const hasHelloTurn = await app.containsSemanticsText('Hello');
    expect(hasHelloTurn).toBe(true);
  });

  test('drives Flutter Web UI through Onboarding (Steps 1-4), downloads model into OPFS, runs WebGPU inference, and measures performance', async ({
    page,
  }) => {
    test.setTimeout(150_000);
    const consoleLogs: string[] = [];
    page.on('console', (msg) => {
      consoleLogs.push(`[${msg.type()}] ${msg.text()}`);
    });

    const app = new FlutterAppPage(page);
    await app.gotoApp('/?route=chat&hf_base_url=origin');

    // Verify we start on consolidated EmptyChatView setup screen (L147.B.1 / L150.D.2)
    await expect
      .poll(
        async () =>
          (await app.containsSemanticsText('Set Up ')) ||
          (await app.containsSemanticsText('Download ')) ||
          (await app.containsSemanticsText('All models')),
        {
          timeout: 15_000,
        },
      )
      .toBe(true);

    // Trigger 1-click recommended model download directly from EmptyChatView
    const uiDownloadStart = Date.now();
    const downloadBtn = app.semanticsButton(/^Set Up |^Download(\b|\s)/i).first();
    await expect(downloadBtn).toBeVisible();
    await downloadBtn.click();

    const probeDownloadedOpfsModel = async (): Promise<{
      safetensorsBytes: number;
      tokenizerBytes: number;
    } | null> => {
      return await page.evaluate(async () => {
        interface IterableDirectoryHandle extends FileSystemDirectoryHandle {
          entries(): AsyncIterableIterator<[string, FileSystemHandle]>;
        }
        try {
          const rootDir = (await navigator.storage.getDirectory()) as IterableDirectoryHandle;
          const sizes = new Map<string, number>();
          for await (const [name, handle] of rootDir.entries()) {
            if (handle.kind === 'file') {
              const file = await (handle as FileSystemFileHandle).getFile();
              sizes.set(name, file.size);
            }
          }
          const suffix = '__model.safetensors';
          for (const [name, stSize] of sizes.entries()) {
            if (!name.endsWith(suffix)) {
              continue;
            }
            const prefix = name.slice(0, -suffix.length);
            const tokSize = sizes.get(`${prefix}__tokenizer.json`);
            if (stSize === 54589 && tokSize === 5879) {
              return { safetensorsBytes: stSize, tokenizerBytes: tokSize };
            }
          }
        } catch {
          return null;
        }
        return null;
      });
    };

    // Wait for OPFS download to complete and model to become Active / Ready in UI
    await expect
      .poll(async () => (await probeDownloadedOpfsModel()) !== null, {
        timeout: 30_000,
        intervals: [500, 1000],
      })
      .toBe(true);
    const uiDownloadWallMs = Date.now() - uiDownloadStart;

    // Verify real OPFS files were written by the UI-triggered download
    const opfsCheck = await probeDownloadedOpfsModel();
    if (opfsCheck === null) {
      throw new Error('No downloaded checkpoint found in OPFS');
    }
    expect(opfsCheck.safetensorsBytes).toBe(54589);
    expect(opfsCheck.tokenizerBytes).toBe(5879);

    // Navigate back to Conversations view if Model Management screen was opened by Setup button
    if (!(await app.composerTextarea.isVisible())) {
      const convTab = page.getByRole('button', { name: /^Conversations\b/i }).first();
      if (await convTab.isVisible()) {
        await convTab.click();
        await page.waitForTimeout(500);
      }
    }

    // If Permissions & Sandbox button is still visible on EmptyChatView, open and complete it
    const permsBtn = page.getByRole('button', { name: /Permissions & Sandbox/i });
    if (await permsBtn.isVisible()) {
      await permsBtn.click();
      await expect
        .poll(async () => await app.containsSemanticsText('Permissions & Sandbox Onboarding'), {
          timeout: 10_000,
        })
        .toBe(true);
      const applyFinishBtn = page.getByRole('button', { name: /Apply & Finish/i });
      await expect(applyFinishBtn).toBeVisible();
      await applyFinishBtn.click();
      await page.waitForTimeout(500);
    }

    // Wait for Chat Composer to be unlocked and ready
    await expect(app.composerTextarea).toBeVisible({ timeout: 15_000 });

    // Submit prompt in Chat UI and measure end-to-end WebGPU inference in browser
    const promptText = 'Hello from browser E2E';
    const inferStart = Date.now();
    await app.typeComposer(promptText);
    await page.keyboard.press('Enter');

    // Wait for WebGPU tokens to stream into the Chat UI
    const expandBtns = page.getByRole('button', { name: 'Expand', exact: true });
    const ferrisAvatars = page.getByRole('button', { name: /Ferris Mascot Avatar/i });
    const hasStreamedTurnTokens = async (minAssistantTurns: number): Promise<boolean> => {
      const texts = await app.getSemanticsTextList();
      const streamedAssistantTurns = texts.filter((t) => {
        if (!t.includes('Ferris Mascot Avatar')) {
          return false;
        }
        const prefix = t.replace('Ferris Mascot Avatar', '').trim();
        return (
          prefix.length > 0 &&
          !prefix.startsWith('Reading prompt') &&
          !prefix.startsWith('Generating') &&
          !prefix.startsWith('KV Prefill')
        );
      });
      return streamedAssistantTurns.length >= minAssistantTurns;
    };
    await expect
      .poll(
        async () => {
          if ((await app.turnStatsButtons.count()) >= 1) return true;
          if ((await expandBtns.count()) >= 1) return true;
          return (
            (await hasStreamedTurnTokens(1)) ||
            ((await ferrisAvatars.count()) >= 1 && (await app.containsSemanticsText('tok/s')))
          );
        },
        { timeout: 45_000 },
      )
      .toBe(true);

    // If software WebGPU (SwiftShader) is still streaming toward 2048 max_tokens, click Stop once tokens have streamed
    const stopBtn = page.getByRole('button', { name: 'Stop', exact: true });
    const stopTurnIfStillStreaming = async (): Promise<void> => {
      const visible = await stopBtn.isVisible();
      if (visible === false) {
        return;
      }
      await Promise.race([
        stopBtn.click({ force: true, timeout: 3_000 }).then(
          () => 'clicked',
          (err: unknown) => String(err),
        ),
        stopBtn.waitFor({ state: 'hidden', timeout: 15_000 }),
      ]);
      await expect(stopBtn).toBeHidden({ timeout: 15_000 });
    };
    await stopTurnIfStillStreaming();
    const inferWallMs = Date.now() - inferStart;

    // Verify user prompt is rendered and no error banner was emitted
    expect(await app.containsSemanticsText(promptText)).toBe(true);
    expect(await app.containsSemanticsText('No model selected')).toBe(false);

    // Run a SECOND WebGPU inference turn in the same conversation before reload
    const secondPromptText = 'Second WebGPU turn before reload';
    await app.typeComposer(secondPromptText);
    await page.keyboard.press('Enter');
    await expect
      .poll(
        async () => {
          if ((await expandBtns.count()) >= 2) return true;
          return await hasStreamedTurnTokens(2);
        },
        { timeout: 45_000 },
      )
      .toBe(true);
    await stopTurnIfStillStreaming();
    expect(await app.containsSemanticsText(secondPromptText)).toBe(true);
    expect(await app.containsSemanticsText('No model selected')).toBe(false);

    // Type an unsent draft in the composer, reload the page, and verify we resume where we were
    const draftBeforeReload = 'Third WebGPU turn after reload';
    await app.typeComposer(draftBeforeReload);
    expect(await app.getComposerValue()).toBe(draftBeforeReload);

    await page.reload();
    await app.activateSemanticsTree();

    // Wait for session restoration to reload the active conversation and OPFS model
    await expect
      .poll(
        async () =>
          (await app.containsSemanticsText(promptText)) &&
          (await app.containsSemanticsText(secondPromptText)),
        { timeout: 20_000 },
      )
      .toBe(true);
    expect(await app.getComposerValue()).toBe(draftBeforeReload);
    expect(await app.containsSemanticsText('No model selected')).toBe(false);

    // Submit the restored composer draft (Turn 3) after page reload and verify WebGPU inference works
    await page.keyboard.press('Enter');
    await expect
      .poll(
        async () => {
          if ((await expandBtns.count()) >= 3) return true;
          return await hasStreamedTurnTokens(3);
        },
        { timeout: 45_000 },
      )
      .toBe(true);
    await stopTurnIfStillStreaming();
    expect(await app.containsSemanticsText(draftBeforeReload)).toBe(true);
    expect(await app.containsSemanticsText('No model selected')).toBe(false);

    // Open Turn Statistics (NerdStats) if present to inspect live performance telemetry
    if ((await app.turnStatsButtons.count()) > 0) {
      await app.turnStatsButtons.first().click();
      await page.waitForTimeout(500);
    }
    const postInferSemantics = await app.getSemanticsTextList();
    const joinedSemantics = postInferSemantics.join(' | ');

    console.info(
      `[BROWSER_E2E_PERF] uiDownloadWallMs=${uiDownloadWallMs}ms, opfsSafetensorsBytes=${opfsCheck.safetensorsBytes}, inferWallMs=${inferWallMs}ms`,
    );
    expect(uiDownloadWallMs).toBeGreaterThan(0);
    expect(inferWallMs).toBeGreaterThan(0);
    expect(joinedSemantics.length).toBeGreaterThan(0);
  });
});

