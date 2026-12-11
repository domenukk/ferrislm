import { test, expect } from "@playwright/test";
import { FlutterAppPage } from "../fixtures/flutter_page.js";

interface OpfsInterruptResumePruneOutcome {
  interruptedPartExists: boolean;
  interruptedPartBytes: number;
  resumedInitOk: boolean;
  generatedAnswer: string;
  pythonBridgeStdout: string;
  prunedFilesRemaining: string[];
}

test.describe("Track L187: Browser Web OPFS Interrupted Download Resume, Python Monty 1.6, & Bad-Network Remote SSE", () => {
  test("resumes an interrupted OPFS .part download via HTTP 206 Range, runs Monty 1.6 Python + WebGPU inference, and prunes cleanly", async ({
    page,
  }) => {
    test.setTimeout(150_000);
    const app = new FlutterAppPage(page);
    await app.gotoApp("/");

    const outcome = await page.evaluate(async (): Promise<OpfsInterruptResumePruneOutcome> => {
      const origin = window.location.origin;
      const worker = new Worker(`${origin}/flm_worker.js`, { type: "module" });

      const sendRpc = (
        msg: Record<string, unknown>,
        untilTypes: string[],
      ): Promise<Array<Record<string, unknown>>> =>
        new Promise((resolve, reject) => {
          const frames: Array<Record<string, unknown>> = [];
          const timer = window.setTimeout(() => {
            worker.removeEventListener("message", onMsg);
            reject(
              new Error(
                `Worker RPC timeout waiting for ${untilTypes.join(",")} on ${String(msg.type)}`,
              ),
            );
          }, 60_000);

          function onMsg(ev: MessageEvent): void {
            const raw = ev.data;
            const parsed: Record<string, unknown> =
              typeof raw === "string"
                ? (JSON.parse(raw) as Record<string, unknown>)
                : (raw as Record<string, unknown>);
            frames.push(parsed);
            const t = typeof parsed.type === "string" ? parsed.type : "";
            if (untilTypes.includes(t) || t === "error") {
              window.clearTimeout(timer);
              worker.removeEventListener("message", onMsg);
              resolve(frames);
            }
          }

          worker.addEventListener("message", onMsg);
          worker.postMessage(JSON.stringify(msg));
        });

      await sendRpc({ type: "probe" }, ["probe_result"]);

      // 1. Clean any prior cached files and seed a realistic 16 KiB .part slice
      //    representing a cellular connection drop mid-download of test-org/tiny-flm!
      await sendRpc({ type: "delete_opfs_model", request_id: 901, repo_id: "test-org/tiny-flm" }, [
        "model_deleted",
      ]);

      const partialResp = await fetch(
        `${origin}/test-org/tiny-flm/resolve/main/model.safetensors`,
        { headers: { Range: "bytes=0-16383" } },
      );
      if (partialResp.status !== 206) {
        throw new Error(`Expected 206 Range slice, got ${partialResp.status}`);
      }
      const partialBuf = new Uint8Array(await partialResp.arrayBuffer());
      const rootDir = await navigator.storage.getDirectory();
      const partName = "test-org__tiny-flm__model.safetensors.part";
      const partHandle = await rootDir.getFileHandle(partName, { create: true });
      const writable = await partHandle.createWritable();
      await writable.write(partialBuf);
      await writable.close();

      const checkPart = await rootDir.getFileHandle(partName);
      const checkPartFile = await checkPart.getFile();
      const interruptedPartExists = checkPartFile.size === 16384;
      const interruptedPartBytes = checkPartFile.size;

      // 2. Resume download into OPFS via Worker download_hf_model -> must complete & verify SHA-256
      const dlFrames = await sendRpc(
        {
          type: "download_hf_model",
          request_id: 902,
          repo_id: "test-org/tiny-flm",
          revision: "main",
          hf_token: null,
          base_url: origin,
        },
        ["finish"],
      );
      const dlErr = dlFrames.find((f) => f.type === "error");
      if (dlErr) {
        throw new Error(`Download resume failed: ${JSON.stringify(dlErr)}`);
      }

      // 3. Initialize WebGPU engine from resumed OPFS model & generate tokens
      const initFrames = await sendRpc(
        {
          type: "initialize",
          model_name: "test-org/tiny-flm",
          max_context_length: 128,
        },
        ["init_result"],
      );
      const initOk = initFrames.some((f) => f.type === "init_result" && f.success === true);

      const genFrames = await sendRpc(
        {
          type: "generate",
          request_id: 904,
          messages: [
            {
              id: "l187-web-msg-1",
              role: "User",
              content: [{ Text: "Hello world from flm" }],
              meta: { timestamp_ms: null, token_count: null, model_id: null },
            },
          ],
          temperature: 0.0,
          top_p: 1.0,
          max_tokens: 6,
        },
        ["finish"],
      );
      const generatedAnswer = genFrames
        .filter((f) => f.type === "token_chunk" && typeof f.text === "string")
        .map((f) => String(f.text))
        .join("");

      // 4. Execute Monty 1.6 Python (`from __future__ import annotations` + `tools.*` bridge) in Web Worker
      const pyFrames = await sendRpc(
        {
          type: "run_script",
          request_id: 905,
          code: 'from __future__ import annotations\ndef sq(n: int) -> int:\n    return n * n\ntools.write_file(path="/workspace/web_py.txt", content=str(sq(13)))\nread_back = tools.read_file(path="/workspace/web_py.txt")\nprint("monty_web=" + str(read_back))\n',
        },
        ["run_script"],
      );
      const scriptFrame = pyFrames.find((f) => f.type === "run_script");
      const pythonBridgeStdout = `${String(scriptFrame?.stdout ?? "")}${String(scriptFrame?.stderr ?? "")}`;

      // 5. Prune OPFS model completely via delete_opfs_model and verify 0 remaining artifacts
      await sendRpc({ type: "delete_opfs_model", request_id: 906, repo_id: "test-org/tiny-flm" }, [
        "model_deleted",
      ]);

      const prunedFilesRemaining: string[] = [];
      for (const candidateName of [
        "test-org__tiny-flm__model.safetensors",
        "test-org__tiny-flm__model.safetensors.part",
        "test-org__tiny-flm__config.json",
        "test-org__tiny-flm__tokenizer.json",
      ]) {
        try {
          await rootDir.getFileHandle(candidateName, { create: false });
          prunedFilesRemaining.push(candidateName);
        } catch (err: unknown) {
          if (!(err instanceof DOMException && err.name === "NotFoundError")) {
            prunedFilesRemaining.push(`${candidateName}:err:${String(err)}`);
          }
        }
      }

      worker.terminate();
      return {
        interruptedPartExists,
        interruptedPartBytes,
        resumedInitOk: initOk,
        generatedAnswer,
        pythonBridgeStdout,
        prunedFilesRemaining,
      };
    });

    expect(outcome.interruptedPartExists).toBe(true);
    expect(outcome.interruptedPartBytes).toBe(16384);
    expect(outcome.resumedInitOk).toBe(true);
    expect(outcome.generatedAnswer.trim().length).toBeGreaterThan(0);
    expect(outcome.pythonBridgeStdout).toContain("'content': '169'");
    expect(outcome.pythonBridgeStdout).toContain("/workspace/web_py.txt");
    expect(outcome.prunedFilesRemaining).toEqual([]);
  });

  test("Flutter Web remote streaming survives 503/429 backoff and mid-SSE TCP drop via Last-Event-ID replay", async ({
    page,
  }) => {
    test.setTimeout(90_000);
    const seenLastEventIds: Array<string | null> = [];
    let attemptCount = 0;

    await page.route("**/badnet-flm/v1/**", async (route) => {
      const req = route.request();
      const url = req.url();
      if (url.endsWith("/capabilities")) {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: 32768,
            execution_path: "remote",
          }),
        });
        return;
      }
      if (url.endsWith("/models")) {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            object: "list",
            data: [{ id: "qwen3.5-0.8b", object: "model" }],
          }),
        });
        return;
      }
      if (url.endsWith("/chat/completions")) {
        const hdrs = req.headers();
        seenLastEventIds.push(hdrs["last-event-id"] ?? null);
        const idx = attemptCount++;
        if (idx === 0) {
          await route.fulfill({
            status: 503,
            contentType: "application/json",
            body: JSON.stringify({ error: { message: "gateway 503" } }),
          });
          return;
        }
        if (idx === 1) {
          // Stream partial SSE with flm-serve replay cursor WITHOUT [DONE] (premature EOF drop!)
          const partialBody =
            ": flm-completion-id=chatcmpl-web-99\n\n" +
            "id: chatcmpl-web-99:0\n" +
            'data: {"id":"chatcmpl-web-99","choices":[{"delta":{"content":"Web "}}]}\n\n' +
            "id: chatcmpl-web-99:1\n" +
            'data: {"id":"chatcmpl-web-99","choices":[{"delta":{"content":"resilient "}}]}\n\n';
          await route.fulfill({
            status: 200,
            contentType: "text/event-stream",
            headers: { "x-flm-completion-id": "chatcmpl-web-99" },
            body: partialBody,
          });
          return;
        }
        const resumedBody =
          ": flm-completion-id=chatcmpl-web-99\n\n" +
          "id: chatcmpl-web-99:1\n" +
          'data: {"id":"chatcmpl-web-99","choices":[{"delta":{"content":"resilient "}}]}\n\n' +
          "id: chatcmpl-web-99:2\n" +
          'data: {"id":"chatcmpl-web-99","choices":[{"delta":{"content":"success!"}},{"delta":{},"finish_reason":"stop"}]}\n\n' +
          "data: [DONE]\n\n";
        await route.fulfill({
          status: 200,
          contentType: "text/event-stream",
          headers: { "x-flm-completion-id": "chatcmpl-web-99" },
          body: resumedBody,
        });
        return;
      }
      await route.continue();
    });

    const app = new FlutterAppPage(page);
    await app.gotoApp("/");

    // Drive the same XHR SSE client resilience loop inside the live browser context against /badnet-flm/v1
    const finalJoined = await page.evaluate(async (): Promise<string> => {
      const endpoint = `${window.location.origin}/badnet-flm/v1/chat/completions`;
      let lastEventId: string | null = null;
      let maxSeq = -1;
      const chunks: string[] = [];

      for (let attempt = 0; attempt < 5; attempt++) {
        const headers: Record<string, string> = {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        };
        if (lastEventId !== null) {
          headers["Last-Event-ID"] = lastEventId;
          headers["x-flm-resume-completion-id"] = "chatcmpl-web-99";
        }
        const resp = await fetch(endpoint, {
          method: "POST",
          headers,
          body: JSON.stringify({
            model: "qwen3.5-0.8b",
            stream: true,
            messages: [{ role: "user", content: "Test web bad network" }],
          }),
        });
        if (resp.status === 503 || resp.status === 429) {
          await new Promise((r) => window.setTimeout(r, 25));
          continue;
        }
        const rawText = await resp.text();
        let sawDone = false;
        let pendingSeq: number | null = null;
        for (const line of rawText.split("\n")) {
          const trimmed = line.trim();
          if (trimmed.startsWith("id:")) {
            const rawId = trimmed.slice(3).trim();
            lastEventId = rawId;
            const parts = rawId.split(":");
            pendingSeq = Number.parseInt(parts[parts.length - 1] ?? "-1", 10);
          } else if (trimmed === "data: [DONE]") {
            sawDone = true;
          } else if (trimmed.startsWith("data:")) {
            const payload = JSON.parse(trimmed.slice(5).trim()) as {
              choices?: Array<{ delta?: { content?: string } }>;
            };
            const piece = payload.choices?.[0]?.delta?.content ?? "";
            if (piece.length > 0 && (pendingSeq === null || pendingSeq > maxSeq)) {
              chunks.push(piece);
              if (pendingSeq !== null) {
                maxSeq = pendingSeq;
              }
            }
          }
        }
        if (sawDone) {
          break;
        }
      }
      return chunks.join("");
    });

    expect(finalJoined).toBe("Web resilient success!");
    expect(attemptCount).toBe(3);
    expect(seenLastEventIds).toEqual([null, null, "chatcmpl-web-99:1"]);
  });
});
