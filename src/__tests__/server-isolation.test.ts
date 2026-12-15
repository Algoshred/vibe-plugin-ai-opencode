/**
 * vibe-plugin-ai-opencode server isolation & env-resolution tests (BOFF-17624).
 *
 * Verifies:
 * - resolveEnv() is called BEFORE deciding whether to reuse or spawn a server
 * - Two concurrent instances with distinct provider configurations do NOT
 *   silently reuse each other's server on the default port; they get separate
 *   ports and isolated XDG_DATA_HOME directories (0700)
 * - Changing an instance's provider config restarts its managed server
 * - Explicit OPENCODE_PORT occupied by another server refuses silent reuse
 *   unless OPENCODE_ALLOW_SHARED_SERVER=true is explicitly set
 * - Explicit OPENCODE_URL is respected
 */
import { afterEach, describe, expect, it } from "bun:test";
import { existsSync, mkdtempSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  OpenCodeServerManager,
  computeEnvFingerprint,
  createPlugin,
} from "../index.js";

interface FakeProc {
  exitCode: number | null;
  killed: boolean;
  kill: () => void;
  cmd: string[];
  env: Record<string, string>;
}

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  delete process.env["OPENCODE_URL"];
  delete process.env["OPENCODE_PORT"];
  delete process.env["OPENCODE_ALLOW_SHARED_SERVER"];
  delete process.env["OPENCODE_XDG_DATA_HOME"];
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) rmSync(dir, { recursive: true, force: true });
  }
});

describe("OpenCodeServerManager isolation & resolveEnv ordering (BOFF-17624)", () => {
  it("resolves env before spawning and allocates separate ports for two instances even when default port is occupied", async () => {
    const runningPorts = new Set<number>();
    const spawned: FakeProc[] = [];
    const callOrder: string[] = [];

    const makeManager = (label: string) =>
      new OpenCodeServerManager({
        allocatePortFn: async (preferred?: number) => {
          callOrder.push(`${label}:allocatePort`);
          if (preferred && !runningPorts.has(preferred)) {
            return preferred;
          }
          // Simulate OS ephemeral port when preferred default port is busy
          let next = 45000;
          while (runningPorts.has(next)) next += 1;
          return next;
        },
        healthCheckFn: async (baseUrl: string) => {
          const port = Number(new URL(baseUrl).port);
          return runningPorts.has(port);
        },
        spawnFn: ((cmd: string[], opts?: { env?: Record<string, string> }) => {
          callOrder.push(`${label}:spawn`);
          const portIdx = cmd.indexOf("--port");
          const port = Number(cmd[portIdx + 1]);
          runningPorts.add(port);
          const proc: FakeProc = {
            exitCode: null,
            killed: false,
            kill() {
              this.killed = true;
              this.exitCode = 0;
              runningPorts.delete(port);
            },
            cmd: [...cmd],
            env: { ...(opts?.env ?? {}) },
          };
          spawned.push(proc);
          return proc;
        }) as unknown as typeof Bun.spawn,
        sleepFn: async () => {},
        maxHealthAttempts: 3,
      });

    const mgrA = makeManager("A");
    const mgrB = makeManager("B");

    try {
      const urlA = await mgrA.ensure(
        async () => {
          callOrder.push("A:resolveEnv");
          return {
            OPENAI_API_KEY: "sk-account-a",
            XDG_DATA_HOME: "/tmp/opencode-a",
          };
        },
        () => {},
      );

      const urlB = await mgrB.ensure(
        async () => {
          callOrder.push("B:resolveEnv");
          return {
            OPENAI_API_KEY: "sk-account-b",
            XDG_DATA_HOME: "/tmp/opencode-b",
          };
        },
        () => {},
      );

      // resolveEnv MUST execute before port allocation or spawn for both instances
      expect(callOrder.indexOf("A:resolveEnv")).toBeLessThan(
        callOrder.indexOf("A:allocatePort"),
      );
      expect(callOrder.indexOf("B:resolveEnv")).toBeLessThan(
        callOrder.indexOf("B:allocatePort"),
      );

      // Two instances must NOT share the same server URL or credentials
      expect(urlA).toBe("http://localhost:3100");
      expect(urlB).toBe("http://localhost:45000");
      expect(urlA).not.toBe(urlB);
      expect(spawned).toHaveLength(2);
      expect(spawned[0]!.env["OPENAI_API_KEY"]).toBe("sk-account-a");
      expect(spawned[1]!.env["OPENAI_API_KEY"]).toBe("sk-account-b");

      // Re-ensuring with unchanged config reuses the same managed server
      const urlA2 = await mgrA.ensure(
        async () => ({
          OPENAI_API_KEY: "sk-account-a",
          XDG_DATA_HOME: "/tmp/opencode-a",
        }),
        () => {},
      );
      expect(urlA2).toBe(urlA);
      expect(spawned).toHaveLength(2);

      // Changing provider config restarts the managed server with the new key
      const urlA3 = await mgrA.ensure(
        async () => ({
          OPENAI_API_KEY: "sk-account-a-rotated",
          XDG_DATA_HOME: "/tmp/opencode-a",
        }),
        () => {},
      );
      expect(spawned[0]!.killed).toBe(true);
      expect(spawned).toHaveLength(3);
      expect(spawned[2]!.env["OPENAI_API_KEY"]).toBe("sk-account-a-rotated");
      expect(urlA3).toBe("http://localhost:3100");
    } finally {
      mgrA.shutdown();
      mgrB.shutdown();
    }
  });

  it("refuses silent reuse of an occupied explicit OPENCODE_PORT unless OPENCODE_ALLOW_SHARED_SERVER=true", async () => {
    process.env["OPENCODE_PORT"] = "3199";
    let envResolved = false;

    const mgr = new OpenCodeServerManager({
      healthCheckFn: async () => true,
      sleepFn: async () => {},
    });

    await expect(
      mgr.ensure(
        async () => {
          envResolved = true;
          return { OPENAI_API_KEY: "sk-test", XDG_DATA_HOME: "/tmp/a" };
        },
        () => {},
      ),
    ).rejects.toThrow(/Refusing to reuse an unverified server/);
    expect(envResolved).toBe(true);

    // Explicit opt-in allows intentional shared server reuse
    process.env["OPENCODE_ALLOW_SHARED_SERVER"] = "true";
    const reused = await mgr.ensure(
      async () => ({ OPENAI_API_KEY: "sk-test", XDG_DATA_HOME: "/tmp/a" }),
      () => {},
    );
    expect(reused).toBe("http://localhost:3199");
  });

  it("respects explicit OPENCODE_URL override", async () => {
    process.env["OPENCODE_URL"] = "http://127.0.0.1:4999";
    const mgr = new OpenCodeServerManager();
    const url = await mgr.ensure(
      async () => ({}),
      () => {},
    );
    expect(url).toBe("http://127.0.0.1:4999");
  });

  it("isolates default XDG_DATA_HOME per profile instance with 0700 permissions", async () => {
    const dirA = makeTempDir("opencode-profile-a-");
    const dirB = makeTempDir("opencode-profile-b-");
    const pluginA = createPlugin({ name: "profile-a", dataDir: dirA });
    const pluginB = createPlugin({ name: "profile-b", dataDir: dirB });

    expect(pluginA.providers?.ai).not.toBe(pluginB.providers?.ai);

    const providerA = pluginA.providers!.ai as unknown as {
      resolveCliEnv(): Promise<Record<string, string>>;
      shutdownServer(): void;
    };
    const providerB = pluginB.providers!.ai as unknown as {
      resolveCliEnv(): Promise<Record<string, string>>;
      shutdownServer(): void;
    };

    try {
      const envA = await providerA.resolveCliEnv();
      const envB = await providerB.resolveCliEnv();

      expect(envA["XDG_DATA_HOME"]).toBeDefined();
      expect(envB["XDG_DATA_HOME"]).toBeDefined();
      expect(envA["XDG_DATA_HOME"]).not.toBe(envB["XDG_DATA_HOME"]);
      expect(envA["XDG_DATA_HOME"]).not.toBe(
        join(tmpdir(), "vibe-opencode-data"),
      );
      expect(computeEnvFingerprint(envA)).not.toBe(computeEnvFingerprint(envB));

      if (process.platform !== "win32") {
        expect(statSync(envA["XDG_DATA_HOME"]!).mode & 0o777).toBe(0o700);
        expect(statSync(envB["XDG_DATA_HOME"]!).mode & 0o777).toBe(0o700);
      }
    } finally {
      providerA.shutdownServer();
      providerB.shutdownServer();
    }

    const envAfterA = await providerA.resolveCliEnv();
    providerA.shutdownServer();
    expect(existsSync(envAfterA["XDG_DATA_HOME"]!)).toBe(false);
  });
});
