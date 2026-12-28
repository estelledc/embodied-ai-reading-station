import { test } from "node:test";
import assert from "node:assert/strict";
import {
  formatServiceWorkerBuildId,
  loadSiteCommit,
  renderServiceWorker,
} from "./assets.mjs";

const SITE_COMMIT = "abcdef0123456789abcdef0123456789abcdef01";
const BUILD_ID = "20250702234640-abcdef012345";
const SOURCE = `
const BUILD_ID = "__EAI_BUILD_ID__";
const DATA_CACHE = \`eai-data-\${BUILD_ID}\`;
`;

test("service worker renderer injects exact build identity", () => {
  const output = renderServiceWorker(SOURCE, { buildId: BUILD_ID });
  assert.match(output, /const BUILD_ID = "20250702234640-abcdef012345";/);
  assert.doesNotMatch(output, /__EAI_[A-Z0-9_]+__/);
});

test("service worker renderer fails closed when BUILD_ID sentinel is missing or duplicated", () => {
  assert.throws(
    () => renderServiceWorker(SOURCE.replace("__EAI_BUILD_ID__", "missing"), { buildId: BUILD_ID }),
    /requires one exact sentinel declaration for: __EAI_BUILD_ID__/,
  );
  assert.throws(
    () => renderServiceWorker(`${SOURCE}\nconst BUILD_ID = "__EAI_BUILD_ID__";`, { buildId: BUILD_ID }),
    /unreplaced sentinel.*__EAI_BUILD_ID__/,
  );
});

test("service worker renderer rejects malformed build identities", () => {
  for (const buildId of [
    "20250702234640",
    "20250702234640-abcdef01234",
    "20250702234640-ABCDEF012345",
    "",
  ]) {
    assert.throws(
      () => renderServiceWorker(SOURCE, { buildId }),
      /buildId must be 14 UTC digits plus a 12-character lowercase commit prefix/,
    );
  }
});

test("fixed SOURCE_DATE_EPOCH and site commit map to a deterministic worker", () => {
  const buildId = formatServiceWorkerBuildId(new Date(1_751_500_000 * 1000), SITE_COMMIT);
  assert.equal(buildId, BUILD_ID);
  assert.equal(renderServiceWorker(SOURCE, { buildId }), renderServiceWorker(SOURCE, { buildId }));
  assert.throws(() => formatServiceWorkerBuildId(new Date("invalid"), SITE_COMMIT), /valid Date/);
  assert.throws(() => formatServiceWorkerBuildId(new Date(0), "HEAD"), /40 lowercase hexadecimal/);
});

test("site commit loader reads exact lowercase HEAD and fails closed on mismatch", () => {
  const commit = loadSiteCommit({
    cwd: "/tmp/example",
    environment: { PATH: "/usr/bin:/bin", GIT_DIR: "/tmp/wrong.git" },
    executor(_cmd, args) {
      return args.includes("--show-toplevel") ? "/tmp/example\n" : `${SITE_COMMIT}\n`;
    },
  });
  assert.equal(commit, SITE_COMMIT);
  assert.throws(
    () => loadSiteCommit({ executor() { throw new Error("boom"); } }),
    /must be readable with git rev-parse HEAD/,
  );
});
