import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  formatProvenanceRepositoryErrors,
  validateProvenanceRepository,
  validateProvenanceRepositoryFile,
} from "./provenance-validator.mjs";

const ZERO_SHA256 = "0".repeat(64);
const CONTENT_COMMIT = "0123456789abcdef0123456789abcdef01234567";

function sha256(value) {
  return crypto.createHash("sha256").update(value).digest("hex");
}

function write(filePath, value) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, value);
}

function fixtureRepository(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "eai-provenance-validator-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true, maxRetries: 3, retryDelay: 20 }));

  const localPaper = "local parsed paper\n";
  const card = Buffer.from([0x00, 0x0a, 0xff, 0x62, 0x69, 0x6e, 0x61, 0x72, 0x79, 0x0a]);
  const localNote = [
    "---",
    "num: 1",
    "topic: demo",
    "title: Demo Local",
    "来源: papers/demo-local/paper.md",
    "---",
    "# Demo Local",
    "",
  ].join("\n");
  const remoteNote = [
    "---",
    "num: 2",
    "topic: demo",
    "title: Demo Remote",
    "来源: https://example.com/paper",
    "---",
    "# Demo Remote",
    "",
  ].join("\n");

  write(path.join(root, "notes", "demo-local.md"), localNote);
  write(path.join(root, "notes", "demo-remote.md"), remoteNote);
  write(path.join(root, "papers", "demo-local", "paper.md"), localPaper);
  write(path.join(root, "site", "src", "images", "cards", "demo-local.webp"), card);

  const document = {
    schema_version: "2.0.0",
    content_commit: CONTENT_COMMIT,
    notes: [
      {
        slug: "demo-local",
        note_path: "notes/demo-local.md",
        note_sha256: sha256(localNote),
        source: {
          kind: "local",
          url: null,
          path: "papers/demo-local/paper.md",
          sha256: sha256(localPaper),
          artifact_type: "parsed-paper-markdown",
        },
        human_verification: {
          status: "UNVERIFIED",
          by: null,
          date: null,
          scope: null,
          blocked_reason: null,
        },
        generated_assets: [{
          kind: "card",
          tracked: true,
          path: "site/src/images/cards/demo-local.webp",
          sha256: sha256(card),
          generator: "fixture-card-v1",
          input_fingerprint: sha256("fixture input"),
          content_commit: CONTENT_COMMIT,
        }],
      },
      {
        slug: "demo-remote",
        note_path: "notes/demo-remote.md",
        note_sha256: sha256(remoteNote),
        source: {
          kind: "remote",
          url: "https://example.com/paper",
          path: null,
          sha256: null,
          artifact_type: null,
        },
        human_verification: {
          status: "UNVERIFIED",
          by: null,
          date: null,
          scope: null,
          blocked_reason: null,
        },
        generated_assets: [],
      },
    ],
  };
  write(path.join(root, "papers", "provenance.json"), `${JSON.stringify(document, null, 2)}\n`);
  return { root, document };
}

function codes(result) {
  return new Set(result.errors.map((error) => error.code));
}

function assertSanitized(result, root) {
  const structured = JSON.stringify(result.errors);
  const rendered = formatProvenanceRepositoryErrors(result.errors);
  assert.equal(structured.includes(root), false);
  assert.equal(structured.includes(fs.realpathSync(root)), false);
  assert.equal(structured.includes(os.tmpdir()), false);
  assert.equal(rendered.includes(root), false);
  assert.equal(rendered.includes(fs.realpathSync(root)), false);
  assert.equal(rendered.includes(os.tmpdir()), false);
  assert.doesNotMatch(rendered, /\x00|\r|fatal:|ENOENT/);
}

test("valid repository proves worktree and manifest agreement without Git commit deadlock", (t) => {
  const { root, document } = fixtureRepository(t);
  const result = validateProvenanceRepository({ root, document });
  assert.equal(result.ok, true, formatProvenanceRepositoryErrors(result.errors));
  assert.deepEqual(result.stats, {
    notes: 2,
    local_sources: 1,
    remote_sources: 1,
    generated_assets: 1,
    checked_paths: 4,
  });
  assert.equal(validateProvenanceRepositoryFile({ root }).ok, true);
});

test("shape, inventory, hash, and deterministic order mutations fail closed", async (t) => {
  const { root, document } = fixtureRepository(t);
  const mutations = [
    ["unknown exact version", (candidate) => { candidate.schema_version = "2.1.0"; }, "UNSUPPORTED_SCHEMA_VERSION"],
    ["deleted record", (candidate) => { candidate.notes.splice(1, 1); }, "INVENTORY_NOTE_MISSING"],
    ["orphan record", (candidate) => {
      const orphan = structuredClone(candidate.notes[1]);
      orphan.slug = "phantom";
      orphan.note_path = "notes/phantom.md";
      candidate.notes.push(orphan);
    }, "INVENTORY_NOTE_ORPHAN"],
    ["duplicate slug", (candidate) => { candidate.notes.push(structuredClone(candidate.notes[0])); }, "DUPLICATE_SLUG"],
    ["note hash", (candidate) => { candidate.notes[0].note_sha256 = ZERO_SHA256; }, "NOTE_HASH_MISMATCH"],
    ["source hash", (candidate) => { candidate.notes[0].source.sha256 = ZERO_SHA256; }, "SOURCE_HASH_MISMATCH"],
    ["asset hash", (candidate) => { candidate.notes[0].generated_assets[0].sha256 = ZERO_SHA256; }, "ASSET_HASH_MISMATCH"],
    ["log injection path", (candidate) => {
      const asset = candidate.notes[0].generated_assets[0];
      asset.kind = "extracted-figure";
      asset.path = "papers/demo-local/images/evil\n[FORGED].png";
    }, "INVALID_REPOSITORY_PATH"],
    ["record order", (candidate) => { candidate.notes.reverse(); }, "NON_DETERMINISTIC_ORDER"],
  ];
  for (const [name, mutate, expectedCode] of mutations) {
    await t.test(name, () => {
      const candidate = structuredClone(document);
      mutate(candidate);
      const result = validateProvenanceRepository({ root, document: candidate });
      assert.equal(result.ok, false);
      assert.ok(codes(result).has(expectedCode), formatProvenanceRepositoryErrors(result.errors));
      assertSanitized(result, root);
    });
  }
});

test("current content drift and frontmatter source drift fail independently", async (t) => {
  await t.test("current note bytes", (st) => {
    const { root, document } = fixtureRepository(st);
    fs.appendFileSync(path.join(root, "notes", "demo-remote.md"), "changed\n");
    const result = validateProvenanceRepository({ root, document });
    assert.ok(codes(result).has("NOTE_HASH_MISMATCH"));
    assertSanitized(result, root);
  });
  await t.test("frontmatter locator", (st) => {
    const { root, document } = fixtureRepository(st);
    const notePath = path.join(root, "notes", "demo-remote.md");
    const changed = fs.readFileSync(notePath, "utf8").replace("https://example.com/paper", "https://example.com/other");
    fs.writeFileSync(notePath, changed);
    const candidate = structuredClone(document);
    candidate.notes[1].note_sha256 = sha256(changed);
    const result = validateProvenanceRepository({ root, document: candidate });
    assert.ok(codes(result).has("SOURCE_LOCATOR_MISMATCH"));
    assertSanitized(result, root);
  });
});

test("intermediate and final symlinks fail even when target bytes match", async (t) => {
  await t.test("intermediate directory", (st) => {
    const { root, document } = fixtureRepository(st);
    const original = path.join(root, "papers", "demo-local");
    const holding = path.join(root, "papers", "holding");
    const outside = fs.mkdtempSync(path.join(os.tmpdir(), "eai-provenance-outside-"));
    const outsidePaper = path.join(outside, "paper.md");
    fs.writeFileSync(outsidePaper, "must not be read\n");
    st.after(() => fs.rmSync(outside, { recursive: true, force: true }));
    fs.renameSync(original, holding);
    fs.symlinkSync(outside, original);
    const result = validateProvenanceRepository({ root, document });
    assert.ok(codes(result).has("INTERMEDIATE_SYMLINK"));
    assertSanitized(result, root);
  });
  await t.test("final file", (st) => {
    const { root, document } = fixtureRepository(st);
    const original = path.join(root, "papers", "demo-local", "paper.md");
    const holding = path.join(root, "papers", "demo-local", "holding.md");
    fs.renameSync(original, holding);
    fs.symlinkSync("holding.md", original);
    const result = validateProvenanceRepository({ root, document });
    assert.ok(codes(result).has("PATH_SYMLINK"));
    assertSanitized(result, root);
  });
});

test("missing generated asset or malformed manifest fails with sanitized error", async (t) => {
  await t.test("missing asset", (st) => {
    const { root, document } = fixtureRepository(st);
    fs.unlinkSync(path.join(root, "site", "src", "images", "cards", "demo-local.webp"));
    const result = validateProvenanceRepository({ root, document });
    assert.ok(codes(result).has("PATH_MISSING"));
    assertSanitized(result, root);
  });
  await t.test("malformed JSON", (st) => {
    const { root } = fixtureRepository(st);
    fs.writeFileSync(path.join(root, "papers", "provenance.json"), "{ invalid\n");
    const result = validateProvenanceRepositoryFile({ root });
    assert.ok(codes(result).has("MANIFEST_JSON_INVALID"));
    assertSanitized(result, root);
  });
});
