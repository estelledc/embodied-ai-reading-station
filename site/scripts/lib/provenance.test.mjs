import { test } from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadNotes } from "./content.mjs";
import {
  buildProvenanceV2,
  checkProvenanceFile,
  computeNotesContentDigest,
  generateProvenanceFile,
  loadCanonicalNotes,
  migrateProvenanceV1ToV2,
  resolveContentCommit,
  serializeProvenanceDocument,
  writeJsonAtomically,
} from "./provenance.mjs";
import { validateProvenanceDocument } from "./provenance-schema.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, "../../..");
const COMMIT_A = "0123456789abcdef0123456789abcdef01234567";
const COMMIT_B = "fedcba9876543210fedcba9876543210fedcba98";

function sha256(value) {
  return crypto.createHash("sha256").update(value).digest("hex");
}

function fixtureRoot() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "eai-provenance-"));
  fs.mkdirSync(path.join(root, "notes"), { recursive: true });
  fs.mkdirSync(path.join(root, "papers", "demo-local"), { recursive: true });
  const localPaper = "parsed paper\n";
  fs.writeFileSync(path.join(root, "papers", "demo-local", "paper.md"), localPaper);
  fs.writeFileSync(path.join(root, "notes", "demo-local.md"), [
    "---",
    "num: 1",
    "topic: demo",
    "title: Demo Local",
    "来源: papers/demo-local/paper.md",
    "---",
    "# Demo Local",
    "",
  ].join("\n"));
  fs.writeFileSync(path.join(root, "notes", "demo-remote.md"), [
    "---",
    "num: 1",
    "topic: demo",
    "title: Demo Remote",
    "来源: https://arxiv.org/abs/1234.5678",
    "---",
    "# Demo Remote",
    "",
  ].join("\n"));
  const v1 = {
    schema_version: "1.0.0",
    algorithm: "sha256",
    entries: [{
      slug: "demo-local",
      path: "papers/demo-local/paper.md",
      sha256: sha256(localPaper),
      artifact_type: "parsed-paper-markdown",
    }],
  };
  return { root, v1 };
}

test("loadCanonicalNotes enumerates every repository note in slug order dynamically", () => {
  const loadedNotes = loadNotes();
  const digest = computeNotesContentDigest(REPO_ROOT);
  assert.match(digest, /^[a-f0-9]{40}$/);
  const notes = loadCanonicalNotes({ root: REPO_ROOT, previousManifest: null, contentCommit: digest });
  assert.equal(notes.length, loadedNotes.length);
  assert.equal(new Set(notes.map((note) => note.slug)).size, loadedNotes.length);
  assert.deepEqual(notes.map((note) => note.slug), [...notes.map((note) => note.slug)].sort());
  assert.ok(notes.every((note) => /^notes\/[a-z0-9-]+\.md$/.test(note.note_path)));
  assert.ok(notes.every((note) => /^[a-f0-9]{64}$/.test(note.note_sha256)));
});

test("v1 migration preserves local evidence and allows live worktree note edits without deadlock", (t) => {
  const { root, v1 } = fixtureRoot();
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));

  const migrated = migrateProvenanceV1ToV2({ root, v1Manifest: v1, contentCommit: COMMIT_A });
  assert.equal(validateProvenanceDocument(migrated).ok, true);
  assert.equal(migrated.notes.length, 2);

  // Edit a note in the worktree and regenerate without making a Git commit
  fs.appendFileSync(path.join(root, "notes", "demo-local.md"), "\nUpdated explanation.\n");
  const target = path.join(root, "papers", "provenance.json");
  writeJsonAtomically(target, migrated);
  const refreshed = generateProvenanceFile({ root, filePath: target });
  assert.equal(refreshed.ok, true);
  assert.equal(validateProvenanceDocument(refreshed.document).ok, true);
  assert.equal(checkProvenanceFile(target, refreshed.document).ok, true);
});

test("content commit resolution supports explicit env override and content digest", (t) => {
  const { root } = fixtureRoot();
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));

  assert.equal(resolveContentCommit({ root, env: { PROVENANCE_CONTENT_COMMIT: COMMIT_B } }), COMMIT_B);
  const autoDigest = resolveContentCommit({ root, env: {} });
  assert.match(autoDigest, /^[a-f0-9]{40}$/);
  assert.throws(
    () => resolveContentCommit({ root, env: { PROVENANCE_CONTENT_COMMIT: "HEAD" } }),
    /40 lowercase/i,
  );
});
