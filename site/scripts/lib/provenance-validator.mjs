import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import matter from "gray-matter";
import { validateProvenanceDocument } from "./provenance-schema.mjs";

// 仓库来源与文件一致性校验：校验 provenance schema、当前 notes/papers/assets 普通文件与 SHA-256、
// 以及笔记 frontmatter 来源引用一致性（废除死锁式的 Git commit/index 三方锁与篇数硬编码）。
const PHASES = ["schema", "current"];
const PHASE_ORDER = new Map(PHASES.map((phase, index) => [phase, index]));
const SAFE_SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const UNSAFE_TEXT_RE = /[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/u;
const UNSAFE_TEXT_RE_GLOBAL = /[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/gu;
const LOCAL_SOURCE_RE = /^papers\/([^/]+)\/(paper\.(?:md|pdf))$/;

function sha256(value) {
  return crypto.createHash("sha256").update(value).digest("hex");
}

function isSafeRepositoryPath(value) {
  if (typeof value !== "string" || !value || value.includes("\\") || UNSAFE_TEXT_RE.test(value)) return false;
  if (value.startsWith("/") || /^[a-z][a-z0-9+.-]*:/i.test(value)) return false;
  const segments = value.split("/");
  return segments.every((segment) => segment && segment !== "." && segment !== "..")
    && path.posix.normalize(value) === value;
}

function sanitizeField(value) {
  return String(value ?? "$unknown")
    .replace(/[^a-zA-Z0-9_$.[\]-]/g, "?")
    .slice(0, 200);
}

function sanitizeMessage(value) {
  return String(value ?? "validation failed").replace(UNSAFE_TEXT_RE_GLOBAL, " ").slice(0, 300);
}

function createState() {
  return {
    errors: [],
    stats: {
      notes: 0,
      local_sources: 0,
      remote_sources: 0,
      generated_assets: 0,
      checked_paths: 0,
    },
  };
}

function addError(state, phase, {
  code,
  field = "$",
  slug = null,
  repoPath = null,
  message,
}) {
  state.errors.push({
    phase,
    code,
    field: sanitizeField(field),
    slug: typeof slug === "string" && SAFE_SLUG_RE.test(slug) ? slug : null,
    repo_path: isSafeRepositoryPath(repoPath) ? repoPath : null,
    message: sanitizeMessage(message),
  });
}

function addPrerequisiteErrors(state) {
  addError(state, "current", {
    code: "PREREQUISITE_FAILED",
    message: "schema validation must pass before repository bytes are inspected",
  });
}

function finalize(state) {
  state.errors.sort((a, b) => (
    (PHASE_ORDER.get(a.phase) ?? 99) - (PHASE_ORDER.get(b.phase) ?? 99)
    || String(a.slug).localeCompare(String(b.slug), "en")
    || a.field.localeCompare(b.field, "en")
    || String(a.repo_path).localeCompare(String(b.repo_path), "en")
    || a.code.localeCompare(b.code, "en")
  ));
  const phases = Object.fromEntries(PHASES.map((phase) => {
    const errors = state.errors.filter((error) => error.phase === phase);
    return [phase, { ok: errors.length === 0, errors }];
  }));
  return {
    ok: state.errors.length === 0,
    errors: state.errors,
    phases,
    stats: state.stats,
  };
}

function inspectRegularFile({ state, phase, rootReal, repoPath, field, slug, fsImpl }) {
  if (!isSafeRepositoryPath(repoPath)) {
    addError(state, phase, {
      code: "INVALID_REPOSITORY_PATH",
      field,
      slug,
      message: "path must be printable and repository-relative",
    });
    return null;
  }

  const segments = repoPath.split("/");
  let current = rootReal;
  for (const [index, segment] of segments.entries()) {
    current = path.join(current, segment);
    let stat;
    try {
      stat = fsImpl.lstatSync(current);
    } catch {
      addError(state, phase, {
        code: "PATH_MISSING",
        field,
        slug,
        repoPath,
        message: "declared repository path does not exist",
      });
      return null;
    }
    const final = index === segments.length - 1;
    if (stat.isSymbolicLink()) {
      addError(state, phase, {
        code: final ? "PATH_SYMLINK" : "INTERMEDIATE_SYMLINK",
        field,
        slug,
        repoPath,
        message: final ? "declared file must not be a symlink" : "path contains an intermediate symlink",
      });
      return null;
    }
    if (!final && !stat.isDirectory()) {
      addError(state, phase, {
        code: "PATH_COMPONENT_NOT_DIRECTORY",
        field,
        slug,
        repoPath,
        message: "an intermediate path component is not a directory",
      });
      return null;
    }
    if (final && !stat.isFile()) {
      addError(state, phase, {
        code: "PATH_NOT_REGULAR_FILE",
        field,
        slug,
        repoPath,
        message: "declared path must be a regular file",
      });
      return null;
    }
  }

  let real;
  try {
    real = fsImpl.realpathSync(current);
  } catch {
    addError(state, phase, {
      code: "PATH_REALPATH_FAILED",
      field,
      slug,
      repoPath,
      message: "declared path cannot be resolved safely",
    });
    return null;
  }
  if (real !== rootReal && !real.startsWith(`${rootReal}${path.sep}`)) {
    addError(state, phase, {
      code: "PATH_ESCAPES_ROOT",
      field,
      slug,
      repoPath,
      message: "declared path escapes the repository root",
    });
    return null;
  }
  try {
    return fsImpl.readFileSync(current);
  } catch {
    addError(state, phase, {
      code: "PATH_READ_FAILED",
      field,
      slug,
      repoPath,
      message: "declared file cannot be read",
    });
    return null;
  }
}

function inspectRepositoryDirectory({ state, phase, rootReal, repoPath, field, fsImpl }) {
  if (!isSafeRepositoryPath(repoPath)) {
    addError(state, phase, {
      code: "INVALID_REPOSITORY_PATH",
      field,
      message: "directory path must be printable and repository-relative",
    });
    return null;
  }
  let current = rootReal;
  for (const segment of repoPath.split("/")) {
    current = path.join(current, segment);
    let stat;
    try {
      stat = fsImpl.lstatSync(current);
    } catch {
      addError(state, phase, {
        code: "PATH_MISSING",
        field,
        repoPath,
        message: "repository directory does not exist",
      });
      return null;
    }
    if (stat.isSymbolicLink()) {
      addError(state, phase, {
        code: "INTERMEDIATE_SYMLINK",
        field,
        repoPath,
        message: "inventory directory must not contain or be a symlink",
      });
      return null;
    }
    if (!stat.isDirectory()) {
      addError(state, phase, {
        code: "PATH_NOT_DIRECTORY",
        field,
        repoPath,
        message: "inventory path must be a directory",
      });
      return null;
    }
  }
  let real;
  try {
    real = fsImpl.realpathSync(current);
  } catch {
    addError(state, phase, {
      code: "PATH_REALPATH_FAILED",
      field,
      repoPath,
      message: "repository directory cannot be resolved safely",
    });
    return null;
  }
  if (real !== rootReal && !real.startsWith(`${rootReal}${path.sep}`)) {
    addError(state, phase, {
      code: "PATH_ESCAPES_ROOT",
      field,
      repoPath,
      message: "repository directory escapes the root",
    });
    return null;
  }
  return current;
}

function compareInventory(state, phase, manifestPaths, actualPaths, {
  missingCode,
  orphanCode,
  label,
}) {
  const manifestSet = new Set(manifestPaths);
  const actualSet = new Set(actualPaths);
  for (const repoPath of actualSet) {
    if (!manifestSet.has(repoPath)) {
      addError(state, phase, {
        code: missingCode,
        repoPath,
        field: "$.notes",
        message: `${label} contains a note without a manifest record`,
      });
    }
  }
  for (const repoPath of manifestSet) {
    if (!actualSet.has(repoPath)) {
      addError(state, phase, {
        code: orphanCode,
        repoPath,
        field: "$.notes",
        message: `manifest contains a note absent from ${label}`,
      });
    }
  }
}

function collectDeclaredFiles(state, document) {
  const declared = new Map();
  function add({ repoPath, expectedHash, kind, slug, field }) {
    const existing = declared.get(repoPath);
    if (existing) {
      addError(state, "current", {
        code: "DECLARED_PATH_COLLISION",
        field,
        slug,
        repoPath,
        message: "one repository path is declared by multiple provenance fields",
      });
      return;
    }
    declared.set(repoPath, { repoPath, expectedHash, kind, slug, field });
  }

  for (const [index, note] of document.notes.entries()) {
    add({
      repoPath: note.note_path,
      expectedHash: note.note_sha256,
      kind: "note",
      slug: note.slug,
      field: `notes[${index}].note_sha256`,
    });
    if (note.source.kind === "local") {
      add({
        repoPath: note.source.path,
        expectedHash: note.source.sha256,
        kind: "source",
        slug: note.slug,
        field: `notes[${index}].source.sha256`,
      });
    }
    for (const [assetIndex, asset] of note.generated_assets.entries()) {
      add({
        repoPath: asset.path,
        expectedHash: asset.sha256,
        kind: "asset",
        slug: note.slug,
        field: `notes[${index}].generated_assets[${assetIndex}].sha256`,
      });
    }
  }
  return declared;
}

function hashMismatchCode(kind) {
  if (kind === "note") return "NOTE_HASH_MISMATCH";
  if (kind === "source") return "SOURCE_HASH_MISMATCH";
  return "ASSET_HASH_MISMATCH";
}

function parseFrontmatterSource(noteSlug, value) {
  if (typeof value !== "string" || !value.trim()) return { ok: false };
  const source = value.trim();
  if (/^[a-z][a-z0-9+.-]*:/i.test(source) && !source.startsWith("papers/")) {
    try {
      const url = new URL(source);
      if (url.protocol !== "https:" || url.username || url.password) return { ok: false };
      return { ok: true, kind: "remote", url: url.href };
    } catch {
      return { ok: false };
    }
  }
  const match = LOCAL_SOURCE_RE.exec(source);
  if (!match || match[1] !== noteSlug) return { ok: false };
  return {
    ok: true,
    kind: "local",
    path: source,
    artifact_type: match[2].endsWith(".pdf") ? "original-pdf" : "parsed-paper-markdown",
  };
}

function compareFrontmatterSource(state, { note, index, noteBytes }) {
  let data;
  try {
    data = matter(noteBytes.toString("utf8")).data;
  } catch {
    addError(state, "current", {
      code: "NOTE_FRONTMATTER_INVALID",
      field: `notes[${index}].source`,
      slug: note.slug,
      repoPath: note.note_path,
      message: "note frontmatter cannot be parsed",
    });
    return;
  }
  const sourceValue = String(data["来源"] ?? data.source ?? "").trim();
  const result = parseFrontmatterSource(note.slug, sourceValue);
  if (!result.ok) {
    addError(state, "current", {
      code: "SOURCE_REFERENCE_INVALID",
      field: `notes[${index}].source`,
      slug: note.slug,
      repoPath: note.note_path,
      message: "note frontmatter source is invalid",
    });
    return;
  }
  if (result.kind !== note.source.kind) {
    addError(state, "current", {
      code: "SOURCE_KIND_MISMATCH",
      field: `notes[${index}].source.kind`,
      slug: note.slug,
      repoPath: note.note_path,
      message: "frontmatter and manifest source kinds differ",
    });
    return;
  }
  if (result.kind === "remote" && result.url !== note.source.url) {
    addError(state, "current", {
      code: "SOURCE_LOCATOR_MISMATCH",
      field: `notes[${index}].source.url`,
      slug: note.slug,
      repoPath: note.note_path,
      message: "frontmatter and manifest remote locators differ",
    });
  }
  if (result.kind === "local") {
    if (result.path !== note.source.path || result.artifact_type !== note.source.artifact_type) {
      addError(state, "current", {
        code: "SOURCE_LOCATOR_MISMATCH",
        field: `notes[${index}].source.path`,
        slug: note.slug,
        repoPath: note.note_path,
        message: "frontmatter and manifest local locators differ",
      });
    }
  }
}

export function validateProvenanceRepository({
  root,
  document,
  expectedNoteCount = null,
  fsImpl = fs,
} = {}) {
  const state = createState();
  const schema = validateProvenanceDocument(document);
  if (!schema.ok) {
    for (const error of schema.errors) {
      addError(state, "schema", {
        code: error.code,
        field: error.path,
        message: error.message,
      });
    }
    addPrerequisiteErrors(state);
    return finalize(state);
  }

  let rootReal;
  try {
    rootReal = fsImpl.realpathSync(root);
  } catch {
    addError(state, "current", {
      code: "ROOT_INVALID",
      message: "repository root cannot be resolved",
    });
    return finalize(state);
  }

  state.stats.notes = document.notes.length;
  state.stats.local_sources = document.notes.filter((note) => note.source.kind === "local").length;
  state.stats.remote_sources = document.notes.filter((note) => note.source.kind === "remote").length;
  state.stats.generated_assets = document.notes.reduce((count, note) => count + note.generated_assets.length, 0);

  if (expectedNoteCount !== null && document.notes.length !== expectedNoteCount) {
    addError(state, "current", {
      code: "NOTE_COUNT_MISMATCH",
      field: "$.notes",
      message: "manifest note count does not match expectedNoteCount",
    });
  }
  const slugs = document.notes.map((note) => note.slug);
  const sortedSlugs = [...slugs].sort((a, b) => a.localeCompare(b, "en"));
  if (slugs.some((slug, index) => slug !== sortedSlugs[index])) {
    addError(state, "current", {
      code: "NON_DETERMINISTIC_ORDER",
      field: "$.notes",
      message: "manifest notes must be sorted by slug",
    });
  }

  const declared = collectDeclaredFiles(state, document);
  state.stats.checked_paths = declared.size;
  const manifestNotePaths = document.notes.map((note) => note.note_path);
  let currentNotePaths = [];
  const notesDirectory = inspectRepositoryDirectory({
    state,
    phase: "current",
    rootReal,
    repoPath: "notes",
    field: "$.notes",
    fsImpl,
  });
  if (notesDirectory) {
    try {
      currentNotePaths = fsImpl.readdirSync(notesDirectory, { withFileTypes: true })
        .filter((entry) => entry.name.endsWith(".md"))
        .map((entry) => `notes/${entry.name}`);
      compareInventory(state, "current", manifestNotePaths, currentNotePaths, {
        missingCode: "INVENTORY_NOTE_MISSING",
        orphanCode: "INVENTORY_NOTE_ORPHAN",
        label: "current notes inventory",
      });
    } catch {
      addError(state, "current", {
        code: "NOTES_INVENTORY_UNAVAILABLE",
        field: "$.notes",
        message: "current notes inventory cannot be read",
      });
    }
  }

  const currentBytes = new Map();
  for (const item of declared.values()) {
    const bytes = inspectRegularFile({
      state,
      phase: "current",
      rootReal,
      repoPath: item.repoPath,
      field: item.field,
      slug: item.slug,
      fsImpl,
    });
    if (bytes === null) continue;
    currentBytes.set(item.repoPath, bytes);
    if (sha256(bytes) !== item.expectedHash) {
      addError(state, "current", {
        code: hashMismatchCode(item.kind),
        field: item.field,
        slug: item.slug,
        repoPath: item.repoPath,
        message: "current file bytes do not match the manifest hash",
      });
    }
  }
  for (const [index, note] of document.notes.entries()) {
    const noteBytes = currentBytes.get(note.note_path);
    if (noteBytes) compareFrontmatterSource(state, { note, index, noteBytes });
  }

  return finalize(state);
}

export function validateProvenanceRepositoryFile({
  root,
  manifestPath = "papers/provenance.json",
  expectedNoteCount = null,
  fsImpl = fs,
} = {}) {
  const state = createState();
  let rootReal;
  try {
    rootReal = fsImpl.realpathSync(root);
  } catch {
    addError(state, "schema", {
      code: "ROOT_INVALID",
      message: "repository root cannot be resolved",
    });
    addPrerequisiteErrors(state);
    return finalize(state);
  }
  const bytes = inspectRegularFile({
    state,
    phase: "schema",
    rootReal,
    repoPath: manifestPath,
    field: "$",
    slug: null,
    fsImpl,
  });
  if (bytes === null) {
    addPrerequisiteErrors(state);
    return finalize(state);
  }
  let document;
  try {
    document = JSON.parse(bytes.toString("utf8"));
  } catch {
    addError(state, "schema", {
      code: "MANIFEST_JSON_INVALID",
      field: "$",
      repoPath: manifestPath,
      message: "provenance manifest is not valid JSON",
    });
    addPrerequisiteErrors(state);
    return finalize(state);
  }
  return validateProvenanceRepository({
    root: rootReal,
    document,
    expectedNoteCount,
    fsImpl,
  });
}

export function formatProvenanceRepositoryErrors(errors, { limit = 20 } = {}) {
  const visible = errors.slice(0, limit).map((error) => {
    const parts = [`[${sanitizeField(error.code)}]`, `field=${sanitizeField(error.field)}`];
    if (error.slug) parts.push(`slug=${error.slug}`);
    if (isSafeRepositoryPath(error.repo_path)) parts.push(`path=${error.repo_path}`);
    return `${parts.join(" ")}: ${sanitizeMessage(error.message)}`;
  });
  if (errors.length > limit) visible.push(`[TRUNCATED] ${errors.length - limit} additional validation errors`);
  return visible.join("\n");
}
