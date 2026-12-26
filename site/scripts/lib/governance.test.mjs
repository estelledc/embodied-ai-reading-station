import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  GOVERNANCE_CONTRACT,
  REPOSITORY_LICENSE_URL,
  buildGovernanceReferences,
  validateGovernanceFieldBindings,
  validateLicenseDocument,
} from "./governance.mjs";
import { PROVENANCE_FIELD_DICTIONARY } from "./provenance-schema.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..", "..", "..");

test("license metadata defines four clear open-source and third-party asset classes", () => {
  assert.deepEqual(GOVERNANCE_CONTRACT.asset_classes.map(assetClass => [
    assetClass.id,
    assetClass.license_expression,
    assetClass.project_license_declared,
  ]), [
    ["project-code", "MIT", true],
    ["project-notes", "CC-BY-4.0", true],
    ["project-generated-images", "CC-BY-4.0", true],
    ["third-party-paper-materials", "NOASSERTION", false],
  ]);
  assert.ok(Object.isFrozen(GOVERNANCE_CONTRACT));
  assert.ok(Object.isFrozen(GOVERNANCE_CONTRACT.asset_classes));
  assert.ok(Object.isFrozen(GOVERNANCE_CONTRACT.asset_classes[0]));
  assert.throws(() => { GOVERNANCE_CONTRACT.asset_classes[0].id = "drift"; }, TypeError);
});

test("governance references are base-aware clones without /governance/ bloat routes", () => {
  const first = buildGovernanceReferences({ route: value => `/repo${value}` });
  const second = buildGovernanceReferences({ route: value => value });

  assert.equal(first.license.about, "/repo/about/");
  assert.equal(first.license.repository_license, REPOSITORY_LICENSE_URL);
  assert.equal(first.provenance.endpoint, "/repo/data/v2/provenance.json");
  assert.equal(first.provenance.schema_version, "2.0.0");
  first.license.asset_classes[0].id = "local-mutation";
  assert.equal(second.license.asset_classes[0].id, "project-code");
  assert.throws(() => buildGovernanceReferences({ route: "not-a-function" }), /route/);
});

test("every license scope binds only known provenance v2 fields", () => {
  const result = validateGovernanceFieldBindings();
  assert.deepEqual(result, { ok: true, errors: [] });
  for (const assetClass of GOVERNANCE_CONTRACT.asset_classes) {
    for (const fieldName of assetClass.provenance_fields) {
      assert.ok(Object.hasOwn(PROVENANCE_FIELD_DICTIONARY, fieldName));
    }
  }
});

test("repository LICENSE is a regular UTF-8 MIT license file", () => {
  assert.deepEqual(validateLicenseDocument({ root: ROOT }), { ok: true, errors: [] });
});

test("validateLicenseDocument rejects missing or symlinked LICENSE", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "eai-license-"));
  try {
    assert.equal(validateLicenseDocument({ root }).ok, false);
    fs.writeFileSync(path.join(root, "LICENSE.real"), "MIT License\n");
    fs.symlinkSync("LICENSE.real", path.join(root, "LICENSE"));
    assert.equal(validateLicenseDocument({ root }).ok, false);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});
