import fs from "node:fs";
import path from "node:path";

import {
  PROVENANCE_FIELD_DICTIONARY,
  PROVENANCE_SCHEMA_VERSION,
} from "./provenance-schema.mjs";

export const REPOSITORY_LICENSE_URL = "https://github.com/estelledc/embodied-ai-reading-station/blob/main/LICENSE";

function deepFreeze(value) {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    for (const child of Object.values(value)) deepFreeze(child);
    Object.freeze(value);
  }
  return value;
}

export const GOVERNANCE_CONTRACT = deepFreeze({
  provenance_endpoint: "/data/v2/provenance.json",
  about_route: "/about/",
  repository_license_url: REPOSITORY_LICENSE_URL,
  license_fields: ["asset_classes", "about", "repository_license"],
  asset_class_fields: [
    "id",
    "license_expression",
    "reference_url",
    "project_license_declared",
    "provenance_fields",
  ],
  provenance_fields: ["schema_version", "endpoint"],
  asset_classes: [
    {
      id: "project-code",
      license_expression: "MIT",
      reference_url: "https://opensource.org/license/mit",
      project_license_declared: true,
      provenance_fields: [],
    },
    {
      id: "project-notes",
      license_expression: "CC-BY-4.0",
      reference_url: "https://creativecommons.org/licenses/by/4.0/",
      project_license_declared: true,
      provenance_fields: ["notes[].note_path", "notes[].note_sha256"],
    },
    {
      id: "project-generated-images",
      license_expression: "CC-BY-4.0",
      reference_url: "https://creativecommons.org/licenses/by/4.0/",
      project_license_declared: true,
      provenance_fields: [],
    },
    {
      id: "third-party-paper-materials",
      license_expression: "NOASSERTION",
      reference_url: "https://spdx.github.io/spdx-spec/v2.3/package-information/",
      project_license_declared: false,
      provenance_fields: ["notes[].source", "notes[].generated_assets"],
    },
  ],
});

export function buildGovernanceReferences({ route = value => value } = {}) {
  if (typeof route !== "function") throw new TypeError("governance route must be a function");
  return {
    license: {
      asset_classes: GOVERNANCE_CONTRACT.asset_classes.map(assetClass => ({
        ...assetClass,
        provenance_fields: [...assetClass.provenance_fields],
      })),
      about: route(GOVERNANCE_CONTRACT.about_route),
      repository_license: GOVERNANCE_CONTRACT.repository_license_url,
    },
    provenance: {
      schema_version: PROVENANCE_SCHEMA_VERSION,
      endpoint: route(GOVERNANCE_CONTRACT.provenance_endpoint),
    },
  };
}

export function validateLicenseDocument({ root, fsImpl = fs } = {}) {
  const errors = [];
  let rootReal;
  try {
    rootReal = fsImpl.realpathSync(root);
  } catch {
    return { ok: false, errors: ["repository root cannot be resolved"] };
  }
  const licensePath = path.join(rootReal, "LICENSE");
  try {
    const stat = fsImpl.lstatSync(licensePath);
    if (!stat.isFile() || stat.isSymbolicLink()) {
      return { ok: false, errors: ["LICENSE must be a readable regular file"] };
    }
    const bytes = fsImpl.readFileSync(licensePath);
    const text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    if (!text.includes("MIT License")) {
      errors.push("LICENSE must contain MIT License text");
    }
    if (text.includes("\0")) {
      errors.push("LICENSE must not embed binary bytes");
    }
  } catch {
    errors.push("LICENSE must be a readable UTF-8 regular file");
  }
  return { ok: errors.length === 0, errors };
}

export function validateGovernanceFieldBindings() {
  const errors = [];
  for (const assetClass of GOVERNANCE_CONTRACT.asset_classes) {
    for (const fieldName of assetClass.provenance_fields) {
      if (!Object.hasOwn(PROVENANCE_FIELD_DICTIONARY, fieldName)) {
        errors.push(`${assetClass.id} references unknown provenance field ${fieldName}`);
      }
    }
  }
  return { ok: errors.length === 0, errors };
}
