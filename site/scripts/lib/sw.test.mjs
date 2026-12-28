import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SOURCE_PATH = path.resolve(HERE, "..", "..", "src", "sw.js");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");
const BUILD_ID = "20260711093000-0123456789ab";

function cacheNames(scope = "https://example.test/") {
  const scopeUrl = new URL(scope);
  const scopePath = scopeUrl.pathname.endsWith("/")
    ? scopeUrl.pathname
    : `${scopeUrl.pathname}/`;
  const prefix = `eai-${encodeURIComponent(scopePath)}-`;
  return {
    prefix,
    shell: `${prefix}shell-${BUILD_ID}`,
    pages: `${prefix}pages-${BUILD_ID}`,
    images: `${prefix}images-${BUILD_ID}`,
    data: `${prefix}data-${BUILD_ID}`,
  };
}

const {
  prefix: CACHE_PREFIX,
  shell: SHELL_CACHE,
  pages: PAGES_CACHE,
  images: IMAGES_CACHE,
  data: DATA_CACHE,
} = cacheNames();

const REQUIRED_SHELL_URLS = [
  "./",
  "./styles.css",
  "./jx/tokens.css",
  "./jx/components.css",
  "./pagefind/pagefind-ui.css",
  "./pagefind/pagefind-ui.js",
  "./search.js",
  "./outline.js",
  "./reading-progress.js",
  "./quick-filter.js",
  "./keyboard.js",
  "./more-nav.js",
  "./theme-toggle.js",
  "./page-behaviors.js",
  "./math-render.js",
  "./link-preview.js",
  "./sw-register.js",
  "./favicon.svg",
  "./site.webmanifest",
];

function injectSource() {
  return SOURCE.replace('const BUILD_ID = "__EAI_BUILD_ID__";', `const BUILD_ID = "${BUILD_ID}";`);
}

function request(url, { method = "GET", mode = "cors" } = {}) {
  return { url, method, mode };
}

function createHarness({
  scope = "https://example.test/",
  shellFailure = null,
  fetchImpl = async req => new Response(`network:${req.url}`, { status: 200 }),
  cacheOpenFailure = null,
  cachePutFailure = null,
  sharedCacheStore = null,
} = {}) {
  const listeners = new Map();
  const cacheStore = sharedCacheStore ?? new Map();
  const state = {
    addAllRequests: [],
    cacheDeletes: [],
    claimCalls: 0,
    fetchCalls: [],
    fetchImpl,
    skipWaitingCalls: 0,
  };

  function keyOf(value) {
    const raw = typeof value === "string" || value instanceof URL ? String(value) : value.url;
    return new URL(raw, scope).href;
  }

  class FakeCache {
    constructor(name) {
      this.name = name;
      this.entries = new Map();
    }
    async addAll(values) {
      state.addAllRequests.push(...values);
      for (const value of values) {
        const key = keyOf(value);
        if (shellFailure && key === keyOf(shellFailure)) {
          throw new Error(`shell unavailable: ${value}`);
        }
        await this.put(key, new Response(`shell:${value}`));
      }
    }
    async delete(value) { return this.entries.delete(keyOf(value)); }
    async keys() { return [...this.entries.keys()].map(url => ({ url })); }
    async match(value) {
      const hit = this.entries.get(keyOf(value));
      return hit ? hit.clone() : undefined;
    }
    async put(value, response) {
      const key = keyOf(value);
      if (cachePutFailure?.(this.name, key)) throw new Error(`cache put unavailable: ${this.name}`);
      this.entries.set(key, response.clone());
    }
  }

  const caches = {
    async delete(name) { state.cacheDeletes.push(name); return cacheStore.delete(name); },
    async keys() { return [...cacheStore.keys()]; },
    async open(name) {
      if (cacheOpenFailure?.(name)) throw new Error(`cache open unavailable: ${name}`);
      if (!cacheStore.has(name)) cacheStore.set(name, new FakeCache(name));
      return cacheStore.get(name);
    },
  };

  const self = {
    addEventListener(type, listener) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(listener);
    },
    clients: { async claim() { state.claimCalls += 1; } },
    registration: { scope },
    async skipWaiting() { state.skipWaitingCalls += 1; },
  };

  const context = vm.createContext({
    URL,
    Request,
    Response,
    caches,
    console,
    fetch: async req => {
      state.fetchCalls.push(req.url ?? String(req));
      return state.fetchImpl(req);
    },
    self,
  });
  vm.runInContext(injectSource(), context, { filename: SOURCE_PATH });

  function dispatch(type, properties = {}) {
    const waits = [];
    let responsePromise = null;
    const event = {
      ...properties,
      respondWith(value) {
        assert.equal(responsePromise, null);
        responsePromise = Promise.resolve(value);
      },
      waitUntil(value) { waits.push(Promise.resolve(value)); },
    };
    for (const listener of listeners.get(type) ?? []) listener(event);

    async function settleWaits() {
      for (let i = 0; i < waits.length; i += 1) await waits[i];
    }

    return {
      get intercepted() { return responsePromise !== null; },
      async done() {
        if (responsePromise) await responsePromise;
        await settleWaits();
      },
      async response() {
        assert.ok(responsePromise, `${type} event was not intercepted`);
        const res = await responsePromise;
        await settleWaits();
        return res;
      },
    };
  }

  return {
    caches,
    cacheStore,
    dispatch,
    fetch(url, options) { return dispatch("fetch", { request: request(url, options) }); },
    state,
  };
}

test("source defines BUILD_ID placeholder, cache limits, and complete core shell", () => {
  assert.match(SOURCE, /const BUILD_ID = "__EAI_BUILD_ID__";/);
  assert.match(SOURCE, /pages:\s*48/);
  assert.match(SOURCE, /images:\s*96/);
  assert.match(SOURCE, /data:\s*3/);
  for (const relativeUrl of REQUIRED_SHELL_URLS) {
    assert.ok(SOURCE.includes(JSON.stringify(relativeUrl)), `missing core shell URL: ${relativeUrl}`);
  }
});

test("install atomically caches shell and never skips waiting automatically", async () => {
  const scope = "https://example.test/repo/";
  const harness = createHarness({ scope });
  await harness.dispatch("install").done();

  const cache = await harness.caches.open(cacheNames(scope).shell);
  assert.equal((await cache.keys()).length, REQUIRED_SHELL_URLS.length);
  assert.equal(harness.state.skipWaitingCalls, 0);
});

test("failed install deletes only the new partial shell and preserves old caches", async () => {
  const scope = "https://example.test/repo/";
  const names = cacheNames(scope);
  const harness = createHarness({ scope, shellFailure: "./jx/components.css" });
  await (await harness.caches.open(`${names.prefix}shell-old`)).put("./styles.css", new Response("old"));

  await assert.rejects(harness.dispatch("install").done(), /shell unavailable/);
  assert.equal(harness.cacheStore.has(names.shell), false);
  assert.equal(harness.cacheStore.has(`${names.prefix}shell-old`), true);
});

test("data endpoints use network-first with offline fallback", async () => {
  const scope = "https://example.test/repo/";
  const endpoint = `${scope}data/papers.json`;
  const harness = createHarness({
    scope,
    fetchImpl: async () => new Response(JSON.stringify([{ slug: "clip" }]), { status: 200 }),
  });

  const online = await harness.fetch(`${endpoint}?fresh=1`).response();
  assert.equal(online.status, 200);
  assert.deepEqual(await online.json(), [{ slug: "clip" }]);
  assert.equal(harness.state.fetchCalls[0], endpoint);

  harness.state.fetchImpl = async () => { throw new Error("offline"); };
  const offline = await harness.fetch(endpoint).response();
  assert.equal(offline.status, 200);
  assert.deepEqual(await offline.json(), [{ slug: "clip" }]);
});

test("visited navigation serves stale offline while unvisited route returns scoped 503", async () => {
  const scope = "https://example.test/repo/";
  const harness = createHarness({ scope, fetchImpl: async () => { throw new Error("offline"); } });
  const visitedUrl = new URL("./papers/visited/", scope).href;
  await (await harness.caches.open(cacheNames(scope).pages)).put(visitedUrl, new Response("cached paper"));

  const visited = await harness.fetch(visitedUrl, { mode: "navigate" }).response();
  assert.equal(visited.status, 200);
  assert.equal(await visited.text(), "cached paper");

  const unvisited = await harness.fetch(new URL("./papers/unvisited/", scope).href, { mode: "navigate" }).response();
  assert.equal(unvisited.status, 503);
  assert.match(await unvisited.text(), /href="\/repo\/"/);
});

test("SKIP_WAITING is message-controlled and activate deletes stale caches in same scope", async () => {
  const harness = createHarness();
  await harness.dispatch("message", { data: { type: "SKIP_WAITING" } }).done();
  assert.equal(harness.state.skipWaitingCalls, 1);

  for (const name of [SHELL_CACHE, PAGES_CACHE, IMAGES_CACHE, DATA_CACHE, `${CACHE_PREFIX}shell-old`, "unrelated-cache"]) {
    await harness.caches.open(name);
  }
  await harness.dispatch("activate").done();
  const remaining = new Set(await harness.caches.keys());
  assert.ok(remaining.has(SHELL_CACHE));
  assert.ok(remaining.has("unrelated-cache"));
  assert.equal(remaining.has(`${CACHE_PREFIX}shell-old`), false);
});
