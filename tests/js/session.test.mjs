// Run with: node --test "tests/js/*.test.mjs"
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { beforeEach, test } from "node:test";

const source = await readFile(new URL("../../static/js/api.js", import.meta.url), "utf8");
const api = await import(`data:text/javascript,${encodeURIComponent(source)}`);

let stored;
let reloads;

beforeEach(() => {
  stored = new Map([["hr-help-access-key", "secret"]]);
  reloads = 0;
  globalThis.sessionStorage = {
    getItem: (name) => stored.get(name) ?? null,
    setItem: (name, value) => stored.set(name, value),
    removeItem: (name) => stored.delete(name),
  };
  globalThis.document = { body: { hidden: false } };
  globalThis.location = { reload: () => { reloads += 1; } };
});

const reply = (status, data) => { globalThis.fetch = async () => Response.json(data, { status }); };

test("signing out forgets the key, hides the page and loads it again", () => {
  api.endSession();
  assert.equal(stored.size, 0);
  assert.equal(document.body.hidden, true);
  assert.equal(reloads, 1);
});

test("a key refused during a session ends it, with a message shown once", async () => {
  reply(401, { detail: "No." });
  await assert.rejects(api.askQuestion("private question"));
  assert.equal(api.savedKey(), null);
  assert.equal(document.body.hidden, true);
  assert.equal(reloads, 1);
  assert.match(api.takeNotice(), /no longer accepted/);
  assert.equal(stored.size, 0);
});

test("a wrong key at sign-in does not reload the page", async () => {
  reply(401, { detail: "No." });
  await assert.rejects(api.getMe("wrong"), { status: 401 });
  assert.equal(reloads, 0);
});

test("other errors keep the session and show the server's sentence", async () => {
  reply(413, { detail: "That file is too large." });
  await assert.rejects(api.getPolicies(), { status: 413, message: "That file is too large." });
  assert.equal(api.savedKey(), "secret");
  assert.equal(reloads, 0);
});
