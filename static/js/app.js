// Starts the page, signs people in and out, and switches between screens.
import { endSession, getConfig, getMe, saveKey, savedKey } from "./api.js";
import { clearChat, setUpChat } from "./chat.js";
import { byId, showMessage } from "./dom.js";
import { clearPolicies, setUpPolicies, showPolicies } from "./policies.js";

const signInMessage = byId("sign-in-message");
const keyInput = byId("access-key");
const navButtons = byId("hr-nav").querySelectorAll("button");
let ready = false;
let signingIn = false;

async function start() {
  showMessage(signInMessage, "");
  byId("reconnect").hidden = true;
  try {
    if (!ready) setUp(await getConfig());
    const key = savedKey();
    if (!key) return showSignIn();
    const { role } = await getMe(key);
    showSignedIn(role);
  } catch (error) {
    if (error.status === 401) {
      endSession();
      return showSignIn("Please sign in again.");
    }
    showSignIn(error.message);
    byId("sign-in-options").hidden = true;
    byId("reconnect").hidden = false;
  }
}

function setUp(config) {
  ready = true;
  byId("demo-sign-in").hidden = !config.demo_mode;
  setUpChat(config);
  setUpPolicies();
}

async function signIn(key) {
  if (signingIn) return;
  signingIn = true;
  showMessage(signInMessage, "");
  try {
    // Browsers refuse to send other characters in a header, so such a key cannot be right.
    if (!/^[\x21-\x7e]+$/.test(key)) throw { status: 401 };
    const { role } = await getMe(key);
    saveKey(key);
    keyInput.value = "";
    showSignedIn(role);
    byId("chat-heading").focus();
  } catch (error) {
    showMessage(signInMessage, error.status === 401 ? "That access key was not recognised." : error.message, "error");
  } finally {
    signingIn = false;
  }
}

function signOut({ message = "", keepDraft = false } = {}) {
  endSession();
  clearChat({ keepDraft });
  clearPolicies();
  showSignIn(message);
  byId("sign-in-heading").focus();
}

function showSignIn(message = "") {
  byId("signed-in").hidden = true;
  byId("sign-in").hidden = false;
  byId("sign-in-options").hidden = false;
  showMessage(signInMessage, message, message ? "error" : "plain");
}

function showSignedIn(role) {
  byId("sign-in").hidden = true;
  byId("signed-in").hidden = false;
  byId("hr-nav").hidden = role !== "hr";
  byId("role-name").textContent = role === "hr" ? "HR" : "employee";
  showView("chat");
}

function showView(name) {
  byId("chat-view").hidden = name !== "chat";
  byId("policies-view").hidden = name !== "policies";
  for (const button of navButtons) {
    if (button.dataset.view === name) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  if (name === "policies") showPolicies();
}

byId("key-form").addEventListener("submit", (event) => {
  event.preventDefault();
  signIn(keyInput.value.trim());
});
for (const button of byId("demo-sign-in").querySelectorAll("button")) {
  button.addEventListener("click", () => signIn(button.dataset.demoKey));
}
for (const button of navButtons) {
  button.addEventListener("click", () => {
    showView(button.dataset.view);
    byId(`${button.dataset.view}-heading`).focus();
  });
}
byId("sign-out").addEventListener("click", () => signOut());
byId("reconnect").addEventListener("click", start);
window.addEventListener("key-refused", () => {
  signOut({ message: "Your access key is no longer accepted. Please sign in again.", keepDraft: true });
});

start();
