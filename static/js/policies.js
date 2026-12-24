// The HR-only screen: see, publish and restore policies.
import { getPolicies, publishPolicy, restorePolicy, sessionEnded } from "./api.js";
import { announce, byId, el, formatDate, isBusy, setBusy, showMessage } from "./dom.js";

const READERS = { employee: "All employees", hr: "HR only" };

const list = byId("policy-list");
const listMessage = byId("list-message");
const reloadButton = byId("reload-policies");
const publishForm = byId("publish-form");
const publishButton = byId("publish");
const publishMessage = byId("publish-message");
const dialog = byId("restore-dialog");
const confirmButton = byId("restore-confirm");
let toRestore = null;

export function setUpPolicies() {
  publishForm.addEventListener("submit", publish);
  reloadButton.addEventListener("click", showPolicies);
  confirmButton.addEventListener("click", restore);
  byId("restore-cancel").addEventListener("click", () => { if (!isBusy(confirmButton)) dialog.close(); });
  dialog.addEventListener("cancel", (event) => { if (isBusy(confirmButton)) event.preventDefault(); });
}

export function clearPolicies() {
  if (dialog.open) dialog.close();
  list.replaceChildren();
  byId("policy-titles").replaceChildren();
  publishForm.reset();
  setPublishing(false);
  setBusy(confirmButton, false);
  showMessage(listMessage, "");
  showMessage(publishMessage, "");
}

// Returns whether the list on screen is up to date.
export async function showPolicies() {
  reloadButton.hidden = true;
  if (!list.hasChildNodes()) showMessage(listMessage, "Loading policies");
  try {
    const documents = groupByDocument(await getPolicies());
    list.replaceChildren(...documents.map(documentCard));
    byId("policy-titles").replaceChildren(...documents.map(([newest]) => el("option", { value: newest.title })));
    showMessage(listMessage, documents.length ? "" : "Nothing has been published yet.");
    return true;
  } catch (error) {
    if (sessionEnded(error)) return false;
    showMessage(listMessage, `The list could not be loaded. ${error.message}`, "error");
    reloadButton.hidden = false;
    return false;
  }
}

function groupByDocument(versions) {
  const documents = new Map();
  for (const policy of versions) {
    documents.set(policy.document_id, [...(documents.get(policy.document_id) ?? []), policy]);
  }
  return [...documents.values()]
    .map((group) => group.sort((a, b) => b.version - a.version))
    .sort(([a], [b]) => a.title.localeCompare(b.title));
}

function documentCard(versions) {
  const headingId = `policy-${versions[0].document_id}`;
  const current = versions.find((policy) => policy.active);
  return el("section", { class: "policy", "aria-labelledby": headingId },
    el("h3", { id: headingId, tabindex: "-1" }, versions[0].title),
    el("ul", {}, ...versions.map((policy) => versionRow(policy, current))));
}

function versionRow(policy, current) {
  const details = `${READERS[policy.audience]}. Effective from ${formatDate(policy.effective_date)}.`;
  const action = policy.active
    ? el("span", { class: "label" }, "In use")
    : el("button", {
      type: "button",
      class: "link-button",
      "aria-label": `Restore version ${policy.version} of ${policy.title}`,
      onclick: () => confirmRestore(policy, current),
    }, "Restore");
  return el("li", {},
    el("div", {}, el("strong", {}, `Version ${policy.version}`), el("p", { class: "hint" }, details)),
    action);
}

async function publish(event) {
  event.preventDefault();
  if (isBusy(publishButton)) return;
  setPublishing(true);
  showMessage(publishMessage, "Reading and publishing the file. This can take a minute.");
  try {
    const { status, policy } = await publishPolicy(new FormData(publishForm));
    showMessage(publishMessage, publishedText(status, policy), status === "published" ? "success" : "plain");
    if (status === "published") publishForm.reset();
    await showPolicies();
  } catch (error) {
    if (sessionEnded(error)) return;
    // With no reply, the file may or may not have been published, so refresh the list to show which.
    const text = error.status ? error.message : "The connection dropped. Check the list before trying again.";
    showMessage(publishMessage, text, "error");
    if (!error.status) await showPolicies();
  } finally {
    setPublishing(false);
  }
}

function publishedText(status, policy) {
  const name = `${policy.title}, version ${policy.version}`;
  if (status === "published") return `Published. ${name}, is now in use.`;
  if (policy.active) return `Nothing to change. This is the same as ${name}, which is already in use.`;
  return `Nothing was published. This is the same as ${name}. To use it again, restore it from the list.`;
}

function setPublishing(busy) {
  setBusy(publishButton, busy);
  byId("publish-progress").hidden = !busy;
}

function confirmRestore(policy, current) {
  if (isBusy(confirmButton)) return;
  toRestore = policy;
  byId("restore-heading").textContent = `Restore version ${policy.version} of ${policy.title}?`;
  byId("restore-text").textContent = [
    current ? `It will replace version ${current.version} in answers straight away.` : "Answers will use it straight away.",
    policy.audience === "hr" ? "Only HR will be able to read it." : "All employees will be able to read it.",
    current ? `Version ${current.version} stays in the list.` : "",
  ].join(" ").trim();
  showMessage(byId("restore-error"), "");
  dialog.showModal();
}

async function restore() {
  if (isBusy(confirmButton)) return;
  setBusy(confirmButton, true);
  confirmButton.textContent = "Restoring";
  try {
    const policy = await restorePolicy(toRestore.document_id, toRestore.version);
    dialog.close();
    const text = `${policy.title}, version ${policy.version}, is now in use.`;
    if (await showPolicies()) {
      showMessage(listMessage, text, "success");
      // The Restore button that opened the dialog has gone, so go to the policy it belonged to.
      byId(`policy-${policy.document_id}`)?.focus();
    } else {
      announce(text);
    }
  } catch (error) {
    if (!sessionEnded(error)) showMessage(byId("restore-error"), error.message, "error");
  } finally {
    setBusy(confirmButton, false);
    confirmButton.textContent = "Restore";
  }
}
