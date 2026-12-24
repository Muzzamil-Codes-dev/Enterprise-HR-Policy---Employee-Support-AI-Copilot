// Small helpers for building the page. Data is only ever added as text, never as HTML.

export const byId = (id) => document.getElementById(id);

export function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name === "onclick") node.addEventListener("click", value);
    else node.setAttribute(name, value);
  }
  node.append(...children.filter((child) => child !== null));
  return node;
}

// Shows and announces a message in a paragraph that starts hidden. An empty message hides it.
export function showMessage(node, text, kind = "plain") {
  node.hidden = !text;
  node.dataset.kind = kind;
  node.textContent = text;
  if (text) announce(text);
}

// Tells screen reader users about a change without moving their focus.
export function announce(text) {
  byId("announcer").textContent = "";
  // Emptying first, then waiting, makes a repeated message count as a change.
  setTimeout(() => { byId("announcer").textContent = text; }, 50);
}

// A disabled button drops keyboard focus, so a busy one is only marked as disabled.
// Its handler must check isBusy before doing anything.
export function setBusy(button, busy) {
  button.setAttribute("aria-disabled", String(busy));
}

export const isBusy = (button) => button.getAttribute("aria-disabled") === "true";

export function formatDate(isoDate) {
  // Adding a time makes this a local date. Without it, some time zones show the day before.
  return new Date(`${isoDate}T00:00`).toLocaleDateString("en-GB", { dateStyle: "long" });
}
