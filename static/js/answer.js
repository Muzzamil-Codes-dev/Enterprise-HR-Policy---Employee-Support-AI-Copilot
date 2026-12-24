// Builds the card for one answer: what kind of answer it is, its sources and the feedback buttons.
import { sendFeedback, sessionEnded } from "./api.js";
import { announce, el, formatDate } from "./dom.js";

// The label says in words where an answer came from. Colour only repeats it.
const LABELS = {
  answered: "From company policy",
  external: "From a public source, not company policy",
  clarify: "A question for you",
  needs_hr: "This needs HR",
  greeting: "",
  error: "Something went wrong",
};

export const labelFor = (status) => LABELS[status] ?? LABELS.error;

export function answerCard(result, { hrContact, onRetry }) {
  const label = labelFor(result.status);
  const card = el("article", { class: "answer", "data-status": result.status, "aria-label": label || "Reply" });
  if (label) card.append(el("p", { class: "label" }, label));
  card.append(el("p", { class: "answer-text" }, result.answer));

  if (result.citations?.length) card.append(sourceList(result.citations));
  if (result.status === "error") {
    card.append(el("button", { type: "button", class: "button", onclick: onRetry }, "Try again"));
  }
  if (result.status === "needs_hr" || result.status === "error") card.append(contactLine(hrContact));
  if (result.steps?.length) card.append(stepList(result.steps));
  if (result.request_id && !["greeting", "error"].includes(result.status)) {
    card.append(feedback(result.request_id));
  }
  return card;
}

function sourceList(citations) {
  const sections = groupBySection(citations);
  return el("div", { class: "sources" },
    el("p", { class: "sources-heading" }, sections.length === 1 ? "Source" : "Sources"),
    ...sections.map(source));
}

// An answer can quote one section several times. Those quotes are shown under one heading.
function groupBySection(citations) {
  const sections = new Map();
  for (const citation of citations) {
    const key = JSON.stringify([citation.title, citation.section, citation.version, citation.url]);
    sections.set(key, [...(sections.get(key) ?? []), citation]);
  }
  return [...sections.values()];
}

function source(citations) {
  const [first] = citations;
  const name = [first.title, first.section].filter(Boolean).join(", ");
  const facts = [
    first.version ? `Version ${first.version}` : "",
    first.effective_date ? `effective from ${formatDate(first.effective_date)}` : "",
  ].filter(Boolean).join(", ");

  return el("details", {},
    el("summary", {}, name),
    facts ? el("p", { class: "hint" }, facts) : null,
    ...citations.map(({ quote }) => (quote ? el("blockquote", {}, quote) : null)),
    first.external ? externalLink(first.url) : null);
}

function externalLink(url) {
  // Only web addresses become links, so a source can never supply a javascript: address.
  if (!/^https?:\/\//i.test(url) || !URL.canParse(url)) return null;
  return el("p", {},
    el("a", { href: url, target: "_blank", rel: "noopener noreferrer" },
      `Read it on ${new URL(url).hostname} (opens in a new tab)`));
}

function contactLine(hrContact) {
  if (!hrContact) return null;
  // The question is left out of the email on purpose: it may hold private details.
  const href = `mailto:${hrContact}?subject=${encodeURIComponent("Question for HR")}`;
  return el("p", { class: "contact" }, el("a", { href }, "Email HR"), ` at ${hrContact}`);
}

function stepList(steps) {
  return el("details", { class: "steps" },
    el("summary", {}, "How this was found"),
    el("ol", {}, ...steps.map((step) => el("li", {}, step))));
}

function feedback(requestId) {
  const message = el("span", { class: "hint" });
  const yes = el("button", { type: "button", "aria-pressed": "false", onclick: () => send(true) }, "Helpful");
  const no = el("button", { type: "button", "aria-pressed": "false", onclick: () => send(false) }, "Not helpful");
  let sending = false;

  function say(text) {
    message.textContent = text;
    announce(text);
  }

  async function send(helpful) {
    if (sending) return;
    sending = true;
    try {
      await sendFeedback(requestId, helpful);
      yes.setAttribute("aria-pressed", String(helpful));
      no.setAttribute("aria-pressed", String(!helpful));
      say("Thank you, that is saved.");
    } catch (error) {
      if (!sessionEnded(error)) say("That was not saved. Please try again.");
    } finally {
      sending = false;
    }
  }

  return el("div", { class: "feedback", role: "group", "aria-label": "Was this helpful?" }, yes, no, message);
}
