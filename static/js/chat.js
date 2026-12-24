// The question box and the conversation above it.
import { answerCard, labelFor } from "./answer.js";
import { askQuestion, sessionEnded } from "./api.js";
import { announce, byId, el, isBusy, setBusy } from "./dom.js";

const SLOW_AFTER_MS = 8000;

const input = byId("question");
const askButton = byId("ask");
const conversation = byId("conversation");
let hrContact = "";

export function setUpChat(config) {
  hrContact = config.hr_contact;

  byId("chat-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question || isBusy(askButton)) return;
    input.value = "";
    ask(question);
  });

  input.addEventListener("keydown", (event) => {
    // isComposing: Enter also confirms a word in Japanese, Chinese and Korean keyboards.
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    byId("chat-form").requestSubmit();
  });

  for (const example of byId("examples").querySelectorAll("button")) {
    example.addEventListener("click", () => {
      if (!isBusy(askButton)) ask(example.textContent, { moveFocus: true });
    });
  }
}

export function clearChat({ keepDraft }) {
  conversation.replaceChildren();
  setBusy(askButton, false);
  if (!keepDraft) input.value = "";
}

function ask(question, { moveFocus = false } = {}) {
  const asked = el("p", { class: "asked", tabindex: "-1" },
    el("span", { class: "visually-hidden" }, "You asked: "), question);
  const exchange = el("div", { class: "exchange" }, asked);
  conversation.append(exchange);
  if (moveFocus) asked.focus({ preventScroll: true });
  return answer(question, exchange);
}

async function answer(question, exchange) {
  const waiting = el("p", { class: "waiting" }, "Looking through the policies");
  exchange.append(waiting);
  exchange.scrollIntoView();
  announce("Looking through the policies");
  setBusy(askButton, true);
  const slow = setTimeout(() => {
    waiting.textContent = "Still looking. This one is taking a little longer";
    announce(waiting.textContent);
  }, SLOW_AFTER_MS);

  let result;
  try {
    result = await askQuestion(question);
  } catch (error) {
    if (sessionEnded(error)) {
      // A refused key keeps the draft, so the question is not lost. Signing out clears it.
      if (error.status === 401) restoreDraft(question);
      return;
    }
    result = { status: "error", answer: error.message };
  } finally {
    clearTimeout(slow);
    waiting.remove();
  }

  setBusy(askButton, false);
  const card = answerCard(result, { hrContact, onRetry: () => retry(question, exchange, card) });
  exchange.append(card);
  exchange.scrollIntoView();
  announce(`${labelFor(result.status)}. ${result.answer}`);

  if (result.status === "error") restoreDraft(question);
  else if (input.value.trim() === question) input.value = "";
}

function retry(question, exchange, card) {
  if (isBusy(askButton)) return;
  // The button being pressed is about to go, so move focus to the question first.
  exchange.querySelector(".asked").focus({ preventScroll: true });
  card.remove();
  answer(question, exchange);
}

function restoreDraft(question) {
  if (!input.value.trim()) input.value = question;
}
