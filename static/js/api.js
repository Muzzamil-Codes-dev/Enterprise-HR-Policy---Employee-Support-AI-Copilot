// Every call to the server goes through here.

const KEY = "hr-help-access-key";
const NOTICE = "hr-help-notice";
const UNREACHABLE = "We could not reach the service. Check your connection and try again.";
const UNEXPECTED = "Something went wrong at our end. Please try again.";

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.status = status; // 0 means no reply arrived
  }
}

export const savedKey = () => sessionStorage.getItem(KEY);
export const saveKey = (key) => sessionStorage.setItem(KEY, key);

// The only way out of a session. Loading the page again drops everything the last person saw or
// typed, including timers and answers still on their way, so no screen has to clean up after itself.
export function endSession(notice = "") {
  sessionStorage.removeItem(KEY);
  if (notice) sessionStorage.setItem(NOTICE, notice);
  document.body.hidden = true; // nothing shows while the new page loads
  location.reload();
}

// The message left by endSession, shown once.
export function takeNotice() {
  const notice = sessionStorage.getItem(NOTICE) ?? "";
  sessionStorage.removeItem(NOTICE);
  return notice;
}

async function request(path, { method = "GET", json, form, key = savedKey() } = {}) {
  const headers = {};
  if (key) headers.Authorization = `Bearer ${key}`;
  if (json) headers["Content-Type"] = "application/json";

  let response;
  let data = null;
  try {
    response = await fetch(path, {
      method, headers, body: json ? JSON.stringify(json) : form, cache: "no-store",
    });
    if (response.status !== 204) data = await response.json();
  } catch {
    throw response ? new ApiError(UNEXPECTED, response.status) : new ApiError(UNREACHABLE);
  }

  // /api/me is how a key is checked at sign-in, so there is no session to end yet.
  if (response.status === 401 && path !== "/api/me") {
    endSession("Your access key is no longer accepted. Please sign in again.");
  }
  if (!response.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : UNEXPECTED;
    throw new ApiError(detail, response.status);
  }
  return data;
}

export const getConfig = () => request("/api/config");
export const getMe = (key) => request("/api/me", { key });
export const askQuestion = (question) => request("/api/chat", { method: "POST", json: { question } });
export const sendFeedback = (requestId, helpful) =>
  request("/api/feedback", { method: "POST", json: { request_id: requestId, helpful } });
export const getPolicies = () => request("/api/documents");
export const publishPolicy = (form) => request("/api/documents", { method: "POST", form });
export const restorePolicy = (documentId, version) =>
  request(`/api/documents/${encodeURIComponent(documentId)}/restore`, { method: "POST", json: { version } });
