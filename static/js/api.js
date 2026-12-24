// Every call to the server goes through here.

const STORAGE_KEY = "hr-help-access-key";
const UNREACHABLE = "We could not reach the service. Check your connection and try again.";
const UNEXPECTED = "Something went wrong at our end. Please try again.";

// Cancelled on sign-out, so a late answer never appears in the next person's session.
let session = new AbortController();

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.status = status; // 0 means no reply arrived
  }
}

export const savedKey = () => sessionStorage.getItem(STORAGE_KEY);
export const saveKey = (key) => sessionStorage.setItem(STORAGE_KEY, key);

export function endSession() {
  sessionStorage.removeItem(STORAGE_KEY);
  session.abort();
  session = new AbortController();
}

// True when the person is already back at the sign-in screen, so there is nothing to show.
export const sessionEnded = (error) => error.name === "AbortError" || error.status === 401;

async function request(path, { method = "GET", json, form, key = savedKey() } = {}) {
  const { signal } = session;
  const headers = {};
  if (key) headers.Authorization = `Bearer ${key}`;
  if (json) headers["Content-Type"] = "application/json";

  let response;
  let data = null;
  try {
    response = await fetch(path, { method, headers, signal, body: json ? JSON.stringify(json) : form });
    if (response.status !== 204) data = await response.json();
  } catch (error) {
    if (signal.aborted) throw error;
    throw response ? new ApiError(UNEXPECTED, response.status) : new ApiError(UNREACHABLE);
  }

  if (response.status === 401 && path !== "/api/me") window.dispatchEvent(new Event("key-refused"));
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
