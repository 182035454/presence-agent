export const CONTROL_TOKEN_STORAGE_KEY = "presence_control_token";

export interface MinimalStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

/**
 * Per-tab isolated controller credential store:
 * - Stored ONLY in sessionStorage (survives same-tab refresh, WS reconnect, and server restart;
 *   NEVER shared across newly opened tabs in the same browser).
 * - Proactively clears any legacy localStorage entry so sibling tabs can never inherit credentials.
 */
export function readTabControlToken(
  sessionStore?: MinimalStorage | null,
  localStore?: MinimalStorage | null
): string {
  const sStore = sessionStore === undefined ? (typeof window !== "undefined" ? window.sessionStorage : null) : sessionStore;
  const lStore = localStore === undefined ? (typeof window !== "undefined" ? window.localStorage : null) : localStore;
  try {
    lStore?.removeItem(CONTROL_TOKEN_STORAGE_KEY);
  } catch {
    // ignore storage restriction
  }
  try {
    return (sStore?.getItem(CONTROL_TOKEN_STORAGE_KEY) ?? "").trim();
  } catch {
    return "";
  }
}

export function saveTabControlToken(
  token: string,
  sessionStore?: MinimalStorage | null,
  localStore?: MinimalStorage | null
): void {
  const clean = token.trim();
  if (!clean) return;
  const sStore = sessionStore === undefined ? (typeof window !== "undefined" ? window.sessionStorage : null) : sessionStore;
  const lStore = localStore === undefined ? (typeof window !== "undefined" ? window.localStorage : null) : localStore;
  try {
    sStore?.setItem(CONTROL_TOKEN_STORAGE_KEY, clean);
  } catch {
    // ignore storage restriction
  }
  try {
    lStore?.removeItem(CONTROL_TOKEN_STORAGE_KEY);
  } catch {
    // ignore storage restriction
  }
}

export function shouldDemoteController(params: {
  prevIsController: boolean;
  nextIsController: boolean;
  nextMode: "private" | "public";
}): boolean {
  return !params.nextIsController && (params.prevIsController || params.nextMode === "private");
}
