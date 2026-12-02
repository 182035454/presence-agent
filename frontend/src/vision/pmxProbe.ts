export function isValidPmxHeader(bytes: Uint8Array, contentType?: string | null): boolean {
  if (contentType && contentType.toLowerCase().includes("text/html")) return false;
  return (
    bytes.length >= 4 &&
    bytes[0] === 0x50 &&
    bytes[1] === 0x4d &&
    bytes[2] === 0x58 &&
    bytes[3] === 0x20
  );
}

export async function probeLocalPmx(
  url: string,
  fetcher: typeof fetch = globalThis.fetch
): Promise<boolean> {
  try {
    const resp = await fetcher(url, {
      method: "GET",
      headers: { Range: "bytes=0-3" },
    });
    if (!resp.ok) return false;
    const contentType = resp.headers?.get?.("content-type") ?? "";
    if (contentType.toLowerCase().includes("text/html")) return false;
    const buf = new Uint8Array(await resp.arrayBuffer());
    return isValidPmxHeader(buf, contentType);
  } catch {
    return false;
  }
}
