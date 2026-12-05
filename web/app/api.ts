export async function callApi(path: string, body?: unknown) {
  const url = process.env.FLASK_API_URL;
  if (!url) return null;
  const headers = new Headers({ "Content-Type": "application/json" });
  const bypass = process.env.FLASK_PROTECTION_BYPASS;
  if (bypass) headers.set("x-vercel-protection-bypass", bypass);
  try {
    const response = await fetch(new URL(path, url), {
      method: body === undefined ? "GET" : "POST",
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
      signal: AbortSignal.timeout(40_000),
    });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}
