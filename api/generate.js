// Serverless function: keeps the OpenAI key on the server and calls OpenAI's
// image REST API directly (same request format as Print Gakuen's
// openai-image-transformer.server.ts).
// Env vars (Vercel → Project → Settings → Environment Variables):
//   OPENAI_API_KEY      required
//   OPENAI_IMAGE_MODEL  model id (default: gpt-image-2.6-sunburst)
//   OPENAI_BASE_URL     optional, default https://api.openai.com/v1
//   DEMO_PASSCODE       optional; if set, callers must send it

const DEFAULT_MODEL = 'gpt-image-2.6-sunburst';
const SIZES = new Set(['auto', '1024x1024', '1536x1024', '1024x1536']);
const QUALITIES = new Set(['auto', 'low', 'medium', 'high']);
const MAX_REFS = 4;
const DATA_URL = /^data:image\/(?:png|jpeg|webp);base64,[A-Za-z0-9+/=]+$/;

// Vercel stops the function at 60s (vercel.json) and sunburst takes ~18s per
// image, so retries are bounded by a time budget rather than a fixed count.
const DEADLINE_MS = 55_000;     // stop starting new work after this
const MIN_ATTEMPT_MS = 22_000;  // don't start an attempt with less time left than this
const RETRY_DELAYS_MS = [2_000, 4_000];

class ImageApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status; // undefined for network errors / timeouts
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const isRetriable = (err) => err instanceof ImageApiError && (err.status === undefined || err.status === 429 || err.status >= 500);

async function callImageApi({ apiKey, baseUrl, path, body, deadline }) {
  const remaining = deadline - Date.now();
  let response;
  try {
    response = await fetch(`${baseUrl}${path}`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${apiKey}`, 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(Math.max(1_000, remaining)),
    });
  } catch (err) {
    const timedOut = err?.name === 'TimeoutError' || err?.name === 'AbortError';
    throw new ImageApiError(undefined, timedOut
      ? 'The image API took too long to respond. Try again, or pick a lower quality.'
      : `Could not reach the image API: ${err?.message || err}`);
  }

  const text = await response.text().catch(() => '');
  let json = null;
  try { json = text ? JSON.parse(text) : null; } catch {}

  if (!response.ok) {
    const message = json?.error?.message || text.trim().slice(0, 500) || `Image API returned ${response.status}.`;
    throw new ImageApiError(response.status, message);
  }
  return json;
}

async function callWithRetries(opts) {
  for (let attempt = 0; ; attempt++) {
    try {
      return await callImageApi(opts);
    } catch (err) {
      const delay = RETRY_DELAYS_MS[attempt];
      const timeLeftAfterDelay = opts.deadline - Date.now() - (delay ?? 0);
      if (!isRetriable(err) || delay === undefined || timeLeftAfterDelay < MIN_ATTEMPT_MS) throw err;
      await sleep(delay);
    }
  }
}

export default async function handler(req, res) {
  const started = Date.now();
  const passcode = process.env.DEMO_PASSCODE || '';
  const model = process.env.OPENAI_IMAGE_MODEL || DEFAULT_MODEL;

  if (req.method === 'GET') {
    return res.status(200).json({ model, passcodeRequired: Boolean(passcode), maxRefs: MAX_REFS });
  }

  if (req.method !== 'POST') {
    res.setHeader('Allow', 'GET, POST');
    return res.status(405).json({ error: 'Method not allowed' });
  }

  if (passcode && req.headers['x-demo-passcode'] !== passcode) {
    return res.status(401).json({ error: 'Wrong or missing passcode.' });
  }

  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey) {
    return res.status(500).json({ error: 'OPENAI_API_KEY is not set on the server.' });
  }

  const { prompt, size = 'auto', quality = 'auto', images = [] } = req.body || {};
  if (typeof prompt !== 'string' || !prompt.trim()) {
    return res.status(400).json({ error: 'Prompt is required.' });
  }
  if (prompt.length > 4000) {
    return res.status(400).json({ error: 'Prompt is too long (max 4000 characters).' });
  }
  if (!SIZES.has(size) || !QUALITIES.has(quality)) {
    return res.status(400).json({ error: 'Invalid size or quality.' });
  }
  if (!Array.isArray(images) || images.length > MAX_REFS) {
    return res.status(400).json({ error: `Attach at most ${MAX_REFS} reference images.` });
  }
  if (!images.every((img) => typeof img === 'string' && DATA_URL.test(img))) {
    return res.status(400).json({ error: 'Reference images must be PNG, JPEG or WebP.' });
  }

  const baseUrl = (process.env.OPENAI_BASE_URL || 'https://api.openai.com/v1').replace(/\/+$/, '');
  const deadline = started + DEADLINE_MS;
  const hasRefs = images.length > 0;

  // Prompt only → /images/generations. With references → /images/edits as JSON,
  // passing the browser's data URLs straight through as image_url.
  const buildBody = (sizeValue) => ({
    model,
    ...(hasRefs ? { images: images.map((dataUrl) => ({ image_url: dataUrl })) } : {}),
    prompt: prompt.trim(),
    output_format: 'png',
    quality,
    size: sizeValue,
  });
  const path = hasRefs ? '/images/edits' : '/images/generations';

  try {
    let usedSize = size;
    let json;
    try {
      json = await callWithRetries({ apiKey, baseUrl, path, body: buildBody(size), deadline });
    } catch (err) {
      // Some models reject size "auto": retry once at 1024x1024 if there is time.
      const rejectedAuto = size === 'auto' && err instanceof ImageApiError && err.status === 400 && /size|auto/i.test(err.message);
      if (!rejectedAuto || deadline - Date.now() < MIN_ATTEMPT_MS) throw err;
      usedSize = '1024x1024';
      json = await callWithRetries({ apiKey, baseUrl, path, body: buildBody(usedSize), deadline });
    }

    const item = json?.data?.[0];
    if (!item?.b64_json || typeof item.b64_json !== 'string') {
      return res.status(502).json({ error: 'The image API returned no image. Try rephrasing the prompt.' });
    }

    return res.status(200).json({
      image: `data:image/png;base64,${item.b64_json}`,
      model,
      revisedPrompt: item.revised_prompt || null,
      usage: json.usage || null, // raw OpenAI usage: { input_tokens, output_tokens, total_tokens, ... }
      refsUsed: images.length,
      usedSize,
    });
  } catch (err) {
    if (err instanceof ImageApiError) {
      return res.status(err.status || 504).json({ error: err.message });
    }
    return res.status(500).json({ error: `Image generation failed: ${err?.message || err}` });
  }
}
