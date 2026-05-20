import type { PersonDetectionResult, PromptDetectionResult } from './types'

export async function detectPerson(
  file?: File,
  url?: string,
): Promise<PersonDetectionResult> {
  if (file) {
    // Multipart file upload
    const fd = new FormData()
    fd.append('file', file)
    const res = await fetch('/v1/detect/person', { method: 'POST', body: fd })
    if (!res.ok) throw new Error(await extractError(res))
    return res.json()
  }

  if (url) {
    // JSON body to /url endpoint
    const res = await fetch('/v1/detect/person/url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_url: url }),
    })
    if (!res.ok) throw new Error(await extractError(res))
    return res.json()
  }

  throw new Error('Provide either a file or a URL')
}

export async function detectPrompt(
  prompt: string,
  file?: File,
  url?: string,
): Promise<PromptDetectionResult> {
  if (file) {
    // Multipart file + form prompt
    const fd = new FormData()
    fd.append('file', file)
    fd.append('prompt', prompt)
    const res = await fetch('/v1/detect/prompt', { method: 'POST', body: fd })
    if (!res.ok) throw new Error(await extractError(res))
    return res.json()
  }

  if (url) {
    // JSON body to /url endpoint
    const res = await fetch('/v1/detect/prompt/url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_url: url, prompt }),
    })
    if (!res.ok) throw new Error(await extractError(res))
    return res.json()
  }

  throw new Error('Provide either a file or a URL')
}

async function extractError(res: Response): Promise<string> {
  try {
    const body = await res.json()
    return body.detail ?? body.error ?? `HTTP ${res.status}`
  } catch {
    return `HTTP ${res.status}`
  }
}
