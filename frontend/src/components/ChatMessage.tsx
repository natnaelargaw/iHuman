import { useState } from 'react'
import type { ChatMessage as ChatMessageType } from '../types'

interface Props {
  msg: ChatMessageType
}

function ActionRow({ onCopy, text }: { onCopy: () => void; text: string }) {
  const [copied, setCopied] = useState(false)
  const handleCopy = () => {
    navigator.clipboard.writeText(text).catch(() => {})
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
    onCopy()
  }
  return (
    <div className="flex items-center gap-1 mt-2 ml-9">
      <button title="Copy" onClick={handleCopy}
        className="p-1.5 rounded-full text-[#9aa0a6] hover:bg-[#2a2b2d] hover:text-white transition-colors">
        {copied ? (
          <svg className="w-4 h-4 text-green-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
          </svg>
        ) : (
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8}
              d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z" />
          </svg>
        )}
      </button>
      <button title="Good response"
        className="p-1.5 rounded-full text-[#9aa0a6] hover:bg-[#2a2b2d] hover:text-white transition-colors">
        <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8}
            d="M14 10h4.764a2 2 0 011.789 2.894l-3.5 7A2 2 0 0115.263 21h-4.017c-.163 0-.326-.02-.485-.06L7 20m7-10V5a2 2 0 00-2-2h-.095c-.5 0-.905.405-.905.905 0 .714-.211 1.412-.608 2.006L7 11v9m7-10h-2M7 20H5a2 2 0 01-2-2v-6a2 2 0 012-2h2.5" />
        </svg>
      </button>
      <button title="Bad response"
        className="p-1.5 rounded-full text-[#9aa0a6] hover:bg-[#2a2b2d] hover:text-white transition-colors">
        <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8}
            d="M10 14H5.236a2 2 0 01-1.789-2.894l3.5-7A2 2 0 018.736 3h4.018c.163 0 .326.02.485.06L17 4m-7 10v2a2 2 0 002 2h.095c.5 0 .905-.405.905-.905 0-.714.211-1.412.608-2.006L17 13V4m-7 10h2m5-10h2a2 2 0 012 2v6a2 2 0 01-2 2h-2.5" />
        </svg>
      </button>
    </div>
  )
}

export function ChatMessage({ msg }: Props) {
  // ── User image message ────────────────────────────────────────────────
  if (msg.kind === 'user-image') {
    return (
      <div className="flex justify-end px-4 py-2">
        <div className="max-w-[70%]">
          {msg.imagePreview ? (
            <div className="rounded-2xl overflow-hidden border border-[#3c4043]">
              <img src={msg.imagePreview} alt="uploaded" className="max-h-64 object-contain block" />
            </div>
          ) : (
            <div className="bg-[#282a2c] rounded-3xl px-4 py-2.5 text-sm text-[#e3e3e3] flex items-center gap-2 max-w-sm">
              <svg className="w-4 h-4 text-[#9aa0a6] shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M13.828 10.172a4 4 0 00-5.656 0l-4 4a4 4 0 105.656 5.656l1.102-1.101m-.758-4.899a4 4 0 005.656 0l4-4a4 4 0 00-5.656-5.656l-1.1 1.1" />
              </svg>
              <span className="truncate">{msg.imageUrl}</span>
            </div>
          )}
          {msg.prompt && (
            <div className="mt-1.5 bg-[#282a2c] rounded-3xl px-4 py-2.5 text-sm text-[#e3e3e3]">
              {msg.prompt}
            </div>
          )}
        </div>
      </div>
    )
  }

  // ── Loading ───────────────────────────────────────────────────────────
  if (msg.kind === 'loading') {
    return (
      <div className="flex items-start gap-3 px-4 py-3 max-w-2xl mx-auto w-full">
        <div className="w-7 h-7 shrink-0 mt-0.5">
          <svg viewBox="0 0 192 192" fill="none">
            <path d="M96 16C96 60 132 96 176 96C132 96 96 132 96 176C96 132 60 96 16 96C60 96 96 60 96 16Z"
              fill="url(#lg2)" />
            <defs>
              <linearGradient id="lg2" x1="16" y1="16" x2="176" y2="176" gradientUnits="userSpaceOnUse">
                <stop stopColor="#4285F4" /><stop offset="0.5" stopColor="#9B72CB" /><stop offset="1" stopColor="#D96570" />
              </linearGradient>
            </defs>
          </svg>
        </div>
        <div className="flex gap-1 pt-2">
          {[0, 1, 2].map(i => (
            <span key={i} className="w-2 h-2 rounded-full bg-[#9aa0a6] animate-bounce"
              style={{ animationDelay: `${i * 0.15}s` }} />
          ))}
        </div>
      </div>
    )
  }

  // ── Error ─────────────────────────────────────────────────────────────
  if (msg.kind === 'error') {
    return (
      <div className="flex items-start gap-3 px-4 py-3 max-w-2xl mx-auto w-full">
        <div className="w-7 h-7 shrink-0 mt-0.5">
          <svg viewBox="0 0 192 192" fill="none">
            <path d="M96 16C96 60 132 96 176 96C132 96 96 132 96 176C96 132 60 96 16 96C60 96 96 60 96 16Z" fill="#D96570" />
          </svg>
        </div>
        <p className="text-red-400 text-sm pt-1">{msg.errorText}</p>
      </div>
    )
  }

  // ── Human detection result ────────────────────────────────────────────
  if (msg.kind === 'result-human' && msg.humanResult) {
    const r = msg.humanResult
    const copyText = r.contains_person
      ? `Human detected — confidence ${(r.confidence * 100).toFixed(1)}%`
      : 'No human detected'
    return (
      <div className="max-w-2xl mx-auto w-full">
        <div className="flex items-start gap-3 px-4 py-3">
          <div className="w-7 h-7 shrink-0 mt-0.5">
            <svg viewBox="0 0 192 192" fill="none">
              <path d="M96 16C96 60 132 96 176 96C132 96 96 132 96 176C96 132 60 96 16 96C60 96 96 60 96 16Z"
                fill="url(#lg3)" />
              <defs>
                <linearGradient id="lg3" x1="16" y1="16" x2="176" y2="176" gradientUnits="userSpaceOnUse">
                  <stop stopColor="#4285F4" /><stop offset="0.5" stopColor="#9B72CB" /><stop offset="1" stopColor="#D96570" />
                </linearGradient>
              </defs>
            </svg>
          </div>
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-2 mb-3">
              <span className={`text-2xl ${r.contains_person ? 'text-green-400' : 'text-[#9aa0a6]'}`}>
                {r.contains_person ? '✅' : '🚫'}
              </span>
              <span className="text-[#e3e3e3] font-medium">
                {r.contains_person ? 'Human Detected' : 'No Human Found'}
              </span>
            </div>

            {/* Confidence bar */}
            <div className="bg-[#1e1f20] rounded-xl p-3 border border-[#2a2b2d]">
              <div className="flex justify-between text-xs text-[#9aa0a6] mb-2">
                <span>Confidence</span>
                <span>{(r.confidence * 100).toFixed(1)}%</span>
              </div>
              <div className="w-full bg-[#2a2b2d] rounded-full h-1.5">
                <div
                  className={`h-1.5 rounded-full transition-all duration-700 ${r.contains_person ? 'bg-green-500' : 'bg-[#9aa0a6]'}`}
                  style={{ width: `${r.confidence * 100}%` }}
                />
              </div>
              <p className="text-xs text-[#5f6368] mt-2 text-right">{r.latency_ms.toFixed(0)} ms · YOLOv8n</p>
            </div>
          </div>
        </div>
        <ActionRow onCopy={() => {}} text={copyText} />
      </div>
    )
  }

  // ── Prompt detection result ───────────────────────────────────────────
  if (msg.kind === 'result-prompt' && msg.promptResult) {
    const r = msg.promptResult
    const copyText = `Prompt "${r.prompt}": ${r.matched ? 'Matched' : 'No match'} — confidence ${(r.confidence * 100).toFixed(1)}%`
    return (
      <div className="max-w-2xl mx-auto w-full">
        <div className="flex items-start gap-3 px-4 py-3">
          <div className="w-7 h-7 shrink-0 mt-0.5">
            <svg viewBox="0 0 192 192" fill="none">
              <path d="M96 16C96 60 132 96 176 96C132 96 96 132 96 176C96 132 60 96 16 96C60 96 96 60 96 16Z"
                fill="url(#lg4)" />
              <defs>
                <linearGradient id="lg4" x1="16" y1="16" x2="176" y2="176" gradientUnits="userSpaceOnUse">
                  <stop stopColor="#4285F4" /><stop offset="0.5" stopColor="#9B72CB" /><stop offset="1" stopColor="#D96570" />
                </linearGradient>
              </defs>
            </svg>
          </div>
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-2 mb-3">
              <span className="text-2xl">{r.matched ? '✅' : '❌'}</span>
              <span className="text-[#e3e3e3] font-medium">
                {r.matched ? 'Matched' : 'No Match'}
              </span>
            </div>
            <p className="text-[#9aa0a6] text-sm mb-3">
              Prompt: <span className="text-[#e3e3e3] italic">"{r.prompt}"</span>
            </p>

            <div className="bg-[#1e1f20] rounded-xl p-3 border border-[#2a2b2d]">
              <div className="flex justify-between text-xs text-[#9aa0a6] mb-2">
                <span>Confidence</span>
                <span>{(r.confidence * 100).toFixed(1)}%</span>
              </div>
              <div className="w-full bg-[#2a2b2d] rounded-full h-1.5">
                <div
                  className={`h-1.5 rounded-full transition-all duration-700 ${r.matched ? 'bg-blue-500' : 'bg-[#9aa0a6]'}`}
                  style={{ width: `${Math.min(r.confidence * 100, 100)}%` }}
                />
              </div>
              <p className="text-xs text-[#5f6368] mt-2 text-right">{r.latency_ms.toFixed(0)} ms · {r.model}</p>
            </div>
          </div>
        </div>
        <ActionRow onCopy={() => {}} text={copyText} />
      </div>
    )
  }

  return null
}
