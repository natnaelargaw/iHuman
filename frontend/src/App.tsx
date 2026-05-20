import { useState, useRef, useEffect } from 'react'
import { Sidebar } from './components/Sidebar'
import { ChatMessage } from './components/ChatMessage'
import { InputBar } from './components/InputBar'
import { detectPerson, detectPrompt } from './api'
import type { ChatMessage as ChatMessageType } from './types'

function uid() { return Math.random().toString(36).slice(2) }

interface AttachedImage { file?: File; url?: string; preview?: string }

function WelcomeScreen() {
  return (
    <div className="flex flex-col items-center justify-center flex-1 px-6 text-center gap-6">
      {/* Gemini-style star logo */}
      <div className="w-16 h-16">
        <svg viewBox="0 0 192 192" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M96 16C96 60 132 96 176 96C132 96 96 132 96 176C96 132 60 96 16 96C60 96 96 60 96 16Z"
            fill="url(#wg)" />
          <defs>
            <linearGradient id="wg" x1="16" y1="16" x2="176" y2="176" gradientUnits="userSpaceOnUse">
              <stop stopColor="#4285F4" />
              <stop offset="0.5" stopColor="#9B72CB" />
              <stop offset="1" stopColor="#D96570" />
            </linearGradient>
          </defs>
        </svg>
      </div>

      <div>
        <h1 className="text-3xl font-semibold text-[#e3e3e3] mb-2">
          Vision Detector
        </h1>
        <p className="text-[#9aa0a6] text-sm max-w-sm">
          Upload an image to detect human presence or match a visual prompt using SigLIP SO400M.
        </p>
      </div>

      {/* Suggestion chips */}
      <div className="flex flex-wrap gap-2 justify-center max-w-md">
        {[
          { icon: '👤', label: 'Is there a person?' },
          { icon: '🐕', label: 'Is there a dog?' },
          { icon: '🔥', label: 'Detect fire' },
          { icon: '🚗', label: 'A car present?' },
        ].map(s => (
          <div key={s.label}
            className="flex items-center gap-1.5 bg-[#1e1f20] hover:bg-[#282a2c] border border-[#2a2b2d] rounded-2xl px-3 py-2 text-sm text-[#9aa0a6] cursor-default transition-colors">
            <span>{s.icon}</span>
            <span>{s.label}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

export default function App() {
  const [messages, setMessages] = useState<ChatMessageType[]>([])
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const push = (msg: Omit<ChatMessageType, 'id' | 'timestamp'>) => {
    const full: ChatMessageType = { ...msg, id: uid(), timestamp: new Date() }
    setMessages(prev => [...prev, full])
    return full.id
  }

  const replace = (id: string, update: Partial<ChatMessageType>) => {
    setMessages(prev => prev.map(m => m.id === id ? { ...m, ...update } : m))
  }

  const handleDetectHuman = async (image: AttachedImage) => {
    push({ kind: 'user-image', imagePreview: image.preview, imageFile: image.file, imageUrl: image.url })
    const loadId = push({ kind: 'loading' })
    try {
      const result = await detectPerson(image.file, image.url)
      replace(loadId, { kind: 'result-human', humanResult: result })
    } catch (err) {
      replace(loadId, { kind: 'error', errorText: String(err) })
    }
  }

  const handleSendPrompt = async (prompt: string, image: AttachedImage) => {
    push({ kind: 'user-image', imagePreview: image.preview, imageFile: image.file, imageUrl: image.url, prompt })
    const loadId = push({ kind: 'loading' })
    try {
      const result = await detectPrompt(prompt, image.file, image.url)
      replace(loadId, { kind: 'result-prompt', promptResult: result })
    } catch (err) {
      replace(loadId, { kind: 'error', errorText: String(err) })
    }
  }

  const handleNewChat = () => setMessages([])

  return (
    <div className="flex h-dvh bg-[#131314] text-[#e3e3e3] overflow-hidden">

      {/* Sidebar */}
      <Sidebar onNewChat={handleNewChat} />

      {/* Main */}
      <div className="flex flex-col flex-1 min-w-0">

        {/* Top bar */}
        <header className="flex items-center justify-between px-4 py-2.5 shrink-0">
          {/* Mobile logo */}
          <div className="md:hidden w-6 h-6">
            <svg viewBox="0 0 192 192" fill="none">
              <path d="M96 16C96 60 132 96 176 96C132 96 96 132 96 176C96 132 60 96 16 96C60 96 96 60 96 16Z"
                fill="url(#mh)" />
              <defs>
                <linearGradient id="mh" x1="16" y1="16" x2="176" y2="176" gradientUnits="userSpaceOnUse">
                  <stop stopColor="#4285F4" /><stop offset="0.5" stopColor="#9B72CB" /><stop offset="1" stopColor="#D96570" />
                </linearGradient>
              </defs>
            </svg>
          </div>

          {/* Model pill */}
          <div className="flex items-center gap-1.5 bg-[#1e1f20] hover:bg-[#282a2c] border border-[#2a2b2d] rounded-full px-3 py-1 text-xs text-[#9aa0a6] cursor-default transition-colors ml-auto">
            <span className="w-1.5 h-1.5 rounded-full bg-green-400" />
            SigLIP SO400M · YOLOv8n
          </div>

          {/* Options */}
          <button className="ml-2 w-8 h-8 rounded-full flex items-center justify-center text-[#9aa0a6] hover:bg-[#2a2b2d] hover:text-white transition-colors">
            <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 24 24">
              <path d="M12 8c1.1 0 2-.9 2-2s-.9-2-2-2-2 .9-2 2 .9 2 2 2zm0 2c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2zm0 6c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2z" />
            </svg>
          </button>
        </header>

        {/* Messages / Welcome */}
        <main className="flex-1 overflow-y-auto">
          {messages.length === 0 ? (
            <WelcomeScreen />
          ) : (
            <div className="max-w-2xl mx-auto w-full py-4 space-y-1">
              {messages.map(msg => <ChatMessage key={msg.id} msg={msg} />)}
              <div ref={bottomRef} />
            </div>
          )}
        </main>

        {/* Input */}
        <div className="shrink-0 pb-2 pt-1">
          <InputBar onDetectHuman={handleDetectHuman} onSendPrompt={handleSendPrompt} />
        </div>

      </div>
    </div>
  )
}
