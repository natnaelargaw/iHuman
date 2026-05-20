import { useRef, useState, DragEvent, ChangeEvent, KeyboardEvent } from 'react'

interface AttachedImage {
  file?: File
  url?: string
  preview?: string
}

interface Props {
  onSendPrompt: (prompt: string, image: AttachedImage) => void
  onDetectHuman: (image: AttachedImage) => void
}

export function InputBar({ onSendPrompt, onDetectHuman }: Props) {
  const [text, setText] = useState('')
  const [image, setImage] = useState<AttachedImage | null>(null)
  const [urlMode, setUrlMode] = useState(false)
  const [urlDraft, setUrlDraft] = useState('')
  const [isDragging, setIsDragging] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const attachFile = (file: File) => {
    const preview = URL.createObjectURL(file)
    setImage({ file, preview })
    setUrlMode(false)
  }

  const attachUrl = () => {
    const url = urlDraft.trim()
    if (!url) return
    setImage({ url })
    setUrlDraft('')
    setUrlMode(false)
  }

  const clearImage = () => setImage(null)

  const handleSend = () => {
    if (!image) return
    const t = text.trim()
    if (t) {
      onSendPrompt(t, image)
      setText('')
    } else {
      onDetectHuman(image)
    }
  }

  const handleKey = (e: KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSend() }
  }

  const handleDragOver = (e: DragEvent) => { e.preventDefault(); setIsDragging(true) }
  const handleDragLeave = () => setIsDragging(false)
  const handleDrop = (e: DragEvent) => {
    e.preventDefault(); setIsDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file) attachFile(file)
  }

  const canSend = !!image

  return (
    <div className="w-full max-w-2xl mx-auto px-4">

      {/* URL input panel */}
      {urlMode && (
        <div className="mb-2 flex gap-2">
          <input
            type="url"
            value={urlDraft}
            onChange={e => setUrlDraft(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && attachUrl()}
            placeholder="Paste image URL…"
            autoFocus
            className="flex-1 bg-[#1e1f20] border border-[#3c4043] rounded-xl px-3 py-2 text-sm text-[#e3e3e3] placeholder-[#5f6368] focus:outline-none focus:border-[#8ab4f8]"
          />
          <button onClick={attachUrl} disabled={!urlDraft.trim()}
            className="bg-[#8ab4f8] hover:bg-[#93bbf9] disabled:opacity-40 text-[#131314] font-medium rounded-xl px-3 py-2 text-sm transition-colors">
            Attach
          </button>
          <button onClick={() => setUrlMode(false)}
            className="text-[#9aa0a6] hover:text-white px-2 transition-colors text-lg">
            ×
          </button>
        </div>
      )}

      {/* Attached image chip */}
      {image && (
        <div className="mb-2 flex items-center gap-2">
          <div className="flex items-center gap-2 bg-[#282a2c] border border-[#3c4043] rounded-xl px-3 py-2 text-sm text-[#e3e3e3] max-w-full">
            {image.preview ? (
              <img src={image.preview} alt="" className="h-6 w-6 rounded object-cover shrink-0" />
            ) : (
              <svg className="w-4 h-4 text-[#8ab4f8] shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M13.828 10.172a4 4 0 00-5.656 0l-4 4a4 4 0 105.656 5.656l1.102-1.101m-.758-4.899a4 4 0 005.656 0l4-4a4 4 0 00-5.656-5.656l-1.1 1.1" />
              </svg>
            )}
            <span className="truncate max-w-[180px] text-xs">
              {image.file?.name ?? image.url}
            </span>
            <button onClick={clearImage} className="text-[#5f6368] hover:text-white ml-1 shrink-0">
              <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>

          {/* Quick action: Detect Human */}
          <button
            onClick={() => onDetectHuman(image)}
            className="shrink-0 flex items-center gap-1.5 bg-[#282a2c] hover:bg-[#3c4043] border border-[#3c4043] text-[#e3e3e3] rounded-xl px-3 py-2 text-xs font-medium transition-colors"
          >
            <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
            </svg>
            Detect Human
          </button>
        </div>
      )}

      {/* Main input pill */}
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`flex items-end gap-2 bg-[#1e1f20] rounded-3xl border px-4 py-3 transition-colors
          ${isDragging ? 'border-[#8ab4f8] bg-[#1a2030]' : 'border-[#3c4043] focus-within:border-[#5f6368]'}`}
      >
        {/* Attachment buttons */}
        <div className="flex gap-1 pb-0.5">
          <button
            onClick={() => fileInputRef.current?.click()}
            title="Upload image"
            className="w-8 h-8 rounded-full flex items-center justify-center text-[#9aa0a6] hover:bg-[#2a2b2d] hover:text-white transition-colors"
          >
            <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8}
                d="M15.172 7l-6.586 6.586a2 2 0 102.828 2.828l6.414-6.586a4 4 0 00-5.656-5.656l-6.415 6.585a6 6 0 108.486 8.486L20.5 13" />
            </svg>
          </button>
          <button
            onClick={() => setUrlMode(v => !v)}
            title="Image URL"
            className={`w-8 h-8 rounded-full flex items-center justify-center transition-colors
              ${urlMode ? 'text-[#8ab4f8] bg-[#2a2b2d]' : 'text-[#9aa0a6] hover:bg-[#2a2b2d] hover:text-white'}`}
          >
            <svg className="w-4.5 h-4.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8}
                d="M13.828 10.172a4 4 0 00-5.656 0l-4 4a4 4 0 105.656 5.656l1.102-1.101m-.758-4.899a4 4 0 005.656 0l4-4a4 4 0 00-5.656-5.656l-1.1 1.1" />
            </svg>
          </button>
        </div>

        {/* Text area */}
        <textarea
          rows={1}
          value={text}
          onChange={e => {
            setText(e.target.value)
            // Auto-resize
            e.target.style.height = 'auto'
            e.target.style.height = Math.min(e.target.scrollHeight, 120) + 'px'
          }}
          onKeyDown={handleKey as never}
          placeholder={image ? 'Describe what to look for, or send to detect human…' : 'Upload an image first…'}
          disabled={!image && !text}
          className="flex-1 bg-transparent text-[#e3e3e3] placeholder-[#5f6368] text-sm resize-none focus:outline-none min-h-[24px] leading-6 self-center disabled:cursor-default"
          style={{ height: '24px' }}
        />

        {/* Send / mic */}
        {canSend || text.trim() ? (
          <button
            onClick={handleSend}
            disabled={!canSend}
            className="w-8 h-8 rounded-full flex items-center justify-center bg-[#8ab4f8] hover:bg-[#93bbf9] disabled:opacity-40 disabled:cursor-not-allowed text-[#131314] transition-colors shrink-0 pb-0.5"
          >
            <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
              <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z" />
            </svg>
          </button>
        ) : (
          <button
            title="Voice input (not available)"
            className="w-8 h-8 rounded-full flex items-center justify-center text-[#9aa0a6] hover:bg-[#2a2b2d] transition-colors shrink-0 pb-0.5"
          >
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8}
                d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
            </svg>
          </button>
        )}
      </div>

      <p className="text-center text-[#5f6368] text-[11px] mt-2 pb-safe">
        Vision Detector may be inaccurate. Verify important results.
      </p>

      <input ref={fileInputRef} type="file" accept="image/*" className="hidden"
        onChange={(e: ChangeEvent<HTMLInputElement>) => {
          const f = e.target.files?.[0]; if (f) attachFile(f); e.target.value = ''
        }} />
    </div>
  )
}
