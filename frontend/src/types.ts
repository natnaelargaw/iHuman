export interface PersonDetectionResult {
  contains_person: boolean
  confidence: number
  model: string
  latency_ms: number
}

export interface PromptDetectionResult {
  matched: boolean
  confidence: number
  prompt: string
  model: string
  latency_ms: number
}

export type MessageKind =
  | 'user-image'
  | 'result-human'
  | 'result-prompt'
  | 'loading'
  | 'error'

export interface ChatMessage {
  id: string
  kind: MessageKind
  imagePreview?: string
  imageFile?: File
  imageUrl?: string
  prompt?: string
  humanResult?: PersonDetectionResult
  promptResult?: PromptDetectionResult
  errorText?: string
  timestamp: Date
}
