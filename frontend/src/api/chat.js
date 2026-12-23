import axios from 'axios'
import { ServiceError, chatErrorKey } from './errors'

const request = axios.create({
  baseURL: 'http://127.0.0.1:8080/api',
  timeout: 15000,
  headers: {
    'Content-Type': 'application/json'
  }
})

export function createConversation() {
  return request.post('/chat/conversations')
}

export function getConversations() {
  return request.get('/chat/conversations')
}

export function getMessages(conversationId) {
  return request.get(`/chat/conversations/${conversationId}/messages`)
}

export function deleteConversation(conversationId) {
  return request.delete(`/chat/conversations/${conversationId}`)
}

export async function transcribeAudio(file, language, signal) {
  const form = new FormData()
  form.append('file', file)
  form.append('language', language)
  const { data } = await request.post('/asr/transcribe', form, {
    headers: { 'Content-Type': undefined },
    timeout: 205000,
    signal
  })
  if (typeof data?.text !== 'string' || !data.text.trim()) {
    throw new ServiceError('noSpeech')
  }
  return data.text.trim()
}

export function sendMessage(conversationId, content, replyLanguage) {
  return request.post(
    `/chat/conversations/${conversationId}/messages`,
    { content, replyLanguage },
    { timeout: 205000 }
  )
}

export async function streamMessage(conversationId, content, signal, onDelta, replyLanguage) {
  const url = request.getUri({
    url: '/chat/conversations/' + conversationId + '/messages/stream'
  })
  const response = await fetch(url, {
    method: 'POST',
    signal,
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify({ content, replyLanguage })
  })
  if (!response.ok) {
    throw new ServiceError(chatErrorKey(response.status))
  }
  if (!response.body || !response.headers.get('content-type')?.includes('text/event-stream')) {
    throw new ServiceError('incomplete')
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder('utf-8', { fatal: true })
  let buffer = ''
  let answer = ''
  try {
    while (true) {
      const { value, done } = await reader.read()
      buffer += decoder.decode(value, { stream: !done })
      const frames = buffer.split(/\r?\n\r?\n/)
      buffer = frames.pop()
      for (const frame of frames) {
        const lines = frame.split(/\r?\n/)
        const event = lines.find(line => line.startsWith('event:'))?.slice(6).trim()
        const payload = lines.filter(line => line.startsWith('data:'))
          .map(line => line.slice(5).trimStart()).join('\n')
        if (!payload) continue
        const data = JSON.parse(payload)
        if (event === 'error') throw new ServiceError(chatErrorKey(data.code))
        if (event === 'delta' && typeof data.text === 'string') {
          answer += data.text
          onDelta(data.text)
          continue
        }
        if (event === 'done' && data.conversationId === conversationId &&
            data.messageId && answer && data.message === answer) {
          return data
        }
        throw new ServiceError('incomplete')
      }
      if (done) throw new ServiceError('incomplete')
    }
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}
