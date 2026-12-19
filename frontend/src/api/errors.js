// 只把本地定义的翻译键传给界面，切换语言时可以重新显示当前错误。
export class ServiceError extends Error {
  constructor(key) {
    super(key)
    this.key = key
  }
}

// 现有 ASR 接口将具体原因写入 message，多个原因共用 HTTP 422。
const audioReasons = new Map([
  ['音频为静音或包含无效采样值', 'silent'],
  ['录音不能超过 30 秒', 'duration'],
  ['请使用常见采样率的单声道或双声道音频，推荐 16 kHz', 'sampleRate'],
  ['未识别出有效文字', 'noSpeech'],
  ['请使用自动识别、中文、英语或日语', 'invalidLanguage'],
  ['请选择非空音频文件', 'fileSize'],
  ['音频为空', 'fileSize']
])

export function voiceErrorKey(error) {
  if (error instanceof ServiceError) return error.key
  const status = error.response?.status
  if (error.code === 'ECONNABORTED' || status === 504) return 'voiceTimeout'
  if (status === 413) return 'fileSize'
  if (status === 400 || status === 422) {
    return audioReasons.get(error.response.data?.message) ?? 'invalidAudio'
  }
  if (error.code === 'ERR_NETWORK') return 'offline'
  return 'voiceFailed'
}

export function chatErrorKey(status, fallback = 'sendFailed') {
  switch (status) {
    case 400:
    case 422: return 'invalidMessage'
    case 404: return 'missingChat'
    case 502: return 'incomplete'
    case 503: return 'unavailable'
    case 504: return 'requestTimeout'
    default: return fallback
  }
}
