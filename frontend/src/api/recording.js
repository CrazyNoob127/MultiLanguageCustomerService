// 将浏览器录音解码为 16 kHz 单声道 PCM，避免直接上传 WebM 或 MP4。
const rate = 16000
export const recordingLimit = 30

export async function recordingToWav(blob) {
  if (!blob.size) throw new Error('录音为空，请重新录音。')
  const context = new OfflineAudioContext(1, 1, rate)
  const decoded = await context.decodeAudioData(await blob.arrayBuffer())
  // 计时器可能延迟触发，截掉超出上限的采样。
  const count = Math.min(decoded.length, rate * recordingLimit)
  const bytes = new ArrayBuffer(44 + count * 2)
  const view = new DataView(bytes)
  function tag(offset, value) {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i))
  }
  tag(0, 'RIFF')
  view.setUint32(4, bytes.byteLength - 8, true)
  tag(8, 'WAVE')
  tag(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, rate, true)
  view.setUint32(28, rate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  tag(36, 'data')
  view.setUint32(40, count * 2, true)
  const channels = Array.from({ length: decoded.numberOfChannels }, (_, i) => decoded.getChannelData(i))
  for (let i = 0; i < count; i++) {
    let sample = 0
    for (const channel of channels) sample += channel[i]
    sample = Math.min(1, Math.max(-1, sample / channels.length))
    view.setInt16(44 + i * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true)
  }
  return new File([bytes], 'recording.wav', { type: 'audio/wav' })
}
