<script setup>
import { ref, onBeforeUnmount } from 'vue'
import { transcribeAudio } from '../api/chat'
import { voiceErrorKey } from '../api/errors'
import { recordingLimit, recordingToWav } from '../api/recording'
import { ui, languages } from '../uiLanguage'

const props = defineProps({ disabled: Boolean })
const emit = defineEmits(['busy', 'result', 'error'])
const picker = ref(null)
// 本地识别模型对中、英、日使用语种提示，其余语种交由模型自动判别。
const language = ref('auto')
const stage = ref('idle')
const elapsed = ref(0)
let active = null

function begin(state) {
  if (props.disabled || active) return
  active = { controller: new AbortController() }
  stage.value = state
  emit('busy', true)
  return active
}

function releaseMic(job) {
  clearInterval(job.timer)
  clearTimeout(job.limit)
  if (job.recorder?.state === 'recording') job.recorder.stop()
  job.stream?.getTracks().forEach(track => track.stop())
}

function cancel() {
  const job = active
  if (!job) return
  active = null
  job.controller.abort()
  releaseMic(job)
  stage.value = 'idle'
  emit('busy', false)
}

onBeforeUnmount(cancel)

function fail(job, key) {
  if (active !== job) return
  cancel()
  emit('error', key)
}

async function upload(job, file) {
  if (active !== job) return
  stage.value = 'uploading'
  try {
    // 识别结果包含文字与识别出的语种（language 可能为 null）。
    const result = await transcribeAudio(file, language.value, job.controller.signal)
    if (active !== job) return
    cancel()
    emit('result', result)
  } catch (error) {
    fail(job, voiceErrorKey(error))
  }
}

function selectFile(event) {
  const file = event.target.files?.[0]
  event.target.value = ''
  if (!file) return
  const job = begin('uploading')
  if (!job) return
  if (!file.size || file.size > 10 * 1024 * 1024) {
    fail(job, 'fileSize')
    return
  }
  upload(job, file)
}

function finish() {
  if (stage.value !== 'recording') return
  stage.value = 'encoding'
  releaseMic(active)
}

async function record() {
  const job = begin('permission')
  if (!job) return
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder || !window.OfflineAudioContext) {
    fail(job, 'noRecording')
    return
  }
  try {
    job.stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    // 等待权限期间可能已经取消或退出页面。
    if (active !== job) return releaseMic(job)
    const chunks = []
    const recorder = job.recorder = new MediaRecorder(job.stream)
    recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data) }
    recorder.onerror = () => fail(job, 'recordFailed')
    recorder.onstop = async () => {
      if (active !== job) return
      if (stage.value !== 'encoding') return fail(job, 'interrupted')
      try {
        const wav = await recordingToWav(new Blob(chunks, { type: recorder.mimeType }))
        await upload(job, wav)
      } catch {
        fail(job, 'decodeFailed')
      }
    }
    recorder.start()
    stage.value = 'recording'
    elapsed.value = 0
    const start = performance.now()
    job.timer = setInterval(() => {
      elapsed.value = Math.min(recordingLimit, Math.floor((performance.now() - start) / 1000))
    }, 250)
    job.limit = setTimeout(finish, recordingLimit * 1000)
  } catch (error) {
    fail(job, error.name === 'NotAllowedError' ? 'permissionDenied' : 'micUnavailable')
  }
}
</script>

<template>
  <div class="voice-controls" role="group" :aria-label="ui.voice">
    <input ref="picker" hidden type="file" accept=".wav,.mp3,audio/wav,audio/mpeg" @change="selectFile">
    <template v-if="stage === 'idle'">
      <select v-model="language" :disabled="disabled" :aria-label="ui.speechLanguage" :title="ui.speechLanguage">
        <option value="auto">{{ ui.auto }}</option>
        <option
          v-for="option in languages"
          :key="option.code"
          :value="option.code"
          :lang="option.locale"
        >
          {{ option.label }}
        </option>
      </select>
      <el-button class="record-button" :disabled="disabled" type="primary" plain @click="record">
        <el-icon><Microphone /></el-icon>{{ ui.record }}
      </el-button>
      <el-button :disabled="disabled" @click="picker.click()">{{ ui.upload }}</el-button>
      <span>{{ ui.limits }}</span>
    </template>
    <template v-else>
      <span v-if="stage === 'recording'" class="record-time">{{ ui.recording }} {{ elapsed }} / {{ recordingLimit }} {{ ui.seconds }}</span>
      <span v-else role="status">{{ ui[stage] }}</span>
      <el-button v-if="stage === 'recording'" type="danger" plain @click="finish">{{ ui.finish }}</el-button>
      <el-button @click="cancel">{{ ui.cancel }}</el-button>
    </template>
  </div>
</template>

<style scoped>
.voice-controls {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  padding: 0 5px 9px;
  border-bottom: 1px solid #edf0f5;
  font-size: 12px;
  color: #61718a;
}
.voice-controls select {
  border: 1px solid #d5deeb;
  border-radius: 5px;
  background: white;
  color: #354761;
  padding: 0 8px;
  height: 32px;
}
.voice-controls .el-button { margin: 0; }
.voice-controls .el-icon { margin-right: 5px; }
.record-time { color: #b42318; font-variant-numeric: tabular-nums; }
</style>
