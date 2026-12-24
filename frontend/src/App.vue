<script setup>
import { ref, nextTick, onMounted, onBeforeUnmount } from 'vue'
import { ElMessageBox } from 'element-plus'
import VoiceInput from './components/VoiceInput.vue'
import { ui, uiLanguage, locale, languages, languageLabel } from './uiLanguage'
import { ServiceError } from './api/errors'
import {
  createConversation,
  deleteConversation,
  getConversations,
  getMessages,
  streamMessage
} from './api/chat'

const conversations = ref([])
const messages = ref([])
const currentConversationId = ref(null)

const inputText = ref('')
// 最近一次语音转写识别出的语种，用于在识别结果旁标注「识别语种」。
const recognizedLanguage = ref(null)
// 未发送的语音和文字草稿只留在当前页面，避免切换会话时误发。
const drafts = new Map()
const loading = ref(true)
const sending = ref(false)
const errorMessage = ref('')
const statusNote = ref('')
const generating = ref(false)
const voiceBusy = ref(false)
const deletingId = ref(null)
const composer = ref(null)
const examplesPanel = ref(null)
let activeRequest = null

async function useExample(question) {
  if (inputText.value.trim() || loading.value || sending.value || voiceBusy.value) return
  inputText.value = question
  errorMessage.value = ''
  statusNote.value = ''
  if (examplesPanel.value) examplesPanel.value.open = false
  await nextTick()
  composer.value?.focus()
}

function updateVoiceState(busy) {
  voiceBusy.value = busy
  if (busy) {
    errorMessage.value = ''
    statusNote.value = ''
  }
}

async function appendTranscript(result) {
  // 语音组件回传 { text, language }；language 为识别出的语种，可能为空。
  const text = typeof result === 'string' ? result : result?.text
  if (!text) return
  const draft = inputText.value
  const next = draft + (draft && !/\s$/.test(draft) ? '\n' : '') + text
  if (next.length > 5000) {
    errorMessage.value = 'tooLong'
    return
  }
  inputText.value = next
  recognizedLanguage.value = result?.language ?? null
  statusNote.value = 'review'
  await nextTick()
  composer.value?.focus()
}

function confidenceText(value) {
  return `${Math.round(value * 100)}%`
}

function stopGenerating() {
  activeRequest?.abort()
}

onBeforeUnmount(stopGenerating)

const messageContainer = ref(null)

function activateConversation(id, history) {
  const previous = currentConversationId.value
  if (previous !== id && previous !== null) {
    if (inputText.value) drafts.set(previous, inputText.value)
    inputText.value = drafts.get(id) ?? ''
    drafts.delete(id)
    if (inputText.value) statusNote.value = 'restored'
  }
  recognizedLanguage.value = null
  currentConversationId.value = id
  messages.value = history
}

async function loadConversations() {
  const response = await getConversations()
  conversations.value = response.data
}

async function startNewConversation() {
  if (loading.value || sending.value || voiceBusy.value) return
  statusNote.value = ''
  loading.value = true
  errorMessage.value = ''

  try {
    const response = await createConversation()
    const conversation = response.data

    activateConversation(conversation.id, [])

    await loadConversations()
  } catch (error) {
    showError(error, 'createFailed')
  } finally {
    loading.value = false
  }
}

async function selectConversation(conversation) {
  if (loading.value || sending.value || voiceBusy.value) return
  statusNote.value = ''
  errorMessage.value = ''
  loading.value = true

  try {
    const response = await getMessages(conversation.id)
    activateConversation(conversation.id, response.data)
    await scrollToBottom()
  } catch (error) {
    showError(error, 'loadFailed')
  } finally {
    loading.value = false
  }
}

async function removeConversation(conversation) {
  // 生成中删除会留下无法再确认的流式回复，只能在空闲时操作。
  if (loading.value || sending.value || voiceBusy.value || deletingId.value !== null) return

  try {
    await ElMessageBox.confirm(ui.value.deleteConfirm, ui.value.deleteConfirmTitle, {
      confirmButtonText: ui.value.deleteChat,
      cancelButtonText: ui.value.cancel,
      type: 'warning',
      confirmButtonClass: 'el-button--danger'
    })
  } catch {
    // 用户取消确认时保持原状。
    return
  }

  deletingId.value = conversation.id
  errorMessage.value = ''
  statusNote.value = ''

  try {
    await deleteConversation(conversation.id)
    drafts.delete(conversation.id)
    conversations.value = conversations.value.filter(item => item.id !== conversation.id)

    if (currentConversationId.value === conversation.id) {
      currentConversationId.value = null
      messages.value = []
      inputText.value = ''
      if (conversations.value.length > 0) {
        await selectConversation(conversations.value[0])
      } else {
        await startNewConversation()
      }
    }
    statusNote.value = 'deleted'
  } catch (error) {
    showError(error, 'deleteFailed')
  } finally {
    deletingId.value = null
  }
}

async function handleSend() {
  const content = inputText.value.trim()
  // 本轮使用发送时选定的语言，流式生成中切换界面只影响下一轮。
  const replyLanguage = uiLanguage.value

  if (!content || sending.value || loading.value || voiceBusy.value) return

  errorMessage.value = ''

  if (!currentConversationId.value) {
    await startNewConversation()
  }

  if (!currentConversationId.value) return

  sending.value = true
  generating.value = true
  statusNote.value = ''
  const conversationId = currentConversationId.value
  const controller = new AbortController()
  activeRequest = controller
  let expired = false
  const timer = setTimeout(() => {
    expired = true
    controller.abort()
  }, 205000)
  const previous = messages.value
  const reply = ref({ id: 'pending-reply', role: 'assistant', content: '' })
  messages.value = [
    ...previous,
    { id: 'pending-question', role: 'user', content },
    reply.value
  ]
  inputText.value = ''
  recognizedLanguage.value = null
  await scrollToBottom()

  try {
    const result = await streamMessage(conversationId, content, controller.signal, text => {
      const panel = messageContainer.value
      const nearEnd = panel && panel.scrollHeight - panel.clientHeight - panel.scrollTop < 80
      reply.value.content += text
      if (nearEnd) scrollToBottom()
    }, replyLanguage)
    reply.value.id = result.messageId
  } catch (error) {
    messages.value = previous
    inputText.value = content
    if (expired) {
      errorMessage.value = 'requestTimeout'
    } else if (controller.signal.aborted) {
      statusNote.value = 'stopped'
    } else if (error instanceof ServiceError) {
      errorMessage.value = error.key
    } else {
      errorMessage.value = error instanceof TypeError ? 'offline' : 'incomplete'
    }
  } finally {
    clearTimeout(timer)
    activeRequest = null
    generating.value = false
    // 如果停止与完成同时发生，以数据库中的最终记录为准。
    try {
      const { data } = await getMessages(conversationId)
      messages.value = data
      if (inputText.value && data.length > previous.length &&
          data.at(-2)?.content === content && data.at(-1)?.role === 'assistant') {
        inputText.value = ''
        statusNote.value = 'saved'
        errorMessage.value = ''
      }
      await loadConversations()
    } catch {
      statusNote.value = 'syncFailed'
    }
    sending.value = false
  }
}

function showError(error, fallback) {
  if (error.response?.status === 404 && fallback === 'loadFailed') {
    errorMessage.value = 'missingChat'
  } else if (error.code === 'ECONNABORTED') {
    errorMessage.value = 'requestTimeout'
  } else if (!error.response) {
    errorMessage.value = 'offline'
  } else {
    errorMessage.value = fallback
  }
}

async function scrollToBottom() {
  await nextTick()

  if (messageContainer.value) {
    messageContainer.value.scrollTop =
      messageContainer.value.scrollHeight
  }
}

function formatTime(time) {
  if (!time) return ''

  return new Date(time).toLocaleString(locale.value, {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit'
  })
}

onMounted(async () => {
  try {
    await loadConversations()
  } catch (error) {
    showError(error, 'initializeFailed')
    return
  } finally {
    loading.value = false
  }
  if (conversations.value.length > 0) {
    await selectConversation(conversations.value[0])
  } else {
    await startNewConversation()
  }
})
</script>

<template>
  <div class="app-container">

    <aside class="sidebar">
      <div class="brand">
        <div class="brand-icon">AI</div>
        <div>
          <h2>{{ ui.brand }}</h2>
          <p>Multi-Language Service</p>
        </div>
      </div>

      <el-button
        class="new-chat-button"
        :disabled="loading || sending || voiceBusy"
        type="primary"
        @click="startNewConversation"
      >
        <el-icon><Plus /></el-icon>
        {{ ui.newChat }}
      </el-button>

      <div class="history-title">{{ ui.history }}</div>

      <div class="conversation-list">
        <div
          v-for="item in conversations"
          :key="item.id"
          class="conversation-item"
          :class="{
            active: currentConversationId === item.id,
            removing: deletingId === item.id
          }"
        >
          <button
            type="button"
            class="conversation-main"
            :aria-disabled="loading || sending || voiceBusy"
            @click="selectConversation(item)"
          >
            <span class="conversation-name">
              {{ item.title === '新建会话' ? ui.newChat : item.title }}
            </span>

            <span class="conversation-time">
              {{ formatTime(item.updatedAt) }}
            </span>
          </button>

          <button
            type="button"
            class="conversation-delete"
            :disabled="loading || sending || voiceBusy || deletingId !== null"
            :aria-label="ui.deleteChat"
            :title="ui.deleteChat"
            @click.stop="removeConversation(item)"
          >
            <el-icon><Delete /></el-icon>
          </button>
        </div>

        <el-empty
          v-if="conversations.length === 0"
          :description="ui.empty"
          :image-size="65"
        />
      </div>

      <div class="sidebar-footer">
        {{ ui.local }}
      </div>
    </aside>

    <main class="main-panel">

      <header class="top-header">
        <div>
          <h3>{{ ui.title }}</h3>
          <p>{{ ui.subtitle }}</p>
        </div>

        <div class="header-tools">
          <el-tag :type="sending ? 'primary' : 'info'" effect="light">
            {{ generating ? ui.generating : sending ? ui.syncing : ui.chat }}
          </el-tag>
          <label class="display-language">
            {{ ui.interfaceLanguage }}
            <select v-model="uiLanguage" :aria-label="ui.interfaceLanguage">
              <option
                v-for="option in languages"
                :key="option.code"
                :value="option.code"
                :lang="option.locale"
              >
                {{ option.label }}
              </option>
            </select>
          </label>
        </div>
      </header>

      <div class="chat-content" ref="messageContainer">

        <div v-if="messages.length === 0 && !loading && !sending"
             class="welcome">
          <div class="welcome-icon">AI</div>
          <h1>{{ ui.welcome }}</h1>
          <p>{{ ui.instructions }}</p>
          <span>{{ ui.privacy }}</span>
        </div>

        <div
          v-for="message in messages"
          :key="message.id"
          class="message-row"
          :class="message.role"
        >
          <div class="avatar">
            {{ message.role === 'user' ? ui.me : 'AI' }}
          </div>

          <div class="message-body">
            <div class="message-role">
              {{ message.role === 'user' ? ui.me : ui.brand }}
            </div>

            <div class="message-bubble" :class="{ streaming: message.id === 'pending-reply' }">
              {{ message.content || ui.waiting }}
            </div>

            <div v-if="message.createdAt" class="message-time">
              {{ formatTime(message.createdAt) }}
            </div>
          </div>
        </div>

        <div v-if="loading" class="loading-tip">
          {{ ui.loading }}
        </div>

      </div>

      <div class="input-area">
        <details
          v-if="!loading && !sending && !voiceBusy && !inputText.trim()"
          ref="examplesPanel"
          class="examples-panel"
          :open="messages.length === 0"
        >
          <summary>{{ ui.examplesTitle }}</summary>
          <div class="examples-list">
            <button v-for="question in ui.examples" :key="question" type="button"
                    @click="useExample(question)">{{ question }}</button>
          </div>
        </details>
        <p v-if="statusNote" class="loading-tip" role="status">{{ ui[statusNote] }}</p>

        <el-alert
          v-if="errorMessage"
          :title="ui[errorMessage]"
          type="error"
          show-icon
          closable
          @close="errorMessage = ''"
          class="error-alert"
        />

        <div class="input-box">
          <VoiceInput
            :disabled="loading || sending"
            @busy="updateVoiceState"
            @result="appendTranscript"
            @error="errorMessage = $event"
          />
          <p v-if="recognizedLanguage" class="recognized-language" role="status">
            <span class="recognized-title">{{ ui.detectedLanguage }}</span>
            <strong class="recognized-name">{{ languageLabel(recognizedLanguage.code) }}</strong>
            <span class="recognized-code">{{ recognizedLanguage.code }}</span>
            <span v-if="recognizedLanguage.confidence !== null" class="recognized-confidence">
              {{ confidenceText(recognizedLanguage.confidence) }}
            </span>
            <span v-if="recognizedLanguage.fallback" class="recognized-low">
              {{ ui.lowConfidence }}
            </span>
          </p>
          <el-input
            ref="composer"
            v-model="inputText"
            :readonly="loading || sending || voiceBusy"
            type="textarea"
            :rows="3"
            resize="none"
            maxlength="5000"
            show-word-limit
            :placeholder="ui.placeholder"
            @keydown.ctrl.enter.prevent="handleSend"
          />

          <div class="input-actions">
            <span>{{ generating ? ui.saveAfter : ui.storage }}</span>

            <el-button v-if="generating" type="danger" plain @click="stopGenerating">
              {{ ui.stop }}
            </el-button>
            <el-button
              v-else
              type="primary"
              :loading="sending"
              :disabled="loading || sending || voiceBusy || !inputText.trim()"
              @click="handleSend"
            >
              {{ ui.send }}
              <el-icon><Promotion /></el-icon>
            </el-button>
          </div>
        </div>

      </div>

    </main>
  </div>
</template>

<style>
* {
  box-sizing: border-box;
}

body {
  margin: 0;
  font-family: "Microsoft YaHei", Arial, sans-serif;
  color: #243047;
  background: #f5f7fb;
}

#app {
  min-height: 100vh;
}

.app-container {
  display: flex;
  height: 100vh;
  min-height: 600px;
  overflow: hidden;
}

.sidebar {
  width: 265px;
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  padding: 24px 16px;
  background: #fff;
  border-right: 1px solid #e9edf3;
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 30px;
}

.brand-icon,
.welcome-icon {
  display: flex;
  align-items: center;
  justify-content: center;
  color: white;
  font-weight: bold;
  background: #3478f6;
  border-radius: 12px;
}

.brand-icon {
  width: 43px;
  height: 43px;
}

.brand h2 {
  margin: 0;
  font-size: 18px;
}

.brand p {
  margin: 5px 0 0;
  font-size: 11px;
  color: #929bad;
}

.new-chat-button {
  width: 100%;
  height: 42px;
}

.history-title {
  margin: 28px 0 12px;
  font-size: 13px;
  color: #8993a4;
}

.conversation-list {
  flex: 1;
  overflow-y: auto;
}

.conversation-item {
  display: flex;
  align-items: center;
  gap: 4px;
  padding: 10px 6px 10px 12px;
  margin-bottom: 7px;
  border-radius: 8px;
  transition: background 0.2s, opacity 0.2s;
}

.conversation-item:hover {
  background: #f4f7fc;
}

.conversation-item.active {
  background: #edf3ff;
}

.conversation-item.removing {
  opacity: 0.55;
}

.conversation-main {
  display: flex;
  flex: 1;
  min-width: 0;
  flex-direction: column;
  gap: 6px;
  padding: 0;
  border: 0;
  background: none;
  font: inherit;
  color: inherit;
  text-align: left;
  cursor: pointer;
}

.conversation-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-size: 13px;
}

.conversation-time {
  font-size: 11px;
  color: #9aa3b2;
}

.conversation-delete {
  display: flex;
  flex-shrink: 0;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  padding: 0;
  border: 0;
  border-radius: 6px;
  background: transparent;
  color: #9aa3b2;
  cursor: pointer;
  opacity: 0;
  transition: opacity 0.2s, color 0.2s, background 0.2s;
}

.conversation-item:hover .conversation-delete,
.conversation-item:focus-within .conversation-delete,
.conversation-delete:focus-visible {
  opacity: 1;
}

.conversation-delete:hover:not(:disabled) {
  background: #fdecec;
  color: #c0392b;
}

.conversation-delete:disabled {
  cursor: not-allowed;
  opacity: 0.35;
}

/* 触屏设备没有悬停状态，删除按钮保持可见。 */
@media (hover: none) {
  .conversation-delete {
    opacity: 0.7;
  }
}

.sidebar-footer {
  padding-top: 16px;
  border-top: 1px solid #edf0f5;
  font-size: 12px;
  color: #7b8798;
}

.conversation-main[aria-disabled="true"] {
  cursor: wait;
  opacity: 0.65;
}

.main-panel {
  display: flex;
  flex: 1;
  min-width: 0;
  flex-direction: column;
}

.top-header {
  gap: 12px;
  flex-wrap: wrap;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 18px 30px;
  background: #fff;
  border-bottom: 1px solid #e9edf3;
}

.header-tools,
.display-language {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 12px;
  color: #52627b;
}

.display-language select {
  height: 32px;
  border: 1px solid #d5deeb;
  border-radius: 5px;
  color: #354761;
  background: white;
  padding: 0 8px;
}

.top-header h3 {
  margin: 0;
  font-size: 16px;
}

.top-header p {
  margin: 5px 0 0;
  color: #929bad;
  font-size: 12px;
}

.chat-content {
  flex: 1;
  overflow-y: auto;
  padding: 30px max(30px, calc((100% - 850px) / 2));
}

.welcome {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  height: 100%;
  min-height: 300px;
  text-align: center;
}

.welcome-icon {
  width: 60px;
  height: 60px;
  font-size: 21px;
}

.welcome h1 {
  margin: 22px 0 10px;
  font-size: 23px;
}

.welcome p,
.welcome span {
  color: #8993a4;
  font-size: 13px;
}

.message-row {
  display: flex;
  gap: 12px;
  margin-bottom: 26px;
}

.message-row.user {
  flex-direction: row-reverse;
}

.avatar {
  display: flex;
  flex-shrink: 0;
  align-items: center;
  justify-content: center;
  width: 36px;
  height: 36px;
  border-radius: 10px;
  color: white;
  background: #3478f6;
  font-size: 12px;
}

.message-row.user .avatar {
  background: #64748b;
}

.message-body {
  max-width: 75%;
}

.message-row.user .message-body {
  text-align: right;
}

.message-role {
  margin-bottom: 7px;
  font-size: 12px;
  color: #8490a1;
}

.message-bubble {
  padding: 13px 16px;
  border-radius: 4px 12px 12px 12px;
  background: white;
  box-shadow: 0 2px 8px rgba(30, 50, 90, 0.04);
  font-size: 14px;
  line-height: 1.8;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  text-align: left;
}

.message-row.user .message-bubble {
  background: #3478f6;
  color: white;
  border-radius: 12px 4px 12px 12px;
}

.message-bubble.streaming::after {
  content: '';
  display: inline-block;
  width: 2px;
  height: 1em;
  margin-left: 3px;
  vertical-align: -0.12em;
  background: #3478f6;
}

.message-time {
  margin-top: 7px;
  color: #a2aab7;
  font-size: 10px;
}

.loading-tip {
  text-align: center;
  color: #8993a4;
  font-size: 13px;
}

.input-area {
  padding: 18px 30px 24px;
  background: white;
  border-top: 1px solid #e9edf3;
}

.examples-panel {
  max-width: 850px;
  margin: 0 auto 8px;
  text-align: left;
  font-size: 13px;
  color: #465e81;
}

.examples-panel summary {
  cursor: pointer;
  width: fit-content;
}

.examples-list {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  padding-top: 5px;
}

.examples-list button {
  background: #f2f6ff;
  border: 1px solid #d6e4ff;
  color: #2358a9;
  font: inherit;
  line-height: 1.45;
  padding: 6px 10px;
  border-radius: 8px;
  cursor: pointer;
  text-align: left;
}

.examples-list button:hover,
.examples-list button:focus-visible {
  border-color: #3478f6;
}

.input-box {
  max-width: 850px;
  margin: auto;
  padding: 12px;
  border: 1px solid #e3e9f1;
  border-radius: 12px;
}

.input-box .el-textarea__inner {
  border: none;
  box-shadow: none;
  padding: 8px;
}

/* 识别结果上标注的识别语种 */
.recognized-language {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin: 0 5px 4px;
  font-size: 12px;
  color: #52627b;
}

.recognized-title {
  color: #8993a4;
}

.recognized-name {
  color: #1f3f70;
}

.recognized-code {
  padding: 0 5px;
  border-radius: 4px;
  background: #eef3fb;
  color: #5b6c86;
  font-size: 11px;
  text-transform: uppercase;
}

.recognized-confidence {
  color: #1a7f4b;
  font-variant-numeric: tabular-nums;
}

.recognized-low {
  color: #b42318;
}

.input-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 7px 5px 0;
}

.input-actions > span {
  font-size: 11px;
  color: #9aa3b2;
}

.error-alert {
  max-width: 850px;
  margin: 0 auto 12px;
}

@media (max-width: 700px) {
  .sidebar {
    width: 180px;
    padding: 15px 10px;
  }

  .top-header {
    padding: 15px;
  }

  .chat-content {
    padding: 20px 12px;
  }

  .input-area {
    padding: 12px;
  }

  .message-body {
    max-width: 85%;
  }
}
</style>
