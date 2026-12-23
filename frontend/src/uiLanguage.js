import { computed, ref, watch } from 'vue'
import messages from './locales'

// 支持的界面与回复语言。新增语种时在此登记，并在 locale 目录补齐词条。
export const languages = [
  { code: 'zh', label: '简体中文', locale: 'zh-CN' },
  { code: 'en', label: 'English', locale: 'en-US' },
  { code: 'ja', label: '日本語', locale: 'ja-JP' },
  { code: 'ko', label: '한국어', locale: 'ko-KR' },
  { code: 'es', label: 'Español', locale: 'es-ES' },
  { code: 'fr', label: 'Français', locale: 'fr-FR' },
  { code: 'de', label: 'Deutsch', locale: 'de-DE' },
  { code: 'ru', label: 'Русский', locale: 'ru-RU' }
]

const fallback = 'zh'
const storageKey = 'customer-service.ui-language'
const supported = new Set(languages.map(language => language.code))

function initialLanguage() {
  try {
    const value = localStorage.getItem(storageKey)
    if (supported.has(value)) return value
  } catch {
    // 浏览器禁用本地存储时，仍可在本页切换语言。
  }
  return fallback
}

function localeOf(code) {
  return languages.find(language => language.code === code)?.locale ?? 'zh-CN'
}

export const uiLanguage = ref(initialLanguage())
export const locale = computed(() => localeOf(uiLanguage.value))
export const ui = computed(() => messages[uiLanguage.value] ?? messages[fallback])

watch(uiLanguage, (language, previous) => {
  document.documentElement.lang = locale.value
  document.title = ui.value.title
  if (previous !== undefined) {
    try {
      localStorage.setItem(storageKey, language)
    } catch {
      // 仅保留当前页面的选择。
    }
  }
}, { immediate: true })
