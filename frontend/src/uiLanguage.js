import { computed, ref, watch } from 'vue'
import messages from './locales'

// 界面与回复语言，与 LID 的 15 个语种类别一一对应（ISO 639-3 → 常用两位代码）。
// 词条文件现为 zh / en / ja / ko / es / fr / de / ru 八份；es、fr、de、ru 与 LID 清单不一致，已移出选择器。
// yue / vi / id / th / ms / tl / ar / hi / pt / nl / pl 暂无词条，界面回退英文词条，回复模板同样回退英文。
export const languages = [
  { code: 'zh', lid: 'cmn', label: '简体中文', locale: 'zh-CN' },
  { code: 'en', lid: 'eng', label: 'English', locale: 'en-US' },
  { code: 'yue', lid: 'yue', label: '粤语', locale: 'zh-HK' },
  { code: 'ja', lid: 'jpn', label: '日本語', locale: 'ja-JP' },
  { code: 'ko', lid: 'kor', label: '한국어', locale: 'ko-KR' },
  { code: 'vi', lid: 'vie', label: 'Tiếng Việt', locale: 'vi-VN' },
  { code: 'id', lid: 'ind', label: 'Bahasa Indonesia', locale: 'id-ID' },
  { code: 'th', lid: 'tha', label: 'ไทย', locale: 'th-TH' },
  { code: 'ms', lid: 'msa', label: 'Bahasa Melayu', locale: 'ms-MY' },
  { code: 'tl', lid: 'tgl', label: 'Filipino', locale: 'tl-PH' },
  { code: 'ar', lid: 'ara', label: 'العربية', locale: 'ar-SA' },
  { code: 'hi', lid: 'hin', label: 'हिन्दी', locale: 'hi-IN' },
  { code: 'pt', lid: 'por', label: 'Português', locale: 'pt-PT' },
  { code: 'nl', lid: 'nld', label: 'Nederlands', locale: 'nl-NL' },
  { code: 'pl', lid: 'pol', label: 'Polski', locale: 'pl-PL' }
]

const fallback = 'zh'
const storageKey = 'customer-service.ui-language'
const supported = new Set(languages.map(language => language.code))

// 识别结果里可能出现 LID 的三字母代码，展示时翻译成中文名，与 ai-service 的 languages 配置一致。
const lidNames = {
  cmn: '中文',
  eng: '英文',
  yue: '粤语',
  jpn: '日文',
  kor: '韩文',
  vie: '越南语',
  ind: '印尼语',
  tha: '泰语',
  msa: '马来语',
  tgl: '菲律宾语',
  ara: '阿拉伯语',
  hin: '印地语',
  por: '葡萄牙语',
  nld: '荷兰语',
  pol: '波兰语'
}

/** 把识别出的语种代码（两位或三位）转成可读名称，未知代码原样返回。 */
export function languageLabel(code) {
  const key = String(code || '').toLowerCase()
  return languages.find(language => language.code === key)?.label
    ?? languages.find(language => language.lid === key)?.label
    ?? lidNames[key]
    ?? key.toUpperCase()
}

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
// 有词条的语种用自己的一份，缺词条（yue / vi / id / th / ms / tl / ar / hi / pt / nl / pl）回退英文词条。
export const ui = computed(() => messages[uiLanguage.value] ?? messages.en ?? messages[fallback])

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
