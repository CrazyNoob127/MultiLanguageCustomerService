package com.customer.service.dto;

import com.fasterxml.jackson.annotation.JsonAlias;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;

/**
 * 语音转写结果。前 7 个字段保持原有语义（前端、旧脚本依赖），
 * 之后的 lid_* 字段是识别出的语种及其置信度，全部可选。
 * Python 端还会回 lid_topk、total_ms 等诊断字段，这里用忽略未知属性的方式兼容。
 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record TranscriptionResponse(
        String text,
        @JsonAlias("language_hint") String languageHint,
        @JsonAlias("audio_seconds") double audioSeconds,
        @JsonAlias("transcribe_ms") double transcribeMs,
        @JsonAlias("load_ms") double loadMs,
        String model,
        String device,
        @JsonAlias("lid_language") String lidLanguage,
        @JsonAlias("lid_language_code") String lidLanguageCode,
        @JsonAlias("lid_language_name") String lidLanguageName,
        @JsonAlias("lid_confidence") Double lidConfidence,
        @JsonAlias("lid_window_agreement") Double lidWindowAgreement,
        @JsonAlias("asr_backend") String asrBackend,
        @JsonAlias("fallback_applied") Boolean fallbackApplied,
        @JsonAlias("fallback_reason") String fallbackReason) {}
