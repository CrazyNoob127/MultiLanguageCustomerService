package com.customer.service.dto;

import com.fasterxml.jackson.annotation.JsonAlias;

public record TranscriptionResponse(
        String text,
        @JsonAlias("language_hint") String languageHint,
        @JsonAlias("audio_seconds") double audioSeconds,
        @JsonAlias("transcribe_ms") double transcribeMs,
        @JsonAlias("load_ms") double loadMs,
        String model,
        String device) {}
