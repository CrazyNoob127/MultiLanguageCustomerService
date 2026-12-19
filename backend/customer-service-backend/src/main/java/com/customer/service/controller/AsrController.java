package com.customer.service.controller;

import com.customer.service.dto.TranscriptionResponse;
import com.customer.service.service.AiService;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.server.ResponseStatusException;

import java.util.Map;

@RestController
@RequestMapping("/api/asr")
@CrossOrigin(origins = {"http://localhost:5173", "http://127.0.0.1:5173"})
public class AsrController {
    private final AiService aiService;

    public AsrController(AiService aiService) {
        this.aiService = aiService;
    }

    @PostMapping(value = "/transcribe", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public TranscriptionResponse transcribe(
            @RequestParam(value = "file", required = false) MultipartFile file,
            @RequestParam(value = "language", defaultValue = "auto") String language) {
        return aiService.transcribe(file, language);
    }

    @ExceptionHandler(ResponseStatusException.class)
    public ResponseEntity<Map<String, Object>> handleFailure(ResponseStatusException ex) {
        var status = ex.getStatusCode();
        String message = ex.getReason() == null ? "语音识别失败" : ex.getReason();
        return ResponseEntity.status(status).body(Map.of("code", status.value(), "message", message));
    }
}
