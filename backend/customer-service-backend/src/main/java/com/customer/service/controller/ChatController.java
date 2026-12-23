package com.customer.service.controller;

import com.customer.service.dto.*;
import com.customer.service.service.ChatService;
import jakarta.validation.Valid;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.http.MediaType;
import org.springframework.web.servlet.mvc.method.annotation.StreamingResponseBody;
import tools.jackson.databind.json.JsonMapper;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/chat")
@CrossOrigin(origins = {"http://localhost:5173", "http://127.0.0.1:5173"})
public class ChatController {

    private final ChatService chatService;
    private static final JsonMapper JSON = JsonMapper.builder().build();

    public ChatController(ChatService chatService) {
        this.chatService = chatService;
    }

    @PostMapping("/conversations")
    public ConversationResponse createConversation() {
        return chatService.createConversation();
    }

    @GetMapping("/conversations")
    public List<ConversationResponse> getConversations() {
        return chatService.getConversations();
    }

    @GetMapping("/conversations/{id}/messages")
    public List<MessageResponse> getMessages(@PathVariable Long id) {
        return chatService.getMessages(id);
    }

    @DeleteMapping("/conversations/{id}")
    @ResponseStatus(HttpStatus.NO_CONTENT)
    public void deleteConversation(@PathVariable Long id) {
        chatService.deleteConversation(id);
    }

    @PostMapping("/conversations/{id}/messages")
    public List<MessageResponse> sendMessage(
            @PathVariable Long id,
            @Valid @RequestBody SendMessageRequest request) {

        return chatService.sendMessage(id, request.content(), request.replyLanguage());
    }

    @PostMapping(value = "/conversations/{id}/messages/stream",
            produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public ResponseEntity<StreamingResponseBody> streamMessage(
            @PathVariable Long id, @Valid @RequestBody SendMessageRequest request,
            HttpServletResponse response) {
        StreamingResponseBody body = ignored -> {
            try {
                var reply = chatService.generateReply(id, request.content(), request.replyLanguage(),
                        text -> writeEvent(response, "delta", Map.of("text", text)));
                writeEvent(response, "done", Map.of("conversationId", id,
                        "messageId", reply.id(), "message", reply.content()));
            } catch (UncheckedIOException ex) {
                // 客户端已断开，停止读取模型响应，避免向失效连接再次写入。
                throw ex.getCause();
            } catch (ResponseStatusException ex) {
                writeEvent(response, "error", Map.of("code", ex.getStatusCode().value(),
                        "message", ex.getReason() == null ? "AI 服务请求失败" : ex.getReason()));
            } catch (IllegalArgumentException ex) {
                writeEvent(response, "error", Map.of("code", 404, "message", "会话不存在"));
            } catch (RuntimeException ex) {
                writeEvent(response, "error", Map.of("code", 500, "message", "处理消息失败，请刷新会话。"));
            }
        };
        return ResponseEntity.ok()
                .contentType(MediaType.TEXT_EVENT_STREAM)
                .header("Cache-Control", "no-cache")
                .header("X-Accel-Buffering", "no")
                .body(body);
    }

    private static void writeEvent(HttpServletResponse response, String name, Map<String, ?> data) {
        String event = "event: " + name + "\ndata: " + JSON.writeValueAsString(data) + "\n\n";
        try {
            response.getOutputStream().write(event.getBytes(StandardCharsets.UTF_8));
            // Spring 的输出流会忽略 flush()，只在此 SSE 端点显式刷新 Servlet 缓冲区。
            response.flushBuffer();
        } catch (IOException ex) {
            throw new UncheckedIOException(ex);
        }
    }

    @ExceptionHandler(ResponseStatusException.class)
    public ResponseEntity<Map<String, Object>> handleAiFailure(ResponseStatusException exception) {
        var status = exception.getStatusCode();
        String message = exception.getReason() == null ? "AI 服务请求失败" : exception.getReason();
        return ResponseEntity.status(status).body(Map.of("code", status.value(), "message", message));
    }

    @ExceptionHandler(IllegalArgumentException.class)
    @ResponseStatus(org.springframework.http.HttpStatus.NOT_FOUND)
    public Map<String, Object> handleNotFound(
            IllegalArgumentException exception) {
        return Map.of(
                "code", 404,
                "message", exception.getMessage()
        );
    }
}
