package com.customer.service.service;

import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.web.server.ResponseStatusException;

import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

class AiServiceTest {
    private final AtomicReference<String> request = new AtomicReference<>();
    private final AtomicReference<String> upgrade = new AtomicReference<>();
    private final AtomicReference<String> path = new AtomicReference<>();

    private void withReply(int status, String json, java.util.function.Consumer<AiService> check)
            throws Exception {
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/ai/", exchange -> {
            try (exchange) {
                path.set(exchange.getRequestURI().getPath());
                upgrade.set(exchange.getRequestHeaders().getFirst("Upgrade"));
                request.set(exchange.getRequestMethod() + " " +
                        new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
                byte[] body = json.getBytes(StandardCharsets.UTF_8);
                exchange.getResponseHeaders().set("Content-Type", "application/json");
                exchange.sendResponseHeaders(status, body.length);
                exchange.getResponseBody().write(body);
            }
        });
        server.start();
        try {
            check.accept(new AiService("http://127.0.0.1:" + server.getAddress().getPort(),
                    Duration.ofSeconds(2), Duration.ofSeconds(3)));
        } finally {
            server.stop(0);
        }
    }

    @Test
    void sendsMessageAndExtractsReply() throws Exception {
        withReply(200, """
                {"code":200,"message":"  请查看订单详情。  ","model":"qwen3:4b","time":"2026-12-17"}
                """, service -> {
            assertEquals("请查看订单详情。", service.chat("  物流  "));
            assertEquals("/ai/chat", path.get());
            assertNull(upgrade.get(), "Uvicorn 不支持协议升级");
            assertEquals("POST {\"message\":\"物流\"}", request.get());
        });
    }

    @Test
    void forwardsReplyLanguageSeparatelyFromMessage() throws Exception {
        withReply(200, """
                {"code":200,"message":"Check the order details.","model":"qwen3:4b","time":"2026-12-18"}
                """, service -> {
            var reply = service.requestReply("查询物流", java.util.List.of(), "en", null);
            assertEquals("Check the order details.", reply);
            assertTrue(request.get().contains("\"reply_language\":\"en\""));
            assertTrue(request.get().contains("\"message\":\"查询物流\""));
        });
    }

    @Test
    void forwardsAudioAndMapsTranscription() throws Exception {
        var audio = new MockMultipartFile("file", "private.wav", "audio/wav", new byte[]{65, 66, 67});
        withReply(200, """
                {"text":"こんにちは","language_hint":"ja","audio_seconds":1.5,
                 "transcribe_ms":234.5,"load_ms":0,"model":"nano","device":"cuda"}
                """, service -> {
            var result = service.transcribe(audio, "ja");
            assertEquals("/ai/asr/transcribe", path.get());
            assertEquals("こんにちは", result.text());
            assertEquals("ja", result.languageHint());
            assertEquals(234.5, result.transcribeMs());
            assertTrue(request.get().contains("name=\"file\""));
            assertTrue(request.get().contains("\r\n\r\nABC\r\n"));
            assertFalse(request.get().contains("private.wav"));
            assertTrue(request.get().contains("name=\"language\""));
            assertTrue(request.get().contains("\r\n\r\nja\r\n"));
        });
    }

    @Test
    void passesThroughDetectedLanguage() throws Exception {
        var audio = new MockMultipartFile("file", new byte[]{65, 66, 67});
        withReply(200, """
                {"text":"こんにちは","language_hint":"auto","audio_seconds":1.5,
                 "transcribe_ms":234.5,"load_ms":0,"model":"nano","device":"cuda",
                 "lid_language":"jpn","lid_language_code":"ja","lid_language_name":"日文",
                 "lid_confidence":0.97,"lid_windows":3,"lid_window_agreement":1.0,
                 "lid_topk":[{"language":"jpn","probability":0.97}],
                 "asr_backend":"funasr","fallback_applied":false,"fallback_reason":null,
                 "total_ms":300.1}
                """, service -> {
            var result = service.transcribe(audio, "auto");
            assertEquals("こんにちは", result.text());
            assertEquals("auto", result.languageHint());
            assertEquals("jpn", result.lidLanguage());
            assertEquals("ja", result.lidLanguageCode());
            assertEquals("日文", result.lidLanguageName());
            assertEquals(0.97, result.lidConfidence());
            assertEquals("funasr", result.asrBackend());
            assertFalse(result.fallbackApplied());
        });
    }

    @Test
    void rejectsBadUploadsAndHandlesAsrErrors() throws Exception {
        var audio = new MockMultipartFile("file", new byte[]{1});
        withReply(422, "{\"detail\":\"录音不能超过 30 秒\"}", service -> {
            assertEquals(400, assertThrows(ResponseStatusException.class,
                    () -> service.transcribe(null, "auto")).getStatusCode().value());
            assertEquals(400, assertThrows(ResponseStatusException.class,
                    () -> service.transcribe(audio, "xx")).getStatusCode().value());
            assertNull(request.get());
            var error = assertThrows(ResponseStatusException.class,
                    () -> service.transcribe(audio, "auto"));
            assertEquals(422, error.getStatusCode().value());
            assertEquals("录音不能超过 30 秒", error.getReason());
        });
        withReply(200, "{}", service -> assertEquals(502,
                assertThrows(ResponseStatusException.class, () -> service.transcribe(audio, "zh"))
                        .getStatusCode().value()));
    }

    @Test
    void rejectsInvalidReplies() throws Exception {
        for (String body : new String[]{"{}", "invalid", "{\"code\":200,\"message\":\"  \"}"}) {
            withReply(200, body, service -> assertEquals(502,
                    assertThrows(ResponseStatusException.class, () -> service.chat("物流"))
                            .getStatusCode().value()));
        }
    }

    @Test
    void mapsUpstreamErrors() throws Exception {
        for (int status : new int[]{502, 503, 504}) {
            withReply(status, "{}", service -> assertEquals(status,
                    assertThrows(ResponseStatusException.class, () -> service.chat("退款"))
                            .getStatusCode().value()));
        }
    }

    @Test
    @EnabledIfEnvironmentVariable(named = "RUN_LOCAL_AI_TEST", matches = "true")
    void localFastApiChat() {
        AiService service = new AiService("http://127.0.0.1:8000",
                Duration.ofSeconds(3), Duration.ofSeconds(190));
        long started = System.nanoTime();
        String reply = service.chat("我想查看已发货订单的物流进度。请用一句简短的中文告诉我应该在哪里查看。");
        System.out.printf("Local AI reply (%d ms): %s%n", (System.nanoTime() - started) / 1_000_000, reply);
        assertFalse(reply.isBlank());
        assertFalse(reply.contains("<think>"));
        assertTrue(reply.contains("订单") || reply.contains("物流"));
    }
}
