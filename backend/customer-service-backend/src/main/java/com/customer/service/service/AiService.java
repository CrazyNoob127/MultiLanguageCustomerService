package com.customer.service.service;

import com.customer.service.dto.TranscriptionResponse;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.stereotype.Service;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestClientResponseException;
import org.springframework.web.server.ResponseStatusException;
import tools.jackson.databind.json.JsonMapper;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.net.SocketTimeoutException;
import java.net.http.HttpClient;
import java.net.http.HttpTimeoutException;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

@Service
public class AiService {

    private final RestClient client;
    private static final JsonMapper JSON = JsonMapper.builder().build();

    public AiService(
            @Value("${ai.base-url}") String baseUrl,
            @Value("${ai.connect-timeout}") Duration connectTimeout,
            @Value("${ai.read-timeout}") Duration readTimeout) {
        // 本地 Uvicorn 不支持明文 HTTP/2 升级，直接用 HTTP/1.1 发送请求体。
        HttpClient http = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(connectTimeout)
                .build();
        JdkClientHttpRequestFactory factory = new JdkClientHttpRequestFactory(http);
        factory.setReadTimeout(readTimeout);
        client = RestClient.builder().baseUrl(baseUrl).requestFactory(factory).build();
    }

    public String chat(String message) {
        return chat(message, List.of());
    }

    public record HistoryMessage(String role, String content) {}

    public TranscriptionResponse transcribe(MultipartFile file, String language) {
        if (file == null || file.isEmpty()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "请选择非空音频文件");
        }
        if (file.getSize() > 10L * 1024 * 1024) {
            throw new ResponseStatusException(HttpStatus.valueOf(413), "音频文件不能超过 10 MiB");
        }
        if (language == null || !List.of("auto", "zh", "en", "ja", "ko", "es", "fr", "de", "ru")
                .contains(language)) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "请使用受支持的识别语种");
        }
        try {
            var parts = new LinkedMultiValueMap<String, Object>();
            // 不转发用户文件名。Python 根据音频本身判断格式。
            parts.add("file", new ByteArrayResource(file.getBytes()) {
                @Override
                public String getFilename() { return "audio"; }
            });
            parts.add("language", language);
            var result = client.post().uri("/ai/asr/transcribe")
                    .contentType(MediaType.MULTIPART_FORM_DATA)
                    .body(parts).retrieve().body(TranscriptionResponse.class);
            if (result == null || result.text() == null || result.text().isBlank()
                    || !language.equals(result.languageHint())) {
                throw new ResponseStatusException(HttpStatus.BAD_GATEWAY, "语音服务未返回有效转写结果");
            }
            return result;
        } catch (RestClientResponseException ex) {
            throw switch (ex.getStatusCode().value()) {
                case 400, 422 -> new ResponseStatusException(ex.getStatusCode(), audioError(ex), ex);
                case 413 -> new ResponseStatusException(ex.getStatusCode(), "音频文件不能超过 10 MiB", ex);
                case 503 -> unavailable(ex);
                case 504 -> timeout(ex);
                default -> new ResponseStatusException(HttpStatus.BAD_GATEWAY, "语音识别失败，请稍后重试", ex);
            };
        } catch (ResourceAccessException ex) {
            if (ex.contains(HttpTimeoutException.class) || ex.contains(SocketTimeoutException.class)) {
                throw timeout(ex);
            }
            throw unavailable(ex);
        } catch (RestClientException ex) {
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY, "无法解析语音识别结果", ex);
        } catch (IOException ex) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "无法读取上传的音频", ex);
        }
    }

    private static String audioError(RestClientResponseException ex) {
        try {
            var detail = JSON.readTree(ex.getResponseBodyAsByteArray()).path("detail");
            if (detail.isString() && !detail.asString().isBlank() && detail.asString().length() <= 100) {
                return detail.asString();
            }
        } catch (tools.jackson.core.JacksonException ignored) {
            // 非 JSON 错误或参数校验列表使用统一提示。
        }
        return "请上传 30 秒以内的有效 WAV 或 MP3 录音";
    }

    public String chat(String message, List<HistoryMessage> history) {
        return requestReply(message, history, null, null);
    }

    public String requestReply(String message, List<HistoryMessage> history,
                               String replyLanguage, Consumer<String> onDelta) {
        if (message == null || message.isBlank()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "消息内容不能为空");
        }
        try {
            Map<String, Object> body = new LinkedHashMap<>();
            body.put("message", message.strip());
            if (!history.isEmpty()) body.put("history", history);
            if (replyLanguage != null) body.put("reply_language", replyLanguage);
            if (onDelta != null) {
                return client.post().uri("/ai/chat/stream")
                        .contentType(MediaType.APPLICATION_JSON).accept(MediaType.TEXT_EVENT_STREAM)
                        .body(body).exchange((request, response) -> {
                            if (!response.getStatusCode().is2xxSuccessful()) {
                                throw upstreamError(response.getStatusCode().value());
                            }
                            try (var reader = new BufferedReader(new InputStreamReader(
                                    response.getBody(), StandardCharsets.UTF_8))) {
                                return readStream(reader, onDelta);
                            }
                        });
            }
            Reply reply = client.post().uri("/ai/chat")
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(body)
                    .retrieve().body(Reply.class);
            if (reply == null || reply.code() != 200 || reply.message() == null
                    || reply.message().isBlank()) {
                throw new ResponseStatusException(HttpStatus.BAD_GATEWAY, "AI 服务未返回有效答复");
            }
            return reply.message().strip();
        } catch (RestClientResponseException ex) {
            throw switch (ex.getStatusCode().value()) {
                case 400, 422 -> new ResponseStatusException(HttpStatus.BAD_REQUEST, "请检查消息内容", ex);
                case 503 -> unavailable(ex);
                case 504 -> timeout(ex);
                default -> new ResponseStatusException(HttpStatus.BAD_GATEWAY, "AI 服务生成答复失败", ex);
            };
        } catch (ResourceAccessException ex) {
            if (ex.contains(HttpTimeoutException.class) || ex.contains(SocketTimeoutException.class)) {
                throw timeout(ex);
            }
            throw unavailable(ex);
        } catch (RestClientException ex) {
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY, "无法解析 AI 服务的答复", ex);
        }
    }

    private static ResponseStatusException upstreamError(int code) {
        return switch (code) {
            case 400, 422 -> new ResponseStatusException(HttpStatus.BAD_REQUEST, "请检查消息内容");
            case 503 -> unavailable(null);
            case 504 -> timeout(null);
            default -> new ResponseStatusException(HttpStatus.BAD_GATEWAY, "AI 服务未返回完整答复");
        };
    }

    // Python 端每个 SSE 事件包含一行 JSON，空行结束事件。
    static String readStream(BufferedReader reader, Consumer<String> onDelta) throws IOException {
        StringBuilder text = new StringBuilder();
        String type = "";
        String data = null;
        String line;
        while ((line = reader.readLine()) != null) {
            if (line.startsWith("event:")) {
                type = line.substring(6).strip();
            } else if (line.startsWith("data:")) {
                if (data != null) throw upstreamError(502);
                data = line.substring(5).strip();
            } else if (line.isEmpty() && data != null) {
                StreamEvent event;
                try {
                    event = JSON.readValue(data, StreamEvent.class);
                } catch (tools.jackson.core.JacksonException ex) {
                    throw upstreamError(502);
                }
                if (event == null) throw upstreamError(502);
                switch (type) {
                    case "delta" -> {
                        if (event.text() == null || event.text().isEmpty()) throw upstreamError(502);
                        text.append(event.text());
                        onDelta.accept(event.text());
                    }
                    case "done" -> {
                        if (event.message() == null || event.message().isBlank()
                                || !event.message().contentEquals(text)) throw upstreamError(502);
                        return event.message();
                    }
                    case "error" -> throw upstreamError(event.code() == null ? 502 : event.code());
                    default -> throw upstreamError(502);
                }
                type = "";
                data = null;
            }
        }
        throw upstreamError(502);
    }

    private record StreamEvent(String text, String message, String model, Integer code) {}

    private static ResponseStatusException unavailable(Exception cause) {
        return new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "AI 服务暂时不可用", cause);
    }

    private static ResponseStatusException timeout(Exception cause) {
        return new ResponseStatusException(HttpStatus.GATEWAY_TIMEOUT, "AI 服务响应超时，请重试", cause);
    }

    private record Reply(int code, String message, String model, String time) {}
}
