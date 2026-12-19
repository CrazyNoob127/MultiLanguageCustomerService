package com.customer.service.service;

import org.junit.jupiter.api.Test;
import org.springframework.web.server.ResponseStatusException;

import java.io.BufferedReader;
import java.io.StringReader;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class AiStreamTest {
    private static final String FIRST = "event: delta\ndata: {\"text\":\"订单\"}\n\n";

    private static BufferedReader input(String text) {
        return new BufferedReader(new StringReader(text));
    }

    @Test
    void forwardsEachPartAndChecksTheFinalMessage() throws Exception {
        var parts = new ArrayList<String>();
        var reader = input(FIRST + "event: delta\r\ndata: {\"text\":\"\\n详情🎧\"}\r\n\r\n"
                + "event: done\ndata: {\"model\":\"qwen3:4b\",\"message\":\"订单\\n详情🎧\"}\n\n");
        assertEquals("订单\n详情🎧", AiService.readStream(reader, parts::add));
        assertEquals(List.of("订单", "\n详情🎧"), parts);
    }

    @Test
    void incompleteAndConflictingRepliesFail() {
        for (String ending : List.of("", "event: done\ndata: {\"message\":\"错误\"}\n\n",
                "event: done\ndata: {\"message\":\"订单\"}", "event: delta\ndata: invalid\n\n")) {
            var error = assertThrows(ResponseStatusException.class,
                    () -> AiService.readStream(input(FIRST + ending), part -> {}));
            assertEquals(502, error.getStatusCode().value());
        }
    }

    @Test
    void upstreamFailureAfterFirstPartIsNotSuccess() {
        var error = assertThrows(ResponseStatusException.class, () -> AiService.readStream(
                input(FIRST + "event: error\ndata: {\"code\":504,\"message\":\"超时\"}\n\n"), part -> {}));
        assertEquals(504, error.getStatusCode().value());
    }
}
