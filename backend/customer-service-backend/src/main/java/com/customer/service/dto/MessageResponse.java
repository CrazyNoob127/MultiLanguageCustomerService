package com.customer.service.dto;

import java.time.LocalDateTime;

public record MessageResponse(
        Long id,
        Long conversationId,
        String role,
        String content,
        LocalDateTime createdAt
) {}