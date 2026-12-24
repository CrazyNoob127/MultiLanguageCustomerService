package com.customer.service.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Size;

public record SendMessageRequest(
        @NotBlank(message = "消息内容不能为空")
        @Size(max = 5000, message = "消息长度不能超过5000个字符")
        String content,
        // 与 LID 的 15 个语种类别对齐：cmn/eng/yue/jpn/kor/vie/ind/tha/msa/tgl/ara/hin/por/nld/pol
        @Pattern(regexp = "zh|en|yue|ja|ko|vi|id|th|ms|tl|ar|hi|pt|nl|pl", message = "不支持的回复语言")
        String replyLanguage
) {}
