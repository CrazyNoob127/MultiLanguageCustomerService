package com.customer.service.repository;

import com.customer.service.entity.ChatMessage;
import org.springframework.data.jpa.repository.JpaRepository;
import java.util.List;

public interface ChatMessageRepository
        extends JpaRepository<ChatMessage, Long> {

    List<ChatMessage> findByConversationIdOrderByCreatedAtAscIdAsc(Long conversationId);

    List<ChatMessage> findTop12ByConversationIdOrderByCreatedAtDescIdDesc(Long conversationId);

    void deleteByConversationId(Long conversationId);
}
