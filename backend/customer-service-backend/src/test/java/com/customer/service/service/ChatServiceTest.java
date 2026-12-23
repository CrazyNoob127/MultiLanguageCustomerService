package com.customer.service.service;

import com.customer.service.repository.ChatMessageRepository;
import com.customer.service.repository.ConversationRepository;
import org.junit.jupiter.api.Test;
import org.mockito.InOrder;
import org.springframework.transaction.support.TransactionTemplate;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.inOrder;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

class ChatServiceTest {

    private final ConversationRepository conversations = mock(ConversationRepository.class);
    private final ChatMessageRepository messages = mock(ChatMessageRepository.class);
    private final ChatService service = new ChatService(conversations, messages,
            mock(AiService.class), mock(TransactionTemplate.class));

    @Test
    void deletesMessagesBeforeConversation() {
        when(conversations.existsById(7L)).thenReturn(true);

        service.deleteConversation(7L);

        InOrder order = inOrder(messages, conversations);
        order.verify(messages).deleteByConversationId(7L);
        order.verify(conversations).deleteById(7L);
    }

    @Test
    void missingConversationKeepsStoredData() {
        when(conversations.existsById(9L)).thenReturn(false);

        assertThrows(IllegalArgumentException.class, () -> service.deleteConversation(9L));

        verifyNoInteractions(messages);
        verify(conversations, never()).deleteById(any());
    }
}
