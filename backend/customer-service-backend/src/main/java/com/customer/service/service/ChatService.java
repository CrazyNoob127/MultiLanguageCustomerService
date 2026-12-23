package com.customer.service.service;

import com.customer.service.dto.*;
import com.customer.service.entity.*;
import com.customer.service.repository.*;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.support.TransactionTemplate;

import java.time.LocalDateTime;
import java.util.List;
import java.util.function.Consumer;

@Service
public class ChatService {

    private final ConversationRepository conversationRepository;
    private final ChatMessageRepository messageRepository;
    private final AiService aiService;
    private final TransactionTemplate transactions;

    public ChatService(
            ConversationRepository conversationRepository,
            ChatMessageRepository messageRepository,
            AiService aiService,
            TransactionTemplate transactions) {
        this.conversationRepository = conversationRepository;
        this.messageRepository = messageRepository;
        this.aiService = aiService;
        this.transactions = transactions;
    }

    @Transactional
    public ConversationResponse createConversation() {
        Conversation conversation = new Conversation();
        conversation.setTitle("新建会话");

        Conversation saved = conversationRepository.save(conversation);

        return toConversationResponse(saved);
    }

    public List<ConversationResponse> getConversations() {
        return conversationRepository.findAllByOrderByUpdatedAtDesc()
                .stream()
                .map(this::toConversationResponse)
                .toList();
    }

    // 消息表按 conversation_id 关联，先删消息再删会话，避免留下孤立记录。
    @Transactional
    public void deleteConversation(Long conversationId) {
        if (!conversationRepository.existsById(conversationId)) {
            throw new IllegalArgumentException("会话不存在");
        }

        messageRepository.deleteByConversationId(conversationId);
        conversationRepository.deleteById(conversationId);
    }

    public List<MessageResponse> getMessages(Long conversationId) {
        if (!conversationRepository.existsById(conversationId)) {
            throw new IllegalArgumentException("会话不存在");
        }

        return messageRepository
                .findByConversationIdOrderByCreatedAtAscIdAsc(conversationId)
                .stream()
                .map(this::toMessageResponse)
                .toList();
    }

    public List<MessageResponse> sendMessage(
            Long conversationId,
            String content, String replyLanguage) {
        generateReply(conversationId, content, replyLanguage, null);
        return getMessages(conversationId);
    }

    public MessageResponse generateReply(
            Long conversationId, String content, String replyLanguage, Consumer<String> onDelta) {
        if (!conversationRepository.existsById(conversationId)) {
            throw new IllegalArgumentException("会话不存在");
        }
        // 等待模型期间不占用数据库事务，生成成功后整轮写入。
        String question = content.strip();
        var history = messageRepository
                .findTop12ByConversationIdOrderByCreatedAtDescIdDesc(conversationId)
                .reversed().stream()
                .map(m -> new AiService.HistoryMessage(m.getRole(), m.getContent()))
                .toList();
        String reply = aiService.requestReply(question, history, replyLanguage, onDelta);
        return transactions.execute(status -> saveExchange(conversationId, question, reply));
    }

    private MessageResponse saveExchange(Long conversationId, String content, String reply) {
        Conversation conversation = conversationRepository
                .findById(conversationId)
                .orElseThrow(() ->
                        new IllegalArgumentException("会话不存在"));

        // 保存用户消息
        ChatMessage userMessage = new ChatMessage();
        userMessage.setConversationId(conversationId);
        userMessage.setRole("user");
        userMessage.setContent(content);

        messageRepository.save(userMessage);

        // 第一条用户消息作为会话标题
        if ("新建会话".equals(conversation.getTitle())) {
            String title = content.codePointCount(0, content.length()) > 30
                    ? content.substring(0, content.offsetByCodePoints(0, 30)) + "..."
                    : content;
            conversation.setTitle(title);
        }

        conversation.setUpdatedAt(LocalDateTime.now());
        conversationRepository.save(conversation);

        ChatMessage assistantMessage = new ChatMessage();
        assistantMessage.setConversationId(conversationId);
        assistantMessage.setRole("assistant");
        assistantMessage.setContent(reply);

        return toMessageResponse(messageRepository.save(assistantMessage));
    }

    private ConversationResponse toConversationResponse(
            Conversation conversation) {
        return new ConversationResponse(
                conversation.getId(),
                conversation.getTitle(),
                conversation.getCreatedAt(),
                conversation.getUpdatedAt()
        );
    }

    private MessageResponse toMessageResponse(ChatMessage message) {
        return new MessageResponse(
                message.getId(),
                message.getConversationId(),
                message.getRole(),
                message.getContent(),
                message.getCreatedAt()
        );
    }
}
