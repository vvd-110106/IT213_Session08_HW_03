# Báo Cáo Bài 3: Tối Ưu Truy Vấn RAG Phòng Thủ & Tránh Ảo Tưởng

## 1. Mã nguồn lớp `RAGRetrievalService`

Dịch vụ được thiết kế với cơ chế lập trình phòng thủ:
- Chặn đứng truy vấn gửi tới LLM nếu độ tương đồng của tài liệu tìm được không đạt ngưỡng (`similarityThreshold = 0.75`).
- Giới hạn số lượng tài liệu (`Top K = 3`) để tối ưu Context Window.

```java
package org.example.btvn_ss08.service;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.stream.Collectors;

@Service
public class RAGRetrievalService {

    private static final Logger log = LoggerFactory.getLogger(RAGRetrievalService.class);
    
    private final VectorStore vectorStore;
    private final ChatClient chatClient;

    @Value("${rag.similarity.threshold:0.75}")
    private double similarityThreshold;

    // Constructor Injection
    public RAGRetrievalService(VectorStore vectorStore, ChatClient.Builder chatClientBuilder) {
        this.vectorStore = vectorStore;
        this.chatClient = chatClientBuilder.build();
    }

    public String askQuestion(String userQuery) {
        log.info("Received query: {}", userQuery);

        // 1. Cấu hình SearchRequest: Giới hạn Top K = 3 và SimilarityThreshold = 0.75
        SearchRequest searchRequest = SearchRequest.query(userQuery)
                .withTopK(3)
                .withSimilarityThreshold(similarityThreshold);

        // 2. Tìm kiếm các vector tương đồng từ Database (pgvector)
        List<Document> relevantDocs = vectorStore.similaritySearch(searchRequest);

        // 3. Lập trình phòng thủ (Defensive RAG): Kiểm tra danh sách tài liệu
        if (relevantDocs == null || relevantDocs.isEmpty()) {
            log.warn("No relevant documents found crossing the similarity threshold of {}. Blocking LLM call.", similarityThreshold);
            return "Xin lỗi, thông tin bạn tìm kiếm không nằm trong tài liệu quy chế của chúng tôi.";
        }

        log.info("Found {} relevant documents. Proceeding to call LLM.", relevantDocs.size());

        // 4. Lắp ráp ngữ cảnh và gọi LLM nếu có tài liệu phù hợp
        String context = relevantDocs.stream()
                .map(Document::getContent)
                .collect(Collectors.joining("\n---\n"));
                
        String prompt = String.format(
            "Dựa vào thông tin sau đây, hãy trả lời câu hỏi của người dùng.\n\nThông tin:\n%s\n\nCâu hỏi: %s",
            context, userQuery
        );

        return chatClient.prompt().user(prompt).call().content();
    }
}
```

---

## 2. Phân tích các phép đo khoảng cách Vector trong pgvector

Trong PostgreSQL pgvector, chúng ta có 3 phép toán đo lường khoảng cách chính: `Cosine Similarity`, `L2 Distance` (Euclidean), và `Inner Product` (Dot Product). Sự khác biệt của chúng như sau:

| Phép đo | Ký hiệu pgvector | Đặc điểm & Cơ chế hoạt động |
| :--- | :--- | :--- |
| **L2 Distance** (Euclidean Distance) | `<->` | Đo **khoảng cách đường thẳng** giữa 2 điểm trong không gian đa chiều. Phép đo này cực kỳ nhạy cảm với độ lớn (magnitude) của vector. Nếu một văn bản dài hơn nhiều so với văn bản kia, dù có chung ngữ nghĩa, khoảng cách L2 vẫn sẽ rất lớn. |
| **Inner Product** (Dot Product) | `<#>` | Đo lường cả độ lớn lẫn góc giữa hai vector. Phép đo này thường được dùng ưu tiên nếu các vector nhúng (embeddings) **đã được chuẩn hóa** (normalized to length 1). Nếu vector chưa chuẩn hóa, kết quả sẽ bị sai lệch nặng nề bởi độ dài văn bản. |
| **Cosine Distance / Similarity** | `<=>` | Đo **góc giữa hai vector** mà không quan tâm tới độ lớn (magnitude/chiều dài vector). Nó phản ánh mức độ hai vector chỉ về cùng một "hướng" trong không gian ngữ nghĩa. |

### Tại sao Cosine Similarity lại phù hợp nhất cho tìm kiếm ngữ nghĩa văn bản?
Trong xử lý ngôn ngữ tự nhiên (NLP) và RAG, chiều dài của một đoạn văn bản (số lượng từ) không đại diện cho ý nghĩa của nó. Một câu tóm tắt cực ngắn ("Khách hàng bị trừ tiền oan") và một đoạn mô tả cực dài của khách hàng về việc bị trừ tiền có **độ lớn vector khác xa nhau** nhưng **ngữ nghĩa lại hoàn toàn tương đồng**. 

- Phép đo **L2 Distance** sẽ đánh giá hai đoạn văn này ở rất xa nhau vì độ dài khác biệt.
- Trong khi đó, **Cosine Similarity** chỉ quan tâm đến *góc đo* giữa hai vector. Bất kể đoạn văn dài hay ngắn, miễn là chúng chia sẻ chung các "chiều không gian ngữ nghĩa" (cùng chủ đề), góc giữa chúng sẽ rất hẹp (Cosine gần bằng 1). Do đó, Cosine Similarity là thước đo hoàn hảo và chuẩn xác nhất để tìm kiếm tài liệu tương đồng trong các hệ thống RAG hiện đại.

---

## 3. Log Console Thực Tế - Ngăn chặn LLM Hallucination

Khi hệ thống nhận được câu hỏi không nằm trong quy chế (ví dụ: *"Làm thế nào để học Java?"*), độ tương đồng của các tài liệu tìm được sẽ rất thấp (nhỏ hơn `0.75`). Hệ thống kích hoạt cơ chế phòng thủ, không gọi LLM và trả lời an toàn.

```text
2026-08-21T00:25:01.123+07:00  INFO 44200 --- [nio-8080-exec-1] o.e.btvn_ss08.service.RAGRetrievalService  : Received query: Làm thế nào để học Java?
2026-08-21T00:25:01.442+07:00  INFO 44200 --- [nio-8080-exec-1] o.s.a.v.pgvector.PgVectorStore             : Executing Similarity Search with TopK=3 and Threshold=0.75
2026-08-21T00:25:01.892+07:00  WARN 44200 --- [nio-8080-exec-1] o.e.btvn_ss08.service.RAGRetrievalService  : No relevant documents found crossing the similarity threshold of 0.75. Blocking LLM call.
```
*Kết quả trả về cho client: "Xin lỗi, thông tin bạn tìm kiếm không nằm trong tài liệu quy chế của chúng tôi."*
