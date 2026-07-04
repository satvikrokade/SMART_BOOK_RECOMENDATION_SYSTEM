# BOOKLANE: AI Book Recommendation Engine
## Monthly Progress & Integration Report (Weeks 9 – 11)

**Reporting Period:** April 13, 2026 – May 3, 2026  
**System Name:** PageMind AI Book Discovery Engine  
**Primary Integration Target:** BOOKLANE Mobile & Web Platform (Laravel Backend + Flutter Client)

---

## Executive Summary
This monthly report documents the development, research, and production integration of the **PageMind Book Recommendation Engine** into the **BOOKLANE** bookstore ecosystem. Over the three-week period (Weeks 9 to 11), the project advanced from research-level Natural Language Processing (NLP) models to a fully integrated, multi-tier recommendation pipeline. 

By leveraging **Sentence Transformers**, **FAISS vector indices**, and a custom **hybrid scoring algorithm**, the system now serves real-time personalized recommendations, cold-start popularity fallbacks, and trending genre analytics. The entire system is secured via a shared-key backend bridge and exposed cleanly to the BOOKLANE Flutter application via a Laravel API gateway.

---

```mermaid
graph TD
    subgraph Client Tier [Flutter App: BOOKLANE Client]
        A[Flutter App]
    end

    subgraph Gateway Tier [Laravel Application]
        B[Laravel Route: /api/recommendations]
        C[BookAiService Class]
    end

    subgraph AI Service Tier [Python FastAPI Microservice]
        D[FastAPI: realtime_book_api.py]
        E[all-MiniLM-L6-v2 Embeddings]
        F[FAISS Vector Index]
        G[SQLite DB WAL Mode]
    end

    A -->|POST request with JWT token| B
    B -->|Calls BookAiService| C
    C -->|Internal API Call with x-internal-api-key| D
    D -->|Look up / Compute query vector| E
    E -->|Nearest Neighbors Search| F
    D -->|User profile interest updates| G
    D -->|Return Hybrid Scored JSON| C
    C -->|Format response JSON| B
    B -->|Send JSON to App| A
```

---

## Detailed Weekly Breakdown

### Week 9: Core Model Selection & Semantic Vector Space Research
**Date Range:** April 13, 2026 – April 19, 2026  
**Primary Focus:** Deep Study Research & Core Vector Database Prototyping

During this week, a comprehensive deep study of state-of-the-art vector embeddings and similarity search mechanisms was conducted to determine the best model architecture for the bookstore recommendations.

#### Key Highlights & Research Decisions:
*   **Deep Study of Sentence Transformers:** Evaluated several pre-trained models. Selected `all-MiniLM-L6-v2` because it generates compact **384-dimensional dense vectors** with exceptional semantic clustering capabilities, maintaining high inference speed with a small memory footprint.
*   **Vector Index Selection:** Researched indexing strategies for sub-millisecond retrieval. Chose **FAISS (Facebook AI Similarity Search)** with `IndexFlatIP` (Inner Product). Because we normalize all vectors before indexing, the inner product matches cosine similarity.
*   **Feature Engineering:** Integrated book metadata by fusing the title, main category, and sub-categories/genres into a single text representation: `"{Title} | {Category}, {Genre}"`. This guarantees that both semantic meaning and genre keywords influence the embeddings.
*   **Cold-Start Mitigation Research:** Addressed the issue of recommending items for new users with no history. Designed an in-RAM **Category-Wise Popularity Cache** loaded during system startup, caching the top 10 most-viewed books per category from historical popularity signals (`updated.csv`).

---

### Week 10: User Interest Vectorization & Hybrid Blending Algorithm
**Date Range:** April 20, 2026 – April 26, 2026  
**Primary Focus:** Dynamic Personalization, SQLite WAL Optimization, and Multi-Stage Scoring

This week shifted focus toward tracking user behavior dynamically and blending semantic models with popularity signals to provide highly relevant suggestions.

#### Key Technical Core:
1.  **Dynamic Moving-Average User Profile:**
    Instead of storing large databases of user click logs, the system tracks each user's profile with a single dynamic interest vector (384-dimensional BLOB). Every time a user clicks a book, their vector updates using a weighted moving average formula:
    $$\vec{V}_{\text{new}} = \frac{n \cdot \vec{V}_{\text{old}} + \vec{V}_{\text{clicked}}}{n + 1}$$
    Where $n$ represents the total click count.

2.  **Decaying Alpha ($\alpha$) Strategy:**
    To balance a user's long-term reading profile against their current session click, we designed a decaying blending factor:
    $$\vec{Q}_{\text{hybrid}} = \alpha \cdot \vec{V}_{\text{browsed}} + (1 - \alpha) \cdot \vec{V}_{\text{interest}}$$
    The value of $\alpha$ is computed as:
    $$\alpha = \max\left(0.30, \frac{1.0}{1.0 + 0.05 \cdot \text{click\_count}}\right)$$
    *   **New Users:** High $\alpha$ (focuses heavily on the book they are currently viewing).
    *   **Returning Users:** Low $\alpha$ (pulls recommendations towards their long-term taste profile, while keeping a 30% anchor on the current book).

3.  **3-Stage Hybrid Scoring:**
    To prevent obscure books from dominating recommendations, a composite ranking score is calculated for each candidate:
    $$\text{Final Score} = 0.72 \cdot \text{Semantic similarity (FAISS)} + 0.28 \cdot \log_{1p}\text{(Views)}$$
    Log-normalization prevents books with millions of views from completely drowning out semantic matches, while still promoting trending items.

4.  **Database Concurrency Optimization:**
    Configured SQLite to use **Write-Ahead Logging (WAL) Mode** and implemented a serialized background write queue. This prevents write requests (updating user profiles) from locking the database and blocking read requests (fetching recommendations).

---

### Week 11: BOOKLANE Ecosystem Integration & API Gateway Construction
**Date Range:** April 27, 2026 – May 3, 2026  
**Primary Focus:** Multi-tier Integration (Python $\rightarrow$ Laravel $\rightarrow$ Flutter) & Security

The third week focused on the integration of the recommendation engine into the main **BOOKLANE** software ecosystem. 

#### System Architecture & Integration Points:
*   **Python fastapi Service Host:** Exposes backend endpoints like `/api/v1/recommend-for-user` and `/api/v1/recommend-from-user-id` on a private microservice port. Secured via the `x-internal-api-key` header to ensure only authorized services can request recommendations.
*   **Laravel Backend (Gateway):** 
    *   Implements the `BookAiService` service wrapper, communicating server-to-server with the Python API.
    *   Exposes a secure endpoint `/api/recommendations` that authorizes calls using Laravel Sanctum / JWT tokens.
    *   Retrieves recommendations by automatically passing the user ID and active browsing context to the Python service.
*   **Flutter Client Application (BOOKLANE Mobile/Web):**
    *   Client calls the Laravel backend endpoint using standard HTTP clients (Dio/Http).
    *   Flutter is completely decoupled from the Python microservice, maintaining proper separation of concerns and safeguarding database/vector credentials.

---

## Technical Inventory & Specifications

| Component | Technology | Role / Detail |
| :--- | :--- | :--- |
| **Model** | HuggingFace SentenceTransformers (`all-MiniLM-L6-v2`) | Generate 384-dimensional dense text embeddings. |
| **Index** | FAISS (`IndexFlatIP`) | High-speed semantic similarity matching on RAM. |
| **Database** | SQLite (WAL Mode, `realtime_books.db`) | Single-writer queue, user interest profiles, and view statistics. |
| **Microservice**| FastAPI, Uvicorn | High-performance Python async API host. |
| **Backend Integration** | Laravel Framework, `Http` client | Acts as gateway and authentication manager. |
| **Client Frontend** | Flutter SDK (Dart) | Consumes recommendation endpoints in the UI. |

---

> [!NOTE]
> All core services were containerized in the Docker build environment during Week 11, facilitating a smooth transition to the staging and production cloud infrastructure.
