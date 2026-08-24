# Cold Start Problems in Recommender Systems

This repository hosts our research on the cold start problem in recommender systems, focusing on methods to effectively recommend items to new users or items with little historical data.

## Introduction

Recommender systems are critical in helping users discover products, music, or articles aligned with their interests. These systems face challenges when new users or items lack sufficient interaction history, known as the cold start problem. Our research explores various techniques to address this issue, aiming to enhance the accuracy, reduce bias, and improve diversity in recommendations for new entities.

## Methods Explored

We have employed and evaluated several standard and hybrid techniques to tackle the cold start problem:

- **Collaborative Filtering (CF)**: Utilizes user-item interactions to predict user preferences. Variants within CF include:
  - **Memory-Based CF**: 
    - **User-User Collaborative Filtering**: Predicts user preferences based on similarities with other users. (Item-item CF is described in the report as the dual of this, but was not implemented or evaluated.)
  - **Model-Based CF**: 
    - **Matrix Factorization (MF)**: Decomposes user-item matrices to discover latent factors and predict unseen interactions.
- **Content-Based Filtering**: Recommends items based on their content features. Techniques used for content vectorization include:
  - **TF-IDF (Term Frequency-Inverse Document Frequency)**: Analyzes the importance of words within a collection of documents to understand content significance and similarity.
  - **Sentence embeddings**: `all-MiniLM-L6-v2` via `sentence-transformers` — a BERT-family bi-encoder — to capture contextual meaning in titles, genres and tags for content similarity.
- **Hybrid Methods**: Combines multiple recommendation techniques to leverage their strengths and mitigate their weaknesses.

## Dataset

Experiments were conducted using the [MovieLens dataset](https://grouplens.org/datasets/movielens/), specifically `ml-latest-small`: 100,836 ratings from 610 users on 9,742 movies. (The
project report rounds these to 100,000 / 600 / 9,000.) The dataset provides a rich source of user ratings, movie metadata, and user-generated tags.

## Experiments

Our experimental setup is designed to simulate real-world scenarios where new users or items are introduced. We assess the performance of various recommendation strategies, including:

- User-based Collaborative Filtering
- Matrix Factorization
- Content-Based (TF/IDF) + Matrix Factorization
- Content-Based (BERT) + User-based Collaborative Filtering

## Results

My hybrid model (`TsuHao_Movies_Recommendation_Hybrid.ipynb`) was evaluated across all
610 users under a cold-start holdout: each user keeps only five of their ratings and
the model predicts the rest. Averaged over users, mean squared error is **0.692** on
the 1-5 rating scale.

> Two caveats on that figure. The notebook sums the per-user errors after dropping
> NaN entries but divides by a fixed 610, so if any user produced a NaN the mean is
> biased slightly low; the stored outputs do not record how many were dropped. And
> the holdout is deterministic — it keeps the first five ratings by column order
> rather than sampling at random — so the number is reproducible but reflects one
> particular choice of which ratings to withhold.

Predictions blend the two halves 0.7 content-based to 0.3 collaborative. The content
side embeds each film's genres, tags and title with SentenceTransformer and scores
candidates by cosine similarity; the collaborative side is cosine-metric k-nearest
neighbours over the user-item matrix.

Across the four methods the team evaluated, the hybrids beat their own components.
Table 1 of `Cold_Start_Problem_in_Recommender_Systems.pdf` reports loss per user:

| Method | Loss per user |
|---|---|
| Collaborative Filtering | 0.73 |
| Matrix Factorization | 3.63 |
| Content-Based + Matrix Factorization | 0.64 |
| Content-Based + k-NN (this notebook) | 0.69 |

Both hybrids improve on the single method they extend. The report's 0.69 for
Content-Based + k-NN is the same figure as the 0.692 above, rounded.

## Conclusion

The findings suggest that hybrid recommender systems, which integrate multiple recommendation techniques, can effectively mitigate the cold start problem. This approach enhances the system's ability to provide relevant and diverse recommendations to new users or for new items.

## Future Work

- **Testing with Larger Datasets**: Expanding tests to larger datasets like the Netflix Prize dataset or more extensive MovieLens datasets to validate the models' robustness and adaptability.
- **Incorporating More Complex Hybrid Methods**: Exploring sophisticated hybrid models and advanced NLP algorithms to better integrate genre and tag information.
- **Using Advanced Deep Learning Techniques**: Integrating advanced deep-learning methods into hybrid models to further improve predictive performance and tackle the cold start problem.

## Files

| File | Author |
|---|---|
| `TsuHao_Movies_Recommendation_Hybrid.ipynb` | mine — the hybrid model: SBERT content embeddings plus cosine-KNN collaborative filtering, blended 0.7/0.3 |
| `Felicia_MatrixFactorization.ipynb` | Felicia |
| `Nikhil_main.py`, `Nikhil_mem_based.py` | Nikhil ([@nik610](https://github.com/nik610)) |
| `Shreya_hybrid_content_and_matrixfactorization.ipynb` | Shreya |
| `Cold_Start_Problem_in_Recommender_Systems.pdf` | the team's written report |

This is a fork of [nik610/cold_start](https://github.com/nik610/cold_start), the
original repository for a four-person course project. My contribution is the hybrid
notebook, the report and this README. My teammates' files are theirs and are left
exactly as they were.
