## 📌 Overview

Traditional resume–job matching systems often depend heavily on keyword matching or a single semantic similarity score.

**Explainable Job Matcher** takes a comprehensive machine learning approach by combining:

- Natural Language Processing
- Resume parsing
- Job description analysis
- Semantic embeddings
- Skill extraction
- Feature engineering
- Supervised machine learning
- Explainable AI
- Skill-gap analysis
- Job ranking
- Recommendation generation
- Job-market skill intelligence

The system is designed to answer four important questions:

> **How well does this resume match the job?**

> **Why did the model give this score?**

> **Which skills are missing?**

> **What can the candidate improve?**

Instead of returning only a match percentage, the system aims to provide an interpretable and actionable analysis of candidate–job compatibility.

---

## 🎯 Problem Statement

Modern applicant tracking and resume screening systems can rely heavily on keyword matching or basic similarity scores.

This creates several problems for candidates.

### Candidates often do not know:

- Which required skills they are missing
- Why their resume received a low match score
- Which parts of their resume are weak
- Which skills are currently demanded by employers
- Which areas they should improve for a specific role

### Traditional Matching Approach

```text
Resume
   │
   ▼
Keyword Matching
   │
   ▼
Similarity Score
```

## System Architecture


                         ┌──────────────────────┐
                         │         USER         │
                         │                      │
                         │ Resume + Job Search  │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │      Next.js UI      │
                         │                      │
                         │ • Resume Upload      │
                         │ • Job Search         │
                         │ • Match Dashboard    │
                         │ • SHAP Visualization │
                         │ • Skill Gap Analysis │
                         │ • Recommendations    │
                         └──────────┬───────────┘
                                    │
                              REST API / HTTPS
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │       FastAPI        │
                         │       Backend        │
                         │                      │
                         │ • Resume Processing  │
                         │ • Job Processing     │
                         │ • Matching API       │
                         │ • Recommendation API│
                         └──────────┬───────────┘
                                    │
              ┌─────────────────────┼─────────────────────┐
              │                     │                     │
              ▼                     ▼                     ▼
       ┌───────────────┐    ┌────────────────┐    ┌───────────────┐
       │  PostgreSQL   │    │  ML Pipeline   │    │ LLM Service   │
       │               │    │                │    │               │
       │ • Users       │    │ • NLP          │    │               │
       │ • Resumes     │    │ • Embeddings   │    │ • Suggestions │
       │ • Jobs        │    │ • Features     │    │ • Guidance    │
       │ • Skills      │    │ • XGBoost      │    │               │
       │ • Predictions │    │ • SHAP         │    │               │
       └───────────────┘    └───────┬────────┘    └───────────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │ Feature Engineering  │
                         │                      │
                         │ • Skill Match        │
                         │ • Semantic Similarity│
                         │ • Experience Match   │
                         │ • Education Match    │
                         │ • Keyword Coverage   │
                         │ • Project Similarity │
                         └──────────┬───────────┘
                                    │
                                    ▼
                              ┌─────────────┐
                              │   XGBoost   │
                              │             │
                              │ Match Model │
                              └──────┬──────┘
                                     │
                                     ▼
                           ┌──────────────────┐
                           │ Match Prediction │
                           └────────┬─────────┘
                                    │
                          ┌─────────┴─────────┐
                          ▼                   ▼
                   ┌────────────┐      ┌────────────┐
                   │    SHAP    │      │ Skill Gap  │
                   │ Explainer  │      │  Analyzer  │
                   └─────┬──────┘      └─────┬──────┘
                         │                    │
                         └─────────┬──────────┘
                                   ▼
                         ┌────────────────────┐
                         │ Recommendation     │
                         │      Engine        │
                         └─────────┬──────────┘
                                   │
                                   ▼
                              USER RESULT
  
   ## Machine Learning Architecture


                     ┌──────────────────┐
                  │      RESUME      │
                  │                  │
                  │ PDF / DOCX / TXT │
                  └────────┬─────────┘
                           │
                           ▼
                  ┌──────────────────┐
                  │  Resume Parser   │
                  │                  │
                  │ Text Extraction  │
                  │ Section Detection│
                  │ Entity Extraction│
                  └────────┬─────────┘
                           │
                           ▼
                  ┌──────────────────┐
                  │ Candidate Profile│
                  │                  │
                  │ Skills           │
                  │ Experience       │
                  │ Education        │
                  │ Projects         │
                  └────────┬─────────┘
                           │
                           │
                           │
                  ┌────────▼─────────┐
                  │ Job Description  │
                  │                  │
                  │ Requirements     │
                  │ Skills           │
                  │ Experience       │
                  │ Responsibilities │
                  └────────┬─────────┘
                           │
                           ▼
                  ┌──────────────────┐
                  │   Job Analyzer   │
                  │                  │
                  │ Skill Extraction │
                  │ Keyword Extraction│
                  │ Requirement Parse│
                  └────────┬─────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │    Embedding Engine      │
              │                          │
              │ Sentence Transformers    │
              │                          │
              │ Resume Embedding         │
              │ Job Embedding            │
              └────────────┬─────────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │   Feature Engineering    │
              │                          │
              │ Skill Match              │
              │ Required Skill Coverage  │
              │ Preferred Skill Coverage │
              │ Semantic Similarity      │
              │ Experience Match         │
              │ Education Match          │
              │ Keyword Coverage         │
              │ Project Similarity       │
              │ Missing Critical Skills  │
              └────────────┬─────────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │   XGBoost   │
                    │             │
                    │ ML Predictor│
                    └──────┬──────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Match Prediction│
                  │                 │
                  │ Compatibility   │
                  └────────┬────────┘
                           │
                 ┌─────────┴─────────┐
                 ▼                   ▼
          ┌─────────────┐      ┌─────────────┐
          │    SHAP     │      │  Skill Gap  │
          │ Explanation │      │   Analysis  │
          └──────┬──────┘      └──────┬──────┘
                 │                    │
                 └─────────┬──────────┘
                           ▼
                 ┌─────────────────────┐
                 │ Recommendation      │
                 │ Engine              │
                 └─────────────────────┘
   
   
   
   ## End-to-End Data Flow

   ```text
   Resume Upload
      │
      ▼
Resume Parsing
      │
      ▼
Candidate Profile
      │
      ├─────────────────────────┐
      │                         │
      ▼                         ▼
Skill Extraction          Resume Embedding
      │                         │
      └────────────┬────────────┘
                   │
                   ▼
             Feature Store
                   ▲
                   │
      ┌────────────┴────────────┐
      │                         │
      ▼                         ▼
Job Analysis              Job Embedding
      │                         │
      ▼                         │
Job Requirements                │
      │                         │
      └────────────┬────────────┘
                   │
                   ▼
           Feature Engineering
                   │
                   ▼
              XGBoost Model
                   │
                   ▼
            Match Prediction
                   │
          ┌────────┴────────┐
          ▼                 ▼
        SHAP             Skill Gap
          │                 │
          └────────┬────────┘
                   ▼
        Recommendation Engine
                   │
                   ▼
             Final Dashboard
   ▼
Match Percentage
