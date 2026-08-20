# Explainable Job Matcher

An explainable machine learning system that matches resumes with job postings, identifies skill gaps, analyzes the factors behind match predictions, and provides actionable resume improvement recommendations.

## Overview

Traditional resume–job matching systems often rely on keyword matching or a single semantic similarity score. This project goes further by combining **NLP, semantic embeddings, machine learning, and explainability** to answer not only:

> "How well does this resume match the job?"

but also:

> "Why does it match?"  
> "What skills are missing?"  
> "What can the candidate improve?"

The system uses a large collection of job postings to understand job requirements and trains an ML-based matching model.

---

## Key Features

- 📄 Resume parsing
- 💼 Job description analysis
- 🧠 Semantic resume–job matching
- 🤖 ML-based match prediction
- 🔍 Skill gap analysis
- 📊 Explainable predictions using SHAP
- 🔑 Keyword analysis
- ✍️ Actionable resume improvement suggestions
- 🔎 Job ranking
- 📈 Job-market skill intelligence

---

## System Architecture

```text
                         User
                          │
                          ▼
                 ┌─────────────────┐
                 │    Next.js UI   │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │     FastAPI     │
                 │     Backend     │
                 └────────┬────────┘
                          │
              ┌───────────┼───────────┐
              │           │           │
              ▼           ▼           ▼
        PostgreSQL    ML Pipeline   LLM Service
                          │
                          ▼
                 ┌─────────────────┐
                 │ Feature         │
                 │ Engineering     │
                 └────────┬────────┘
                          │
             ┌────────────┼────────────┐
             ▼            ▼            ▼
        Skill Match   Semantic      Experience
                     Similarity       Match
             │            │            │
             └────────────┼────────────┘
                          ▼
                     XGBoost
                          │
                          ▼
                   Match Prediction
                          │
                          ▼
                         SHAP
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
        Explanation                Skill Gap
             │                         │
             └────────────┬────────────┘
                          ▼
                  Recommendations
