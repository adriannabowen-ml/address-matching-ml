# address-matching-ml
Address Matching Optimization System (AMOS) - Applied healthcare ML project for address matching, entity resolution, and scalable model scoring workflows.

## Overview

Healthcare organizations often receive provider, facility, and member data from multiple systems with inconsistent address formatting.

AMOS is a machine learning-based entity resolution framework designed to identify likely address matches across disparate datasets using:

- Address standardization
- Feature engineering
- Similarity scoring
- Gradient boosting classification
- Auditable match outputs

This portfolio project demonstrates a production-inspired ML workflow using synthetic healthcare-style data.

## Problem Statement

Traditional exact matching fails when addresses contain:
- abbreviations
- misspellings
- formatting inconsistencies
- directional variations
- suite/unit discrepancies

Example:

123 Main Street Suite 200
vs
123 Main St Ste 200

AMOS uses probabilistic ML scoring to determine likely matches rather than relying solely on exact comparisons.

## High-Level Architecture

Source Data
    ↓
Address Standardization
    ↓
Candidate Blocking
    ↓
Feature Engineering
    ↓
XGBoost Model Scoring
    ↓
Threshold Classification
    ↓
Auditable Match Output

## Tech Stack

### Data Processing
- PostgreSQL
- Pandas
- NumPy

### Machine Learning
- XGBoost
- scikit-learn

### Cloud / MLOps
- Amazon SageMaker
- AWS concepts

### Analytics
- Jupyter Notebooks
- Python

### Similarity Techniques
- Jaro-Winkler
- Levenshtein Distance
- Phonetic Matching

## Feature Engineering

Example features used for probabilistic scoring:

- street_name_similarity
- zip5_match
- city_match
- directional_match
- suffix_match
- unit_match
- token_overlap
- normalized_levenshtein
- jaro_winkler_similarity

  ## Example Match Candidates

| Address A | Address B | Match Probability |
| 123 Main St Suite 200 | 123 Main Street Ste 200 | 0.98 |
| 88 Oak Rd | 91 Oak Road | 0.14 |

## Model Evaluation

Current experiments evaluate:

- Precision
- Recall
- ROC AUC
- Confusion Matrix
- Threshold optimization

The goal is to minimize false positives while maintaining strong recall for legitimate address matches.

## Disclaimer

This project uses fully synthetic data generated for demonstration purposes only.

No proprietary healthcare or organizational data is included.

build by Adrianna Bowen
