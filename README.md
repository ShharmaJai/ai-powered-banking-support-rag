# AI-Powered Banking Support & Fraud Intelligence System using NLP + RAG

## Project Overview

An AI-assisted banking support system that understands customer queries, retrieves relevant banking policies, generates evidence-based responses, identifies potential financial risk and recommends appropriate actions to human support agents.

The project combines Machine Learning, Natural Language Processing (NLP), Retrieval-Augmented Generation (RAG), FAISS, Groq and Streamlit in a single application.

This is an academic demonstration using sample banking policies and synthetic data, not a live banking service.

## Business Problem

Banking support teams handle large volumes of repetitive customer queries. Manual responses can be slow and inconsistent, while potential fraud incidents require immediate attention. This project assists agents by retrieving relevant information, suggesting responses and prioritizing potentially risky cases.

## Main Features

- Intent classification: Fraud/Unauthorized, Loan, KYC and Account Access.
- Sentiment analysis and rule-based urgency and frustration detection.
- FAISS-based semantic retrieval of policy passages and similar past tickets.
- Evidence selection and policy-grounded response generation using Groq.
- Optional transaction fraud prediction using Random Forest.
- Combined financial risk assessment, support priority and suggested actions.
- Streamlit dashboard with supporting evidence, confidence scores and processing time.
- Safe fallback responses, bounded rate-limit retries and a one-time JSON Object Mode fallback for schema-validation errors.

## System Architecture

```text
Customer Query
    |
    +--> MiniLM Embeddings --> Logistic Regression (Intent)
    +--> RoBERTa + Rules (Sentiment, Urgency, Frustration)
    +--> FAISS Retrieval
              |
              v
         Policy Expansion and Filtering
              |
              v
         LLM Evidence Selection
              |
              v
         LLM Response Generation and Validation
              |
              v
         Query Risk and Suggested Actions
              |
              +-----------------------------+
                                            |
Optional Transaction Details                |
    |                                       |
    v                                       |
Preprocessing --> Random Forest --> Transaction Risk
                                            |
                                            v
                              Combined Risk and Support Priority
                                            |
                                            v
                                    Streamlit Dashboard
```

The application calls the reusable pipeline in `src/banking_pipeline.py`.

## Dataset

| Data source | Description |
|---|---|
| `01_support_tickets.csv` | 200 customer support tickets across four intent categories |
| `02_transactions.csv` | 2,000 synthetic transactions: 1,756 legitimate and 244 fraud |
| Banking policy text files | Fraud handling, KYC, loan processing, refunds and disputes |
| `04_qa_pairs.json` | 20 questions with reference answers, policy references, risk labels and suggested actions |

The FAISS knowledge base contains 112 documents with 384-dimensional embeddings. Evaluation Q&A pairs are excluded from the indexed knowledge base.

## Methodology

### 1. Intent and Sentiment Analysis

Customer queries are converted into normalized embeddings using `all-MiniLM-L6-v2`. A Logistic Regression classifier predicts the intent and returns a confidence score. Scores below 0.70 are treated as uncertain.

Sentiment is classified using `cardiffnlp/twitter-roberta-base-sentiment-latest`. Keyword and regex rules identify urgency, frustration and potential security incidents.

### 2. Retrieval-Augmented Generation

- Retrieve up to five relevant policy passages and past tickets using FAISS semantic similarity.
- Expand relevant policy sources and filter inapplicable or unsafe passages.
- Use `openai/gpt-oss-20b` through Groq to select applicable evidence.
- Generate a response using selected policy evidence, with structured JSON output.
- Validate response fields, evidence IDs and response format; remove placeholder phone numbers from generated guidance and return a safe fallback when evidence is insufficient or an API error occurs.
- Retry short rate-limit failures once. If the strict JSON schema request fails with `json_validate_failed`, try JSON Object Mode once and validate the result locally. The fallback does not enforce the full schema on the API server.

Historical tickets provide retrieval context but are not treated as confirmed facts about the current customer. Final generated guidance uses applicable policy evidence. Evidence status is reported as `supported`, `partial`, `unsupported` or `error`; it is not an independent guarantee of correctness.

### 3. Transaction Fraud Classification

A Random Forest classifier with 200 trees and balanced class weights uses three input features:

- `amount_inr`: transaction amount
- `hour_of_day`: hour (0–23)
- `day_of_week`: day of the transaction

Day of week is one-hot encoded. Identifiers, outcome-revealing fields and strongly predictive synthetic indicators are excluded from the revised model to reduce shortcut learning.

The model uses a classification threshold of 0.50. Its score is not a calibrated probability of real-world fraud.

### 4. Risk Assessment and Action Layer

Financial security signals determine query risk. A confident fraud intent without an explicit security signal is treated as Medium risk. Optional transaction analysis provides a separate risk assessment.

The final risk is the higher of query risk and transaction risk. High-risk cases receive High support priority and human-review recommendations. Urgency, frustration and response-generation errors also influence support priority.

The system recommends actions but cannot block accounts, investigate transactions, issue refunds or execute banking operations.

## Technologies Used

Python, Pandas, NumPy, Scikit-learn, Sentence Transformers, Transformers, PyTorch, FAISS, Groq API, Streamlit, Joblib, Python Dotenv and Jupyter notebooks (ipykernel).

## Project Structure

```text
AI-Powered Banking Support/
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- .env                         # Local only; never commit
|-- data/
|   |-- raw/
|       |-- Banking_Data/
|           |-- 01_support_tickets.csv
|           |-- 02_transactions.csv
|           |-- 04_qa_pairs.json
|           |-- fraud_handling_policy.txt
|           |-- kyc_policy.txt
|           |-- loan_processing_policy.txt
|           |-- refund_dispute_policy.txt
|-- models/
|   |-- intent_embedding_model.pkl
|   |-- fraud_classification_pipeline.pkl
|   |-- fraud_classification_metadata.json
|-- vector_store/
|   |-- banking_faiss.index
|   |-- knowledge_documents.pkl
|-- src/
|   |-- __init__.py
|   |-- banking_pipeline.py
|-- notebooks/
|   |-- 01_data_understanding.ipynb
|   |-- 02_intent_classification.ipynb
|   |-- 03_rag_pipeline.ipynb
|   |-- 04_response_generation.ipynb
|   |-- 05_risk_classification.ipynb
|   |-- 06_action_and_integration.ipynb
|   |-- 07_evaluation.ipynb
|-- outputs/
    |-- fraud_model_comparison.csv
    |-- fraud_threshold_comparison.csv
    |-- rag_evaluation_metrics.csv
    |-- rag_evaluation_snapshot.pkl
    |-- rag_response_examples.json
    |-- rag_unsupported_examples.json
    |-- banking_response_evaluation_baseline.csv
    |-- banking_response_evaluation.csv
    |-- banking_evaluation_summary.csv
```

The tree shows the main project files and evaluation outputs. Other experimental outputs may also be present.

## Installation and Usage

Open a terminal in the project root. Activate the Python environment used for training, or create a compatible environment.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Create a local `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Ensure the saved model files and FAISS artifacts listed above are available. If they are missing, regenerate them using the corresponding notebooks (02 for intent, 03 for retrieval, 05 for fraud) before starting the application. The pretrained embedding and sentiment models may require internet access on first use. Live RAG responses require an internet connection and available Groq quota.

Start Streamlit:

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in a browser. Press `Ctrl+C` in the terminal to stop the app.

## Streamlit Dashboard

Enter a customer query and select **Analyze Query**. Optionally enable transaction fraud analysis and enter the amount, hour and day.

The dashboard displays intent, confidence, sentiment, urgency, final financial risk, support priority, generated response, evidence status, suggested actions, risk reasons, selected sources, supporting evidence and processing latency. Transaction predictions and scores appear when transaction inputs are enabled.

## Example Queries

- Fraud: Someone used my OTP to transfer money. What should I do?
- Loan: What is the minimum CIBIL score required for a personal loan?
- KYC: Which documents are required to complete my KYC?
- Account Access: I cannot log in to my net banking account.

For a combined pipeline demonstration, use the loan question with a synthetic transaction amount of 41,478.01, hour 2 and Sunday. In the observed demo, the model returned a fraud score of 96.50%, High combined risk and High support priority while answering the loan question.

## Evaluation Results

### Intent and Sentiment

| Metric | Observed result |
|---|---:|
| Best cross-validation intent accuracy | 84.38% |
| Grouped held-out intent accuracy (40 tickets) | 75.00% |
| Fresh example intent accuracy (16 queries) | 87.50% |
| Q&A intent accuracy (20 questions) | 100.00% |
| RoBERTa sentiment accuracy (15 examples) | 93.33% |

### Fraud Classification

| Metric | Revised model (400 test transactions) |
|---|---:|
| Accuracy | 96.50% |
| Balanced accuracy | 86.59% |
| ROC-AUC | 0.9360 |
| Average precision | 0.8593 |
| Fraud precision | 97.30% |
| Fraud recall | 73.47% |
| Fraud F1-score | 0.8372 |

Confusion matrix: 350 true negatives, 1 false positive, 13 false negatives and 36 true positives. The earlier 11-feature model achieved perfect scores on synthetic data; the revised model deliberately uses fewer features. The test results informed development decisions and are not an independent final validation.

### Retrieval Evaluation

| Metric | Observed result |
|---|---:|
| Initial policy source Hit Rate@5 (17 questions) | 100% |
| Initial policy section Hit Rate@5 (16 questions) | 62.50% |
| Account Access ticket category Hit Rate@5 (3 questions) | 100% |

Source and section hit rates measure retrieval coverage, not overall precision or answer correctness. These metrics refer to initial retrieval, before the subsequent policy filtering and LLM evidence selection stages.

### End-to-End Evaluation (Notebook 7)

All 20 questions have recorded final outcomes. The baseline and corrected results are preserved separately.

| Metric | Baseline | Final |
|---|---:|---:|
| Intent accuracy | 100% | 100% |
| Risk agreement | 70% | 80% |
| Mean response cosine similarity | 0.5023 | 0.5453 |
| Reported supported responses | 55% (11/20) | 55% (11/20) |
| Reported partial responses | 0% (0/20) | 5% (1/20) |
| Reported unsupported responses | 45% (9/20) | 40% (8/20) |
| At least partially supported | 55% | 60% |
| Unresolved pipeline error rate | 0% | 0% |
| Average processing latency (seconds) | 1.34 | 2.005 |
| Reference high-risk cases detected | 3/6 (50%) | 5/6 (83.33%) |

Risk agreement improved by 10 percentage points. Two missed credential-related security incidents were corrected. Fraud investigation timelines and KYC review frequency became available to the response generator, and the general KYC document question received evidence from the appropriate policy rather than loan-specific requirements.

The average latency excludes the deliberate delays between evaluation questions. The baseline latency is rounded to two decimal places. The final evaluation was resumed after daily token-limit errors; five previously completed post-correction responses were retained and the remaining 15 were completed after adding the JSON validation fallback. The zero unresolved error rate therefore does not mean that every initial API request succeeded. These results combine completed records across sessions rather than a single uninterrupted run of the final code.

### Manual Response Quality Review

A qualitative review of the final saved answers against the supplied sample policies produced the following assessment:

| Assessment | Questions | Share |
|---|---:|---:|
| Correct and adequately grounded | 9 | 45% |
| Useful but imperfect answers | 3 | 15% |
| Conservative fallback responses | 8 | 40% |
| Unresolved technical failures | 0 | 0% |

The nine adequately grounded responses are QA002, QA004, QA006, QA007, QA008, QA009, QA013, QA014 and QA019. QA001, QA012 and QA020 were useful but imperfect: an investigation commitment was not explicitly supported by the selected evidence, specific name-correction steps were unavailable, and video KYC guidance included unsupported troubleshooting advice, respectively. The eight unsupported responses retained safe fallback guidance, but did not fully answer the questions. This is a subjective review, not an independently labeled accuracy benchmark.

Semantic similarity measures meaning alignment with reference answers, not factual accuracy. The LLM's evidence status is also not an independent correctness measure. The same 20 questions informed development and were reused for the final comparison, so the results should not be presented as independent test performance.

### Final Risk Assessment

Rows show reference labels and columns show predicted financial security risk:

| Reference / Predicted | Low | Medium | High |
|---|---:|---:|---:|
| Low | 11 | 0 | 0 |
| Medium | 3 | 0 | 0 |
| High | 1 | 0 | 5 |

The remaining High-to-Low mismatch concerns loan repayment hardship. All three reference Medium-risk cases were classified as Low. The current risk layer focuses on financial security threats and does not fully cover the broader reference risk categories.

### Verification and Saved Results

All 10 targeted offline security and policy-filtering checks passed. Live Streamlit tests confirmed a supported loan answer, multi-part fraud guidance, combined transaction risk assessment and safe fallback behaviour during API failures. The bounded JSON fallback also succeeded during the resumed evaluation.

- `outputs/banking_response_evaluation_baseline.csv`: original 20-question baseline.
- `outputs/banking_response_evaluation.csv`: completed post-correction results with per-question metrics.
- `outputs/banking_evaluation_summary.csv`: baseline and final metric comparison.

## Limitations and Security

- Small, synthetic datasets limit real-world generalization; fraud scores are not calibrated.
- Risk rules focus on financial security threats and may miss unfamiliar wording or financial hardship. The final evaluation missed one reference High-risk case and all three reference Medium-risk cases.
- Missing, filtered or incomplete policy evidence can lead to unsupported responses, including for account access, loan repayment hardship and some fraud and KYC questions. LLM evidence selection and grounding checks reduce but do not eliminate unsupported claims; minor issues remained in the manual review.
- The system has no access to live banking records and cannot verify actual account or loan status.
- Groq rate limits, structured-output validation failures, connectivity and API availability affect live responses. Bounded retries and safe fallbacks mitigate failures but do not guarantee successful generation.
- Do not enter real customer records, account numbers, passwords, OTPs, PINs or CVVs. Queries and selected evidence may be sent to an external AI service.
- Never commit `.env` or expose API keys. Load saved model artifacts only from trusted sources.
- This system is not intended for real financial decisions or verified regulatory guidance.

## Future Improvements

Expand policy coverage and independently labeled evaluation data, improve security detection and risk calibration, add multilingual support and human feedback, and introduce secure integrations and monitoring if deployed in a real banking environment.

## Conclusion

The project demonstrates the integration of NLP, Machine Learning, semantic retrieval and LLM response generation into a unified banking-support dashboard. It assists human agents with evidence-based guidance and potential fraud triage while preserving safe fallback behaviour when reliable information is unavailable.
