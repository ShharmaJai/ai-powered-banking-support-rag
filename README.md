# AI-Powered Banking Support & Fraud Intelligence System using NLP + RAG

## Project Overview

This project is an AI-powered banking support system that understands customer queries, retrieves relevant banking information, generates grounded responses, identifies risk levels, and suggests suitable actions.

The system handles common banking-support categories such as:

- Fraud / Unauthorized Transactions
- Loan Queries
- KYC Issues
- Account Access Problems

It combines Machine Learning, NLP, Retrieval-Augmented Generation (RAG), FAISS vector search, Groq LLM inference, and Streamlit.

---

## Business Problem

Banks receive a large number of customer queries every day. Manual responses can be slow, inconsistent, and difficult to manage, especially for urgent fraud-related issues.

This project provides a unified system that can:

- Understand customer queries
- Detect customer intent and sentiment
- Retrieve relevant banking policies and similar past tickets
- Generate context-aware responses
- Classify fraud risk
- Suggest the next action
- Assist human support agents

---

## Main Features

### 1. Intent Classification

The system classifies customer queries into:

- Fraud / Unauthorized
- Loan
- KYC
- Account Access

A TF-IDF vectorizer and Logistic Regression model are used for intent classification.

### 2. Sentiment, Urgency, and Frustration Detection

The system detects:

- Positive, Negative, or Neutral sentiment
- High or Normal urgency
- Whether frustration is detected

VADER sentiment analysis and banking-specific keyword rules are used.

### 3. RAG-Based Information Retrieval

The system retrieves relevant information from:

- Banking policy documents
- Previous customer-support tickets
- Past resolution examples

Documents are converted into embeddings using `all-MiniLM-L6-v2` and stored in a FAISS vector index.

### 4. Grounded Response Generation

The retrieved information is passed to the Groq-hosted `openai/gpt-oss-20b` model.

The prompt is designed to:

- Use only retrieved information
- Avoid unsupported banking advice
- Avoid exposing previous customer details
- Avoid inventing policies or timelines
- Escalate to a human agent when information is insufficient

### 5. Fraud Classification

A Random Forest classification pipeline predicts whether a transaction is:

- Legitimate
- Fraudulent

The model also returns a fraud probability and transaction risk level.

### 6. Risk and Action Layer

The system assigns a final risk level:

- Low
- Medium
- High

It also suggests actions such as:

- Report the transaction immediately
- Block the affected card or account
- Escalate the case to the fraud team
- Update KYC information
- Reset the password or IPIN
- Contact a loan-support agent

### 7. Streamlit Interface

The Streamlit application displays:

- Customer query input
- Predicted intent
- Sentiment
- Urgency
- Final risk level
- Generated response
- Suggested actions
- Retrieved sources

---

## System Architecture

```text
Customer Query
      |
      v
Intent + Sentiment + Urgency Analysis
      |
      v
FAISS Retriever
      |
      v
Relevant Policies + Past Tickets
      |
      v
Groq LLM Response Generation
      |
      v
Risk Classification + Suggested Actions
      |
      v
Streamlit Output
```

For transaction analysis:

```text
Transaction Details
      |
      v
Preprocessing Pipeline
      |
      v
Random Forest Fraud Model
      |
      v
Fraud Prediction + Probability + Risk
```

---

## Dataset

The project uses course-provided banking data.

### Customer Support Tickets

Contains:

- Customer query
- Category
- Sub-category
- Sentiment
- Risk level
- Resolution
- Escalation status

### Transaction Dataset

Contains:

- Transaction amount
- Merchant information
- Transaction type
- City
- Time information
- International-transaction flag
- Velocity flag
- Geographic anomaly flag
- High-amount flag
- Fraud label

### Banking Policy Documents

Includes policies related to:

- Fraud handling
- KYC
- Loan processing
- Refunds and disputes

### Q&A Evaluation Dataset

Contains:

- Question
- Reference answer
- Category
- Policy reference
- Risk level
- Suggested action

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK VADER
- Sentence Transformers
- FAISS
- Groq API
- Streamlit
- Joblib
- Python Dotenv

---

## Project Structure

```text
AI-Powered Banking Support/
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .env
|-- .gitignore
|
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
|
|-- models/
|   |-- intent_model.pkl
|   |-- tfidf_vectorizer.pkl
|   |-- fraud_classification_pipeline.pkl
|
|-- vector_store/
|   |-- banking_faiss.index
|   |-- knowledge_documents.pkl
|
|-- src/
|   |-- __init__.py
|   |-- banking_pipeline.py
|
|-- notebooks/
|   |-- 01_data_understanding.ipynb
|   |-- 02_intent_classification.ipynb
|   |-- 03_rag_pipeline.ipynb
|   |-- 04_response_generation.ipynb
|   |-- 05_risk_classification.ipynb
|   |-- 06_action_and_integration.ipynb
|   |-- 07_evaluation.ipynb
|
|-- outputs/
    |-- rag_response_examples.json
```

---

## Installation

### 1. Clone or download the project

```bash
git clone <your-repository-url>
cd "AI-Powered Banking Support"
```

### 2. Create or activate a Python environment

Example with Conda:

```bash
conda create -n banking_ai python
conda activate banking_ai
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Create the `.env` file

Create a file named `.env` in the main project folder:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Do not upload the `.env` file to GitHub.

Recommended `.gitignore` entries:

```text
.env
__pycache__/
*.pyc
.ipynb_checkpoints/
```

---

## Running the Streamlit Application

Open a terminal in the main project folder and run:

```bash
streamlit run app.py
```

The application will normally open at:

```text
http://localhost:8501
```

Keep the terminal running while using the application.

To stop Streamlit:

```text
Ctrl + C
```

---

## Example Queries

### Fraud

```text
I see an unauthorized transaction that I did not make.
```

### Loan

```text
Why is my loan application still pending?
```

### KYC

```text
My KYC verification keeps failing. What should I do?
```

### Account Access

```text
I cannot log in to my mobile banking account.
```

---

## Model Results

### Intent Classification

- Test Accuracy: 100%
- External Q&A Intent Accuracy: 100%

### Fraud Classification

- Accuracy: 100%
- ROC-AUC Score: 1.00
- Fraud Precision: 1.00
- Fraud Recall: 1.00
- Fraud F1-score: 1.00

The fraud dataset is synthetic and contains very clear fraud indicators. Therefore, the perfect fraud-classification result should not be treated as representative of real-world banking performance.

### RAG Evaluation

- Retrieval Relevance Score: 100%
- Relevant Retrievals: 20/20
- Average Response Semantic Similarity: 62.76%
- Response Accuracy at Similarity Threshold 0.50: 75%
- Acceptable Responses: 15/20

Semantic similarity is used because generated responses may express the same meaning using different wording from the reference answer.

---

## Saved Models and Components

### Intent Classification

```text
models/intent_model.pkl
models/tfidf_vectorizer.pkl
```

### Fraud Classification

```text
models/fraud_classification_pipeline.pkl
```

### RAG Vector Store

```text
vector_store/banking_faiss.index
vector_store/knowledge_documents.pkl
```

---

## Important Design Decisions

### Data Leakage Prevention

The following transaction columns were excluded from model training:

- `transaction_id`
- `account_id`
- `timestamp`
- `fraud_reason`
- `fraud_label`

`fraud_reason` was removed because it directly reveals the fraud outcome.

### Policy Priority

When official policy information is available, the response generator treats it as the authoritative source.

Past tickets are used only as supporting examples and are not presented as confirmed facts about the current customer.

### Hallucination Control

The system prompt prevents the model from:

- Inventing banking policies
- Inventing timelines or guarantees
- Claiming access to live customer records
- Mentioning previous customer-specific details
- Adding unsupported troubleshooting steps
- Treating past ticket outcomes as official policy

---

## Limitations

- The datasets are small and synthetic.
- Fraud indicators are strongly correlated with the fraud label.
- The system does not connect to a live banking database.
- The system cannot confirm a customer's real account or loan status.
- Generated responses depend on the retrieved policy content.
- Placeholder contact details such as `1800-XXX-XXXX` should be replaced with official contact information before real deployment.
- The application is an academic prototype and should not be used for real financial decisions.

---

## Future Improvements

- Connect the system to a secure live banking database
- Add customer authentication
- Add multilingual support
- Add transaction input controls to Streamlit
- Add agent feedback and response-rating features
- Improve policy chunking and reranking
- Add conversation history
- Add model monitoring and logging
- Replace placeholder contact details with verified official information

---

## Security Notes

- Never commit `.env` to GitHub.
- Never display the Groq API key inside notebooks or Streamlit.
- Do not use real customer data without encryption and access controls.
- Do not expose account numbers, card numbers, OTPs, or personal documents.

---

## Conclusion

This project demonstrates how Machine Learning, NLP, FAISS-based retrieval, RAG, and an LLM can work together to automate banking support.

The final system can understand a customer query, retrieve relevant knowledge, generate a grounded response, identify risk, suggest actions, and detect potentially fraudulent transactions through a Streamlit interface.
