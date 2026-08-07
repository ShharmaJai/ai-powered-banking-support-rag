from pathlib import Path
import os

import faiss
import joblib
import nltk
import pandas as pd

from dotenv import load_dotenv
from groq import Groq
from nltk.sentiment import SentimentIntensityAnalyzer
from sentence_transformers import SentenceTransformer


# Project paths
project_root = Path(__file__).resolve().parent.parent

models_dir = project_root / "models"
vector_store_dir = project_root / "vector_store"
env_path = project_root / ".env"


# Check required files
required_files = [
    models_dir / "intent_model.pkl",
    models_dir / "tfidf_vectorizer.pkl",
    models_dir / "fraud_classification_pipeline.pkl",
    vector_store_dir / "banking_faiss.index",
    vector_store_dir / "knowledge_documents.pkl",
    env_path
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file was not found: {file_path}"
        )


# Load Groq API key
load_dotenv(env_path)

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError(
        "GROQ_API_KEY was not found inside the .env file."
    )

groq_client = Groq(
    api_key=groq_api_key
)


# Load saved models
intent_model = joblib.load(
    models_dir / "intent_model.pkl"
)

tfidf_vectorizer = joblib.load(
    models_dir / "tfidf_vectorizer.pkl"
)

fraud_pipeline = joblib.load(
    models_dir / "fraud_classification_pipeline.pkl"
)


# Load FAISS components
faiss_index = faiss.read_index(
    str(vector_store_dir / "banking_faiss.index")
)

knowledge_documents = joblib.load(
    vector_store_dir / "knowledge_documents.pkl"
)


# Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# Load sentiment analyzer
try:
    sentiment_analyzer = SentimentIntensityAnalyzer()

except LookupError:
    nltk.download("vader_lexicon")
    sentiment_analyzer = SentimentIntensityAnalyzer()


def analyze_customer_query(customer_query):
    """Predict intent, sentiment, urgency, and frustration."""

    query_lower = customer_query.lower().strip()

    query_vector = tfidf_vectorizer.transform(
        [customer_query]
    )

    predicted_intent = intent_model.predict(
        query_vector
    )[0]

    sentiment_scores = sentiment_analyzer.polarity_scores(
        customer_query
    )

    compound_score = sentiment_scores["compound"]

    if compound_score >= 0.05:
        sentiment = "Positive"

    elif compound_score <= -0.05:
        sentiment = "Negative"

    else:
        sentiment = "Neutral"

    negative_keywords = [
        "hacked",
        "stolen",
        "unauthorized",
        "without permission",
        "used my card",
        "card was used",
        "didn't make",
        "did not make",
        "unknown transaction",
        "not working",
        "unable",
        "cannot",
        "can't",
        "failed",
        "blocked",
        "lost card"
    ]

    if any(
        keyword in query_lower
        for keyword in negative_keywords
    ):
        sentiment = "Negative"

    urgent_keywords = [
        "urgent",
        "immediately",
        "right now",
        "hacked",
        "stolen",
        "unauthorized",
        "didn't make",
        "did not make",
        "block my card",
        "unknown transaction",
        "otp"
    ]

    urgency = (
        "High"
        if any(
            keyword in query_lower
            for keyword in urgent_keywords
        )
        else "Normal"
    )

    frustration_keywords = [
        "frustrated",
        "angry",
        "fed up",
        "not working",
        "still pending",
        "again",
        "unable",
        "cannot",
        "can't"
    ]

    frustration = (
        "Detected"
        if any(
            keyword in query_lower
            for keyword in frustration_keywords
        )
        else "Not Detected"
    )

    return {
        "intent": predicted_intent,
        "sentiment": sentiment,
        "urgency": urgency,
        "frustration": frustration
    }


def retrieve_relevant_documents(
    customer_query,
    predicted_intent,
    top_k=7
):
    """Retrieve relevant policies and previous ticket examples."""

    query_embedding = embedding_model.encode(
        [customer_query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    similarity_scores, document_indices = faiss_index.search(
        query_embedding,
        faiss_index.ntotal
    )

    policy_results = []
    ticket_results = []

    for score, index in zip(
        similarity_scores[0],
        document_indices[0]
    ):
        document = knowledge_documents[index]

        if document.get("category") != predicted_intent:
            continue

        result = document.copy()
        result["similarity_score"] = float(score)

        if document["document_type"] == "policy":
            policy_results.append(result)

        elif document["document_type"] == "past_ticket":
            ticket_results.append(result)

    retrieved_documents = (
        policy_results[:4]
        + ticket_results[:3]
    )

    return retrieved_documents[:top_k]


def generate_rag_response(
    customer_query,
    predicted_intent,
    retrieved_documents
):
    """Generate a response grounded in retrieved banking information."""

    policy_documents = [
        document
        for document in retrieved_documents
        if document["document_type"] == "policy"
    ]

    ticket_documents = [
        document
        for document in retrieved_documents
        if document["document_type"] == "past_ticket"
    ]

    policy_context = "\n\n".join(
        [
            (
                f"Source: {document['source']}\n"
                f"{document['text']}"
            )
            for document in policy_documents
        ]
    )

    ticket_context = "\n\n".join(
        [
            document["text"]
            for document in ticket_documents
        ]
    )

    # Prefer official policy whenever available
    if policy_context:
        response_context = policy_context

        context_instruction = (
            "The context contains official banking policy. "
            "Use only the official policy. Do not use past-ticket "
            "examples or general banking knowledge."
        )

    else:
        response_context = ticket_context

        context_instruction = (
            "No official policy was retrieved. The context contains "
            "past-ticket examples. Use only actions explicitly stated "
            "in those examples. Present them as possible guidance, "
            "not as confirmed facts about the current customer."
        )

    user_prompt = f"""
Customer query:
{customer_query}

Detected intent:
{predicted_intent}

Retrieved context:
{response_context}

Context instruction:
{context_instruction}

Mandatory rule for Fraud/Unauthorized:
- State that the transaction should be reported within 72 hours.
- State separately that zero liability applies only when reported
  within 3 working days.
- Never connect 72 hours with zero liability, eligibility,
  or limited liability.

Generate a clear, concise, professional customer-support response.

Rules:
- Use only information explicitly present in the retrieved context.
- Do not add information from general banking knowledge.
- Do not invent reasons, documents, timelines, app settings,
  troubleshooting steps, job roles, procedures, or guarantees.
- Do not mention previous customer amounts, IDs, dates,
  reference numbers, or case-specific details.
- Do not include internal policy section numbers, clause numbers,
  or internal labels in the customer-facing response.
- You cannot access live customer, loan, account,
  or transaction records.
- Never confirm the customer's current status or cause.
- Use words such as may, might, or could for possible situations.
- For status questions, say the exact status cannot be confirmed
  and recommend contacting a human support agent.
- Do not claim that an action has already been completed.
- Do not combine 72 hours and 3 working days.
- Treat 72 hours only as the fraud-reporting deadline.
- State zero liability only for reporting within 3 working days.
- For KYC queries, if the retrieved policy says KYC information can be
  updated at any branch, clearly mention visiting a branch to update
  or resubmit the KYC information.
- For Account Access, do not suggest clearing cached data,
  reinstalling, restarting, or updating the application.
- If the context does not directly answer the query,
  clearly say so and escalate to a human support agent.
"""

    try:
        completion = groq_client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a banking support assistant. "
                        "Answer strictly from the supplied context. "
                        "Never add external knowledge or unsupported steps."
                    )
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0.0
        )

        generated_response = (
            completion.choices[0].message.content or ""
        ).strip()

        # Remove unsupported Account Access troubleshooting advice
        if predicted_intent == "Account Access":
            forbidden_terms = [
                "clear the cache",
                "clearing the cache",
                "clear cached data",
                "clearing cached data",
                "clearing any cached data",
                "cached data",
                "reinstall the app",
                "reinstalling the app",
                "restart the app",
                "restarting the app",
                "update the app",
                "updating the app"
            ]

            cleaned_lines = [
                line
                for line in generated_response.splitlines()
                if not any(
                    term in line.lower()
                    for term in forbidden_terms
                )
            ]

            generated_response = "\n".join(
                cleaned_lines
            ).strip()

        if not generated_response:
            generated_response = (
                "The available information is insufficient to answer "
                "this query. Please contact a human support agent."
            )

    except Exception as error:
        print("Groq API error:", error)

        generated_response = (
            "The response could not be generated at this time. "
            "Please contact a human support agent."
        )

    return generated_response

def determine_risk_and_action(query_analysis):
    """Assign query risk level and suggest suitable actions."""

    intent = query_analysis["intent"]
    urgency = query_analysis["urgency"]
    frustration = query_analysis["frustration"]

    if intent == "Fraud/Unauthorized":
        risk_level = "High"

        suggested_actions = [
            "Report the transaction immediately",
            "Block the affected card or account",
            "Escalate the case to the fraud team"
        ]

    elif intent == "Account Access":
        risk_level = "Medium"

        suggested_actions = [
            "Reset the password or IPIN",
            "Check whether the account is temporarily locked",
            "Escalate to a support agent if access is not restored"
        ]

    elif intent == "KYC":
        risk_level = "Medium"

        suggested_actions = [
            "Request the required KYC documents",
            "Ask the customer to update KYC details",
            "Escalate if verification continues to fail"
        ]

    elif intent == "Loan":
        risk_level = "Low"

        suggested_actions = [
            "Check the loan application status",
            "Request missing documents if required",
            "Escalate to a loan support agent for detailed status"
        ]

    else:
        risk_level = "Low"

        suggested_actions = [
            "Provide general banking assistance",
            "Escalate to a human support agent if required"
        ]

    if (
        risk_level == "Low"
        and (
            urgency == "High"
            or frustration == "Detected"
        )
    ):
        risk_level = "Medium"

    return {
        "risk_level": risk_level,
        "suggested_actions": suggested_actions
    }


fraud_model_features = [
    "amount_inr",
    "merchant_name",
    "merchant_category",
    "transaction_type",
    "city",
    "hour_of_day",
    "day_of_week",
    "is_international",
    "velocity_flag",
    "geo_anomaly_flag",
    "high_amount_flag"
]


def predict_transaction_fraud(transaction_details):
    """Predict whether a transaction is fraudulent."""

    if isinstance(transaction_details, dict):
        transaction_data = pd.DataFrame(
            [transaction_details]
        )

    elif isinstance(transaction_details, pd.DataFrame):
        transaction_data = transaction_details.copy()

    else:
        raise TypeError(
            "Transaction details must be a dictionary "
            "or pandas DataFrame."
        )

    missing_features = [
        feature
        for feature in fraud_model_features
        if feature not in transaction_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing transaction features: {missing_features}"
        )

    transaction_data = transaction_data[
        fraud_model_features
    ]

    fraud_prediction = int(
        fraud_pipeline.predict(
            transaction_data
        )[0]
    )

    fraud_probability = float(
        fraud_pipeline.predict_proba(
            transaction_data
        )[0, 1]
    )

    return {
        "fraud_prediction": (
            "Fraud"
            if fraud_prediction == 1
            else "Legitimate"
        ),
        "fraud_probability": round(
            fraud_probability,
            4
        ),
        "transaction_risk": (
            "High"
            if fraud_prediction == 1
            else "Low"
        )
    }


def combine_risk_levels(
    query_risk,
    transaction_risk=None
):
    """Return the highest available risk level."""

    risk_priority = {
        "Low": 1,
        "Medium": 2,
        "High": 3
    }

    if transaction_risk is None:
        return query_risk

    if (
        risk_priority[transaction_risk]
        > risk_priority[query_risk]
    ):
        return transaction_risk

    return query_risk


def process_customer_query(
    customer_query,
    transaction_details=None
):
    """
    Process a customer query through the complete banking pipeline.

    Optionally analyzes transaction details for fraud risk.
    """

    if not isinstance(customer_query, str):
        raise TypeError(
            "Customer query must be provided as text."
        )

    customer_query = customer_query.strip()

    if not customer_query:
        raise ValueError(
            "Customer query cannot be empty."
        )

    # Step 1: Analyze the customer query
    query_analysis = analyze_customer_query(
        customer_query
    )

    # Step 2: Retrieve relevant policies and tickets
    retrieved_documents = retrieve_relevant_documents(
        customer_query=customer_query,
        predicted_intent=query_analysis["intent"]
    )

    # Step 3: Generate the grounded RAG response
    generated_response = generate_rag_response(
        customer_query=customer_query,
        predicted_intent=query_analysis["intent"],
        retrieved_documents=retrieved_documents
    )

    # Step 4: Determine query-based risk and actions
    risk_action_result = determine_risk_and_action(
        query_analysis
    )

    query_risk = risk_action_result["risk_level"]

    suggested_actions = (
        risk_action_result["suggested_actions"].copy()
    )

    # Step 5: Optional transaction-fraud prediction
    transaction_analysis = None

    if transaction_details is not None:
        transaction_analysis = predict_transaction_fraud(
            transaction_details
        )

        if (
            transaction_analysis["fraud_prediction"]
            == "Fraud"
        ):
            fraud_actions = [
                "Flag the transaction as suspicious",
                "Block the affected card or account",
                "Escalate the case to the fraud team"
            ]

            for action in fraud_actions:
                if action not in suggested_actions:
                    suggested_actions.append(action)

    transaction_risk = (
        transaction_analysis["transaction_risk"]
        if transaction_analysis is not None
        else None
    )

    # Step 6: Select the highest available risk
    final_risk = combine_risk_levels(
        query_risk=query_risk,
        transaction_risk=transaction_risk
    )

    retrieved_sources = sorted(
        {
            document["source"]
            for document in retrieved_documents
        }
    )

    return {
        "customer_query": customer_query,
        "intent": query_analysis["intent"],
        "sentiment": query_analysis["sentiment"],
        "urgency": query_analysis["urgency"],
        "frustration": query_analysis["frustration"],
        "query_risk_level": query_risk,
        "transaction_analysis": transaction_analysis,
        "final_risk_level": final_risk,
        "suggested_actions": suggested_actions,
        "generated_response": generated_response,
        "retrieved_sources": retrieved_sources,
        "retrieved_documents": retrieved_documents
    }


