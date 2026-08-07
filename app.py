import streamlit as st

from src.banking_pipeline import process_customer_query


st.set_page_config(
    page_title="AI Banking Support",
    page_icon="🏦",
    layout="wide"
)


st.title("🏦 AI-Powered Banking Support & Fraud Intelligence")

st.write(
    "Enter a banking-related customer query to detect its intent, "
    "sentiment, risk level, and generate a grounded response."
)


customer_query = st.text_area(
    label="Customer Query",
    placeholder=(
        "Example: I see an unauthorized transaction "
        "that I did not make."
    ),
    height=120
)


analyze_button = st.button(
    "Analyze Query"
)


if analyze_button:
    if not customer_query.strip():
        st.warning(
            "Please enter a customer query."
        )

    else:
        try:
            with st.spinner(
                "Analyzing the customer query..."
            ):
                result = process_customer_query(
                    customer_query=customer_query
                )

            st.success(
                "Query analyzed successfully."
            )

            intent_column, sentiment_column, urgency_column, risk_column = (
                st.columns(4)
            )

            intent_column.metric(
                "Intent",
                result["intent"]
            )

            sentiment_column.metric(
                "Sentiment",
                result["sentiment"]
            )

            urgency_column.metric(
                "Urgency",
                result["urgency"]
            )

            risk_column.metric(
                "Risk Level",
                result["final_risk_level"]
            )

            st.subheader(
                "Generated Response"
            )

            st.markdown(
                result["generated_response"]
            )

            st.subheader(
                "Suggested Actions"
            )

            for action in result["suggested_actions"]:
                st.write(
                    f"- {action}"
                )

            st.subheader(
                "Retrieved Sources"
            )

            for source in result["retrieved_sources"]:
                st.write(
                    f"- {source}"
                )

        except Exception as error:
            st.error(
                f"An error occurred: {error}"
            )