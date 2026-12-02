import streamlit as st

from src.banking_pipeline import process_customer_query


st.set_page_config(page_title="AI Banking Support", page_icon="🏦", layout="wide")

st.title("🏦 AI-Powered Banking Support & Fraud Intelligence")

st.write("Intelligent customer support, policy-based responses and financial risk assessment.")

st.caption("Demonstration system using sample banking policies and synthetic transaction data. Do not enter real account details, passwords, OTPs, PINs or CVVs. Queries are processed using an external AI API.")

st.divider()

# Customer query
customer_query = st.text_area(
    "Customer Query",
    placeholder="Example: I see an unauthorized transaction that I did not make.",
    height=120
)

# Optional transaction analysis
transaction_details = None

with st.expander("Optional Transaction Details"):
    analyze_transaction = st.checkbox("Include transaction fraud analysis")

    if analyze_transaction:
        amount_column, hour_column, day_column = st.columns(3)

        amount = amount_column.number_input("Transaction Amount (₹)", min_value=0.0, step=100.0)
        hour = hour_column.number_input("Hour of Transaction (0-23)", min_value=0, max_value=23, step=1)
        day = day_column.selectbox("Day of Transaction", [
            "Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday"
        ])

        transaction_details = {
            "amount_inr": amount,
            "hour_of_day": hour,
            "day_of_week": day
        }

analyze_button = st.button("Analyze Query", type="primary")

if analyze_button:
    if not customer_query.strip():
        st.warning("Please enter a customer query.")
    else:
        try:
            with st.spinner("Analyzing the customer query..."):
                result = process_customer_query(customer_query, transaction_details)

            st.divider()

            # Customer query analysis
            st.subheader("Query Analysis")

            intent_column, confidence_column, sentiment_column = st.columns(3)

            intent_column.metric("Intent", result["intent"])
            confidence_column.metric("Intent Confidence", f"{result['confidence']:.2%}")
            sentiment_column.metric("Sentiment", result["sentiment"])

            urgency_column, risk_column, priority_column = st.columns(3)

            urgency_column.metric("Urgency", result["urgency"])
            risk_column.metric("Financial Risk", result["final_risk_level"])
            priority_column.metric("Support Priority", result["support_priority"])

            if result["intent_uncertain"]:
                st.warning("The predicted intent has low confidence and may require clarification.")

            # Financial risk indicator
            if result["final_risk_level"] == "High":
                st.error("High financial risk detected. Human review is recommended.")
            elif result["final_risk_level"] == "Medium":
                st.warning("Potential financial risk detected. Further clarification may be required.")
            else:
                st.info("Low financial risk detected by the system. This does not rule out fraud.")

            # Transaction fraud analysis
            if result["transaction_analysis"] is not None:
                st.divider()
                st.subheader("Transaction Fraud Analysis")

                transaction = result["transaction_analysis"]

                prediction_column, score_column, transaction_risk_column = st.columns(3)

                prediction_column.metric("Model Prediction", transaction["fraud_prediction"])
                score_column.metric("Fraud Score", f"{transaction['fraud_probability']:.2%}")
                transaction_risk_column.metric("Transaction Risk", transaction["transaction_risk"])

                st.caption(f"Classification threshold: {transaction['classification_threshold']:.2%}")

                st.caption("The model is trained on synthetic data. Its score is not a verified probability of real-world fraud.")

            st.divider()

            # Generated response
            st.subheader("Generated Response")

            evidence_status = result["evidence_status"]

            if evidence_status == "supported":
                st.success("Supported — The system identified applicable policy evidence.")
            elif evidence_status == "partial":
                st.warning("Partial — Available evidence provides limited guidance.")
            elif evidence_status == "unsupported":
                st.warning("Unsupported — Insufficient applicable policy information.")
            else:
                st.error("Response generation encountered a technical issue.")

            st.markdown(result["generated_response"])

            # Suggested actions
            st.subheader("Suggested Actions")

            for action in result["suggested_actions"]:
                st.write(f"- {action}")

            # Risk assessment details
            with st.expander("Risk Assessment Details"):
                st.write("Query Risk:", result["query_risk_level"])
                st.write("Transaction Risk:", result["transaction_risk_level"])
                st.write("Customer Frustration:", result["frustration"])

                st.markdown("**Risk Reasons**")

                for reason in result["risk_reasons"]:
                    st.write(f"- {reason}")

                if result["security_signals"]:
                    st.markdown("**Detected Security Signals**")

                    for signal in result["security_signals"]:
                        st.write(f"- {signal}")

            # Evidence transparency
            with st.expander("Sources and Supporting Evidence"):
                st.markdown("**Supporting Sources**")

                if result["supporting_sources"]:
                    for source in result["supporting_sources"]:
                        st.write(f"- {source}")
                else:
                    st.write("No supporting sources available.")

                st.markdown("**Supporting Evidence**")

                for document in result["retrieved_documents"]:
                    if document["evidence_id"] in result["supporting_evidence_ids"]:
                        st.markdown(f"**{document['source']}**")
                        st.write(document["text"])

                st.markdown("**Retrieved Sources**")

                if result["retrieved_sources"]:
                    for source in result["retrieved_sources"]:
                        st.write(f"- {source}")
                else:
                    st.write("No sources selected.")

                st.caption("Evidence status is generated by the system and does not guarantee factual accuracy.")

            st.divider()

            st.caption(f"Total Processing Time: {result['total_latency_seconds']:.2f} seconds")

        except Exception:
            st.error("Unable to complete the analysis. Please check the pipeline configuration and try again.")