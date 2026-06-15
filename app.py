
import streamlit as st
import pickle

# ==========================
# Page Configuration
# ==========================

st.set_page_config(
    page_title="Spam Message Detector",
    page_icon="📩",
    layout="centered"
)

# ==========================
# Load Model and Vectorizer
# ==========================

@st.cache_resource
def load_model():
    with open("spam_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)

    return model, vectorizer


model, vectorizer = load_model()

# ==========================
# Sidebar
# ==========================

with st.sidebar:
    st.title("ℹ️ About")
    st.write("""
    **Spam Message Detector**

    This application uses Machine Learning to classify
    messages as **Spam** or **Ham (Not Spam)**.

    **Technologies Used**
    - Python
    - Scikit-learn
    - TF-IDF Vectorizer
    - Streamlit

    **Developed By**
    Kalyani Varpe
    """)

# ==========================
# Main Title
# ==========================

st.title("📩 Spam Message Detector")
st.markdown(
    "Detect whether an SMS or Email is **Spam** or **Ham** using Machine Learning."
)

# ==========================
# User Input
# ==========================

msg = st.text_area(
    "Enter your message:",
    height=180,
    placeholder="Example: Congratulations! You've won ₹50,000. Click here to claim."
)

# ==========================
# Predict Button
# ==========================

if st.button("🔍 Predict"):

    # Empty input check
    if msg.strip() == "":
        st.warning("⚠️ Please enter a message before predicting.")

    else:

        # Show entered message
        st.subheader("📨 Your Message")
        st.info(msg)

        # Loading animation
        with st.spinner("Analyzing message..."):

            # Vectorize
            msg_vector = vectorizer.transform([msg])

            # Prediction
            prediction = model.predict(msg_vector)

            # Probability
            if hasattr(model, "predict_proba"):
                probability = model.predict_proba(msg_vector)

                ham_probability = probability[0][0] * 100
                spam_probability = probability[0][1] * 100
            else:
                ham_probability = None
                spam_probability = None

        st.divider()

        # ==========================
        # Prediction Result
        # ==========================

        st.subheader("🔍 Prediction")

        result = prediction[0]

        if result == 1 or str(result).lower() == "spam":

            st.error("🚨 This message is classified as SPAM.")

        else:

            st.success("✅ This message is classified as HAM (Not Spam).")

        # ==========================
        # Confidence Scores
        # ==========================

        if ham_probability is not None:

            st.subheader("📊 Confidence Scores")

            st.write(f"✅ Ham Probability: **{ham_probability:.2f}%**")
            st.progress(int(ham_probability))

            st.write(f"🚨 Spam Probability: **{spam_probability:.2f}%**")
            st.progress(int(spam_probability))

        # ==========================
        # Final Verdict
        # ==========================

        if spam_probability is not None:

            if spam_probability > 80:
                st.success("High confidence prediction.")
            elif spam_probability > 60:
                st.info("Moderate confidence prediction.")
            else:
                st.warning("Low confidence prediction. The message may require manual review.")

# ==========================
# Example Messages
# ==========================

st.markdown("---")
st.subheader("📝 Try These Sample Messages")

st.code("Congratulations! You've won ₹50,000. Click the link to claim your prize now!")

st.code("Hey Kalyani, are we meeting at 5 PM today?")

st.code("URGENT! Your bank account has been blocked. Verify immediately.")

# ==========================
# Footer
# ==========================

st.markdown("---")
st.caption("❤️ Built with Python, Scikit-learn & Streamlit")
