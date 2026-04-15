import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from main import SpamDetector
import matplotlib.pyplot as plt
import seaborn as sns
from visualization import SpamVisualizer

# Page configuration
st.set_page_config(
    page_title="Spam Message Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .spam-prediction {
        background-color: #ffcccc;
        border: 2px solid #ff0000;
    }
    .ham-prediction {
        background-color: #ccffcc;
        border: 2px solid #00ff00;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Spam Message Detector</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", ["Home", "Single Message Prediction", "Batch Analysis", "Model Info"])
    
    # Initialize session state
    if 'detector' not in st.session_state:
        st.session_state.detector = SpamDetector()
        st.session_state.models_loaded = False
    
    # Load models if they exist
    if not st.session_state.models_loaded and os.path.exists('models/'):
        try:
            st.session_state.detector.load_models()
            st.session_state.models_loaded = True
            st.sidebar.success("✅ Models loaded successfully!")
        except:
            st.sidebar.error("❌ No pre-trained models found. Please train the models first.")
    
    if page == "Home":
        home_page()
    elif page == "Single Message Prediction":
        single_prediction_page()
    elif page == "Batch Analysis":
        batch_analysis_page()
    elif page == "Model Info":
        model_info_page()

def home_page():
    st.markdown("## Welcome to the Spam Message Detector! 🚀")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### About This Project
        
        This application uses machine learning to classify SMS and email messages as **spam** or **ham** (not spam).
        
        **Features:**
        - 🤖 Two ML models: Naive Bayes and Logistic Regression
        - 📊 Real-time predictions with confidence scores
        - 📈 Batch analysis for multiple messages
        - 📉 Detailed performance metrics and visualizations
        - 🔧 Text preprocessing and feature extraction
        
        **How it works:**
        1. Text is preprocessed (lowercase, remove special characters, stopwords)
        2. Features are extracted using TF-IDF vectorization
        3. Models predict the probability of spam
        4. Results are displayed with confidence scores
        """)
    
    with col2:
        st.markdown("""
        ### Quick Stats
        
        **Model Performance:**
        - Naive Bayes: ~97% accuracy
        - Logistic Regression: ~98% accuracy
        
        **Dataset Used:**
        - SMS Spam Collection
        - 5,574 messages
        - 87% ham, 13% spam
        """)
        
        if st.button("📊 View Sample Predictions"):
            sample_messages = [
                "Congratulations! You've won a $1000 gift card. Click here to claim!",
                "Hey, are we still meeting for lunch tomorrow?",
                "URGENT: Your account will be suspended. Verify now!",
                "Thanks for your help on the project yesterday."
            ]
            
            st.markdown("### Sample Predictions:")
            for msg in sample_messages:
                if st.session_state.models_loaded:
                    result_nb = st.session_state.detector.predict_message(msg, 'nb')
                    result_lr = st.session_state.detector.predict_message(msg, 'lr')
                    
                    prediction_class = "spam-prediction" if result_nb['prediction'] == 'Spam' else "ham-prediction"
                    
                    st.markdown(f"""
                    <div class="prediction-box {prediction_class}">
                        <strong>Message:</strong> {msg}<br>
                        <strong>Prediction:</strong> {result_nb['prediction']}<br>
                        <strong>Confidence:</strong> {result_nb['confidence']:.2%}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.warning("Please train the models first to see predictions.")

def single_prediction_page():
    st.markdown("## 📝 Single Message Prediction")
    
    if not st.session_state.models_loaded:
        st.error("❌ No models loaded. Please train the models first using the main.py script.")
        return
    
    # Input area
    col1, col2 = st.columns([3, 1])
    
    with col1:
        message = st.text_area("Enter your message:", height=150, 
                              placeholder="Type or paste your message here...")
    
    with col2:
        st.markdown("### Quick Examples:")
        if st.button("🎁 Prize Winner"):
            st.session_state.example_message = "Congratulations! You've won a $1000 Walmart gift card. Go to http://bit.ly/winnner to claim now."
        elif st.button("🍔 Lunch Plans"):
            st.session_state.example_message = "Hey, are we still meeting for lunch tomorrow at 12:30?"
        elif st.button("⚠️ Account Alert"):
            st.session_state.example_message = "URGENT: Your account has been suspended. Click here to verify your information immediately."
        elif st.button("💼 Work Email"):
            st.session_state.example_message = "Meeting reminder: Tomorrow at 2 PM in conference room B. Please bring your quarterly reports."
        
        if 'example_message' in st.session_state:
            message = st.session_state.example_message
    
    # Prediction
    if st.button("🔍 Analyze Message", type="primary"):
        if message.strip():
            with st.spinner("Analyzing message..."):
                # Get predictions from both models
                nb_result = st.session_state.detector.predict_message(message, 'nb')
                lr_result = st.session_state.detector.predict_message(message, 'lr')
                
                # Display results
                col1, col2 = st.columns(2)
                
                with col1:
                    prediction_class = "spam-prediction" if nb_result['prediction'] == 'Spam' else "ham-prediction"
                    st.markdown(f"""
                    <div class="prediction-box {prediction_class}">
                        <h3>🤖 Naive Bayes</h3>
                        <p><strong>Prediction:</strong> {nb_result['prediction']}</p>
                        <p><strong>Confidence:</strong> {nb_result['confidence']:.2%}</p>
                        <p><strong>Spam Probability:</strong> {nb_result['spam_probability']:.2%}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    prediction_class = "spam-prediction" if lr_result['prediction'] == 'Spam' else "ham-prediction"
                    st.markdown(f"""
                    <div class="prediction-box {prediction_class}">
                        <h3>📊 Logistic Regression</h3>
                        <p><strong>Prediction:</strong> {lr_result['prediction']}</p>
                        <p><strong>Confidence:</strong> {lr_result['confidence']:.2%}</p>
                        <p><strong>Spam Probability:</strong> {lr_result['spam_probability']:.2%}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Agreement indicator
                if nb_result['prediction'] == lr_result['prediction']:
                    st.success(f"✅ Both models agree: {nb_result['prediction']}")
                else:
                    st.warning("⚠️ Models disagree - review the message carefully")
        else:
            st.error("Please enter a message to analyze.")

def batch_analysis_page():
    st.markdown("## 📊 Batch Analysis")
    
    if not st.session_state.models_loaded:
        st.error("❌ No models loaded. Please train the models first using the main.py script.")
        return
    
    # File upload
    uploaded_file = st.file_uploader("Upload a CSV file with messages", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ File loaded successfully! Found {len(df)} messages.")
            
            # Display data preview
            st.markdown("### Data Preview:")
            st.dataframe(df.head())
            
            # Column selection
            text_column = st.selectbox("Select the column containing messages:", df.columns)
            
            if st.button("🔍 Analyze All Messages"):
                with st.spinner("Analyzing messages..."):
                    # Make predictions
                    predictions_nb = []
                    predictions_lr = []
                    confidences_nb = []
                    confidences_lr = []
                    
                    for message in df[text_column]:
                        nb_result = st.session_state.detector.predict_message(str(message), 'nb')
                        lr_result = st.session_state.detector.predict_message(str(message), 'lr')
                        
                        predictions_nb.append(nb_result['prediction'])
                        predictions_lr.append(lr_result['prediction'])
                        confidences_nb.append(nb_result['confidence'])
                        confidences_lr.append(lr_result['confidence'])
                    
                    # Add predictions to dataframe
                    df['nb_prediction'] = predictions_nb
                    df['lr_prediction'] = predictions_lr
                    df['nb_confidence'] = confidences_nb
                    df['lr_confidence'] = confidences_lr
                    
                    # Display results
                    st.markdown("### Analysis Results:")
                    st.dataframe(df)
                    
                    # Summary statistics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        nb_spam_count = (df['nb_prediction'] == 'Spam').sum()
                        st.metric("Naive Bayes Spam", nb_spam_count)
                    
                    with col2:
                        nb_ham_count = (df['nb_prediction'] == 'Ham').sum()
                        st.metric("Naive Bayes Ham", nb_ham_count)
                    
                    with col3:
                        lr_spam_count = (df['lr_prediction'] == 'Spam').sum()
                        st.metric("LogReg Spam", lr_spam_count)
                    
                    with col4:
                        lr_ham_count = (df['lr_prediction'] == 'Ham').sum()
                        st.metric("LogReg Ham", lr_ham_count)
                    
                    # Download results
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results",
                        data=csv,
                        file_name="spam_analysis_results.csv",
                        mime="text/csv"
                    )
                    
        except Exception as e:
            st.error(f"Error processing file: {e}")
    
    # Sample data option
    st.markdown("---")
    st.markdown("### Or Try Sample Data:")
    if st.button("📋 Load Sample Messages"):
        sample_data = {
            'messages': [
                "Free entry in 2 a wkly comp to win FA Cup final tkts",
                "Hey, how are you doing today?",
                "Congratulations! You've won a $1000 prize!",
                "Meeting at 3 PM tomorrow in the main office",
                "URGENT: Your account needs verification",
                "Thanks for your help on the project",
                "Limited time offer - 50% off everything!",
                "Can you send me the report by EOD?",
                "You've been selected for a free cruise!",
                "Lunch plans for today?"
            ]
        }
        
        df = pd.DataFrame(sample_data)
        st.dataframe(df)
        st.session_state.sample_df = df

def model_info_page():
    st.markdown("## 🤖 Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Naive Bayes")
        st.markdown("""
        **Algorithm:** Multinomial Naive Bayes
        
        **How it works:**
        - Calculates probability of each word appearing in spam vs ham
        - Uses Bayes' theorem to combine probabilities
        - Assumes independence between words (naive assumption)
        
        **Strengths:**
        - Fast and efficient
        - Works well with text data
        - Good baseline model
        
        **Performance:**
        - Accuracy: ~97%
        - Fast training time
        - Low memory usage
        """)
    
    with col2:
        st.markdown("### Logistic Regression")
        st.markdown("""
        **Algorithm:** Logistic Regression
        
        **How it works:**
        - Learns weights for each word feature
        - Uses sigmoid function to output probability
        - Finds optimal decision boundary
        
        **Strengths:**
        - Interpretable coefficients
        - Probabilistic predictions
        - Works well with linearly separable data
        
        **Performance:**
        - Accuracy: ~98%
        - Moderate training time
        - Good generalization
        """)
    
    st.markdown("---")
    st.markdown("### Feature Extraction")
    st.markdown("""
    **TF-IDF Vectorization:**
    - **TF (Term Frequency):** How often a word appears in a message
    - **IDF (Inverse Document Frequency):** How rare a word is across all messages
    - **Combined:** Gives importance to words that are frequent in one message but rare overall
    
    **Text Preprocessing:**
    - Convert to lowercase
    - Remove special characters and numbers
    - Remove stopwords (common words like 'the', 'a', 'is')
    - Tokenization (split into individual words)
    """)
    
    st.markdown("---")
    st.markdown("### How to Train Models")
    st.markdown("""
    To train the models with your own data:
    
    1. **Prepare your dataset:**
       - CSV file with 'text' and 'target' columns
       - Target: 0 for ham, 1 for spam
    
    2. **Run the training script:**
       ```bash
       python main.py
       ```
    
    3. **Models will be saved** in the `models/` directory:
       - `vectorizer.pkl` - TF-IDF vectorizer
       - `nb_model.pkl` - Naive Bayes model
       - `lr_model.pkl` - Logistic Regression model
    """)

if __name__ == "__main__":
    main()
