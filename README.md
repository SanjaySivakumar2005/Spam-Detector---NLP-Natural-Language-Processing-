# Spam Message Detector 

A comprehensive machine learning project that classifies SMS and email messages as spam or ham (not spam) using Naive Bayes and Logistic Regression algorithms.

## Features 

- **Dual Model Approach**: Uses both Naive Bayes and Logistic Regression for comparison
- **Text Preprocessing**: Advanced text cleaning and feature extraction
- **Interactive Web Interface**: Streamlit-based user-friendly interface
- **Batch Analysis**: Analyze multiple messages at once
- **Comprehensive Visualizations**: Detailed performance metrics and charts
- **Real-time Predictions**: Get instant spam/ham classification with confidence scores

## Project Structure 

```
Spam Detector/
├── main.py              # Main training and prediction script
├── app.py               # Streamlit web application
├── data_loader.py       # Data loading utilities
├── visualization.py     # Visualization utilities
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── models/             # Trained models (created after training)
└── data/               # Dataset files
```

## Installation 

1. **Clone or download the project**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start 

### Option 1: Command Line Interface

1. **Prepare your dataset** (CSV format with 'text' and 'target' columns)
2. **Train the models:**
   ```bash
   python main.py
   ```
3. **Interactive prediction** will start automatically

### Option 2: Web Interface

1. **Start the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
2. **Open your browser** to the provided URL (usually `http://localhost:8501`)

### Option 3: Create Sample Data

If you don't have a dataset, create sample data:
```bash
python data_loader.py
```

This creates `sample_spam.csv` and `email_spam.csv` for testing.

## Dataset Format 

Your CSV file should have:
- `text` column: The message content
- `target` column: 0 for ham, 1 for spam

Example:
```csv
text,target
"Free entry in 2 a wkly comp to win FA Cup final tkts",1
"Hey, how are you doing today?",0
```

## Usage Examples 

### Command Line Usage

```python
from main import SpamDetector

# Initialize detector
detector = SpamDetector()

# Load and train (if not already trained)
detector.download_nltk_data()
df = detector.load_data('your_dataset.csv')
X_train, X_test, y_train, y_test, X_test_original = detector.prepare_features(df)
detector.train_models(X_train, y_train)

# Predict single message
result = detector.predict_message("Free entry win prize!", model='nb')
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Web Interface Features

1. **Home Page**: Overview and sample predictions
2. **Single Message Prediction**: Analyze individual messages
3. **Batch Analysis**: Upload CSV files for bulk analysis
4. **Model Info**: Detailed information about algorithms

## Model Performance 

Typical performance on SMS Spam Collection dataset:

| Model                | Accuracy | Precision | Recall | F1-Score |
|----------------------|----------|-----------|--------|----------|
| Naive Bayes          | ~97%     | ~96%      | ~97%   | ~96%     |
| Logistic Regression  | ~98%     | ~97%      | ~98%   | ~97%     |

## Algorithms Explained 

### Naive Bayes
- **Type**: Probabilistic classifier
- **Assumption**: Words are independent (naive assumption)
- **Strength**: Fast, works well with text data
- **Use Case**: Good baseline model for text classification

### Logistic Regression
- **Type**: Linear classifier
- **Method**: Learns weights for word features
- **Strength**: Interpretable, probabilistic outputs
- **Use Case**: When you need feature importance analysis

## Feature Engineering 

### Text Preprocessing
1. **Lowercase conversion**
2. **Special character removal**
3. **Stopword removal** (common words)
4. **Tokenization** (word splitting)

### Feature Extraction
- **TF-IDF Vectorization**:
  - TF (Term Frequency): Word frequency in message
  - IDF (Inverse Document Frequency): Word rarity across dataset
  - Combined score gives word importance

## Visualizations 

The project includes comprehensive visualizations:

- **Class Distribution**: Spam vs Ham message counts
- **Message Length Analysis**: Length distributions by class
- **Word Clouds**: Most common words in spam/ham
- **Confusion Matrices**: Model performance visualization
- **ROC Curves**: True positive vs false positive rates
- **Feature Importance**: Top spam/ham indicator words

## File Descriptions 

### `main.py`
- Core spam detection class
- Training and evaluation functions
- Interactive command-line interface
- Model saving/loading functionality

### `app.py`
- Streamlit web application
- User-friendly interface
- Batch upload and analysis
- Real-time predictions

### `data_loader.py`
- Dataset loading utilities
- Sample data generation
- Support for multiple dataset formats

### `visualization.py`
- Comprehensive plotting functions
- Performance metrics visualization
- Word clouds and feature importance

## Advanced Features 

### Model Persistence
- Trained models are saved to `models/` directory
- Easy loading without retraining
- Vectorizer state preserved

### Confidence Scoring
- Both models provide probability estimates
- Confidence thresholding possible
- Uncertainty detection for edge cases

### Batch Processing
- Process multiple messages efficiently
- CSV upload support
- Results download functionality

## Troubleshooting 

### Common Issues

1. **NLTK Data Missing**:
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
   ```

2. **Memory Issues with Large Datasets**:
   - Reduce `max_features` in TfidfVectorizer
   - Use smaller sample for testing

3. **Model Not Loading**:
   - Ensure models are trained first
   - Check `models/` directory exists

### Performance Tips

1. **For Better Accuracy**:
   - Use larger, diverse datasets
   - Try different preprocessing techniques
   - Experiment with feature engineering

2. **For Faster Training**:
   - Reduce vocabulary size
   - Use subset of data for testing
   - Consider more efficient algorithms

## Contributing 

1. Fork the project
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License 

This project is open source and available under the MIT License.

## Acknowledgments 

- **SMS Spam Collection Dataset**: UCI Machine Learning Repository
- **Scikit-learn**: Machine learning library
- **Streamlit**: Web app framework
- **NLTK**: Natural language processing toolkit

---

**Happy Spam Detecting! **

For questions or issues, please refer to the code documentation or create an issue in the project repository.
<img width="591" height="847" alt="Screenshot 2026-04-15 at 10 18 27 AM" src="https://github.com/user-attachments/assets/f2cec5e5-6afb-4223-b102-68ca49271b4b" />
<img width="1678" height="1003" alt="Screenshot 2026-04-15 at 10 09 16 AM" src="https://github.com/user-attachments/assets/286839a3-6dfa-4446-815b-eee55cc0baf0" />
<img width="1657" height="879" alt="Screenshot 2026-04-15 at 10 17 56 AM" src="https://github.com/user-attachments/assets/8daebe6d-e952-4322-b241-28b18be9c0c8" />

