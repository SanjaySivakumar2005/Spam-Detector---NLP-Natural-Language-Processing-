#!/usr/bin/env python3
"""
Demo script for Spam Message Detector
This script demonstrates the basic functionality of the spam detector
"""

import sys
import os
from main import SpamDetector
from data_loader import DataLoader

def run_demo():
    print("🔍 Spam Message Detector Demo")
    print("=" * 50)
    
    # Initialize detector
    detector = SpamDetector()
    
    # Download NLTK data
    print("Downloading NLTK data...")
    detector.download_nltk_data()
    
    # Create sample data if no dataset exists
    if not os.path.exists('sample_spam.csv'):
        print("\nCreating sample dataset...")
        loader = DataLoader()
        df = loader.download_sample_dataset()
    else:
        print("\nLoading existing sample dataset...")
        df = detector.load_data('sample_spam.csv')
    
    if df is None:
        print("❌ Error: Could not load dataset")
        return
    
    # Prepare features
    print("\nPreparing features...")
    X_train, X_test, y_train, y_test, X_test_original = detector.prepare_features(df)
    
    # Train models
    print("\nTraining models...")
    detector.train_models(X_train, y_train)
    
    # Evaluate models
    print("\nEvaluating models...")
    nb_acc, lr_acc = detector.evaluate_models(X_test, y_test, X_test_original)
    
    # Save models
    detector.save_models()
    
    # Interactive demo
    print("\n" + "=" * 50)
    print("🎯 Interactive Demo")
    print("=" * 50)
    
    test_messages = [
        "Congratulations! You've won a $1000 gift card. Click here to claim now!",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT: Your account has been suspended. Verify immediately!",
        "Thanks for your help on the project yesterday.",
        "Free entry in 2 a wkly comp to win FA Cup final tkts"
    ]
    
    print("\nTesting sample messages:")
    print("-" * 30)
    
    for i, message in enumerate(test_messages, 1):
        print(f"\n{i}. Message: {message}")
        
        # Predict with both models
        nb_result = detector.predict_message(message, 'nb')
        lr_result = detector.predict_message(message, 'lr')
        
        print(f"   Naive Bayes: {nb_result['prediction']} (Confidence: {nb_result['confidence']:.2%})")
        print(f"   Logistic Regression: {lr_result['prediction']} (Confidence: {lr_result['confidence']:.2%})")
        
        # Agreement indicator
        if nb_result['prediction'] == lr_result['prediction']:
            print(f"   ✅ Both models agree: {nb_result['prediction']}")
        else:
            print("   ⚠️ Models disagree - review carefully")
    
    print("\n" + "=" * 50)
    print("🎉 Demo completed successfully!")
    print("=" * 50)
    
    print("\nNext steps:")
    print("1. Try the web interface: streamlit run app.py")
    print("2. Use your own dataset: python main.py")
    print("3. Check the README.md for more details")

if __name__ == "__main__":
    run_demo()
