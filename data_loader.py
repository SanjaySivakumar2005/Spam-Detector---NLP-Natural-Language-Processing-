import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import requests
import os

class DataLoader:
    """Utility class for loading and preparing spam datasets"""
    
    @staticmethod
    def download_sample_dataset():
        """Download a sample spam dataset for testing"""
        print("Downloading sample dataset...")
        
        # Sample data - small subset for testing
        sample_data = {
            'text': [
                'Go until jurong point, crazy.. Available only in bugis n great world la e buffet... Cine there got amore wat...',
                'Ok lar... Joking wif u oni...',
                'Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C\'s apply 08452810075over18\'s',
                'U dun say so early hor... U c already then say...',
                'Nah I don\'t think he goes to usf, he lives around here though',
                'FreeMsg Hey there darling it\'s been 3 week\'s now and no word back! I\'d like some fun you up for it still? Tb ok! XxX std chgs to send, £1.50 to rcv',
                'Even my brother is not like to speak with me. They treat me like aids patent.',
                'As per your request \'Melle Melle (Oru Minnaminunginte Nurungu Vettam)\' has been set as your callertune for all Callers. Press *9 to copy your friends Callertune',
                'WINNER!! As a valued network customer you have been selected to receivea £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only.',
                'Had your mobile 11 months or more? U R entitled to Update to the latest colour mobiles with camera for Free! Call The Mobile Update Co FREE on 08002986030'
            ],
            'target': [0, 0, 1, 0, 0, 1, 0, 0, 1, 1]
        }
        
        df = pd.DataFrame(sample_data)
        df.to_csv('sample_spam.csv', index=False)
        print("Sample dataset saved as 'sample_spam.csv'")
        return df
    
    @staticmethod
    def load_kaggle_spam(file_path):
        """Load Kaggle SMS Spam Collection dataset"""
        try:
            df = pd.read_csv(file_path, encoding='latin-1')
            
            # Clean up columns
            df = df.rename(columns={'v1': 'target', 'v2': 'text'})
            df = df[['target', 'text']]
            
            # Convert target to binary
            df['target'] = df['target'].map({'ham': 0, 'spam': 1})
            
            return df
        except Exception as e:
            print(f"Error loading Kaggle dataset: {e}")
            return None
    
    @staticmethod
    def load_uci_spam(file_path):
        """Load UCI SMS Spam Collection dataset"""
        try:
            df = pd.read_csv(file_path, sep='\t', header=None, names=['target', 'text'])
            
            # Convert target to binary
            df['target'] = df['target'].map({'ham': 0, 'spam': 1})
            
            return df
        except Exception as e:
            print(f"Error loading UCI dataset: {e}")
            return None
    
    @staticmethod
    def create_email_dataset():
        """Create a sample email spam dataset"""
        email_data = {
            'text': [
                'Congratulations! You have won a $1,000 Walmart gift card. Go to http://bit.ly/winnner to claim now.',
                'Meeting reminder: Tomorrow at 2 PM in conference room B. Please bring your quarterly reports.',
                'URGENT: Your account has been suspended. Click here to verify your information immediately.',
                'Project update: The new feature implementation is complete and ready for testing.',
                'Limited time offer: Get 50% off on all products. Use code SAVE50 at checkout.',
                'Team lunch this Friday at 12:30 PM. Please RSVP by Wednesday.',
                'You have been selected for a free iPhone 13! Claim your prize now.',
                'Monthly newsletter: Check out our latest updates and announcements.',
                'Viagra now available without prescription! Special discount today only.',
                'Board meeting scheduled for next Monday. Agenda has been sent separately.'
            ],
            'target': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
        }
        
        df = pd.DataFrame(email_data)
        df.to_csv('email_spam.csv', index=False)
        print("Email dataset saved as 'email_spam.csv'")
        return df

if __name__ == "__main__":
    # Create sample datasets for testing
    loader = DataLoader()
    
    print("Creating sample datasets...")
    loader.download_sample_dataset()
    loader.create_email_dataset()
    
    print("\nSample datasets created successfully!")
    print("Files created:")
    print("- sample_spam.csv (SMS messages)")
    print("- email_spam.csv (Email messages)")
