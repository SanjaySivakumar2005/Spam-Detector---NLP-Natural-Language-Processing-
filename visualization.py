import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, auc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Optional wordcloud import
try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False
    print("Warning: wordcloud module not available. Word cloud visualizations will be disabled.")

class SpamVisualizer:
    """Class for creating visualizations for spam detection analysis"""
    
    def __init__(self):
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_class_distribution(self, df, target_col='target'):
        """Plot the distribution of spam vs ham messages"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Count plot
        class_counts = df[target_col].value_counts()
        labels = ['Ham', 'Spam']
        colors = ['#2ecc71', '#e74c3c']
        
        ax1.bar(labels, class_counts.values, color=colors)
        ax1.set_title('Class Distribution')
        ax1.set_ylabel('Count')
        
        # Add count labels on bars
        for i, v in enumerate(class_counts.values):
            ax1.text(i, v + 0.01 * max(class_counts.values), str(v), 
                    ha='center', va='bottom', fontweight='bold')
        
        # Pie chart
        ax2.pie(class_counts.values, labels=labels, colors=colors, autopct='%1.1f%%',
                startangle=90, explode=(0.05, 0.05))
        ax2.set_title('Class Distribution (Percentage)')
        
        plt.tight_layout()
        plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_message_length_distribution(self, df, text_col='text', target_col='target'):
        """Plot message length distribution for spam and ham"""
        df['message_length'] = df[text_col].str.len()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Histogram
        for label, color in zip([0, 1], ['#2ecc71', '#e74c3c']):
            subset = df[df[target_col] == label]
            ax1.hist(subset['message_length'], bins=50, alpha=0.7, 
                    label='Ham' if label == 0 else 'Spam', color=color, density=True)
        
        ax1.set_xlabel('Message Length')
        ax1.set_ylabel('Density')
        ax1.set_title('Message Length Distribution')
        ax1.legend()
        
        # Box plot
        sns.boxplot(data=df, x=target_col, y='message_length', ax=ax2)
        ax2.set_xlabel('Class')
        ax2.set_ylabel('Message Length')
        ax2.set_title('Message Length by Class')
        ax2.set_xticklabels(['Ham', 'Spam'])
        
        plt.tight_layout()
        plt.savefig('message_length_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_word_clouds(self, df, text_col='text', target_col='target'):
        """Create word clouds for spam and ham messages"""
        if not WORDCLOUD_AVAILABLE:
            print("WordCloud module not available. Skipping word cloud generation.")
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Ham word cloud
        ham_text = ' '.join(df[df[target_col] == 0][text_col])
        ham_wordcloud = WordCloud(width=400, height=300, background_color='white',
                                 colormap='Greens', max_words=100).generate(ham_text)
        
        ax1.imshow(ham_wordcloud, interpolation='bilinear')
        ax1.set_title('Ham Messages Word Cloud', fontsize=16, fontweight='bold')
        ax1.axis('off')
        
        # Spam word cloud
        spam_text = ' '.join(df[df[target_col] == 1][text_col])
        spam_wordcloud = WordCloud(width=400, height=300, background_color='white',
                                  colormap='Reds', max_words=100).generate(spam_text)
        
        ax2.imshow(spam_wordcloud, interpolation='bilinear')
        ax2.set_title('Spam Messages Word Cloud', fontsize=16, fontweight='bold')
        ax2.axis('off')
        
        plt.tight_layout()
        plt.savefig('word_clouds.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_model_comparison(self, metrics_dict):
        """Plot model performance comparison"""
        models = list(metrics_dict.keys())
        metrics = list(metrics_dict[models[0]].keys())
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, metric in enumerate(metrics):
            values = [metrics_dict[model][metric] for model in models]
            bars = axes[i].bar(models, values, color=['#3498db', '#e74c3c'])
            axes[i].set_title(f'{metric.upper()} Comparison')
            axes[i].set_ylabel(metric.upper())
            axes[i].set_ylim(0, 1)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrices(self, y_true, y_pred_nb, y_pred_lr):
        """Plot confusion matrices for both models"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Naive Bayes confusion matrix
        from sklearn.metrics import confusion_matrix
        cm_nb = confusion_matrix(y_true, y_pred_nb)
        sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Blues', ax=ax1,
                   xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
        ax1.set_title('Naive Bayes Confusion Matrix')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('Actual')
        
        # Logistic Regression confusion matrix
        cm_lr = confusion_matrix(y_true, y_pred_lr)
        sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=ax2,
                   xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
        ax2.set_title('Logistic Regression Confusion Matrix')
        ax2.set_xlabel('Predicted')
        ax2.set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curves(self, y_true, y_proba_nb, y_proba_lr):
        """Plot ROC curves for both models"""
        from sklearn.metrics import roc_curve, auc
        
        fpr_nb, tpr_nb, _ = roc_curve(y_true, y_proba_nb[:, 1])
        roc_auc_nb = auc(fpr_nb, tpr_nb)
        
        fpr_lr, tpr_lr, _ = roc_curve(y_true, y_proba_lr[:, 1])
        roc_auc_lr = auc(fpr_lr, tpr_lr)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr_nb, tpr_nb, color='blue', lw=2, 
                label=f'Naive Bayes (AUC = {roc_auc_nb:.2f})')
        plt.plot(fpr_lr, tpr_lr, color='red', lw=2,
                label=f'Logistic Regression (AUC = {roc_auc_lr:.2f})')
        
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curves')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self, vectorizer, model, model_name, top_n=20):
        """Plot top features for a given model"""
        if hasattr(model, 'coef_'):
            # For Logistic Regression
            coefficients = model.coef_[0]
        elif hasattr(model, 'feature_log_prob_'):
            # For Naive Bayes
            coefficients = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        else:
            print(f"Feature importance not available for {model_name}")
            return
        
        feature_names = vectorizer.get_feature_names_out()
        
        # Create DataFrame of features and their importance
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': coefficients
        })
        
        # Get top positive and negative features
        top_positive = feature_importance.nlargest(top_n//2, 'importance')
        top_negative = feature_importance.nsmallest(top_n//2, 'importance')
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Top spam indicators (positive importance)
        sns.barplot(data=top_positive, x='importance', y='feature', ax=ax1, palette='Reds_r')
        ax1.set_title(f'Top Spam Indicators - {model_name}')
        ax1.set_xlabel('Importance Score')
        
        # Top ham indicators (negative importance)
        sns.barplot(data=top_negative, x='importance', y='feature', ax=ax2, palette='Greens_r')
        ax2.set_title(f'Top Ham Indicators - {model_name}')
        ax2.set_xlabel('Importance Score')
        
        plt.tight_layout()
        plt.savefig(f'feature_importance_{model_name.lower().replace(" ", "_")}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()

if __name__ == "__main__":
    # Example usage
    print("SpamVisualizer class loaded successfully!")
    print("Use this class to create various visualizations for your spam detection analysis.")
