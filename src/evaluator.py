"""
Model Evaluation and Visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from wordcloud import WordCloud
import logging
from typing import List, Tuple
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


class SentimentEvaluator:
    """Evaluate sentiment analysis model"""

    def __init__(self, save_dir: str = 'results/plots'):
        """
        Initialize evaluator

        Args:
            save_dir: Directory to save plots
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """
        Calculate evaluation metrics

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='binary'),
            'recall': recall_score(y_true, y_pred, average='binary'),
            'f1_score': f1_score(y_true, y_pred, average='binary')
        }

        logger.info("Evaluation Metrics:")
        for metric, value in metrics.items():
            logger.info(f"{metric}: {value:.4f}")

        return metrics

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             save_name: str = 'confusion_matrix.png'):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)

        filepath = os.path.join(self.save_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Confusion matrix saved to {filepath}")

    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                      save_name: str = 'roc_curve.png'):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(alpha=0.3)

        filepath = os.path.join(self.save_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"ROC curve saved to {filepath}")

        return roc_auc

    def plot_metrics_comparison(self, metrics: dict,
                               save_name: str = 'metrics_comparison.png'):
        """Plot metrics comparison"""
        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())

        plt.figure(figsize=(10, 6))
        bars = plt.bar(metric_names, metric_values, color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12'])

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

        plt.ylim([0, 1.1])
        plt.title('Model Performance Metrics', fontsize=16, fontweight='bold')
        plt.ylabel('Score', fontsize=12)
        plt.xlabel('Metrics', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)

        filepath = os.path.join(self.save_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Metrics comparison saved to {filepath}")

    def plot_sentiment_distribution(self, y_true: np.ndarray, y_pred: np.ndarray,
                                   save_name: str = 'sentiment_distribution.png'):
        """Plot sentiment distribution comparison"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # True distribution
        true_counts = pd.Series(y_true).value_counts().sort_index()
        axes[0].bar(['Negative', 'Positive'], true_counts.values,
                   color=['#e74c3c', '#2ecc71'])
        axes[0].set_title('True Sentiment Distribution', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Count', fontsize=11)
        for i, v in enumerate(true_counts.values):
            axes[0].text(i, v, f'{v:,}', ha='center', va='bottom',
                        fontsize=10, fontweight='bold')

        # Predicted distribution
        pred_counts = pd.Series(y_pred).value_counts().sort_index()
        axes[1].bar(['Negative', 'Positive'], pred_counts.values,
                   color=['#e74c3c', '#2ecc71'])
        axes[1].set_title('Predicted Sentiment Distribution', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Count', fontsize=11)
        for i, v in enumerate(pred_counts.values):
            axes[1].text(i, v, f'{v:,}', ha='center', va='bottom',
                        fontsize=10, fontweight='bold')

        filepath = os.path.join(self.save_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Sentiment distribution saved to {filepath}")

    def generate_wordcloud(self, texts: List[str], sentiments: List[int],
                          save_name_pos: str = 'wordcloud_positive.png',
                          save_name_neg: str = 'wordcloud_negative.png'):
        """Generate word clouds for positive and negative sentiments"""
        positive_texts = ' '.join([text for text, sent in zip(texts, sentiments) if sent == 1])
        negative_texts = ' '.join([text for text, sent in zip(texts, sentiments) if sent == 0])

        # Positive word cloud
        if positive_texts:
            wordcloud_pos = WordCloud(width=800, height=400,
                                     background_color='white',
                                     colormap='Greens').generate(positive_texts)

            plt.figure(figsize=(12, 6))
            plt.imshow(wordcloud_pos, interpolation='bilinear')
            plt.axis('off')
            plt.title('Positive Sentiment Word Cloud', fontsize=16, fontweight='bold', pad=20)

            filepath = os.path.join(self.save_dir, save_name_pos)
            plt.tight_layout()
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Positive word cloud saved to {filepath}")

        # Negative word cloud
        if negative_texts:
            wordcloud_neg = WordCloud(width=800, height=400,
                                     background_color='white',
                                     colormap='Reds').generate(negative_texts)

            plt.figure(figsize=(12, 6))
            plt.imshow(wordcloud_neg, interpolation='bilinear')
            plt.axis('off')
            plt.title('Negative Sentiment Word Cloud', fontsize=16, fontweight='bold', pad=20)

            filepath = os.path.join(self.save_dir, save_name_neg)
            plt.tight_layout()
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Negative word cloud saved to {filepath}")

    def plot_training_summary(self, train_metrics: dict, val_metrics: dict,
                            save_name: str = 'training_summary.png'):
        """Plot training vs validation metrics"""
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        train_values = [train_metrics[m] for m in metrics]
        val_values = [val_metrics[m] for m in metrics]

        x = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 6))
        bars1 = ax.bar(x - width/2, train_values, width, label='Training', color='#3498db')
        bars2 = ax.bar(x + width/2, val_values, width, label='Validation', color='#e74c3c')

        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Training vs Validation Performance', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend(fontsize=11)
        ax.set_ylim([0, 1.1])
        ax.grid(axis='y', alpha=0.3)

        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=9)

        filepath = os.path.join(self.save_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Training summary saved to {filepath}")

    def generate_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                      save_name: str = 'classification_report.txt'):
        """Generate and save classification report"""
        report = classification_report(y_true, y_pred,
                                      target_names=['Negative', 'Positive'])

        filepath = os.path.join(self.save_dir.replace('plots', 'metrics'), save_name)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        with open(filepath, 'w') as f:
            f.write("Classification Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(report)

        logger.info(f"Classification report saved to {filepath}")
        print("\n" + report)

    def plot_prediction_confidence(self, y_true: np.ndarray, y_pred: np.ndarray,
                                  confidence: np.ndarray,
                                  save_name: str = 'confidence_analysis.png'):
        """Plot prediction confidence analysis"""
        correct = (y_true == y_pred)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Overall confidence distribution
        axes[0, 0].hist(confidence, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        axes[0, 0].axvline(confidence.mean(), color='red', linestyle='--', linewidth=2,
                          label=f'Mean: {confidence.mean():.3f}')
        axes[0, 0].set_xlabel('Confidence', fontsize=11)
        axes[0, 0].set_ylabel('Frequency', fontsize=11)
        axes[0, 0].set_title('Overall Confidence Distribution', fontsize=13, fontweight='bold')
        axes[0, 0].legend(fontsize=10)
        axes[0, 0].grid(alpha=0.3)

        # Confidence by correctness
        correct_conf = confidence[correct]
        incorrect_conf = confidence[~correct]

        axes[0, 1].hist(correct_conf, bins=50, alpha=0.6, label='Correct',
                       color='green', edgecolor='black')
        axes[0, 1].hist(incorrect_conf, bins=50, alpha=0.6, label='Incorrect',
                       color='red', edgecolor='black')
        axes[0, 1].set_xlabel('Confidence', fontsize=11)
        axes[0, 1].set_ylabel('Frequency', fontsize=11)
        axes[0, 1].set_title('Confidence by Prediction Correctness', fontsize=13, fontweight='bold')
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(alpha=0.3)

        # Box plot by sentiment
        df_temp = pd.DataFrame({
            'confidence': confidence,
            'predicted': y_pred
        })
        df_temp.boxplot(column='confidence', by='predicted', ax=axes[1, 0])
        axes[1, 0].set_xlabel('Predicted Sentiment', fontsize=11)
        axes[1, 0].set_ylabel('Confidence', fontsize=11)
        axes[1, 0].set_title('Confidence by Predicted Sentiment', fontsize=13, fontweight='bold')
        axes[1, 0].set_xticklabels(['Negative', 'Positive'])
        plt.sca(axes[1, 0])
        plt.xticks(rotation=0)

        # Confidence vs Accuracy
        confidence_bins = pd.cut(confidence, bins=10)
        df_temp['confidence_bins'] = confidence_bins
        df_temp['correct'] = correct
        accuracy_by_conf = df_temp.groupby('confidence_bins')['correct'].mean()
        bin_centers = [(interval.left + interval.right) / 2 for interval in accuracy_by_conf.index]

        axes[1, 1].plot(bin_centers, accuracy_by_conf.values, marker='o',
                       linewidth=2, markersize=8, color='purple')
        axes[1, 1].set_xlabel('Confidence Level', fontsize=11)
        axes[1, 1].set_ylabel('Accuracy', fontsize=11)
        axes[1, 1].set_title('Accuracy vs Confidence Level', fontsize=13, fontweight='bold')
        axes[1, 1].set_ylim([0, 1.1])
        axes[1, 1].grid(alpha=0.3)

        filepath = os.path.join(self.save_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Confidence analysis saved to {filepath}")

    def plot_error_analysis(self, y_true: np.ndarray, y_pred: np.ndarray,
                           save_name: str = 'error_analysis.png'):
        """Plot error analysis"""
        # Calculate error types
        fp = ((y_true == 0) & (y_pred == 1)).sum()  # False Positives
        fn = ((y_true == 1) & (y_pred == 0)).sum()  # False Negatives
        tp = ((y_true == 1) & (y_pred == 1)).sum()  # True Positives
        tn = ((y_true == 0) & (y_pred == 0)).sum()  # True Negatives

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Error types
        error_data = pd.DataFrame({
            'Type': ['False Positive', 'False Negative'],
            'Count': [fp, fn]
        })

        bars = axes[0].bar(error_data['Type'], error_data['Count'],
                          color=['#e74c3c', '#3498db'], alpha=0.8)

        for bar in bars:
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height):,}',
                        ha='center', va='bottom', fontsize=12, fontweight='bold')

        axes[0].set_ylabel('Count', fontsize=12)
        axes[0].set_title('Error Type Distribution', fontsize=14, fontweight='bold')
        axes[0].grid(axis='y', alpha=0.3)

        # All classifications
        all_data = pd.DataFrame({
            'Type': ['True Negative', 'False Positive', 'False Negative', 'True Positive'],
            'Count': [tn, fp, fn, tp],
            'Color': ['#2ecc71', '#e74c3c', '#3498db', '#f39c12']
        })

        bars = axes[1].bar(all_data['Type'], all_data['Count'],
                          color=all_data['Color'], alpha=0.8)

        for bar in bars:
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height):,}',
                        ha='center', va='bottom', fontsize=11, fontweight='bold')

        axes[1].set_ylabel('Count', fontsize=12)
        axes[1].set_title('All Classification Types', fontsize=14, fontweight='bold')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].grid(axis='y', alpha=0.3)

        filepath = os.path.join(self.save_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Error analysis saved to {filepath}")

    def save_metrics_json(self, metrics: dict, filename: str = 'metrics.json'):
        import json

        filepath = os.path.join(self.save_dir.replace('plots', 'metrics'), filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=4)

        logger.info(f"Metrics saved to {filepath}")