"""
Main Training Script for Sentiment Analysis with HMM - FIXED VERSION
"""

import sys
import os

sys.path.append('src')

from src.data_loader import Sentiment140Loader
from src.preprocessor import TextPreprocessor
from src.hmm_model import SentimentHMM
from src.evaluator import SentimentEvaluator
import pandas as pd
import numpy as np
import logging
import time

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main():
    """Main training pipeline"""

    print("=" * 80)
    print("SENTIMENT ANALYSIS WITH HIDDEN MARKOV MODEL")
    print("=" * 80)

    # Configuration
    DATA_PATH = 'data/raw/training.1600000.processed.noemoticon.csv'

    # FULL DATASET TRAINING FOR MAXIMUM ACCURACY
    SAMPLE_SIZE = None  # None = use all 1.6M tweets
    N_COMPONENTS = 15  # More hidden states for full dataset
    MAX_FEATURES = 10000  # Larger vocabulary for better accuracy

    # For testing, use smaller values:
    # SAMPLE_SIZE = 50000
    # N_COMPONENTS = 10
    # MAX_FEATURES = 5000

    logger.info("Starting sentiment analysis pipeline...")
    logger.info(f"Configuration:")
    logger.info(f"  Sample size: {'FULL DATASET (1.6M)' if SAMPLE_SIZE is None else f'{SAMPLE_SIZE:,}'}")
    logger.info(f"  HMM components: {N_COMPONENTS}")
    logger.info(f"  Max features: {MAX_FEATURES}")

    # Step 1: Load Data with BALANCED sampling
    print("\n[1/6] Loading dataset...")
    print("⚠️  WARNING: Full dataset loading takes 5-10 minutes and requires 16GB+ RAM")
    print("    For testing, set SAMPLE_SIZE=50000 in main.py")

    loader = Sentiment140Loader(DATA_PATH)
    df = loader.load_data(sample_size=SAMPLE_SIZE, balanced=True)  # ← CRITICAL: balanced=True

    # Verify both classes exist
    sentiment_counts = df['sentiment'].value_counts()
    print(f"\n✓ Loaded {len(df):,} tweets")
    print(f"  Negative: {sentiment_counts.get(0, 0):,}")
    print(f"  Positive: {sentiment_counts.get(1, 0):,}")

    if len(sentiment_counts) < 2:
        print("\n ERROR: Only one sentiment class found!")
        print("Please check your data loading.")
        return

    # Get statistics
    stats = loader.get_statistics()
    print(f"\nDataset Statistics:")
    print(f"  Total tweets: {stats['total_tweets']:,}")
    print(f"  Positive: {stats['positive_tweets']:,}")
    print(f"  Negative: {stats['negative_tweets']:,}")
    print(f"  Avg length: {stats['avg_length']:.1f} characters")

    # Step 2: Split Data
    print("\n[2/6] Splitting data...")
    train_df, val_df, test_df = loader.split_data()

    # Step 3: Preprocess Text
    print("\n[3/6] Preprocessing text...")
    preprocessor = TextPreprocessor(remove_stopwords=True, use_lemmatization=True)

    start_time = time.time()
    train_df['processed_text'] = preprocessor.preprocess_batch(
        train_df['text'].tolist(), verbose=True
    )
    val_df['processed_text'] = preprocessor.preprocess_batch(
        val_df['text'].tolist(), verbose=False
    )
    test_df['processed_text'] = preprocessor.preprocess_batch(
        test_df['text'].tolist(), verbose=False
    )
    preprocessing_time = time.time() - start_time
    print(f"Preprocessing completed in {preprocessing_time:.2f} seconds")

    # Save preprocessed data
    os.makedirs('data/processed', exist_ok=True)
    train_df.to_csv('data/processed/train_processed.csv', index=False)
    val_df.to_csv('data/processed/val_processed.csv', index=False)
    test_df.to_csv('data/processed/test_processed.csv', index=False)
    logger.info("Preprocessed data saved")

    # Step 4: Train HMM Model
    print("\n[4/6] Training HMM model...")
    model = SentimentHMM(
        n_components=N_COMPONENTS,
        vectorizer_type='tfidf',
        max_features=5000
    )

    start_time = time.time()
    model.train(
        train_df['processed_text'].tolist(),
        train_df['sentiment'].tolist()
    )
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds")

    # Save model
    os.makedirs('data/models', exist_ok=True)
    model.save_model('data/models/hmm_sentiment_model.pkl')

    # Step 5: Evaluate Model
    print("\n[5/6] Evaluating model...")
    evaluator = SentimentEvaluator()

    # Evaluate on training set
    print("\nTraining Set Performance:")
    train_pred = model.predict(train_df['processed_text'].tolist())
    train_proba = model.predict_proba(train_df['processed_text'].tolist())
    train_metrics = evaluator.calculate_metrics(
        train_df['sentiment'].values,
        train_pred
    )

    # Evaluate on validation set
    print("\nValidation Set Performance:")
    val_pred = model.predict(val_df['processed_text'].tolist())
    val_proba = model.predict_proba(val_df['processed_text'].tolist())
    val_metrics = evaluator.calculate_metrics(
        val_df['sentiment'].values,
        val_pred
    )

    # Evaluate on test set
    print("\nTest Set Performance:")
    test_pred = model.predict(test_df['processed_text'].tolist())
    test_proba = model.predict_proba(test_df['processed_text'].tolist())
    test_metrics = evaluator.calculate_metrics(
        test_df['sentiment'].values,
        test_pred
    )

    # Step 6: Generate Visualizations
    print("\n[6/6] Generating visualizations...")

    # Confusion Matrix
    evaluator.plot_confusion_matrix(
        test_df['sentiment'].values,
        test_pred,
        save_name='confusion_matrix_test.png'
    )

    # ROC Curve
    test_auc = evaluator.plot_roc_curve(
        test_df['sentiment'].values,
        test_proba,
        save_name='roc_curve_test.png'
    )

    # Metrics Comparison
    evaluator.plot_metrics_comparison(
        test_metrics,
        save_name='test_metrics.png'
    )

    # Training Summary
    evaluator.plot_training_summary(
        train_metrics,
        val_metrics,
        save_name='train_val_comparison.png'
    )

    # Sentiment Distribution
    evaluator.plot_sentiment_distribution(
        test_df['sentiment'].values,
        test_pred,
        save_name='sentiment_distribution_test.png'
    )

    # Word Clouds (use sample for faster generation)
    sample_size_wc = min(5000, len(test_df))
    sample_indices = np.random.choice(len(test_df), sample_size_wc, replace=False)
    evaluator.generate_wordcloud(
        test_df['processed_text'].iloc[sample_indices].tolist(),
        test_df['sentiment'].iloc[sample_indices].tolist()
    )

    # Classification Report
    evaluator.generate_classification_report(
        test_df['sentiment'].values,
        test_pred
    )

    # Final Summary
    print("\n" + "=" * 80)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print(f"\nFinal Test Results:")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1-Score:  {test_metrics['f1_score']:.4f}")
    print(f"  AUC:       {test_auc:.4f}")
    print(f"\nModel saved to: data/models/hmm_sentiment_model.pkl")
    print(f"Visualizations saved to: results/plots/")
    print("=" * 80)


if __name__ == "__main__":
    main()