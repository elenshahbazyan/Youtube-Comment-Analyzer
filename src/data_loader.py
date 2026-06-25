"""
Data Loader for Sentiment140 Dataset - FIXED VERSION
"""

import pandas as pd
import numpy as np
from typing import Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Sentiment140Loader:
    """Load and prepare Sentiment140 dataset"""

    def __init__(self, filepath: str):
        """
        Initialize data loader

        Args:
            filepath: Path to the Sentiment140 CSV file
        """
        self.filepath = filepath
        self.df = None

    def load_data(self, sample_size: int = None, balanced: bool = True) -> pd.DataFrame:
        """
        Load Sentiment140 dataset with proper balanced sampling

        The dataset has 6 columns:
        0 - polarity (0 = negative, 4 = positive)
        1 - id
        2 - date
        3 - query
        4 - user
        5 - text

        IMPORTANT: Sentiment140 dataset is organized as:
        - First ~800,000 rows: negative tweets (polarity=0)
        - Last ~800,000 rows: positive tweets (polarity=4)

        Args:
            sample_size: Number of samples to load (None for all)
            balanced: If True, load equal numbers from both classes

        Returns:
            DataFrame with tweets and sentiments
        """
        logger.info(f"Loading data from {self.filepath}")

        column_names = ['polarity', 'id', 'date', 'query', 'user', 'text']

        try:
            if sample_size is None:
                # Load entire dataset
                logger.info("Loading entire dataset...")
                self.df = pd.read_csv(
                    self.filepath,
                    encoding='latin-1',
                    names=column_names
                )
            elif balanced:
                # Load balanced sample: half negative, half positive
                logger.info(f"Loading {sample_size} balanced samples...")

                neg_size = sample_size // 2
                pos_size = sample_size - neg_size

                # Load negative samples from beginning
                logger.info(f"Loading {neg_size} negative samples from beginning...")
                df_neg = pd.read_csv(
                    self.filepath,
                    encoding='latin-1',
                    names=column_names,
                    nrows=neg_size
                )

                # Count total rows
                logger.info("Counting total rows...")
                with open(self.filepath, 'r', encoding='latin-1') as f:
                    total_rows = sum(1 for _ in f)

                logger.info(f"Total rows in dataset: {total_rows:,}")

                # Load positive samples from end
                logger.info(f"Loading {pos_size} positive samples from end...")
                skip_rows = max(1, total_rows - pos_size)
                df_pos = pd.read_csv(
                    self.filepath,
                    encoding='latin-1',
                    names=column_names,
                    skiprows=range(1, skip_rows)
                )

                # Combine both
                self.df = pd.concat([df_neg, df_pos], ignore_index=True)

                logger.info(f"Loaded {len(df_neg)} negative + {len(df_pos)} positive = {len(self.df)} total samples")
            else:
                # Load first N rows (will be all/mostly negative)
                logger.info(f"Loading first {sample_size} rows (unbalanced)...")
                self.df = pd.read_csv(
                    self.filepath,
                    encoding='latin-1',
                    names=column_names,
                    nrows=sample_size
                )

            logger.info(f"Raw polarity distribution:\n{self.df['polarity'].value_counts().sort_index()}")

            # Convert polarity to binary (0: negative, 1: positive)
            self.df['sentiment'] = self.df['polarity'].map({0: 0, 4: 1})

            # Check for unmapped values
            unmapped = self.df['sentiment'].isna().sum()
            if unmapped > 0:
                logger.warning(f"Found {unmapped} rows with unexpected polarity values")
                logger.warning(f"Unique polarity values: {self.df['polarity'].unique()}")
                self.df = self.df.dropna(subset=['sentiment'])
                logger.info(f"Dropped unmapped rows. Remaining: {len(self.df)}")

            # Convert to int
            self.df['sentiment'] = self.df['sentiment'].astype(int)

            # Keep only text and sentiment
            self.df = self.df[['text', 'sentiment']]

            # Verify both classes exist
            sentiment_counts = self.df['sentiment'].value_counts().sort_index()
            logger.info(f"Final sentiment distribution:\n{sentiment_counts}")

            if len(sentiment_counts) < 2:
                raise ValueError(
                    f"Only {len(sentiment_counts)} class(es) found! "
                    f"Dataset must have both positive and negative samples. "
                    f"Distribution: {sentiment_counts.to_dict()}"
                )

            return self.df

        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise

    def split_data(self, train_ratio: float = 0.7, val_ratio: float = 0.15) -> Tuple:
        """
        Split data into train, validation, and test sets

        Args:
            train_ratio: Ratio of training data
            val_ratio: Ratio of validation data

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        # Shuffle data
        df_shuffled = self.df.sample(frac=1, random_state=42).reset_index(drop=True)

        n = len(df_shuffled)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_df = df_shuffled[:train_end]
        val_df = df_shuffled[train_end:val_end]
        test_df = df_shuffled[val_end:]

        logger.info(f"Train size: {len(train_df)} ({len(train_df)/n*100:.1f}%)")
        logger.info(f"Validation size: {len(val_df)} ({len(val_df)/n*100:.1f}%)")
        logger.info(f"Test size: {len(test_df)} ({len(test_df)/n*100:.1f}%)")

        # Verify each split has both classes
        for name, split_df in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
            counts = split_df['sentiment'].value_counts()
            if len(counts) < 2:
                logger.warning(f"{name} split only has {len(counts)} class(es)!")

        return train_df, val_df, test_df

    def get_statistics(self) -> dict:
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        stats = {
            'total_tweets': len(self.df),
            'positive_tweets': (self.df['sentiment'] == 1).sum(),
            'negative_tweets': (self.df['sentiment'] == 0).sum(),
            'avg_length': self.df['text'].str.len().mean(),
            'max_length': self.df['text'].str.len().max(),
            'min_length': self.df['text'].str.len().min()
        }

        return stats