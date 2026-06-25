"""
Script to create all fixed Jupyter notebooks
Run this to generate the corrected notebook files
"""

import json
import os

def create_notebook_01():
    """Create 01_data_exploration.ipynb"""

    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# Data Exploration - Sentiment140 Dataset (FIXED)\n",
                          "This notebook explores the Sentiment140 dataset with CORRECT balanced loading."]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import sys\n",
                    "sys.path.append('../src')\n",
                    "\n",
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "from data_loader import Sentiment140Loader\n",
                    "\n",
                    "sns.set_style('whitegrid')\n",
                    "plt.rcParams['figure.figsize'] = (12, 6)\n",
                    "%matplotlib inline"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 1. Load Dataset with Balanced Sampling"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "DATA_PATH = '../data/raw/training.1600000.processed.noemoticon.csv'\n",
                    "SAMPLE_SIZE = 50000\n",
                    "\n",
                    "loader = Sentiment140Loader(DATA_PATH)\n",
                    "df = loader.load_data(sample_size=SAMPLE_SIZE, balanced=True)\n",
                    "\n",
                    "print(f\"Dataset shape: {df.shape}\")\n",
                    "print(f\"\\nSentiment distribution:\")\n",
                    "print(df['sentiment'].value_counts())\n",
                    "df.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 2. Verify Both Classes Exist"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "sentiment_counts = df['sentiment'].value_counts()\n",
                    "print(f\"Negative (0): {sentiment_counts.get(0, 0):,}\")\n",
                    "print(f\"Positive (1): {sentiment_counts.get(1, 0):,}\")\n",
                    "\n",
                    "if len(sentiment_counts) == 2:\n",
                    "    print(\"\\n✓ SUCCESS: Both sentiment classes are present!\")\n",
                    "else:\n",
                    "    print(\"\\n❌ ERROR: Missing sentiment class!\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 3. Dataset Statistics"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "stats = loader.get_statistics()\n",
                    "\n",
                    "print(\"Dataset Statistics:\")\n",
                    "print(\"=\"*50)\n",
                    "for key, value in stats.items():\n",
                    "    print(f\"{key:20}: {value:,.2f}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 4. Sentiment Distribution Visualization"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, ax = plt.subplots(figsize=(10, 6))\n",
                    "bars = ax.bar(['Negative (0)', 'Positive (1)'], sentiment_counts.values, \n",
                    "              color=['#e74c3c', '#2ecc71'], alpha=0.8)\n",
                    "\n",
                    "for bar in bars:\n",
                    "    height = bar.get_height()\n",
                    "    ax.text(bar.get_x() + bar.get_width()/2., height,\n",
                    "            f'{int(height):,}\\\\n({height/len(df)*100:.1f}%)',\n",
                    "            ha='center', va='bottom', fontsize=12, fontweight='bold')\n",
                    "\n",
                    "ax.set_ylabel('Count', fontsize=12)\n",
                    "ax.set_title('Sentiment Distribution', fontsize=16, fontweight='bold')\n",
                    "ax.grid(axis='y', alpha=0.3)\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 5. Sample Tweets from Each Class"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "print(\"Sample NEGATIVE Tweets:\")\n",
                    "print(\"=\"*80)\n",
                    "for i, tweet in enumerate(df[df['sentiment'] == 0]['text'].head(5), 1):\n",
                    "    print(f\"{i}. {tweet}\\\\n\")\n",
                    "\n",
                    "print(\"\\\\nSample POSITIVE Tweets:\")\n",
                    "print(\"=\"*80)\n",
                    "for i, tweet in enumerate(df[df['sentiment'] == 1]['text'].head(5), 1):\n",
                    "    print(f\"{i}. {tweet}\\\\n\")"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    os.makedirs('notebooks', exist_ok=True)
    with open('notebooks/01_data_exploration_FIXED.ipynb', 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2)

    print("✓ Created: notebooks/01_data_exploration_FIXED.ipynb")


def create_notebook_02():
    """Create 02_preprocessing.ipynb"""

    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# Text Preprocessing (FIXED)\n",
                          "This notebook demonstrates preprocessing with CORRECT balanced data loading."]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import sys\n",
                    "sys.path.append('../src')\n",
                    "\n",
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "from data_loader import Sentiment140Loader\n",
                    "from preprocessor import TextPreprocessor\n",
                    "from collections import Counter\n",
                    "import time\n",
                    "\n",
                    "sns.set_style('whitegrid')\n",
                    "%matplotlib inline"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 1. Load Data with Balanced Sampling"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "DATA_PATH = '../data/raw/training.1600000.processed.noemoticon.csv'\n",
                    "SAMPLE_SIZE = 10000\n",
                    "\n",
                    "loader = Sentiment140Loader(DATA_PATH)\n",
                    "df = loader.load_data(sample_size=SAMPLE_SIZE, balanced=True)\n",
                    "\n",
                    "print(f\"Loaded {len(df)} tweets\")\n",
                    "print(f\"\\\\nSentiment distribution:\")\n",
                    "print(df['sentiment'].value_counts())\n",
                    "df.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 2. Initialize Preprocessor"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "preprocessor = TextPreprocessor(\n",
                    "    remove_stopwords=True,\n",
                    "    use_lemmatization=True\n",
                    ")\n",
                    "\n",
                    "print(\"Preprocessor initialized\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 3. Preprocess All Text"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "print(\"Preprocessing...\")\n",
                    "start_time = time.time()\n",
                    "\n",
                    "df['processed_text'] = preprocessor.preprocess_batch(\n",
                    "    df['text'].tolist(),\n",
                    "    verbose=True\n",
                    ")\n",
                    "\n",
                    "preprocessing_time = time.time() - start_time\n",
                    "print(f\"\\\\nCompleted in {preprocessing_time:.2f} seconds\")\n",
                    "print(f\"Average: {preprocessing_time/len(df)*1000:.2f} ms per tweet\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 4. Analyze Vocabulary by Sentiment"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "pos_texts = df[df['sentiment'] == 1]['processed_text'].tolist()\n",
                    "neg_texts = df[df['sentiment'] == 0]['processed_text'].tolist()\n",
                    "\n",
                    "pos_words = []\n",
                    "neg_words = []\n",
                    "\n",
                    "for text in pos_texts:\n",
                    "    if text:\n",
                    "        pos_words.extend(text.split())\n",
                    "\n",
                    "for text in neg_texts:\n",
                    "    if text:\n",
                    "        neg_words.extend(text.split())\n",
                    "\n",
                    "print(f\"Positive vocabulary: {len(set(pos_words)):,} unique words\")\n",
                    "print(f\"Negative vocabulary: {len(set(neg_words)):,} unique words\")\n",
                    "\n",
                    "print(f\"\\\\nTop 10 positive words:\")\n",
                    "print(Counter(pos_words).most_common(10))\n",
                    "\n",
                    "print(f\"\\\\nTop 10 negative words:\")\n",
                    "print(Counter(neg_words).most_common(10))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 5. Save Preprocessed Data"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "output_path = '../data/processed/preprocessed_sample.csv'\n",
                    "df[['text', 'processed_text', 'sentiment']].to_csv(output_path, index=False)\n",
                    "print(f\"✓ Saved to: {output_path}\")"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    with open('notebooks/02_preprocessing_FIXED.ipynb', 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2)

    print("✓ Created: notebooks/02_preprocessing_FIXED.ipynb")


def create_notebook_03():
    """Create 03_hmm_training.ipynb"""

    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# HMM Model Training (FIXED)\n",
                          "This notebook trains HMM with CORRECT balanced data."]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import sys\n",
                    "sys.path.append('../src')\n",
                    "\n",
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "from data_loader import Sentiment140Loader\n",
                    "from preprocessor import TextPreprocessor\n",
                    "from hmm_model import SentimentHMM\n",
                    "import time\n",
                    "\n",
                    "%matplotlib inline"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 1. Load and Prepare Data"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "DATA_PATH = '../data/raw/training.1600000.processed.noemoticon.csv'\n",
                    "SAMPLE_SIZE = 50000\n",
                    "\n",
                    "loader = Sentiment140Loader(DATA_PATH)\n",
                    "df = loader.load_data(sample_size=SAMPLE_SIZE, balanced=True)\n",
                    "\n",
                    "print(f\"Loaded {len(df):,} tweets\")\n",
                    "print(f\"\\\\nSentiment distribution:\")\n",
                    "print(df['sentiment'].value_counts())"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "train_df, val_df, test_df = loader.split_data()\n",
                    "print(f\"Train: {len(train_df):,}\")\n",
                    "print(f\"Val: {len(val_df):,}\")\n",
                    "print(f\"Test: {len(test_df):,}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 2. Preprocess"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "preprocessor = TextPreprocessor()\n",
                    "\n",
                    "print(\"Preprocessing...\")\n",
                    "train_df['processed_text'] = preprocessor.preprocess_batch(train_df['text'].tolist())\n",
                    "val_df['processed_text'] = preprocessor.preprocess_batch(val_df['text'].tolist(), verbose=False)\n",
                    "test_df['processed_text'] = preprocessor.preprocess_batch(test_df['text'].tolist(), verbose=False)\n",
                    "print(\"✓ Done\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 3. Train HMM"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "model = SentimentHMM(n_components=10, max_features=5000)\n",
                    "\n",
                    "start = time.time()\n",
                    "model.train(train_df['processed_text'].tolist(), train_df['sentiment'].tolist())\n",
                    "training_time = time.time() - start\n",
                    "\n",
                    "print(f\"\\\\n✓ Training completed in {training_time:.2f} seconds\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 4. Evaluate"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from sklearn.metrics import accuracy_score, classification_report\n",
                    "\n",
                    "test_pred = model.predict(test_df['processed_text'].tolist())\n",
                    "accuracy = accuracy_score(test_df['sentiment'], test_pred)\n",
                    "\n",
                    "print(f\"Test Accuracy: {accuracy:.4f}\")\n",
                    "print(\"\\\\n\" + classification_report(test_df['sentiment'], test_pred))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 5. Save Model"]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "model.save_model('../data/models/hmm_sentiment_model.pkl')\n",
                    "print(\"✓ Model saved\")"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    with open('notebooks/03_hmm_training_FIXED.ipynb', 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2)

    print("✓ Created: notebooks/03_hmm_training_FIXED.ipynb")


if __name__ == "__main__":
    print("Creating fixed Jupyter notebooks...")
    print("=" * 60)

    create_notebook_01()
    create_notebook_02()
    create_notebook_03()

    print("=" * 60)
    print("✓ All notebooks created successfully!")
    print("\nYou now have:")
    print("  - notebooks/01_data_exploration_FIXED.ipynb")
    print("  - notebooks/02_preprocessing_FIXED.ipynb")
    print("  - notebooks/03_hmm_training_FIXED.ipynb")
    print("  - notebooks/04_visualizations.ipynb (already created as artifact)")
    print("\nThese notebooks use the corrected data_loader with balanced=True")