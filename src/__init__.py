"""
Sentiment Analysis Project Structure Setup
Run this script to create the complete project structure
"""

import os


def create_project_structure():
    """Create the complete project directory structure"""

    # Define directory structure
    directories = [
        'data/raw',
        'data/processed',
        'data/models',
        'src',
        'notebooks',
        'results/plots',
        'results/metrics',
        'logs'
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created: {directory}/")

    # Create __init__.py files for src package
    with open('src/__init__.py', 'w') as f:
        f.write('"""Sentiment Analysis Package"""\n')

    print("\n✓ Project structure created successfully!")
    print("\nProject Structure:")
    print("""
    sentiment_analysis_project/
    ├── data/
    │   ├── raw/              # Original dataset
    │   ├── processed/        # Preprocessed data
    │   └── models/           # Saved HMM models
    ├── src/
    │   ├── __init__.py
    │   ├── data_loader.py    # Load and prepare dataset
    │   ├── preprocessor.py   # Text preprocessing
    │   ├── hmm_model.py      # HMM implementation
    │   ├── trainer.py        # Training pipeline
    │   └── evaluator.py      # Evaluation metrics
    ├── notebooks/
    │   ├── 01_data_exploration.ipynb
    │   ├── 02_preprocessing.ipynb
    │   ├── 03_hmm_training.ipynb
    │   └── 04_evaluation_visualization.ipynb
    ├── results/
    │   ├── plots/            # Visualization outputs
    │   └── metrics/          # Performance metrics
    ├── logs/                 # Training logs
    ├── main.py               # Main execution script
    └── requirements.txt      # Dependencies
    """)


if __name__ == "__main__":
    create_project_structure()