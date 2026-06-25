
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import logging
from typing import List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except:
    pass


class TextPreprocessor:
    """Preprocess tweets for sentiment analysis"""

    def __init__(self, remove_stopwords: bool = True, use_lemmatization: bool = True):
        """
        Initialize preprocessor

        Args:
            remove_stopwords: Whether to remove stopwords
            use_lemmatization: Whether to use lemmatization
        """
        self.remove_stopwords = remove_stopwords
        self.use_lemmatization = use_lemmatization

        if remove_stopwords:
            self.stop_words = set(stopwords.words('english'))
            # Keep sentiment-bearing words
            self.stop_words -= {'not', 'no', 'never', 'very', 'too', 'most', 'but', 'however'}

        if use_lemmatization:
            self.lemmatizer = WordNetLemmatizer()

    def clean_tweet(self, text: str) -> str:
        """
        Clean a single tweet

        Args:
            text: Raw tweet text

        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        # Remove user mentions
        text = re.sub(r'@\w+', '', text)

        # Remove hashtags (keep the text)
        text = re.sub(r'#', '', text)

        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Remove extra whitespace
        text = ' '.join(text.split())

        return text

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text

        Args:
            text: Cleaned text

        Returns:
            List of tokens
        """
        if not text:
            return []

        try:
            tokens = word_tokenize(text)
        except:
            # Fallback to simple split if tokenization fails
            tokens = text.split()

        return tokens

    def remove_stopwords_from_tokens(self, tokens: List[str]) -> List[str]:
        """Remove stopwords from token list"""
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]
        return tokens

    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """Lemmatize tokens"""
        if self.use_lemmatization:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        return tokens

    def preprocess(self, text: str) -> str:
        """
        Complete preprocessing pipeline

        Args:
            text: Raw tweet text

        Returns:
            Preprocessed text as string
        """
        # Clean
        text = self.clean_tweet(text)

        if not text:
            return ""

        # Tokenize
        tokens = self.tokenize(text)

        # Remove stopwords
        tokens = self.remove_stopwords_from_tokens(tokens)

        # Lemmatize
        tokens = self.lemmatize_tokens(tokens)

        # Filter out very short tokens
        tokens = [t for t in tokens if len(t) > 2]

        return ' '.join(tokens)

    def preprocess_batch(self, texts: List[str], verbose: bool = True) -> List[str]:
        """
        Preprocess a batch of texts

        Args:
            texts: List of raw texts
            verbose: Show progress

        Returns:
            List of preprocessed texts
        """
        if verbose:
            from tqdm import tqdm
            logger.info(f"Preprocessing {len(texts)} texts...")
            return [self.preprocess(text) for text in tqdm(texts, desc="Preprocessing")]
        else:
            return [self.preprocess(text) for text in texts]

    def get_vocabulary(self, texts: List[str]) -> set:
        """Get vocabulary from texts"""
        vocab = set()
        for text in texts:
            if text:
                vocab.update(text.split())
        return vocab