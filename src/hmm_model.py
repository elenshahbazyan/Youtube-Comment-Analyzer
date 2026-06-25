import numpy as np
from hmmlearn import hmm
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import pickle
import logging
from typing import List, Tuple, Optional
import warnings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress HMM runtime warnings if desired
warnings.filterwarnings('ignore', category=RuntimeWarning)


class SentimentHMM:
    """HMM-based sentiment classifier with memory-efficient TF-IDF + SVD pipeline."""

    def __init__(self,
                 n_components: int = 10,
                 vectorizer_type: str = 'tfidf',
                 max_features: int = 5000,
                 svd_components: Optional[int] = 50,
                 dtype: np.dtype = np.float32):
        """
        Args:
            n_components: number of HMM hidden states
            vectorizer_type: 'tfidf' or 'count'
            max_features: max features for the vectorizer (vocab size)
            svd_components: if not None and >0, apply TruncatedSVD to reduce TFIDF to this many dims
            dtype: storage dtype for reduced arrays (use float32 to save memory)
        """
        self.n_components = n_components
        self.vectorizer_type = vectorizer_type
        self.max_features = max_features
        self.svd_components = svd_components
        self.dtype = dtype

        # HMMs
        self.positive_model = hmm.GaussianHMM(
            n_components=n_components,
            covariance_type="diag",
            n_iter=100,
            random_state=42,
            verbose=False
        )
        self.negative_model = hmm.GaussianHMM(
            n_components=n_components,
            covariance_type="diag",
            n_iter=100,
            random_state=42,
            verbose=False
        )

        # Vectorizer
        if vectorizer_type == 'tfidf':
            self.vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95
            )
        else:
            self.vectorizer = CountVectorizer(
                max_features=max_features,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95
            )

        # SVD will be set during training if svd_components provided
        self.svd: Optional[TruncatedSVD] = None

        self.is_trained = False

    def _transform_texts(self, texts: List[str], fit_svd: bool = False) -> np.ndarray:
        """
        Transform texts -> reduced dense array (n_samples, svd_components) or full dense array.
        If svd_components was set, uses/returns the reduced representation.
        Set fit_svd=True only when SVD must be fit on the provided sparse matrix (used during train).
        """
        texts = [t if t else "empty" for t in texts]
        X_sparse = self.vectorizer.transform(texts)  # csr_matrix

        if self.svd_components and self.svd_components > 0:
            if fit_svd or (self.svd is None):
                # Fit SVD on the full sparse matrix then transform
                self.svd = TruncatedSVD(n_components=self.svd_components, random_state=0)
                X_reduced = self.svd.fit_transform(X_sparse)
            else:
                X_reduced = self.svd.transform(X_sparse)
            X_out = X_reduced.astype(self.dtype, copy=False)
        else:
            # No SVD: convert sparse -> dense (this can be large; avoid by setting svd_components)
            X_out = X_sparse.toarray().astype(self.dtype, copy=False)

        return X_out

    def _add_small_noise(self, X: np.ndarray, scale: float = 1e-4) -> np.ndarray:
        """Add tiny noise to avoid singular covariances; keep dtype."""
        if X.size == 0:
            return X
        noise = np.random.normal(0, scale, X.shape).astype(self.dtype)
        return X + noise

    def train(self, texts: List[str], sentiments: List[int]):
        logger.info("="*60)
        logger.info("TRAINING HMM MODELS")
        logger.info("="*60)

        if len(texts) != len(sentiments):
            raise ValueError("Number of texts and sentiments must match")

        unique_sentiments = set(sentiments)
        logger.info(f"Unique sentiment values: {unique_sentiments}")
        if not unique_sentiments.issubset({0, 1}):
            raise ValueError(f"Sentiments must be 0 or 1. Found: {unique_sentiments}")

        pos_count = sum(1 for s in sentiments if s == 1)
        neg_count = sum(1 for s in sentiments if s == 0)
        logger.info(f"Total samples: {len(texts)}")
        logger.info(f"Positive samples: {pos_count} ({pos_count/len(texts)*100:.1f}%)")
        logger.info(f"Negative samples: {neg_count} ({neg_count/len(texts)*100:.1f}%)")

        if pos_count == 0 or neg_count == 0:
            raise ValueError("Both sentiment classes must be present")

        # Fit vectorizer on all texts
        logger.info("\nFitting vectorizer on all texts...")
        self.vectorizer.fit(texts)
        vocab_size = len(self.vectorizer.get_feature_names_out())
        logger.info(f"Vocabulary size: {vocab_size}")

        # Transform all texts to reduced representation (this will fit SVD if requested)
        logger.info("Transforming texts (this will apply SVD if configured)...")
        # fit_svd=True ensures SVD is fit on the full training sparse matrix
        X_all = self._transform_texts(texts, fit_svd=True)
        logger.info(f"Reduced feature matrix shape: {X_all.shape}, dtype: {X_all.dtype}")

        labels = np.asarray(sentiments)
        pos_idx = np.where(labels == 1)[0]
        neg_idx = np.where(labels == 0)[0]

        X_pos = X_all[pos_idx]
        X_neg = X_all[neg_idx]

        # Add tiny noise to avoid singular covariance matrices
        X_pos = self._add_small_noise(X_pos)
        X_neg = self._add_small_noise(X_neg)

        lengths_pos = [1] * X_pos.shape[0]
        lengths_neg = [1] * X_neg.shape[0]

        # hmmlearn expects float64 input; convert right before fitting (small arrays now)
        try:
            logger.info("\n" + "-"*60)
            logger.info("Training POSITIVE sentiment model...")
            logger.info("-"*60)
            self.positive_model.fit(X_pos.astype(np.float64), lengths_pos)
            logger.info("✓ Positive model trained successfully")
        except Exception as e:
            logger.error(f"Error training positive model: {e}")
            raise

        try:
            logger.info("\n" + "-"*60)
            logger.info("Training NEGATIVE sentiment model...")
            logger.info("-"*60)
            self.negative_model.fit(X_neg.astype(np.float64), lengths_neg)
            logger.info("✓ Negative model trained successfully")
        except Exception as e:
            logger.error(f"Error training negative model: {e}")
            raise

        self.is_trained = True
        logger.info("\n" + "="*60)
        logger.info("✓ TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("="*60)

    def predict(self, texts: List[str]) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        X = self._transform_texts(texts, fit_svd=False)
        X = self._add_small_noise(X)

        predictions = []
        for features in X:
            features = features.reshape(1, -1)
            try:
                pos_score = self.positive_model.score(features, [1])
            except Exception:
                pos_score = -np.inf
            try:
                neg_score = self.negative_model.score(features, [1])
            except Exception:
                neg_score = -np.inf

            predictions.append(1 if pos_score > neg_score else 0)

        return np.array(predictions)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        X = self._transform_texts(texts, fit_svd=False)
        X = self._add_small_noise(X)

        probs = []
        for features in X:
            features = features.reshape(1, -1)
            try:
                pos_score = self.positive_model.score(features, [1])
            except Exception:
                pos_score = -100.0
            try:
                neg_score = self.negative_model.score(features, [1])
            except Exception:
                neg_score = -100.0

            scores = np.array([neg_score, pos_score])
            exp_scores = np.exp(scores - np.max(scores))
            p = exp_scores / exp_scores.sum()
            probs.append(p)

        return np.vstack(probs)

    def save_model(self, filepath: str):
        if not self.is_trained:
            raise ValueError("Model not trained. Cannot save.")
        model_data = {
            'positive_model': self.positive_model,
            'negative_model': self.negative_model,
            'vectorizer': self.vectorizer,
            'svd': self.svd,
            'n_components': self.n_components,
            'vectorizer_type': self.vectorizer_type,
            'max_features': self.max_features,
            'svd_components': self.svd_components,
            'dtype': str(self.dtype)
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        self.positive_model = model_data['positive_model']
        self.negative_model = model_data['negative_model']
        self.vectorizer = model_data['vectorizer']
        self.svd = model_data.get('svd', None)
        self.n_components = model_data.get('n_components', self.n_components)
        self.vectorizer_type = model_data.get('vectorizer_type', self.vectorizer_type)
        self.max_features = model_data.get('max_features', self.max_features)
        self.svd_components = model_data.get('svd_components', self.svd_components)
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")
