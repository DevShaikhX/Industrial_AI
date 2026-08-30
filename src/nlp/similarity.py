import pandas as pd
import numpy as np
from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.nlp.preprocessing import TextPreprocessor
from src.utils.logger import get_logger

logger = get_logger("NLPSimilarity")

class ReportSimilaritySearch:
    """Historical maintenance report retrieval using TF-IDF and Cosine Similarity."""

    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer()
        self.historical_df: pd.DataFrame = None
        self.tfidf_matrix = None

    def index_reports(self, reports_df: pd.DataFrame, maintenance_df: pd.DataFrame = None):
        """Indexes historical technician reports and merges with maintenance history for similarity querying."""
        logger.info(f"Indexing {len(reports_df)} historical reports for similarity search...")
        
        merged_df = reports_df.copy()
        if maintenance_df is not None and not maintenance_df.empty:
            merged_df = pd.merge(merged_df, maintenance_df[["machine_id", "component_replaced", "downtime_hours", "maintenance_description"]], on="machine_id", how="left")

        clean_texts = [self.preprocessor.preprocess(t) for t in merged_df["report_text"].fillna("")]
        self.tfidf_matrix = self.vectorizer.fit_transform(clean_texts)
        self.historical_df = merged_df

    def find_similar_reports(self, new_report_text: str, top_n: int = 3) -> List[Dict[str, Any]]:
        """Finds top N most similar historical maintenance reports using Cosine Similarity."""
        if self.historical_df is None or self.tfidf_matrix is None:
            return []

        clean_query = self.preprocessor.preprocess(new_report_text)
        query_vec = self.vectorizer.transform([clean_query])
        
        similarities = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        top_indices = similarities.argsort()[::-1][:top_n]

        results = []
        for idx in top_indices:
            sim_score = float(similarities[idx])
            row = self.historical_df.iloc[idx]
            results.append({
                "machine_id": str(row.get("machine_id", "Unknown")),
                "similarity_score": round(sim_score, 4),
                "report_text": str(row.get("report_text", "")),
                "issue_type": str(row.get("issue_type", "General")),
                "component_replaced": str(row.get("component_replaced", "Inspected/Serviced")),
                "downtime_hours": float(row.get("downtime_hours", 2.0)) if pd.notnull(row.get("downtime_hours")) else 2.0
            })

        return results
