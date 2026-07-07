"""
Tests for AdaptiveLLM-DS API endpoints and core services.
"""

import io
import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


# ── Health Check ───────────────────────────────────────────────────────

class TestHealthCheck:
    def test_health_check_returns_200(self):
        response = client.get("/api/v1/health")
        assert response.status_code == 200

    def test_health_check_payload(self):
        response = client.get("/api/v1/health")
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "AdaptiveLLM-DS"
        assert "version" in data


# ── Upload ─────────────────────────────────────────────────────────────

class TestUpload:
    def _make_csv(self, content: str = "a,b,c\n1,2,3\n4,5,6\n7,8,9\n"):
        return io.BytesIO(content.encode())

    def test_upload_csv(self):
        csv = self._make_csv()
        response = client.post(
            "/api/v1/upload/",
            files={"file": ("test.csv", csv, "text/csv")},
        )
        assert response.status_code == 200
        data = response.json()
        assert "dataset_id" in data
        assert data["num_rows"] == 3
        assert data["num_columns"] == 3

    def test_upload_invalid_extension(self):
        response = client.post(
            "/api/v1/upload/",
            files={"file": ("test.txt", io.BytesIO(b"hello"), "text/plain")},
        )
        assert response.status_code == 400

    def test_upload_empty_csv(self):
        response = client.post(
            "/api/v1/upload/",
            files={"file": ("empty.csv", io.BytesIO(b"a,b\n"), "text/csv")},
        )
        assert response.status_code == 422


# ── Analyze ────────────────────────────────────────────────────────────

class TestAnalyze:
    def _upload_and_get_id(self):
        csv = io.BytesIO(
            b"age,salary,department,target\n"
            b"25,50000,Engineering,1\n"
            b"30,60000,Marketing,0\n"
            b"35,70000,Engineering,1\n"
            b"40,80000,Sales,0\n"
            b"28,55000,Marketing,1\n"
        )
        resp = client.post(
            "/api/v1/upload/",
            files={"file": ("test.csv", csv, "text/csv")},
        )
        return resp.json()["dataset_id"]

    def test_analyze_dataset(self):
        dataset_id = self._upload_and_get_id()
        response = client.post(
            "/api/v1/analyze/",
            json={"dataset_id": dataset_id},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["metadata"]["num_rows"] == 5
        assert data["metadata"]["num_columns"] == 4
        assert len(data["metadata"]["columns"]) == 4

    def test_analyze_not_found(self):
        response = client.post(
            "/api/v1/analyze/",
            json={"dataset_id": "nonexistent"},
        )
        assert response.status_code == 404

    def test_analyze_metadata_quality(self):
        dataset_id = self._upload_and_get_id()
        response = client.post(
            "/api/v1/analyze/",
            json={"dataset_id": dataset_id},
        )
        metadata = response.json()["metadata"]
        # Check that numeric columns were detected
        assert metadata["numeric_columns"] >= 2  # age, salary
        # Check analysis time is recorded
        assert metadata["analysis_time_seconds"] > 0


# ── Recommend ──────────────────────────────────────────────────────────

class TestRecommend:
    def _upload_analyze_and_get_id(self):
        csv = io.BytesIO(
            b"age,salary,department,target\n"
            b"25,50000,Engineering,1\n"
            b"30,60000,Marketing,0\n"
            b"35,70000,Engineering,1\n"
            b"40,80000,Sales,0\n"
            b"28,55000,Marketing,1\n"
        )
        resp = client.post(
            "/api/v1/upload/",
            files={"file": ("test.csv", csv, "text/csv")},
        )
        dataset_id = resp.json()["dataset_id"]
        client.post("/api/v1/analyze/", json={"dataset_id": dataset_id})
        return dataset_id

    def test_recommend_models(self):
        dataset_id = self._upload_analyze_and_get_id()
        response = client.post(
            "/api/v1/recommend/",
            json={
                "dataset_id": dataset_id,
                "user_level": "beginner",
                "top_k": 3,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["recommendations"]) > 0
        assert data["detected_task_type"] in [
            "classification", "regression", "clustering",
            "time_series", "anomaly_detection", "unknown",
        ]

    def test_recommend_without_analysis(self):
        csv = io.BytesIO(b"a,b\n1,2\n3,4\n")
        resp = client.post(
            "/api/v1/upload/",
            files={"file": ("test.csv", csv, "text/csv")},
        )
        dataset_id = resp.json()["dataset_id"]
        response = client.post(
            "/api/v1/recommend/",
            json={"dataset_id": dataset_id},
        )
        assert response.status_code == 400


# ── Dataset Analyzer Service ──────────────────────────────────────────

class TestDatasetAnalyzer:
    def test_analyze_basic_dataframe(self):
        import pandas as pd
        from backend.services.dataset_analyzer import DatasetAnalyzer

        df = pd.DataFrame({
            "numeric": [1, 2, 3, 4, 5],
            "category": ["a", "b", "a", "b", "a"],
            "target": [0, 1, 0, 1, 0],
        })
        metadata = DatasetAnalyzer.analyze(df, "test.csv")

        assert metadata.num_rows == 5
        assert metadata.num_columns == 3
        assert metadata.numeric_columns >= 2
        assert metadata.categorical_columns >= 1
        assert metadata.analysis_time_seconds > 0

    def test_suggested_target(self):
        import pandas as pd
        from backend.services.dataset_analyzer import DatasetAnalyzer

        df = pd.DataFrame({
            "feature1": [1, 2, 3],
            "feature2": [4, 5, 6],
            "target": [0, 1, 0],
        })
        metadata = DatasetAnalyzer.analyze(df, "test.csv")
        assert metadata.suggested_target == "target"

    def test_correlation_computation(self):
        import pandas as pd
        from backend.services.dataset_analyzer import DatasetAnalyzer

        df = pd.DataFrame({
            "a": [1, 2, 3, 4, 5],
            "b": [2, 4, 6, 8, 10],  # perfectly correlated with a
            "c": [5, 3, 1, 4, 2],
        })
        metadata = DatasetAnalyzer.analyze(df, "corr_test.csv")
        assert metadata.top_correlations is not None
        assert len(metadata.top_correlations) > 0
        # a and b should be highly correlated
        top = metadata.top_correlations[0]
        assert top["abs_correlation"] > 0.9


# ── Fallback Selector ─────────────────────────────────────────────────

class TestFallback:
    def test_classification_fallback(self):
        from backend.models.schemas import DatasetMetadata
        from backend.utils.fallback import fallback_recommend

        metadata = DatasetMetadata(
            dataset_id="test",
            filename="test.csv",
            num_rows=5000,
            num_columns=10,
            numeric_columns=7,
            categorical_columns=3,
        )
        recs = fallback_recommend(metadata, "classification", top_k=3)
        assert len(recs) == 3
        assert recs[0].rank == 1
        assert recs[0].score >= recs[1].score

    def test_regression_fallback(self):
        from backend.models.schemas import DatasetMetadata
        from backend.utils.fallback import fallback_recommend

        metadata = DatasetMetadata(
            dataset_id="test",
            filename="test.csv",
            num_rows=1000,
            num_columns=5,
        )
        recs = fallback_recommend(metadata, "regression", top_k=3)
        assert len(recs) == 3
        assert all(r.model_name for r in recs)
