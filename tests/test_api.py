"""
Tests for the AdaptiveLLM-DS API health check endpoint.
"""

import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_check():
    """Test that the health check endpoint returns 200 with correct payload."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "AdaptiveLLM-DS"
    assert "version" in data


def test_health_check_has_version():
    """Test that the health check response includes a version string."""
    response = client.get("/api/v1/health")
    data = response.json()
    assert isinstance(data["version"], str)
    assert len(data["version"]) > 0
