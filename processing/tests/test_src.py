"""Tests for the shared processing utilities; no external API calls are made."""

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_utils import create_ari_text, encode_texts
from src.llm_utils import call_openai_api, parse_llm_response
from src.prompt import PROMPT_TEMPLATE


def test_prompt_formats_with_expected_placeholders():
    formatted = PROMPT_TEMPLATE.format(
        ari_title="Test ARI title",
        ari_background="Test background",
        ari_organisation="Test organisation",
        ari_department="Test department",
        projects_list='[{"project_id": "P1", "title": "T", "abstract": "A"}]',
        n_projects=1,
    )

    assert "Test ARI title" in formatted
    assert "alignment" in formatted
    assert "Geographical Scope" in formatted
    assert "Contribution Type" in formatted
    assert '"project_id"' in formatted


@pytest.mark.parametrize(
    ("response", "project_id"),
    [
        ('[{"project_id": "P1", "alignment": 2}]', "P1"),
        ('```json\n[{"project_id": "P2"}]\n```', "P2"),
        ('```\n[{"project_id": "P3"}]\n```', "P3"),
        ('{"evaluations": [{"project_id": "P4"}]}', "P4"),
        ('{"results": [{"project_id": "P5"}]}', "P5"),
        ('{"project_id": "P6", "alignment": 3}', "P6"),
        ('[{"project_id": "P7", "alignment": 2,}]', "P7"),
    ],
)
def test_parse_llm_response_variants(response, project_id):
    result = parse_llm_response(response)

    assert isinstance(result, list)
    assert result[0]["project_id"] == project_id


def test_call_openai_api_signature():
    parameters = inspect.signature(call_openai_api).parameters

    assert list(parameters)[:2] == ["client", "prompt"]
    assert "model" in parameters
    assert "max_retries" in parameters


def test_create_ari_text_truncates_lists():
    text = create_ari_text(
        {
            "rewritten_title": "Test title",
            "rewritten_background": "Test background",
            "research_questions": ["Q1?", "Q2?", "Q3?", "Q4?"],
            "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6"],
            "methodologies": ["m1", "m2", "m3", "m4", "m5", "m6"],
        }
    )

    assert "Test title" in text
    assert "Q3?" in text
    assert "Q4?" not in text
    assert "tag5" in text
    assert "tag6" not in text
    assert "m5" in text
    assert "m6" not in text


@pytest.mark.parametrize(
    "row",
    [
        {},
        {
            "research_questions": None,
            "tags": None,
            "methodologies": None,
        },
        {
            "research_questions": "not a list",
            "tags": 42,
            "methodologies": False,
        },
    ],
)
def test_create_ari_text_handles_missing_or_non_list_values(row):
    assert isinstance(create_ari_text(row), str)


class MockModel:
    def __init__(self, dimensions=64):
        self.dimensions = dimensions
        self.call_count = 0

    def encode(self, texts, **_kwargs):
        self.call_count += 1
        return np.ones((len(texts), self.dimensions), dtype=np.float32)


def test_encode_texts_batches_and_preserves_shape():
    model = MockModel(dimensions=32)
    embeddings = encode_texts(model, [f"text_{index}" for index in range(25)], batch_size=10)

    assert embeddings.shape == (25, 32)
    assert model.call_count == 3


def test_encode_texts_rejects_empty_input():
    with pytest.raises(ValueError):
        encode_texts(MockModel(), [])


def test_load_aris_uses_published_rewritten_parquet(tmp_path, monkeypatch):
    import pandas as pd
    import inference_01_run_pipeline as pipeline

    processing_dir = tmp_path / "processing"
    data_dir = tmp_path / "data"
    processing_dir.mkdir()
    data_dir.mkdir()

    raw_path = data_dir / "ARIdataset_20260512.parquet"
    rewritten_path = (
        data_dir / "ARIdataset_20260512_rewrittenFields.parquet"
    )

    pd.DataFrame({
        "engage_db_id": [6379],
    }).to_parquet(raw_path)

    pd.DataFrame({
        "engage_db_id": ["6379"],
        "rewritten_title": ["Test title"],
        "rewritten_background": ["Test background"],
        "research_questions": [["Test question?"]],
        "tags": [["test-tag"]],
        "methodologies": [["test-method"]],
    }).to_parquet(rewritten_path)

    monkeypatch.chdir(processing_dir)
    monkeypatch.setattr(pipeline, "ARI_PATH", str(raw_path))

    result = pipeline.load_aris()

    assert len(result) == 1
    assert result.iloc[0]["research_questions"] == ["Test question?"]
    assert "Test question?" in result.iloc[0]["ari_text"]
