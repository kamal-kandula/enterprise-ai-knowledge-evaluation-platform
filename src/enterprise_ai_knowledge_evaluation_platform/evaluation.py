"""Optional RAG evaluation adapters for Ragas, DeepEval, and MLflow."""
from __future__ import annotations

from typing import Any, Sequence


def evaluate_with_ragas(samples: Sequence[dict[str, Any]], llm=None, embeddings=None):
    """Evaluate rows with user-provided question, answer, contexts, and reference.

    This function is intentionally optional: configure the Ragas evaluator model
    and embeddings for your environment before invoking it.
    """
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.metrics import Faithfulness, ResponseRelevancy
    except ImportError as exc:
        raise RuntimeError("Install the evaluation extra: pip install -e '.[evaluation]'") from exc
    required = {"user_input", "response", "retrieved_contexts"}
    if not samples or any(not required.issubset(row) for row in samples):
        raise ValueError(f"Each sample must contain {sorted(required)}")
    dataset = EvaluationDataset.from_list(list(samples))
    kwargs = {}
    if llm is not None:
        kwargs["llm"] = llm
    if embeddings is not None:
        kwargs["embeddings"] = embeddings
    return evaluate(dataset, metrics=[Faithfulness(), ResponseRelevancy()], **kwargs)


def evaluate_with_deepeval(samples: Sequence[dict[str, Any]], model=None):
    try:
        from deepeval import evaluate
        from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
        from deepeval.test_case import LLMTestCase
    except ImportError as exc:
        raise RuntimeError("Install the evaluation extra: pip install -e '.[evaluation]'") from exc
    required = {"question", "answer", "contexts"}
    if not samples or any(not required.issubset(row) for row in samples):
        raise ValueError(f"Each sample must contain {sorted(required)}")
    cases = [
        LLMTestCase(
            input=row["question"], actual_output=row["answer"],
            retrieval_context=row["contexts"],
        )
        for row in samples
    ]
    metrics = [
        FaithfulnessMetric(model=model, include_reason=True),
        AnswerRelevancyMetric(model=model, include_reason=True),
    ]
    return evaluate(cases, metrics)


def log_metrics_to_mlflow(metrics: dict[str, float], run_name: str = "rag-evaluation") -> None:
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("Install the evaluation extra: pip install -e '.[evaluation]'") from exc
    with mlflow.start_run(run_name=run_name):
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
