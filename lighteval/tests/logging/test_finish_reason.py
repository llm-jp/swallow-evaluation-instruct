from collections import defaultdict
from types import SimpleNamespace

import pytest
from datasets import Dataset

from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.metrics import MetricCategory
from lighteval.models.model_output import GenerativeMultiturnResponse, GenerativeResponse
from lighteval.tasks.requests import Doc


@pytest.mark.parametrize(
    "outputs, predictions, reasons, input_counts, output_counts",
    [
        ([GenerativeResponse(result=["complete", "partial"], finish_reason=["stop", "length"],
                             input_token_count=[12, 12], output_token_count=[2, 25])],
         ["complete", "partial"], ["stop", "length"], [12, 12], [2, 25]),
        ([GenerativeResponse(result=["a"], finish_reason=["stop"], input_token_count=[3], output_token_count=[1]),
          GenerativeResponse(result=["b", "c"], finish_reason=["length", None],
                             input_token_count=[4, None], output_token_count=[10, None])],
         ["a", "b", "c"], ["stop", "length", None], [3, 4, None], [1, 10, None]),
        ([GenerativeResponse(result=["a", "b"])], ["a", "b"], [None, None], [None, None], [None, None]),
        ([GenerativeMultiturnResponse(result=[["a", "b"], ["c", "d"]],
                                     finish_reason=[["stop", "length"], [None, "stop"]],
                                     input_token_count=[[8, 8], [11, 20]],
                                     output_token_count=[[2, 13], [None, 0]])],
         [["a", "b"], ["c", "d"]], [["stop", "length"], [None, "stop"]], [[8, 8], [11, 20]], [[2, 13], [None, 0]]),
        ([GenerativeMultiturnResponse(result=[["a", "b"], ["c", "d"]])],
         [["a", "b"], ["c", "d"]], [[None, None], [None, None]],
         [[None, None], [None, None]], [[None, None], [None, None]]),
    ],
)
def test_finish_reason_survives_logging_and_parquet_save(tmp_path, outputs, predictions, reasons, input_counts, output_counts):
    tracker = EvaluationTracker(output_dir=str(tmp_path), save_details=True)
    tracker.general_config_logger.model_name = "test_model"
    task = SimpleNamespace(has_metric_category=defaultdict(bool, {MetricCategory.GENERATIVE: True}))
    doc = Doc(query="question", choices=["answer"], gold_index=0, ctx="prompt")
    metrics = {"accuracy": 0.5}

    tracker.details_logger.log("test|task|0", task, doc, outputs, metrics)
    detail = tracker.details["test|task|0"][0]
    assert detail["predictions"] == predictions
    assert detail["finish_reason"] == reasons
    assert detail["input_token_count"] == input_counts
    assert detail["output_token_count"] == output_counts
    assert detail["metrics"] == metrics

    tracker.save()
    path, = tmp_path.rglob("details_*.parquet")
    saved = Dataset.from_parquet(str(path), cache_dir=str(tmp_path / "cache"))[0]
    assert saved["predictions"] == predictions
    assert saved["finish_reason"] == reasons
    assert saved["input_token_count"] == input_counts
    assert saved["output_token_count"] == output_counts
    assert saved["metrics"] == metrics


@pytest.mark.parametrize("stored", ["missing", None, ["length"], "['length']"])
def test_loading_metadata_and_older_details_without_finish_reason(stored):
    from lighteval.pipeline import Pipeline
    from lighteval.tasks.requests import RequestType

    # Existing detail reloading accepts string-encoded prediction/token fields.
    row = {"specifics": "sample", "predictions": "['answer']", "input_tokens": "[[]]",
           "cont_tokens": "[[]]", "truncated": "[0]", "padded": "[0]", "pred_logits": "[]"}
    if stored != "missing":
        row["finish_reason"] = stored
        row["input_token_count"] = None if stored is None else "[3]" if isinstance(stored, str) else [3]
        row["output_token_count"] = None if stored is None else "[5]" if isinstance(stored, str) else [5]
    dataset = Dataset.from_list([row])
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.requests = {RequestType.GREEDY_UNTIL: []}
    pipeline.pipeline_parameters = SimpleNamespace(load_responses_from_details_date_id="last", max_samples=None)
    pipeline.task_names_list = ["test|task"]
    pipeline.evaluation_tracker = SimpleNamespace(
        load_details_datasets=lambda *args: {"test|task|0": dataset}
    )
    pipeline._get_task = lambda name: SimpleNamespace(has_metric_category={MetricCategory.GENERATIVE: True})

    responses, = pipeline._load_responses_from_details().values()
    response, = responses
    expected = None if stored is None or stored == "missing" else ["length"]
    assert response.finish_reason == expected
    assert response.input_token_count == (None if expected is None else [3])
    assert response.output_token_count == (None if expected is None else [5])
