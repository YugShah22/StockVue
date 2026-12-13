"""Pinned, English financial headline classifier with local CPU inference."""

from functools import cached_property
from importlib import import_module
from typing import Any

from app.services.news_sentiment import MODEL, REVISION, Probabilities


class HeadlineModel:
    def __init__(self, *, download: bool = False) -> None:
        self.download = download
        self.load_failed = False

    @cached_property
    def pipeline(self) -> Any:
        if self.load_failed:
            raise RuntimeError("Model initialization failed earlier in this refresh")
        self.load_failed = True
        transformers = import_module("transformers")

        # The checkpoint lists PAD/CLS/SEP again in a v5-style list. Their
        # standard roles and IDs already exist in the serialized tokenizer.
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, extra_special_tokens={}, local_files_only=not self.download
        )
        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            MODEL,
            revision=REVISION,
            local_files_only=not self.download,
            use_safetensors=True,
        )
        if set(model.config.id2label.values()) != {"positive", "negative", "neutral"}:
            raise ValueError("Unexpected financial model labels")
        classifier = transformers.pipeline(
            "text-classification",
            model=model.eval(),
            tokenizer=tokenizer,
            device=-1,
            framework="pt",
        )
        self.load_failed = False
        return classifier

    def classify(self, titles: list[str]) -> list[Probabilities]:
        if not titles:
            return []
        rows = self.pipeline(
            titles,
            batch_size=8,
            truncation=True,
            max_length=128,
            top_k=None,
            function_to_apply="softmax",
        )
        if len(rows) != len(titles):
            raise ValueError("Classifier returned an incomplete batch")
        return [
            Probabilities.model_validate({entry["label"]: entry["score"] for entry in row})
            for row in rows
        ]
