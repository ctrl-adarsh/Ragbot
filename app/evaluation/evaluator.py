"""
RAG Evaluation using RAGAS
Metrics:
  - Faithfulness       : Is the answer grounded in the retrieved context? (hallucination detector)
  - Answer Relevancy   : Does the answer actually address the question?
  - Context Precision  : Are retrieved chunks relevant? (retrieval quality)
  - Context Recall     : Did we retrieve all necessary information? (needs ground truth)

RAGAS uses LLMs internally to score each metric, making it reference-free
(except context_recall which needs ground truth answers).
"""

import logging
from typing import List, Optional
from dataclasses import dataclass

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.metrics.base import Metric

from app.agents.rag_agent import AgenticRAG, AgentResponse

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Data Models
# ─────────────────────────────────────────────

@dataclass
class EvalSample:
    question: str
    ground_truth: Optional[str] = None   # Required for context_recall


@dataclass
class EvalResult:
    question: str
    answer: str
    faithfulness: Optional[float]
    answer_relevancy: Optional[float]
    context_precision: Optional[float]
    context_recall: Optional[float]
    context_score: float          # Re-ranker score (our own metric)
    used_web: bool
    iterations: int

    def summary(self) -> dict:
        return {
            "question": self.question[:80] + "..." if len(self.question) > 80 else self.question,
            "faithfulness": round(self.faithfulness, 3) if self.faithfulness is not None else "N/A",
            "answer_relevancy": round(self.answer_relevancy, 3) if self.answer_relevancy is not None else "N/A",
            "context_precision": round(self.context_precision, 3) if self.context_precision is not None else "N/A",
            "context_recall": round(self.context_recall, 3) if self.context_recall is not None else "N/A",
            "retrieval_score": round(self.context_score, 3),
            "iterations_needed": self.iterations,
            "used_web_fallback": self.used_web,
        }


# ─────────────────────────────────────────────
# Evaluator
# ─────────────────────────────────────────────

class RAGEvaluator:
    def __init__(self, agent: AgenticRAG):
        self.agent = agent

    def _build_ragas_dataset(
        self,
        questions: List[str],
        responses: List[AgentResponse],
        ground_truths: Optional[List[str]] = None,
    ) -> Dataset:
        """
        RAGAS expects a HuggingFace Dataset with these columns:
        - question
        - answer
        - contexts       (list of retrieved passage strings)
        - ground_truth   (optional, for context_recall)
        """
        data = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": [],
        }

        for i, (q, resp) in enumerate(zip(questions, responses)):
            data["question"].append(q)
            data["answer"].append(resp.answer)
            data["contexts"].append(
                [s["content_preview"] for s in resp.sources] if resp.sources else [""]
            )
            gt = ground_truths[i] if ground_truths and i < len(ground_truths) else ""
            data["ground_truth"].append(gt)

        return Dataset.from_dict(data)

    def evaluate_batch(
        self,
        samples: List[EvalSample],
        metrics: Optional[List[Metric]] = None,
    ) -> List[EvalResult]:
        """
        Run full RAGAS evaluation on a batch of questions.
        """
        if metrics is None:
            # Auto-select: include context_recall only if ground truths provided
            has_ground_truth = any(s.ground_truth for s in samples)
            metrics = [faithfulness, answer_relevancy, context_precision]
            if has_ground_truth:
                metrics.append(context_recall)

        questions     = [s.question for s in samples]
        ground_truths = [s.ground_truth or "" for s in samples]

        # Run agent on all questions
        logger.info(f"Running agent on {len(questions)} questions...")
        responses = [self.agent.run(q) for q in questions]

        # Build RAGAS dataset
        dataset = self._build_ragas_dataset(questions, responses, ground_truths)

        # Run RAGAS evaluation
        logger.info(f"Running RAGAS evaluation with metrics: {[m.name for m in metrics]}")
        try:
            ragas_result = evaluate(dataset, metrics=metrics)
            scores_df = ragas_result.to_pandas()
        except Exception as e:
            logger.error(f"RAGAS evaluation failed: {e}")
            scores_df = None

        # Compile results
        results = []
        for i, (sample, response) in enumerate(zip(samples, responses)):
            def get_score(col: str) -> Optional[float]:
                if scores_df is not None and col in scores_df.columns:
                    val = scores_df[col].iloc[i]
                    return float(val) if val == val else None  # NaN check
                return None

            results.append(EvalResult(
                question=sample.question,
                answer=response.answer,
                faithfulness=get_score("faithfulness"),
                answer_relevancy=get_score("answer_relevancy"),
                context_precision=get_score("context_precision"),
                context_recall=get_score("context_recall"),
                context_score=response.context_score,
                used_web=response.used_web,
                iterations=response.iterations,
            ))

        return results

    def evaluate_single(self, question: str, ground_truth: str = None) -> EvalResult:
        return self.evaluate_batch([EvalSample(question=question, ground_truth=ground_truth)])[0]

    def print_report(self, results: List[EvalResult]) -> None:
        from rich.table import Table
        from rich.console import Console
        from rich import box

        console = Console()
        table = Table(
            title="RAG Evaluation Report",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold cyan"
        )

        table.add_column("Question", max_width=35, overflow="fold")
        table.add_column("Faithfulness", justify="center")
        table.add_column("Ans. Relevancy", justify="center")
        table.add_column("Ctx. Precision", justify="center")
        table.add_column("Retrieval Score", justify="center")
        table.add_column("Iterations", justify="center")
        table.add_column("Web?", justify="center")

        def fmt(val):
            if val is None or val == "N/A":
                return "[dim]N/A[/dim]"
            color = "green" if val >= 0.7 else "yellow" if val >= 0.4 else "red"
            return f"[{color}]{val:.3f}[/{color}]"

        for r in results:
            s = r.summary()
            table.add_row(
                s["question"],
                fmt(r.faithfulness),
                fmt(r.answer_relevancy),
                fmt(r.context_precision),
                fmt(r.retrieval_score),
                str(s["iterations_needed"]),
                "✓" if s["used_web_fallback"] else "✗",
            )

        # Averages row
        def avg(vals):
            valid = [v for v in vals if v is not None]
            return sum(valid) / len(valid) if valid else None

        table.add_section()
        table.add_row(
            "[bold]AVERAGE[/bold]",
            fmt(avg([r.faithfulness for r in results])),
            fmt(avg([r.answer_relevancy for r in results])),
            fmt(avg([r.context_precision for r in results])),
            fmt(avg([r.context_score for r in results])),
            f"{avg([r.iterations for r in results]):.1f}" if results else "N/A",
            f"{sum(r.used_web for r in results)}/{len(results)} used web",
        )

        console.print(table)
