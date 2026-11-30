"""Shared, lightweight contracts for evaluation modules."""
from dataclasses import dataclass, field
from typing import Any, Literal

ModuleType = Literal["search", "qa", "compare", "analytics", "out_of_scope", "clarify"]

@dataclass
class ProductCard:
    product_id: int
    title_fa: str
    category: str = ""
    category2: str = ""
    sub_category: str = ""
    brand: str = ""
    price: float | None = None
    rate: float | None = None
    rate_cnt: int = 0
    n_comments: int = 0
    rec_ratio: float | None = None
    avg_comment_rate: float | None = None
    top_pros: list[str] = field(default_factory=list)
    top_cons: list[str] = field(default_factory=list)

@dataclass
class ReviewHit:
    comment_id: int
    product_id: int
    text: str
    score: float = 0.0
    rate: float | None = None
    recommendation_status: str | None = None

@dataclass
class ModuleResult:
    module: ModuleType
    answer: str = ""
    evidence: list[ReviewHit] = field(default_factory=list)
    evidence_ids: list[int] = field(default_factory=list)
    products: list[int] = field(default_factory=list)
    table: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.evidence_ids = validate_citations(self.answer, self.evidence, self.evidence_ids)

def validate_citations(answer: str, evidence: list[ReviewHit], requested_ids=None) -> list[int]:
    """Return only requested citation IDs that occur in both answer and evidence."""
    import re
    valid = {int(item.comment_id) for item in evidence}
    cited = {int(value) for value in re.findall(r"\[c:(\d+)\]", answer or "")}
    requested = cited if requested_ids is None else {int(value) for value in requested_ids}
    return sorted(valid & cited & requested)
