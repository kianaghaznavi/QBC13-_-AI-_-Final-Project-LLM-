"""pipeline.py - End-to-End Orchestrator for the Digikala Shopping Assistant (QBC13).

Connects:
    User Query (+ UI mode & selected_product_ids)
        -> Router (router_core.py)
        -> Dispatch by intent:
             * qa           -> QAEngine (qa.py + retrieval.py)
             * search       -> teammate's search_fn (or built-in card filter fallback)
             * compare      -> teammate's compare_fn (or built-in side-by-side table fallback)
             * analytics    -> teammate's analytics_fn (or built-in category stats fallback)
             * clarify      -> clarification_question from Router
             * out_of_scope -> polite Persian refusal
        -> Unified ModuleResult with end-to-end latency, tokens, warnings & route trace.

Quick start:
    from pipeline import AssistantPipeline, set_default_pipeline, ask

    pipe = AssistantPipeline.from_data(llm, products_df, comments_df)
    set_default_pipeline(pipe)
    res = ask("ایرادهای پرتکرار این محصول چیست؟", mode="buyer", selected_product_ids=[101])
    print(res.answer)
"""
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import qa
import retrieval
from qa import ModuleResult, QAConfig, QAEngine, _construct, _g, _is_nan
from router_core import LLMClient, RouteResult, Router, RouterConfig

OUT_OF_SCOPE_MSG = (
    "این سؤال خارج از حوزه‌ی دستیار خرید و تحلیل محصولات دیجی‌کالا است. "
    "می‌توانم در جست‌وجوی محصول، بررسی نظرات کاربران، مقایسه‌ی کالاها یا تحلیل دسته‌بندی‌ها کمکت کنم."
)


@dataclass
class PipelineConfig:
    router_primary_model: str = "openai/gpt-4.1-mini"
    router_strong_model: Optional[str] = "openai/gpt-4.1"
    router_strategy: str = "cascade"          # "single" | "cascade" | "strong_only"
    qa_model: str = "openai/gpt-4.1-mini"
    qa_variant: str = "rag_verified"          # "baseline" | "rag" | "rag_verified"
    retrieval_mode: str = "hybrid"            # "char" | "hybrid" | "dense" | "hybrid_dense"
    retrieval_strategy: str = "smart_evidence"
    price_unit_in_data: str = "toman"         # "toman" | "rial"
    rating_scale_in_data: float = 100.0
    fallback_search_topk: int = 5


class AssistantPipeline:
    """Unified entry point that routes every user query to the right module."""

    def __init__(
        self,
        router: Router,
        qa_engine: Optional[QAEngine] = None,
        search_fn: Optional[Callable[[RouteResult], ModuleResult]] = None,
        compare_fn: Optional[Callable[[RouteResult, Sequence[Any]], ModuleResult]] = None,
        analytics_fn: Optional[Callable[[RouteResult], ModuleResult]] = None,
        product_cards: Optional[pd.DataFrame] = None,
        comments: Optional[pd.DataFrame] = None,
        cfg: Optional[PipelineConfig] = None,
    ):
        self.router = router
        self.qa_engine = qa_engine
        self.search_fn = search_fn
        self.compare_fn = compare_fn
        self.analytics_fn = analytics_fn
        self.cards = product_cards
        self.comments = comments
        self.cfg = cfg or PipelineConfig()

        # Ensure qa.py uses retrieval.py's evidence selector
        qa.select_evidence = retrieval.select_evidence

    @classmethod
    def from_data(
        cls,
        llm: LLMClient,
        products_df: pd.DataFrame,
        comments_df: pd.DataFrame,
        cfg: Optional[PipelineConfig] = None,
        search_fn: Optional[Callable[[RouteResult], ModuleResult]] = None,
        compare_fn: Optional[Callable[[RouteResult, Sequence[Any]], ModuleResult]] = None,
        analytics_fn: Optional[Callable[[RouteResult], ModuleResult]] = None,
        embed_client: Any = None,
        embed_cache_dir: Optional[str] = None,
    ) -> "AssistantPipeline":
        """Build Router + HybridReviewIndex + QAEngine + Pipeline directly from raw DataFrames."""
        cfg = cfg or PipelineConfig()
        cards = qa.prepare_cards(products_df)
        comments = qa.prepare_comments(comments_df)

        cat_cols = [c for c in ("category", "category2", "Category1", "Category2") if c in cards.columns]
        categories = (
            pd.unique(pd.concat([cards[c] for c in cat_cols]).dropna().astype(str)).tolist()
            if cat_cols else []
        )
        brand_col = "brand" if "brand" in cards.columns else ("Brand" if "Brand" in cards.columns else None)
        brands = cards[brand_col].dropna().astype(str).unique().tolist() if brand_col else []

        r_cfg = RouterConfig(
            primary_model=cfg.router_primary_model,
            strong_model=cfg.router_strong_model,
            strategy=cfg.router_strategy,
            price_unit_in_data=cfg.price_unit_in_data,
            rating_scale_in_data=cfg.rating_scale_in_data,
        )
        router = Router(llm, r_cfg, categories=categories or None, brands=brands or None)

        index = retrieval.HybridReviewIndex(
            comments,
            default_mode=cfg.retrieval_mode,
            embed_client=embed_client,
            embed_cache_dir=embed_cache_dir,
        )
        qa_cfg = QAConfig(model=cfg.qa_model, variant=cfg.qa_variant)
        qa_engine = QAEngine(llm, index, product_cards=cards, cfg=qa_cfg)

        return cls(
            router=router,
            qa_engine=qa_engine,
            search_fn=search_fn,
            compare_fn=compare_fn,
            analytics_fn=analytics_fn,
            product_cards=cards,
            comments=comments,
            cfg=cfg,
        )

    # =====================================================================
    # Main entry point
    # =====================================================================
    def run(
        self,
        query: str,
        mode: Optional[str] = None,
        selected_product_ids: Optional[Sequence[Any]] = None,
    ) -> ModuleResult:
        t0 = time.time()
        sel_ids = list(selected_product_ids or [])
        route_res: RouteResult = self.router.route(query, mode=mode, selected_product_ids=sel_ids)
        intent = route_res.intent

        if intent == "clarify":
            res = _construct(
                ModuleResult,
                module="clarify",
                answer=route_res.clarification_question or "لطفاً سؤالت را دقیق‌تر بنویس.",
                warnings=list(route_res.warnings),
                meta={},
            )
        elif intent == "out_of_scope":
            res = _construct(
                ModuleResult,
                module="out_of_scope",
                answer=OUT_OF_SCOPE_MSG,
                warnings=list(route_res.warnings),
                meta={},
            )
        elif intent == "qa":
            if self.qa_engine is None:
                res = self._missing_module("qa", route_res)
            else:
                res = self.qa_engine.answer_from_route(route_res, selected_product_ids=sel_ids)
        elif intent == "search":
            res = self._dispatch_search(route_res)
        elif intent == "compare":
            res = self._dispatch_compare(route_res, sel_ids)
        elif intent == "analytics":
            res = self._dispatch_analytics(route_res)
        else:
            res = _construct(
                ModuleResult,
                module="unknown",
                answer="متأسفانه نتوانستم نوع درخواست را تشخیص دهم.",
                warnings=list(route_res.warnings) + [f"unknown_intent:{intent}"],
                meta={},
            )

        return self._attach_trace(res, route_res, time.time() - t0)

    # =====================================================================
    # Dispatchers + safe data-grounded fallbacks
    # =====================================================================
    def _missing_module(self, name: str, route_res: RouteResult) -> ModuleResult:
        return _construct(
            ModuleResult,
            module=name,
            answer=f"ماژول {name} هنوز به pipeline متصل نشده است.",
            warnings=list(route_res.warnings) + [f"module_not_connected:{name}"],
            meta={},
        )

    def _dispatch_search(self, route_res: RouteResult) -> ModuleResult:
        if self.search_fn is not None:
            return self.search_fn(route_res)
        if self.cards is None or len(self.cards) == 0:
            return self._missing_module("search", route_res)

        df = self.cards.copy()
        f = route_res.data_filters or {}
        if f.get("price_min") is not None and "price" in df.columns:
            df = df[df["price"] >= f["price_min"]]
        if f.get("price_max") is not None and "price" in df.columns:
            df = df[df["price"] <= f["price_max"]]
        if f.get("rate_min") is not None and "rate" in df.columns:
            df = df[df["rate"] >= f["rate_min"]]

        res_brand = route_res.resolved.get("brand")
        if res_brand and "brand" in df.columns:
            sub = df[df["brand"].astype(str) == str(res_brand)]
            if len(sub):
                df = sub

        res_cat = route_res.resolved.get("category")
        if res_cat and "category" in df.columns:
            sub = df[df["category"].astype(str) == str(res_cat)]
            if len(sub):
                df = sub

        # Simple text filter fallback if semantic_query / category_text is given
        q_txt = retrieval.normalize(route_res.semantic_query or route_res.filters.category_text or "")
        if q_txt and "title_fa" in df.columns and len(df) > self.cfg.fallback_search_topk:
            toks = [t for t in retrieval.tokens(q_txt) if len(t) > 1]
            if toks:
                scores = df["title_fa"].fillna("").astype(str).map(
                    lambda s: sum(1 for t in toks if t in retrieval.normalize(s).lower())
                )
                if scores.max() > 0:
                    df = df.assign(_match=scores).sort_values(
                        by=["_match", "rate"] if "rate" in df.columns else ["_match"],
                        ascending=False,
                    )
        elif "rate" in df.columns:
            asc = (f.get("price_sensitivity") == "high") and ("price" in df.columns)
            sort_cols = ["price", "rate"] if asc else ["rate"]
            df = df.sort_values(by=sort_cols, ascending=[True, False] if asc else [False])

        top = df.head(self.cfg.fallback_search_topk)
        if top.empty:
            return _construct(
                ModuleResult,
                module="search",
                answer="محصولی با این فیلترها در داده پیدا نشد. لطفاً محدوده‌ی قیمت یا فیلترها را تغییر بده.",
                warnings=["fallback_handler:search", "no_products_matched"],
                meta={},
            )

        cols = [c for c in ("product_id", "title_fa", "brand", "category", "price", "rate") if c in top.columns]
        table = top[cols].to_dict("records")
        lines = [f"نتایج پیشنهادی ({len(table)} محصول):"]
        for i, row in enumerate(table, 1):
            pr = f"{int(row['price']):,}" if not _is_nan(row.get("price")) else "نامشخص"
            rt = f"{row['rate']}" if not _is_nan(row.get("rate")) else "-"
            lines.append(f"{i}. {row.get('title_fa', row.get('product_id'))} | قیمت: {pr} | امتیاز: {rt}")
        return _construct(
            ModuleResult,
            module="search",
            answer="\n".join(lines),
            products=[r["product_id"] for r in table if "product_id" in r],
            table=table,
            warnings=["fallback_handler:search"],
            meta={},
        )

    def _dispatch_compare(self, route_res: RouteResult, sel_ids: List[Any]) -> ModuleResult:
        if self.compare_fn is not None:
            return self.compare_fn(route_res, sel_ids)
        if self.cards is None or len(sel_ids) < 2:
            return _construct(
                ModuleResult,
                module="compare",
                answer="برای مقایسه، لطفاً حداقل دو محصول را انتخاب کن.",
                warnings=["needs_product:compare_needs_two_products"],
                meta={},
            )

        sub = self.cards[self.cards["product_id"].isin(sel_ids)]
        if sub.empty:
            return _construct(
                ModuleResult,
                module="compare",
                answer="اطلاعات محصولات انتخاب‌شده در داده پیدا نشد.",
                warnings=["fallback_handler:compare", "products_not_found"],
                meta={},
            )

        cols = [c for c in ("product_id", "title_fa", "brand", "price", "rate", "rate_cnt") if c in sub.columns]
        table = sub[cols].to_dict("records")
        lines = ["مقایسه‌ی مستقیم محصولات بر اساس داده‌ی فروشگاه:"]
        for row in table:
            lines.append(
                f"• {row.get('title_fa', row.get('product_id'))} — "
                f"قیمت: {row.get('price', '-')} | امتیاز: {row.get('rate', '-')}"
            )
        return _construct(
            ModuleResult,
            module="compare",
            answer="\n".join(lines),
            products=[r["product_id"] for r in table if "product_id" in r],
            table=table,
            warnings=["fallback_handler:compare"],
            meta={},
        )

    def _dispatch_analytics(self, route_res: RouteResult) -> ModuleResult:
        if self.analytics_fn is not None:
            return self.analytics_fn(route_res)
        if self.cards is None or len(self.cards) == 0:
            return self._missing_module("analytics", route_res)

        df = self.cards.copy()
        res_cat = route_res.resolved.get("category")
        if res_cat and "category" in df.columns:
            sub = df[df["category"].astype(str) == str(res_cat)]
            if len(sub):
                df = sub

        if "brand" in df.columns and "rate" in df.columns:
            agg = (
                df.groupby("brand")
                .agg(n_products=("product_id", "count"), mean_rate=("rate", "mean"))
                .sort_values("n_products", ascending=False)
                .head(5)
                .round(2)
                .reset_index()
            )
            table = agg.to_dict("records")
            scope = f"دسته‌ی «{res_cat}»" if res_cat else "کل داده‌ی فعلی"
            lines = [f"خلاصه‌ی تحلیلی {scope} (برندهای پرتعداد):"]
            for r in table:
                lines.append(f"• {r['brand']}: {r['n_products']} محصول | میانگین امتیاز: {r['mean_rate']}")
            return _construct(
                ModuleResult,
                module="analytics",
                answer="\n".join(lines),
                table=table,
                warnings=["fallback_handler:analytics"],
                meta={"analytics_type": route_res.analytics_type},
            )
        return self._missing_module("analytics", route_res)

    @staticmethod
    def _attach_trace(res: ModuleResult, route_res: RouteResult, total_latency_s: float) -> ModuleResult:
        rm = route_res.meta or {}
        mm = dict(res.meta or {})
        mm["route"] = {
            "intent": route_res.intent,
            "analytics_type": route_res.analytics_type,
            "confidence": route_res.confidence,
            "model_used": rm.get("model_used"),
            "escalated": rm.get("escalated", False),
            "filters": route_res.filters.model_dump(),
            "resolved": route_res.resolved,
        }
        mm["total_latency_s"] = round(total_latency_s, 4)
        mm["total_prompt_tokens"] = int((rm.get("prompt_tokens") or 0) + (mm.get("prompt_tokens") or 0))
        mm["total_completion_tokens"] = int((rm.get("completion_tokens") or 0) + (mm.get("completion_tokens") or 0))
        mm["total_llm_calls"] = int((rm.get("n_llm_calls") or 0) + (mm.get("n_llm_calls") or 0))
        res.meta = mm
        for w in route_res.warnings:
            if w not in res.warnings:
                res.warnings.append(w)
        return res


# =====================================================================
# Module-level convenience API
# =====================================================================
_DEFAULT_PIPELINE: Dict[str, Optional[AssistantPipeline]] = {"pipe": None}


def set_default_pipeline(pipe: AssistantPipeline) -> None:
    _DEFAULT_PIPELINE["pipe"] = pipe


def ask(
    query: str,
    mode: Optional[str] = None,
    selected_product_ids: Optional[Sequence[Any]] = None,
) -> ModuleResult:
    if _DEFAULT_PIPELINE["pipe"] is None:
        raise RuntimeError("call set_default_pipeline(AssistantPipeline(...)) first")
    return _DEFAULT_PIPELINE["pipe"].run(query, mode=mode, selected_product_ids=selected_product_ids)
