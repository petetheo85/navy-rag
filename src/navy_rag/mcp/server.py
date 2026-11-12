"""Model Context Protocol (MCP) server exposing retrieval tools."""

from __future__ import annotations

import logging
import sys

from mcp.server.fastmcp import FastMCP

from navy_rag.chain.graph import run_graph
from navy_rag.chain.rag_chain import (
    SCOPE_DISPLAY_METADATA,
    consolidate_sources,
    resolve_effective_scope,
)
from navy_rag.config import settings
from navy_rag.ingestion.embedder import get_chroma_collection

logger = logging.getLogger(__name__)

mcp = FastMCP(
    name="Navy RAG",
    instructions=(
        "Demonstration intelligence and policy knowledge base for Navy recruiting. "
        "Answers questions about enlistment eligibility, moral/medical waivers, "
        "physical fitness standards, tattoo/appearance policies, ratings, ASVAB requirements, "
        "pay, and benefits using published Navy/DoD instructions. "
        "Unofficial demonstration project; not affiliated with or endorsed by the U.S. Navy."
    ),
)


@mcp.tool()
def search_navy_instructions(
    question: str,
    audience: str = "public",
    chat_history: list[dict] | None = None,
) -> str:
    """Query the Navy knowledge base and return a grounded response with citations."""
    if audience not in settings.allowed_audiences:
        return f"Invalid audience '{audience}'. Valid choices: {settings.allowed_audiences}"

    try:
        result = run_graph(question, audience=audience, chat_history=chat_history or [])
        answer = result["answer"]
        scope = result.get("scope", "")
        sources = result.get("sources", [])
    except Exception:
        logger.exception("Inference failed for question: %s", question)
        return (
            "An error occurred while querying the Navy intelligence knowledge base. "
            "Please try again."
        )

    effective_scope = resolve_effective_scope(scope, sources)

    footer_lines = []
    if effective_scope in SCOPE_DISPLAY_METADATA:
        _, scope_text = SCOPE_DISPLAY_METADATA[effective_scope]
        footer_lines.append(f"[{scope_text}]")

    if effective_scope == "in_scope_with_docs" and sources:
        consolidated = consolidate_sources(sources)
        for item in consolidated:
            page_suffix = f" · {item['page_text']}" if item["page_text"] else ""
            footer_lines.append(f"  - {item['name']}{page_suffix}")

    if footer_lines:
        answer += "\n\n" + "\n".join(footer_lines)

    return answer


@mcp.tool()
def list_available_topics() -> str:
    """Return catalog of topic domains covered by the knowledge base."""
    topics = [
        "Enlistment eligibility — age, education, citizenship",
        "Moral character and criminal history waivers",
        "Medical conditions and physical fitness standards (PRT)",
        "Tattoo, body art, and appearance policy",
        "Navy ratings (job specialties) and ASVAB qualification scores",
        "Pay grades and basic pay (enlisted and officer)",
        "Basic Allowance for Housing (BAH) and Basic Allowance for Subsistence (BAS)",
        "Enlistment bonuses and special incentive pay",
        "TRICARE health insurance and dental/vision benefits",
        "Servicemembers Group Life Insurance (SGLI)",
        "Thrift Savings Plan (TSP) and Blended Retirement System (BRS)",
        "Dependent benefits and family support",
        "Recruit Training Command (boot camp) overview and requirements",
    ]
    return "Topics covered by the Navy RAG knowledge base:\n" + "\n".join(f"- {t}" for t in topics)


@mcp.tool()
def get_suggested_inquiries() -> list[str]:
    """Return suggested inquiries matching the recruiting intelligence interface."""
    return [
        "What is the Navy's tattoo policy?",
        "What medical conditions require a waiver?",
        "Can I join the Navy with a misdemeanor?",
        "What are the physical fitness standards?",
        "What are the age limits to enlist?",
        "Can someone with a GED enlist?",
    ]


@mcp.tool()
def get_document_summary(filename: str) -> str:
    """Retrieve metadata and sample content for a specific instruction document by filename."""
    collection = get_chroma_collection()
    results = collection.get(
        where={"filename": filename},
        limit=3,
        include=["documents", "metadatas"],
    )

    if not results["documents"]:
        return f"No document found with filename '{filename}' in the knowledge base."

    meta = results["metadatas"][0] if results["metadatas"] else {}
    source = meta.get("instruction_number") or meta.get("source") or filename

    preview = results["documents"][0][:500].strip()
    return (
        f"Document: {source}\n"
        f"Filename: {filename}\n"
        f"Audience: {meta.get('audience', 'unknown')}\n"
        f"Last ingested: {meta.get('ingested_at', 'unknown')}\n\n"
        f"Preview:\n{preview}..."
    )


if __name__ == "__main__":
    from navy_rag.config import validate_settings

    validate_settings()
    transport = "stdio"
    if "--transport" in sys.argv:
        idx = sys.argv.index("--transport")
        transport = sys.argv[idx + 1]

    mcp.run(transport=transport)
