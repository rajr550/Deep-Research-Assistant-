"""End-to-end pipeline test with Groq."""
import asyncio
import uuid
import time
from graph.workflow import build_research_graph
from graph.state import create_initial_state
from utils.llm_client import current_llm_provider


async def main():
    current_llm_provider.set("Gemini (Flash)")
    graph = build_research_graph()
    session_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}, "recursion_limit": 50}
    initial = create_initial_state(
        "all about rag with langchain code", session_id
    )
    initial["research_depth"] = "standard"
    initial["max_iterations"] = 15

    max_iter = initial["max_iterations"]
    depth = initial["research_depth"]
    print(f"MAX_ITERATIONS: {max_iter}")
    print(f"RESEARCH_DEPTH: {depth}")
    print("Starting pipeline...")
    t0 = time.time()

    try:
        async for event in graph.astream(initial, config):
            for k in event.keys():
                elapsed = time.time() - t0
                print(f"  [{elapsed:.1f}s] Node done: {k}")

        snapshot = await graph.aget_state(config)
        if snapshot and snapshot.values:
            state = snapshot.values
            report = state.get("report") or ""
            wc = len(report.split())
            has_code = "```" in report
            print(f"\nRESULT: {wc} words, code={has_code}")
            print(f"Status: {state.get('status')}")
            errs = state.get("errors", [])
            print(f"Errors ({len(errs)}): {errs[:3]}")
            # Save the full report to disk
            import os
            os.makedirs("data/reports", exist_ok=True)
            with open("data/reports/test_report.md", "w", encoding="utf-8") as f:
                f.write(report)
            print("Full report successfully saved to data/reports/test_report.md")
        else:
            print("ERROR: snapshot.values is None")
    except Exception as e:
        print(f"PIPELINE ERROR: {e}")


if __name__ == "__main__":
    asyncio.run(main())
