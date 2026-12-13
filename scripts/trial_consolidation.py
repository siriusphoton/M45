import argparse
import asyncio
import json
from datetime import date
from typing import Any
from uuid import uuid4

from langchain.agents import create_agent  # pyright: ignore[reportUnknownVariableType]
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from sqlalchemy import select
from sqlalchemy.orm import Session

from m45.agent import create_configured_chat_model
from m45.config import load_settings
from m45.consolidation import (
    TRIAL_CONSOLIDATION_PROMPT,
    ConsolidationProposal,
    consolidation_evidence,
    validate_proposal_references,
)
from m45.consolidation_runs import ReviewedSource, save_consolidation
from m45.daily_log import (
    load_daily_source_messages,
    load_latest_daily_log_revision,
)
from m45.database import create_database_engine
from m45.interaction import AGENT_CHAT_UI_SOURCE, DISCORD_SOURCE
from m45.memory_ambiguities import MemoryAmbiguity
from m45.retrieval_tools import (
    create_daily_log_browse_tool,
    create_daily_log_read_tool,
    create_memory_account_read_tool,
    create_memory_account_search_tool,
    create_memory_ambiguity_read_tool,
    create_memory_ambiguity_search_tool,
    create_memory_search_tool,
    create_source_conversation_browse_tool,
    create_source_message_read_tool,
)
from m45.tracing import create_trace_handler, flush_traces


async def main(
    processing_day: date, *, save: bool = False, ambiguity_ids: tuple[int, ...] = ()
) -> None:
    """Review new trial messages or selected ambiguities and optionally save."""
    settings = load_settings()
    if settings.model_provider != "openai":
        raise ValueError("This native structured-output trial requires MODEL_PROVIDER=openai")
    engine = create_database_engine(settings)
    trace_handler = None

    try:
        if engine.url.database != "m45_trial" or engine.url.username != "m45_trial":
            raise ValueError("Use the m45_trial database and login")

        with Session(engine) as session:
            messages = load_daily_source_messages(
                session,
                processing_day=processing_day,
                eligible_sources=(AGENT_CHAT_UI_SOURCE, DISCORD_SOURCE),
            )
            if not messages and not ambiguity_ids:
                raise ValueError("No source messages found for this processing day")
            selected_ambiguities = list(
                session.scalars(
                    select(MemoryAmbiguity)
                    .where(MemoryAmbiguity.id.in_(ambiguity_ids))
                    .order_by(MemoryAmbiguity.id)
                )
            )
            missing_ids = set(ambiguity_ids) - {row.id for row in selected_ambiguities}
            if missing_ids:
                raise ValueError(f"Unknown ambiguity IDs: {sorted(missing_ids)}")
            initial_ambiguities = [row for row in selected_ambiguities if row.resolved_at is None]
            initial_source_ids = frozenset(message.id for message in messages)
            reviewed_ids = set(
                session.scalars(
                    select(ReviewedSource.source_message_id).where(
                        ReviewedSource.source_message_id.in_(initial_source_ids)
                    )
                )
            )
            pending_source_ids = initial_source_ids - reviewed_ids
            if not pending_source_ids and not initial_ambiguities:
                print("No unreviewed messages or selected open ambiguities; nothing to save.")
                return
            log = load_latest_daily_log_revision(
                session,
                processing_day=processing_day,
            )
            evidence = consolidation_evidence(
                processing_day=processing_day,
                messages=messages,
                pending_source_ids=pending_source_ids,
                initial_ambiguities=initial_ambiguities,
                daily_log=log.content if log is not None else None,
            )

        trace_handler = create_trace_handler(settings)
        config: RunnableConfig = {"run_name": "trial_consolidation"}
        if trace_handler is not None:
            config["callbacks"] = [trace_handler]

        middleware: list[AgentMiddleware[Any, None, ConsolidationProposal]] = [
            ModelCallLimitMiddleware[ConsolidationProposal, None](
                run_limit=8,
                exit_behavior="error",
            ),
            ToolCallLimitMiddleware[ConsolidationProposal, None](
                run_limit=20,
                exit_behavior="error",
            ),
        ]

        agent = create_agent(
            model=create_configured_chat_model(settings),
            tools=[
                create_memory_account_search_tool(engine),
                create_memory_account_read_tool(engine),
                create_memory_search_tool(engine, settings),
                create_source_message_read_tool(engine),
                create_source_conversation_browse_tool(engine),
                create_daily_log_read_tool(engine),
                create_daily_log_browse_tool(engine),
                create_memory_ambiguity_search_tool(engine),
                create_memory_ambiguity_read_tool(engine),
            ],
            system_prompt=TRIAL_CONSOLIDATION_PROMPT,
            response_format=ProviderStrategy(ConsolidationProposal, strict=True),
            middleware=middleware,
            name="trial_consolidation",
        )
        consolidation_id = uuid4()
        print(f"Consolidation ID: {consolidation_id}")
        print(
            f"Investigating {processing_day}: {len(pending_source_ids)} unreviewed messages; "
            f"{len(initial_ambiguities)} assigned open ambiguities; "
            f"{len(messages)} messages supplied for context."
        )
        result = await agent.ainvoke(  # pyright: ignore[reportUnknownMemberType]
            {"messages": [{"role": "user", "content": evidence}]},
            config=config,
        )

        proposal = ConsolidationProposal.model_validate(result.get("structured_response"))

        print("\n=== ATTEMPTED TOOL CALLS ===")
        for message in result["messages"]:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    print(f"{call['name']}: {json.dumps(call['args'], ensure_ascii=False)}")

        print("\n=== CONSOLIDATION PROPOSAL ===")
        print(proposal.model_dump_json(indent=2))
        if not save:
            validate_proposal_references(
                proposal,
                initial_source_ids=initial_source_ids,
                investigation_messages=result["messages"],
                initial_ambiguities=initial_ambiguities,
            )
            print("\nReference checks passed. Nothing saved or marked reviewed.")
            return

        with Session(engine) as session, session.begin():
            saved = save_consolidation(
                session,
                consolidation_id=consolidation_id,
                processing_day=processing_day,
                proposal=proposal,
                reviewed_source_ids=pending_source_ids,
                initial_source_ids=initial_source_ids,
                investigation_messages=result["messages"],
                initial_ambiguities=initial_ambiguities,
            )

        print("\n=== SAVED CONSOLIDATION ===")
        print(json.dumps(saved, indent=2, ensure_ascii=False))
        print("Structural checks passed; semantic quality still needs review.")
    finally:
        engine.dispose()
        if trace_handler is not None:
            flush_traces(settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preview or save memory consolidation in m45_trial."
    )
    parser.add_argument(
        "processing_day",
        type=date.fromisoformat,
        help="Processing day: YYYY-MM-DD",
    )
    parser.add_argument(
        "--ambiguity",
        type=int,
        action="append",
        default=[],
        help="Reconsider this saved ambiguity ID; repeat to select more than one.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save the validated proposal and mark its assigned messages reviewed.",
    )
    arguments = parser.parse_args()
    asyncio.run(
        main(
            arguments.processing_day,
            save=arguments.save,
            ambiguity_ids=tuple(arguments.ambiguity),
        )
    )
