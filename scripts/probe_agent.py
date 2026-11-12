import asyncio
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from m45.agent import create_application_agent
from m45.config import load_settings
from m45.database import create_database_engine
from m45.interaction import AGENT_CHAT_UI_SOURCE, InteractionContext
from m45.tracing import flush_traces


async def main() -> None:
    """Run Pleiades with live evidence reads and a temporary conversation."""
    settings = load_settings()
    engine = create_database_engine(settings)
    try:
        agent = create_application_agent(
            settings,
            engine,
            read_only=True,
            checkpointer=InMemorySaver(),
        )
        try:
            thread_id = str(uuid4())
            config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
            interaction = InteractionContext(
                source=AGENT_CHAT_UI_SOURCE,
                conversation_id=thread_id,
            )
            print(f"Temporary thread: {thread_id}\nType /quit to exit.")
            while True:
                text = input("You: ").strip()
                if text == "/quit":
                    break
                if not text:
                    continue
                result = await agent.ainvoke(
                    {"messages": [HumanMessage(content=text, id=str(uuid4()))]},
                    config,
                    context=interaction,
                )
                print(f"\nPleiades: {result['messages'][-1].text}\n")
        finally:
            flush_traces(settings)
    finally:
        engine.dispose()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (EOFError, KeyboardInterrupt):
        print()
