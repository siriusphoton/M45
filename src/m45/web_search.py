import httpx
from langchain_core.tools import BaseTool, tool

WEB_SEARCH_TOOL_NAME = "web_search"
WEB_SEARCH_RESULT_LIMIT = 3


def create_tavily_web_search_tool(api_key: str) -> BaseTool:
    @tool(WEB_SEARCH_TOOL_NAME)
    def web_search(query: str) -> str:
        """Search the public web for current or externally verifiable information.

        Keep the query concise. Do not include private personal details unless the
        user explicitly requests a personalized search and those details are needed.
        """
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "query": query,
                    "search_depth": "basic",
                    "max_results": WEB_SEARCH_RESULT_LIMIT,
                    "topic": "general",
                    "auto_parameters": False,
                    "include_answer": False,
                    "include_raw_content": False,
                    "include_images": False,
                },
            )
            response.raise_for_status()
            results = response.json()["results"]

        if not results:
            return "No web search results found."

        return "\n\n".join(
            (
                f"Title: {result.get('title') or 'Untitled result'}\n"
                f"URL: {result.get('url') or 'URL unavailable'}\n"
                f"Snippet: {result.get('content') or 'No snippet available.'}"
            )
            for result in results
        )

    return web_search
