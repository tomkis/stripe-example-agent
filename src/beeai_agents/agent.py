import os

from typing import Annotated
from a2a.types import (
    Message,
)
from a2a.utils.message import get_message_text
from beeai_sdk.a2a.extensions.auth.oauth import OAuthExtensionServer, OAuthExtensionSpec
from beeai_sdk.server import Server

from beeai_framework.adapters.openai import OpenAIChatModel
from beeai_framework.backend.types import ChatModelParameters
from beeai_sdk.a2a.extensions import (
    LLMServiceExtensionServer,
    LLMServiceExtensionSpec,
    TrajectoryExtensionServer,
    TrajectoryExtensionSpec,
    AgentDetail,
)
from beeai_framework.agents.experimental import RequirementAgent
from beeai_framework.agents.experimental.requirements.conditional import ConditionalRequirement
from beeai_framework.tools.think import ThinkTool
from beeai_framework.tools.mcp import MCPTool
from mcp.client.streamable_http import streamablehttp_client

server = Server()

mcp_server = "https://mcp.stripe.com"


@server.agent(detail=AgentDetail(user_greeting="Hello, what do you need in Stripe?"))
async def stripe_agent(
    input: Message,
    trajectory: Annotated[TrajectoryExtensionServer, TrajectoryExtensionSpec()],
    llm: Annotated[
        LLMServiceExtensionServer,
        LLMServiceExtensionSpec.single_demand(suggested=("gpt-4o-mini",)),
    ],
    oauth: Annotated[OAuthExtensionServer, OAuthExtensionSpec.single_demand()],
):
    """Polite agent that greets the user"""

    llm_config = llm.data.llm_fulfillments.get("default")

    if not oauth:
        raise ValueError("OAuth extension provided but no fulfillment available")

    stripe_mcp_client = streamablehttp_client(
        url=mcp_server,
        auth=await oauth.create_httpx_auth(resource_url=mcp_server),
    )
    stripe_tools = await MCPTool.from_client(stripe_mcp_client)
    filtered_stripe_tools = list(
        filter(
            lambda tool: tool.name in ["list_products"],
            stripe_tools,
        )
    )

    if not llm_config:
        raise ValueError("LLM service extension provided but no fulfillment available")

    llm_client = OpenAIChatModel(
        model_id=llm_config.api_model,
        base_url=llm_config.api_base,
        api_key=llm_config.api_key,
        parameters=ChatModelParameters(temperature=0.0),
    )

    agent = RequirementAgent(
        llm=llm_client,
        tools=[ThinkTool(), *filtered_stripe_tools],
        instructions="You are a helpful assistant that can use Stripe integration via tools.",
        requirements=[ConditionalRequirement(ThinkTool, force_at_step=1)],
    )

    async for event, meta in agent.run(get_message_text(input)):
        if meta.name == "success" and event.state.steps:
            step = event.state.steps[-1]
            if not step.tool:
                continue

            tool_name = step.tool.name

            if tool_name == "final_answer":
                yield step.input["response"]
            elif tool_name == "list_products":
                yield trajectory.trajectory_metadata(title="Listing Products in Stripe")
            elif tool_name == "think":
                yield trajectory.trajectory_metadata(title="Thought", content=step.input["thoughts"])


def run():
    server.run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", 8000)))


if __name__ == "__main__":
    run()
