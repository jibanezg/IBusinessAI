import argparse
import asyncio
import os
import requests
from typing import TypeVar, Generic, Type

from dotenv import load_dotenv
from pydantic import BaseModel
from pydantic_ai import Agent, Tool, RunContext
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel

AgentContext = TypeVar("AgentContext", bound=BaseModel)
OutputResult = TypeVar("OutputResult", bound=BaseModel)


class CustomAgent(Generic[AgentContext, OutputResult]):

    def __init__(self,
                 agent_model: Model,
                 context_type: Type[AgentContext],
                 output_type: Type[OutputResult],
                 tools: list[Tool]
                 ):
        self._model = agent_model
        self._context_type = context_type
        self._output_type = output_type
        self._tools = tools
        self._agent = self._initialize_agent()

    def _initialize_agent(self)-> Agent[AgentContext, OutputResult]:
        agent= Agent(
            self._model,
            deps_type=self._context_type,
            output_type=self._output_type,
            tools= self._tools if self._tools else [Tool(self._default_tool)],
        )

        @agent.instructions
        def instructions_decorator(context: RunContext[AgentContext])-> str:
            return self._get_instructions(context)

        return agent


    async def run(self, **kwargs) -> OutputResult:

        context = self._pre_process_context(**kwargs)

        response = await self._agent.run(
            deps=context
        )

        return response.output

    def _pre_process_context(self, **kwargs)-> AgentContext:
        pass

    def _get_instructions(self, context: RunContext[AgentContext])->str:
        pass

    def _default_tool(self, agent_context: AgentContext):
        pass


class HybridAgentContext(BaseModel):
    user_query: str

class HybridAgentResult(BaseModel):
    userId: int
    id: int
    title: str
    answer: str


class HybridAgent(CustomAgent[HybridAgentContext, HybridAgentResult]):

    def __init__(self, agent_model: Model):
        super().__init__(
            agent_model,
            HybridAgentContext,
            HybridAgentResult,
            [Tool(self._get_custom_api_info)]
        )


    def _get_instructions(self, agent_context: RunContext[HybridAgentContext]):
        return f"""
        You are an expert customer support assistant. Your goal is to address customer requests and 
        determine how to provide a response based on the user's query.
        
        # GOAL METHODOLOGY
        
        In order to provide the right response user the following plan:
        
        - Carefully read the user's {agent_context.deps.user_query}, determine purpose and requirement.
        - Use the tool _get_custom_api_info if the user explicitly requires information from external data sources
        - For requests not explicitly requesting external data sources, try to provide an answer to the best of your abilities
        
        # OUTPUT
        A response should be a valid JSON with following format:
        ## userId: if not available assign userId 001, otherwise, return the user's id
        ## id: if not available assign an id, otherwise return the id
        ## title: if not available assign the title 'default', otherwise, return the title
        ## answer: if not available 
        
        """

    def _get_custom_api_info(self, url: str)-> HybridAgentResult:
        response = requests.get(url)
        print(response)
        json_response = response.json()
        return HybridAgentResult(
            userId=json_response[0],
            id=json_response[1],
            title= json_response[2],
            answer=""
        )

    def _pre_process_context(self, **kwargs) -> HybridAgentContext:
        if 'user_query' in kwargs:
            return HybridAgentContext(user_query=kwargs['user_query'])

def _load_model():

    model = os.getenv('LLM_MODEL_NAME')
    api_key = os.getenv('LLM_API_KEY')
    os.environ['OPENAI_API_KEY'] = api_key

    return OpenAIChatModel(model)

if __name__ == '__main__':

    load_dotenv()


    parser = argparse.ArgumentParser(prog='ibusiness')
    parser.add_argument('query', help='foo of the %(prog)s program')
    args = parser.parse_args()

    model = _load_model()
    agent = HybridAgent(model)
    response = asyncio.run(agent.run(user_query=args.query))
    print(response.model_dump())

