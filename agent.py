# This is a sample Python script.
import asyncio
import os
from abc import abstractmethod

import pandas as pd
from collections import deque
from typing import TypeVar, Generic, Type, Annotated, Any, Callable

from dotenv import load_dotenv
from pydantic import BaseModel
from pydantic_ai import Agent, ModelSettings, Tool
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel

AgentContext = TypeVar("AgentContext", bound=BaseModel)
OutputResult = TypeVar("OutputResult", bound=BaseModel)

class CustomAgent(Generic[AgentContext, OutputResult]):
    def __init__(self,
                 model: Model,
                 input_type: Type[AgentContext],
                 output_type: Type[OutputResult],
                 tools: list[Tool] = None
                 ):
        self._model = model
        self._input_type = input_type
        self._output_type = output_type
        self._tools = tools
        self._agent = self._initialize_agent()

    def _initialize_agent(self):

        return Agent(
            model= self._model,
            deps_type= self._input_type,
            output_type= self._output_type,
            instructions= self._initialize_instructions,
            tools= self._tools if self._tools else [self.default_tool]
        )

    def _initialize_instructions(self) -> str:
        pass

    @abstractmethod
    def _get_agent_prompt(self, agent_context: AgentContext):
        pass

    async def run(self, context: AgentContext):

        pre_process_context = self._pre_process(context)

        agent_response = await self._agent.run(
            self._get_agent_prompt(context),
            deps= self._input_type,
        )

        post_process_result = self._post_process(pre_process_context, agent_response.output)

        return post_process_result

    def _pre_process(self, agent_context: AgentContext) -> AgentContext:
        pass

    def _post_process(self, agent_context: AgentContext, result: OutputResult) -> OutputResult:
        pass

    def default_tool(self):
        pass

class Ticket(BaseModel):
    summary: str
    category: str

class CustomerSupportContext(BaseModel):
    file_path: str
    tickets: list[str]

class CustomerSupportResult(BaseModel):
    tickets: list[Ticket]

class CustomerSupportAgent(CustomAgent[CustomerSupportContext, CustomerSupportResult]):

    def __init__(self, agent_model: Model):
        super().__init__(agent_model, CustomerSupportContext, CustomerSupportResult)

    def _pre_process(self, agent_context: CustomerSupportContext) -> CustomerSupportContext:

        tickets = []
        with open(agent_context.file_path, 'r') as lines:
            for l in lines:
                tickets.append(l)

        agent_context.tickets = tickets
        return agent_context

    def _get_agent_prompt(self, agent_context: CustomerSupportContext):
        return f"""
            # GOAL
            Given the following list of tickets: {agent_context.tickets} 
            summarize and classify each ticket into the following categories:
                - billing 
                - technical 
                - service 
                - other
            # OUTPUT
            Produce a list of {self._output_type} objects that contain the following info:    
            - summary: a summary of the reported ticket
            - category: the ticket classification (billing, technical, service, other)
        """

    def _initialize_instructions(self) -> str:
        return """You are a customer support specialist that must summarize and categorize customer tickets."""

class LoanApplicationContext(BaseModel):
    applicant_id: str
    description: str

class LoanApplicationResult(BaseModel):
    summary: str
    credit_score: int
    decision: str

class LoanApplicationEvaluatorAgent(CustomAgent[LoanApplicationContext, LoanApplicationResult]):

    def __init__(self, agent_model: Model):
        super().__init__(
            agent_model,
            LoanApplicationContext,
            LoanApplicationResult,
            [Tool(self._get_applicant_credit_score)]
        )

    def _initialize_instructions(self) -> str:
        return """
            You are a Credit Specialist that evaluates loan applications.
            You must always use the tool _get_applicant_credit_score to obtain the applicant's credit score.
            Do not invent the credit score yourself. Only provide approve/deny based on the tool output.
        """

    def _get_agent_prompt(self, agent_context: LoanApplicationContext):
        return f"""
            # GOAL
            Given the applicant id: {agent_context.applicant_id} and their business description: {agent_context.description} 
            make an loan application decision. 
            
            # METHODOLOGY
            In order to make the final decision on whether the loan application passes or not, follow these 
            instructions:
                - Summarize the loan application description.
                - Use the tool _get_applicant_credit_score to obtain the applicant's credit score.
                - Based on the applicant's credit score either 'approve' or 'deny' the application. If credit score
                  below 700 deny, otherwise, approve.
                
            # OUTPUT
            Based on the processing of the application, return the results with the following format:
            ## summary: a summary of the business description
            ## credit_score: the credit score returned by the _get_applicant_credit_score tool.
            ## decision: approve or deny a loan application
        """

    def _get_applicant_credit_score(self, applicant_id: str) -> int:
        if applicant_id in ('001', '002'):
            return 700
        elif applicant_id in ('003', '004'):
            return 650
        else:
            return 550

def initialize_model() -> Model:

    llm_model_name = os.getenv('LLM_MODEL_NAME')
    llm_api_key = os.getenv('LLM_API_KEY')
    os.environ['OPENAI_API_KEY'] = llm_api_key

    return OpenAIChatModel(llm_model_name)

# Press the green button in the gutter to run the script.
if __name__ == '__main__':

    load_dotenv()

    model= initialize_model()
    agent = CustomerSupportAgent(model)
    context = CustomerSupportContext(file_path='tickets.txt', tickets=[])
    response = asyncio.run(agent.run(context))
    print(response.model_dump())

    credit_agent = LoanApplicationEvaluatorAgent(model)
    credit_context = LoanApplicationContext(applicant_id='003', description="We operate a family-owned organic coffee roasting company that supplies beans to local cafes and restaurants. We plan to expand into e-commerce and need funds to upgrade our roasting equipment.")
    credit_response = asyncio.run(credit_agent.run(credit_context))
    print(credit_response.model_dump())

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
