# agents/critic.py
"""
Critic Agent
------------
This agent reviews written content for clarity, coherence,
grammar, and factual accuracy. It suggests edits or directly
returns an improved version.
"""

from langchain import LLMChain, PromptTemplate
from core.llm_utils import load_llm


critic_prompt = PromptTemplate(
    input_variables=["content"],
    template="""
You are an expert content reviewer and editor.
Review the following text for clarity, logical flow, grammar, and tone.

Content:
{content}

Return an improved version that:
- Fixes errors
- Enhances readability
- Keeps the original meaning intact
- Uses natural human phrasing
"""
)

class CriticAgent:
    def __init__(self, model_name="mistralai/Mistral-7B-Instruct", provider="huggingface"):
        self.llm = load_llm(provider=provider, model_name=model_name)
        self.chain = LLMChain(prompt=critic_prompt, llm=self.llm)

    def run(self, content):
        print(f"[CriticAgent] Reviewing content quality...")
        result = self.chain.run(content=content)
        return result
