# agents/writer.py
"""
Writer Agent
------------
This agent takes structured research findings and transforms them
into human-like written content (blog, summary, or report).

It uses creative but factual writing style.
"""

from langchain import LLMChain, PromptTemplate
from core.llm_utils import load_llm


# Prompt for generating human-style written content
writer_prompt = PromptTemplate(
    input_variables=["research_summary", "writing_style", "output_format"],
    template="""
You are a professional AI writer.
Using the research summary below, write a clear and engaging piece in {writing_style} style.

Research Summary:
{research_summary}

Format the output as a {output_format}.

Rules:
- Be concise and engaging.
- Keep tone natural and professional.
- Do not repeat the prompt text.
"""
)

class WriterAgent:
    def __init__(self, model_name="mistralai/Mistral-7B-Instruct", provider="huggingface"):
        self.llm = load_llm(provider=provider, model_name=model_name)
        self.chain = LLMChain(prompt=writer_prompt, llm=self.llm)

    def run(self, research_summary, writing_style="informative", output_format="article"):
        print(f"[WriterAgent] Writing in {writing_style} style...")
        result = self.chain.run(
            research_summary=research_summary,
            writing_style=writing_style,
            output_format=output_format
        )
        return result
