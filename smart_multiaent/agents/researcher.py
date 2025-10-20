# agents/researcher.py
"""
Researcher Agent
----------------
This agent handles research-oriented tasks such as:
- understanding the user query
- searching the web or internal data (if available)
- summarizing the gathered information

It outputs structured text the Writer or Manager Agent can use.
"""

from langchain import LLMChain, PromptTemplate
from core.llm_utils import load_llm
from core.tools import web_search_tool  # we'll create this later (simple web search)

# Define the prompt template that instructs the agent how to "think"
research_prompt = PromptTemplate(
    input_variables=["topic"],
    template="""
You are an AI research assistant. Your job is to gather key insights about the following topic:
"{topic}"

Search online or use your knowledge base to identify the most relevant points, facts, and summaries.

Return your findings in this structured format:
1. Summary (2–3 sentences)
2. Key points (bulleted)
3. References (if available)
"""
)

class ResearcherAgent:
    def __init__(self, model_name="mistralai/Mistral-7B-Instruct", provider="huggingface"):
        self.llm = load_llm(provider=provider, model_name=model_name)
        self.chain = LLMChain(prompt=research_prompt, llm=self.llm)

    def run(self, topic):
        """Executes the research task for a given topic."""
        print(f"[ResearcherAgent] Researching topic: {topic}")
        # Optional: get quick web info to add context
        web_info = web_search_tool(topic)
        # Combine the web info with the topic for better context
        input_text = f"{topic}\n\nAdditional context from web:\n{web_info}"
        result = self.chain.run(topic=input_text)
        return result
