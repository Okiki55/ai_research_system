# agents/manager.py
"""
Manager Agent
-------------
Coordinates the workflow between Researcher, Writer, and Critic agents.
Takes user input, delegates subtasks, and returns final polished output.
"""

from agents.researcher import ResearcherAgent
from agents.writer import WriterAgent
from agents.critic import CriticAgent


class ManagerAgent:
    def __init__(self):
        self.researcher = ResearcherAgent()
        self.writer = WriterAgent()
        self.critic = CriticAgent()

    def run(self, user_request, writing_style="informative", output_format="article"):
        print("[ManagerAgent] Received user request:", user_request)

        # Step 1: Research
        research_result = self.researcher.run(user_request)

        # Step 2: Write content
        written_content = self.writer.run(
            research_summary=research_result,
            writing_style=writing_style,
            output_format=output_format
        )

        # Step 3: Review and refine
        final_output = self.critic.run(written_content)

        print("[ManagerAgent] Task completed.")
        return final_output
