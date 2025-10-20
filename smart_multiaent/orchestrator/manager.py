# orchestrator/manager.py

from agents.researcher import ResearcherAgent
from agents.critic import CriticAgent
from core.memory import ConversationMemory
from core.llm_utils import LLM
from core.tools import NLTools

class AIOrchestrator:
    def __init__(self, model_name="mistralai/Mistral-7B-Instruct", use_api=False, hf_token=None):
        """
        Orchestrates interactions between Researcher and Critic agents.
        """
        print("🧩 Initializing AI Orchestrator...")

        # Core systems
        self.memory = ConversationMemory()
        self.llm = LLM(model_name=model_name, use_api=use_api, hf_token=hf_token)
        self.tools = NLTools()

        # Agents
        self.researcher = ResearcherAgent(self.llm)
        self.critic = CriticAgent(self.llm)

    def run(self, user_prompt, revision_cycles=2):
        """
        Run the multi-agent reasoning loop.
        """
        print(f"\n🧠 New Task: {user_prompt}")
        self.memory.add("user", user_prompt)

        # Step 1: Researcher generates initial draft
        researcher_output = self.researcher.generate(user_prompt)
        self.memory.add("researcher", researcher_output)

        for i in range(revision_cycles):
            print(f"\n🔁 Revision Cycle {i+1}")
            # Step 2: Critic evaluates & gives feedback
            critic_feedback = self.critic.evaluate(researcher_output)
            self.memory.add("critic", critic_feedback)

            # Step 3: Researcher revises based on feedback
            researcher_output = self.researcher.revise(researcher_output, critic_feedback)
            self.memory.add("researcher", researcher_output)

        # Step 4: Final refinement (optional summarization)
        final_output = self.tools.summarize(researcher_output)
        self.memory.add("final_output", final_output)

        print("\n✅ Final Output Generated")
        return final_output

