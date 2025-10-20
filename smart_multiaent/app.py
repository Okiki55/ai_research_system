# app.py

from orchestrator.manager import AIOrchestrator

def main():
    print("🤖 Welcome to your AI Research & Critique System!")
    print("Type 'exit' anytime to quit.\n")

    # Initialize the orchestrator (you can change model here)
    orchestrator = AIOrchestrator(
        model_name="mistralai/Mistral-7B-Instruct",
        use_api=True,           # Set to False to load locally
        hf_token="your_huggingface_tohf_oyOfCNsvLUeaFsXTjsaBkKeGeXzmAVqwaBken_here"  # Replace with your token
    )

    while True:
        user_prompt = input("🗣️ Enter your research topic or idea: ")

        if user_prompt.lower() == "exit":
            print("👋 Goodbye!")
            break

        # Run the multi-agent reasoning system
        final_output = orchestrator.run(user_prompt)

        print("\n🎯 FINAL RESULT:")
        print(final_output)
        print("-" * 80)

if __name__ == "__main__":
    main()
