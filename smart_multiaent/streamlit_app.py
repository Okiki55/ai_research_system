# streamlit_app.py

import streamlit as st
from orchestrator.manager import AIOrchestrator

st.set_page_config(
    page_title="AI Research System",
    page_icon="🤖",
    layout="wide"
)

# ---- Sidebar ----
st.sidebar.title("⚙️ Settings")
model_name = st.sidebar.text_input("Model name", value="mistralai/Mistral-7B-Instruct")
use_api = st.sidebar.checkbox("Use Hugging Face API", value=True)
hf_token = st.sidebar.text_input("Hugging Face Token", type="password")

revision_cycles = st.sidebar.slider("Revision cycles", 1, 5, 2)
st.sidebar.markdown("---")
st.sidebar.info("Built with ❤️ using Streamlit + Hugging Face")

# ---- Main UI ----
st.title("🧠 AI Research & Critique System")
st.markdown(
    """
    This app simulates collaboration between a **Researcher Agent** and a **Critic Agent**  
    to produce well-structured, refined AI research outputs.
    """
)

# ---- Input Section ----
user_prompt = st.text_area("💬 Enter your research topic or question:", height=120)

if st.button("🚀 Run AI Agents"):
    if not hf_token and use_api:
        st.error("Please provide your Hugging Face API token.")
    elif not user_prompt.strip():
        st.warning("Please enter a research topic or question first.")
    else:
        with st.spinner("Initializing AI system..."):
            orchestrator = AIOrchestrator(
                model_name=model_name,
                use_api=use_api,
                hf_token=hf_token
            )

        with st.spinner("🤖 Running Researcher and Critic agents..."):
            final_output = orchestrator.run(user_prompt, revision_cycles=revision_cycles)

        st.success("✅ Process complete!")
        st.subheader("🎯 Final Refined Output")
        st.write(final_output)

        # Optionally show conversation history
        with st.expander("🧩 View full reasoning process"):
            context = orchestrator.memory.get_context()
            st.text(context)
