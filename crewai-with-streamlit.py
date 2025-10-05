import streamlit as st
from crewai import Agent, Task, Crew, Process, LLM
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="CrewAI Research Assistant",
    page_icon="🤖",
    layout="wide"
)

# Configure Groq LLM
@st.cache_resource
def get_groq_llm():
    return LLM(
        model="groq/openai/deepseek-r1-distill-llama-70b",
        api_key=os.getenv("GROQ_API_KEY")
    )

groq_llm = get_groq_llm()

# Define your agents
def create_agents():
    researcher = Agent(
        role='Research Analyst',
        goal='Research and gather information about {topic}',
        backstory="""You are an expert research analyst with years of experience 
        in gathering and analyzing information. You're thorough and detail-oriented.""",
        verbose=False,
        allow_delegation=False,
        llm=groq_llm
    )

    writer = Agent(
        role='Content Writer',
        goal='Write engaging content about {topic}',
        backstory="""You are a skilled content writer who can transform research 
        into compelling and easy-to-understand content.""",
        verbose=False,
        allow_delegation=False,
        llm=groq_llm
    )
    
    return researcher, writer

# Define your tasks
def create_tasks(researcher, writer):
    research_task = Task(
        description="""Research the topic: {topic}
        Gather key facts, statistics, and interesting points.
        Focus on recent developments and important insights.""",
        expected_output="A detailed research report with key findings",
        agent=researcher
    )

    writing_task = Task(
        description="""Using the research provided, write a brief article about {topic}.
        Make it engaging and informative.
        Include an introduction, main points, and conclusion.""",
        expected_output="A well-written article of 300-400 words",
        agent=writer
    )
    
    return research_task, writing_task

# Streamlit UI
st.title("🤖 CrewAI Research Assistant")
st.markdown("### Powered by Groq LLM")

st.markdown("""
This app uses AI agents to research and write articles about any topic you choose.
- **Research Agent**: Gathers information and key insights
- **Writer Agent**: Creates engaging content based on research
""")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    api_key_status = "✅ Connected" if os.getenv("GROQ_API_KEY") else "❌ Not Found"
    st.info(f"Groq API Key: {api_key_status}")
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("This is a simple CrewAI demo that uses two agents working together to research and write content.")

# Main input
topic = st.text_input(
    "Enter a topic to research and write about:",
    placeholder="e.g., Artificial Intelligence in Healthcare",
    help="Enter any topic you'd like the AI agents to research and write about"
)

# Run button
if st.button("🚀 Start Research & Writing", type="primary", use_container_width=True):
    if not topic:
        st.warning("⚠️ Please enter a topic first!")
    elif not os.getenv("GROQ_API_KEY"):
        st.error("❌ GROQ_API_KEY not found in environment variables. Please add it to your .env file.")
    else:
        # Create placeholder for progress
        progress_placeholder = st.empty()
        output_placeholder = st.empty()
        
        try:
            with st.spinner("🔍 Agents are working..."):
                progress_placeholder.info("🔍 Research Agent is gathering information...")
                
                # Create agents and tasks
                researcher, writer = create_agents()
                research_task, writing_task = create_tasks(researcher, writer)
                
                # Create crew
                crew = Crew(
                    agents=[researcher, writer],
                    tasks=[research_task, writing_task],
                    process=Process.sequential,
                    verbose=True
                )
                
                progress_placeholder.info("✍️ Writer Agent is creating content...")
                
                # Run the crew
                result = crew.kickoff(inputs={'topic': topic})
                
                progress_placeholder.empty()
                
                # Display results
                st.success("✅ Task Completed!")
                
                st.markdown("---")
                st.markdown("### 📝 Final Article")
                
                # Display the result in a nice container
                with st.container():
                    st.markdown(result)
                
                # Download button
                st.download_button(
                    label="📥 Download Article",
                    data=str(result),
                    file_name=f"{topic.replace(' ', '_')}_article.txt",
                    mime="text/plain"
                )
                
        except Exception as e:
            st.error(f"❌ An error occurred: {str(e)}")
            st.info("💡 Make sure your GROQ_API_KEY is set correctly in the .env file")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>Built with CrewAI, Groq, and Streamlit</div>",
    unsafe_allow_html=True
)