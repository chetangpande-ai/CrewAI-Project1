from crewai import Agent, Task, Crew, Process, LLM
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Configure Groq LLM
groq_llm = LLM(
    model="groq/openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY")
)

# Define your agents
researcher = Agent(
    role='Research Analyst',
    goal='Research and gather information about {topic}',
    backstory="""You are an expert research analyst with years of experience 
    in gathering and analyzing information. You're thorough and detail-oriented.""",
    verbose=True,
    allow_delegation=False,
    llm=groq_llm
)

writer = Agent(
    role='Content Writer',
    goal='Write engaging content about {topic}',
    backstory="""You are a skilled content writer who can transform research 
    into compelling and easy-to-understand content.""",
    verbose=True,
    allow_delegation=False,
    llm=groq_llm
)

# Define your tasks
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

# Create your crew
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.sequential,  # Tasks will be executed one after another
    verbose=True
)

# Run the crew
if __name__ == "__main__":
    result = crew.kickoff(inputs={'topic': 'Artificial Intelligence in Healthcare'})
    print("\n\n========================")
    print("FINAL RESULT:")
    print("========================")
    print(result)