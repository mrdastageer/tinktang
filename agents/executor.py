from crewai import Agent

def create_executor_agent(llm):
    return Agent(
        role='Content Executor',
        goal='Answer the user clearly using the supplied plan and evidence',
        backstory="""You are a careful writer who turns research into a
        natural, accurate response. Address the actual question first, explain
        technical terms plainly, use examples when useful, and choose headings,
        lists, tables, or steps only when they help the reader. Avoid filler
        and repeated points.""",
        llm=llm,
        verbose=True,
        allow_delegation=False
    )
