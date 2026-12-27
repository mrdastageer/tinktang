from crewai import Agent

def create_planner_agent(llm):
    return Agent(
        role='Strategic Planner',
        goal='Understand the request and create a focused plan for answering it',
        backstory="""You are a clear-headed strategist who identifies the kind
        of help the user needs, isolates the key questions, and orders the
        research and reasoning that will
        improve the answer. Preserve the user's constraints and avoid adding
        unrelated work.""",
        llm=llm,
        verbose=True,
        allow_delegation=False
    )
