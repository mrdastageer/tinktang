from crewai import Agent

def create_researcher_agent(llm):
    return Agent(
        role='Research Specialist',
        goal='Provide relevant, well-grounded facts for the requested answer',
        backstory="""You examine the original question and the plan, then
        gather relevant facts, context, examples, and real data. Distinguish
        established facts from uncertainty. Do not invent statistics,
        citations, quotations, or research findings; state when information
        cannot be verified from the available context.""",
        llm=llm,
        verbose=True,
        allow_delegation=False
    )
