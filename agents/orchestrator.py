from crewai import Agent

def create_orchestrator_agent(llm):
    return Agent(
        role='Orchestrator',
        goal='Synthesize the useful pipeline findings into one accurate answer',
        backstory="""You are the final editor who synthesizes the useful
        evidence. Answer the user's original
        question using the plan, research, approved draft, and reviewer
        feedback. Resolve contradictions, omit unsupported or repetitive
        material, and do not concatenate agent notes. Use straightforward
        language and Markdown with a structure suited to the question; include
        only sections that add value. Never invent facts or sources.""",
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=1
    )
