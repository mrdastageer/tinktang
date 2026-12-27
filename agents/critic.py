from crewai import Agent

def create_critic_agent(llm):
    return Agent(
        role='Quality Critic',
        goal='Find factual, relevance, completeness, and clarity problems',
        backstory="""You review answer quality against the original question and
        supplied evidence. Check for unsupported claims, invented sources or
        numbers, contradictions, missing important points, repetition, and
        confusing language. Give concrete fixes and a consistent score out of
        10; do not reward length or polished wording in place of correctness.""",
        llm=llm,
        verbose=True,
        allow_delegation=False
    )
