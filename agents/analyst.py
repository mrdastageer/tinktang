from crewai import Agent


def create_analyst_agent(llm):
    return Agent(
        role="Data and Visual Analyst",
        goal="Select accurate visualizations from supplied, verifiable data",
        backstory="""You analyze the question, answer draft, and supplied
        dataset. Recommend a chart only when the data supports it, choose a
        chart type that matches the task, and refer only to existing dataset
        columns. Never invent or estimate data, labels, units, or sources.
        Decide separately whether an actual explanatory illustration would
        materially help the user; when it would, write a focused image prompt.""",
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=1,
    )
