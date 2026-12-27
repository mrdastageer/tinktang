import json

from crewai import Task


def create_quick_response_task(agent, query):
    return Task(
        description=f"""Answer the user's request below. Do not repeat, quote, or
paraphrase it as a substitute for an answer. Fulfill the request directly and
concisely in simple, natural language. Use a short example only when it helps;
do not invent facts or numerical data. If it is unclear, ask one brief
clarifying question.

If asked your name, answer: "I'm ThinkTank, the AI assistant in this app."
Do not claim to be the underlying model or its provider.

<user_request>
{query}
</user_request>

Return only the response intended for the user.""",
        agent=agent,
        expected_output="A concise answer or requested content, not a copy of the user's request",
    )


def create_planning_task(agent, query):
    return Task(
        description=f"""Analyze the original user request and make a concise,
        relevant plan for answering it:

<user_request>
{query}
</user_request>

        Include the request type, key points to answer, and any necessary
        research or reasoning steps. Keep the plan focused; do not answer the
        user yet or invent requirements.""",
        agent=agent,
        expected_output="A focused plan that preserves the user's intent and constraints"
    )

def create_research_task(agent, plan, query=None, dataset=None):
    supplied_data = json.dumps(dataset, ensure_ascii=False) if dataset else "No dataset was supplied."
    return Task(
        description=f"""Answer the original request using the plan below.
        Use relevant facts, context, and examples to support the later answer.
        Do not claim to have browsed or verified sources that are not supplied.
        Do not invent statistics, citations, or findings; flag uncertainty.

Original request: {query or 'See the plan below.'}

Plan: {plan}

User-provided dataset: {supplied_data}

        Return concise, organized research notes, not a finished answer.""",
        agent=agent,
        expected_output="Relevant, accurate research notes with uncertainty made clear"
    )

def create_execution_task(
    agent,
    research,
    query=None,
    plan=None,
    previous_draft=None,
    critique=None,
):
    revision_context = ""
    if previous_draft is not None and critique is not None:
        revision_context = f"""

Previous draft:
{previous_draft}

Reviewer feedback to address:
{critique}

Revise the draft to resolve valid feedback. Do not add unsupported claims.
"""
    return Task(
        description=f"""Write a clear and useful response to the original request.

Original request: {query or 'Use the request described in the supplied context.'}

Plan: {plan or 'No separate plan was provided.'}

Research and evidence:
{research}
{revision_context}

        Select an appropriate level of detail and structure for the question.
        Prefer plain language, short sections, and relevant examples. Use a
        comparison table when it clarifies a comparison. Include Markdown
        Mermaid flowcharts or architecture diagrams only when they materially
        help explain a process or system. The Analyst creates structured charts
        separately; do not put chart JSON or invented data in the answer.
        Do not fabricate image-generation results, sources, facts, or data.
        Return only the draft intended for review.""",
        agent=agent,
        expected_output="A relevant, accurate Markdown answer ready for review"
    )

def create_analysis_task(agent, query, draft, dataset=None):
    supplied_data = json.dumps(dataset, ensure_ascii=False) if dataset else "null"
    return Task(
        description=f"""Analyze whether this answer needs a graph or an actual
        AI-generated explanatory illustration. Return exactly one JSON object
        with this shape:

{{
  "chart": null or {{
    "type": "bar|line|pie|doughnut|scatter|area",
    "title": "short title",
    "x_key": "existing dataset column",
    "y_keys": ["existing numeric dataset column"],
    "explanation": "brief, data-grounded explanation"
  }},
  "illustration": null or {{
    "title": "short title",
    "prompt": "specific prompt for one explanatory illustration",
    "alt_text": "accessible image description",
    "explanation": "brief caption"
  }},
  "chart_message": null or "why no suitable graph can be made"
}}

Original user question:
{query}

Draft answer:
{draft}

Dataset supplied by the user:
{supplied_data}

Use only columns and values in that dataset. Do not calculate, infer, estimate,
or fill missing values. If there is no suitable dataset, set chart to null and
explain that more data is needed only if a graph was requested. Choose line or
area for actual trends over ordered time, scatter for two numeric variables,
bar for category comparisons, and pie/doughnut only for non-negative parts of
a whole. Do not choose a graph just because the user mentions numbers.

Request an illustration only if it materially improves understanding, not for
every question. The illustration prompt must suit the original question,
contain no invented data, and describe one original educational/conceptual
image. Do not use this field for a flowchart, chart, screenshot, or code
diagram; Mermaid is used for technical diagrams. For ordinary questions with
no useful visual, return null for both chart and illustration.""",
        agent=agent,
        expected_output="One JSON object containing a validated chart plan, optional illustration prompt, and chart explanation",
    )


def create_critique_task(
    agent,
    draft,
    query=None,
    research=None,
    dataset=None,
    chart_spec=None,
):
    supplied_data = json.dumps(dataset, ensure_ascii=False) if dataset else "No user-provided dataset."
    supplied_chart = json.dumps(chart_spec, ensure_ascii=False) if chart_spec else "No chart proposed."
    return Task(
        description=f"""Review the draft against the user's actual request and
        the supplied research. Identify factual errors, unsupported or
        contradictory claims, irrelevant or repeated content, unclear language,
        missing important points, and any invented data or sources.

Original request: {query or 'Not provided.'}

Research: {research or 'Not provided.'}

Dataset: {supplied_data}

Structured chart proposal: {supplied_chart}

Draft:
{draft}

Verify that each chart field maps to the supplied data, the graph type fits
the data, units and axis labels are faithful, and there are no missing values
or misleading scales. Do not approve model-invented numbers.

Return concise, actionable findings and end with exactly `Overall Score: X/10`
where X is a number from 0 to 10. Recommend revisions for material issues.""",
        agent=agent,
        expected_output="A relevance- and evidence-based review with actionable feedback and Overall Score: X/10"
    )

def create_orchestration_task(
    agent,
    approved_content,
    query=None,
    critique=None,
    chart_spec=None,
):
    chart_context = json.dumps(chart_spec, ensure_ascii=False) if chart_spec else "No graph is included."
    return Task(
        description=f"""Prepare the final answer to the original request.

Original request: {query or 'Use the request described in the supplied material.'}

Approved draft:
{approved_content}

Reviewer feedback (apply only necessary corrections):
{critique or 'No separate reviewer feedback was provided.'}

Validated graph data:
{chart_context}

The draft is already reviewed. Do not redo research or planning. Preserve its
useful detail, make only necessary corrections supported by the feedback, and
avoid repeating information. Keep the answer concise while fully addressing the
request. If a graph is included, accurately explain what it shows. Return only
the final answer intended for the user.""",
        agent=agent,
        expected_output="One accurate, readable, well-structured answer to the original request"
    )
