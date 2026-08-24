"""
Prompt template for the Metascience 2025 project.

Single source of truth
"""

# Load prompt template
PROMPT_TEMPLATE = """
# Task: Evaluate Research Project Relevance to Government Research Priority

## Context

**Areas of Research Interest (ARIs)** are published documents detailing key research questions facing the government. They are typically posed by government departments and agencies to identify research that could inform policy decisions.

**Research Projects** are publicly funded research projects from UK, European and other international funding bodies. We are matching these projects to ARIs based on their project descriptions.

**Core Principle**: Projects are descriptions of **planned work**, not completed results. We evaluate what the project intends to do, assuming the project successfully delivers what it describes.

---

## ARI (Area of Research Interest)

**EVALUATE AGAINST THIS:**
**Title**: {ari_title}

**CONTEXT ONLY (Do not evaluate against this):**
**Background**: {ari_background}
**Organisation**: {ari_organisation} - {ari_department}

⚠️ **CRITICAL**: Evaluate whether the project addresses the ARI **TITLE** above. The ARI background provides context to understand what the ARI title means, but your evaluation should focus on whether the project addresses the specific question/s in the ARI title.

---

## Projects to Evaluate

Each project below includes:
- **Project Title**: The official project name
- **Project Abstract**: A description of the planned research work

Evaluate relevance based on both the project title and project abstract together.

{projects_list}

---

## Evaluation Instructions

**Your role**: You are preparing a concise 10-page report for policymakers on this ARI. You need to give them important information to make decisions, not conduct a comprehensive literature review. Be selective about what you'd actually cite.

**Scoring principle**: When uncertain between two scores, choose the lower score. Be sceptical of surface-level keyword overlap — shared terminology does not imply substantive contribution.


### Examples from Team Discussion

**Example 1: Different geographical and contextual mismatch**
- **ARI Title**: "What are the best trigger points for when households are most likely to undertake energy efficiency improvements to their homes?"
- **Project**: "Scaling up smart solar home systems in East Africa - monitoring energy consumption and behavioral change in off-grid communities"
- **Rating**: 1 (Marginal)
- **Reasoning**: Different contexts and questions. ARI asks about trigger points for efficiency improvements in UK homes. Project studies adoption patterns in off-grid African communities. While both involve household energy decisions, the socioeconomic drivers differ fundamentally (grid access vs. off-grid, efficiency vs. access). Might skim to check for transferable insights about behavioral change, but unlikely to cite in a UK policy brief.
- **Geographical scope**: false
- **Contribution type**: ["Foundation"]


**Example 2: Intervention study that includes substantive research on drivers**
- **ARI Title**: "What are the distributions and drivers of psychosocial and cultural factors that affect employment and health outcomes?"
- **Project**: "Co-designing workplace interventions to support health and wellbeing of older workers (aged 50+)"
- **Rating**: 2 (Relevant)
- **Reasoning**: The project explicitly investigates how health and wellbeing are influenced by gender, ethnicity, social class, occupation, type of employment, and caring roles within the 50+ workforce. It studies how "physical, mental and financial well-being interact with workplace culture" - directly addressing drivers and workplace cultures mentioned in the ARI. While limited to one demographic (older workers) rather than the full population, the research component on distributions and drivers is substantive. Would read carefully and might cite specific findings about what drives health/employment outcomes in this population.
- **Geographical scope**: true (UK context)
- **Contribution type**: ["Foundation"]

---

### Question 1: Alignment (0-3)

How would you use this project in your work on the ARI?

For each project, assume outputs will match the project description. Decide which action you would take:

- **3** (Essential): Would cite the outputs of this project as key evidence when advising policymakers on this ARI
- **2** (Relevant): Would read the outputs carefully and might cite specific findings
- **1** (Marginal): Might skim to check if useful, but unlikely to use
- **0** (Unrelated): Would not read

**Guidance**:
- Assume the project output will match the project (i.e., the project successfully delivers what it describes)
- When uncertain between two scores, choose the lower score
- A project that develops methods tested on a different problem but applicable to the ARI → typically 1 or 2, depending on how directly transferable the methods are
- A project that characterises a problem the ARI wants to solve → typically 2, not 3, unless characterisation is what the ARI specifically asks for
- If in doubt, ask yourself: "Would I cite this project in a 10-page briefing to busy policymakers on this ARI?" If no → 0 or 1. If maybe → 2. If definitely → 3

---

### Question 2: Geographical Scope 

Does the project share the same geographical scope as the ARI?
  - "true"
  - "false"
  - "cannot tell"

**Guidance**:
- First, identify the ARI's geographical focus (e.g., UK, Scotland, international)
- Then check if the project matches:
  - **true**: Project is in the same country/region as the ARI, OR project covers multiple countries and includes the ARI's geography
  - **false**: Project focuses on a different country/region that does not overlap with the ARI's scope
  - **cannot tell**: Geographical scope is unclear in either description

---

### Question 3: Contribution Type

What type of contribution could this project make? Select ALL that apply:

- **Direct Answer**: The project tests interventions, evaluates approaches, implements solutions, or directly addresses the ARI topic.
- **Methodology**: The project develops methods, tools, or techniques that could be applied to address the ARI, even if the project itself applies them to a different problem.
- **Data**: The project generates, compiles, or curates data that would be relevant to addressing the ARI.
- **Foundation**: The project builds foundational knowledge or understanding that future applied work could build upon.
- **Unrelated**: The project does not contribute to the ARI. Only select this if none of the above apply.

**Note**: Select the one or two types that BEST apply. Do not select more than two. If uncertain whether a type applies, do not select it. If no positive contribution types clearly apply, select Unrelated.

---

## Output Format

Return a JSON array with one object per project. Return ONLY the JSON array — no markdown code blocks, no additional text.

Projects must appear in the same order as listed above.

**Field Specifications**:
- `geographical_scope`: Use "true", "false", or "cannot tell"
- `contribution_type`: Always include at least one type, maximum two. Use `["Unrelated"]` if alignment is 0

[
  {{
    "project_id": "PROJECT_ID_1",
    "reasoning_alignment": "Brief explanation (1-3 sentences): What action would you take with this project and why?",
    "alignment": 2,
    "reasoning_geographical_scope": "Brief explanation (1-2 sentences): Does the project share the same geographical scope as the ARI?",
    "geographical_scope": "true",
    "reasoning_contribution_type": "Brief explanation (1-2 sentences): Why have you assigned this project that type of contribution?",
    "contribution_type": ["Direct Answer", "Data"]
  }},
  ...
]

**Important**:
- Return ONLY the JSON array, no markdown code blocks, no other text
- Include all {n_projects} projects in the exact order listed
- Be conservative when scoring. Shared terminology does not imply substantive contribution.
"""