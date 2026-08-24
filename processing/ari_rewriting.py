"""
ari_rewriting.py

Rewrites raw Areas of Research Interest (ARIs) using an LLM to produce
structured, academically-worded versions suitable for semantic matching
against research project abstracts.

Each ARI is rewritten to include: a rewritten title and background,
research questions, keyword tags, COFOG government function categories,
UN Sustainable Development Goal classifications, and suggested
methodologies.

Pipeline position:
    (data harvesting) → THIS → training_01_create_candidate_pairs.ipynb

Inputs:
    - ../data/ARIdataset_20260512.parquet
      Columns: engage_db_id, title, description, organisation, organisation_department

Outputs:
    - cached/ARI_rewriting/batch_*.txt
      JSON files, each containing a list of rewritten ARIs with fields:
      id, rewritten_title, rewritten_background, research_questions,
      tags, cofog_categories, sdg_goals, methodologies

Environment variables:
    - OPENAI_KEY: OpenAI API key
    - REWRITE_ARI_MODEL: Model to use (default: gpt-5-mini)
    - REWRITE_ARI_CACHE: Output directory for rewritten ARI batches
      (default: cached/ARI_rewriting)

Note on identifiers:
    This script uses `engage_db_id` (renamed to `id` internally) as the
    primary ARI identifier. The Engage database is more complete than
    ari.org.uk and includes regional ARIs.
"""

import pandas as pd
from openai import OpenAI
import concurrent.futures
from datetime import datetime
from tqdm import tqdm
import time
import json
import os
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

try:
    OPENAI_KEY = os.environ["OPENAI_KEY"]
    REWRITE_ARI_MODEL = os.environ.get("REWRITE_ARI_MODEL", "gpt-5-mini")
except KeyError as e:
    print(f"Missing environment variable: {e}")
    import sys
    sys.exit(1)

# Initialize OpenAI client
client = OpenAI(api_key=OPENAI_KEY)

# Create cache directory
CACHE_DIR = Path(os.getenv("REWRITE_ARI_CACHE", "cached/ARI_rewriting"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Define Pydantic models
class RewrittenARI(BaseModel):
    id: str
    rewritten_title: str
    rewritten_background: str
    research_questions: List[str]
    tags: List[str]
    cofog_categories: List[str]
    sdg_goals: List[str]
    methodologies: List[str]

class ARIsResponse(BaseModel):
    aris: List[RewrittenARI]


def get_completion(prompt, model="gpt-5-mini"):
    """Request to GPT using OpenAI library for multiple ARIs"""
    messages = [{"role": "user", "content": prompt}]
    response = client.beta.chat.completions.parse(
        model=model,
        messages=messages,
        response_format=ARIsResponse,
    )        
    
    return response.choices[0].message.parsed.aris


def create_prompt(aris_lst):
    return f"""Your task is to rewrite Areas of Research Interest (ARIs) according to the guidelines below. An ARI is a question or topic where a government body is seeking research expertise or evidence to inform policy decisions.

## **Rewrite ARIs for Academic Matching**

You will receive a JSON list of ARIs. Your task is to transform each ARI into a format optimized for matching with research project abstracts while maintaining clarity.

### **Input Format**
Each ARI contains:
- `id`
- `title`
- `description`
- `organisation`
- `organisation_department` (may be empty)

### **Output Format**
Return a JSON list where each object contains:
```json
{{
  "id": "<the same id from the input>",
  "rewritten_title": "<research-oriented title>",
  "rewritten_background": "<transformed text with research focus>",
  "research_questions": ["<key research questions>"],
  "tags": ["<relevant keywords>"],
  "cofog_categories": ["<relevant COFOG categories>"],
  "sdg_goals": ["<relevant SDG goals>"],
  "methodologies": ["<relevant research methodologies>"]
}}
```

---

### **Transformation Rules for Academic Matching**

1. **Identify Research Questions and Knowledge Gaps**  
   - Extract or formulate explicit research questions from the ARI, **preserving all specific sub-topics and technical areas**
   - Highlight knowledge gaps that require academic expertise
   - Frame policy challenges as research problems **without losing concrete details about what is being studied**
   - If the original lists multiple specific research interests, **maintain each one as a distinct research question**

2. **Enhance Domain-Specific Terminology**  
   - Incorporate relevant academic and technical terminology used in the field
   - Maintain accessibility while using discipline-appropriate language
   - Replace bureaucratic terms with their academic equivalents

3. **Focus on Methodology and Evidence Needs**  
   - Identify types of evidence, data, or analysis that would address the policy challenge
   - Suggest relevant research methodologies (e.g., "longitudinal studies," "qualitative analysis," "predictive modeling")
   - Highlight measurement or evaluation components

4. **Structure for Research Relevance**  
   - Begin with context and significance to research community, **retaining organizational details and specific initiatives**
   - Emphasize theoretical or empirical contributions potential
   - Include interdisciplinary connection points
   - **Preserve all specific named programs, partnerships, timelines, and measurable targets** from the original
   - End with practical applications or policy implications

5. **Maintain Core Information Clarity**
   - **Keep ALL critical technical terms, specific program names, and organizational context**
   - Include relevant government department where it gives context
   - Preserve the objective and goals using academic framing
   - **Retain concrete details:** numeric targets, dates, geographic specifics, named technologies, partnership names, and policy mechanisms
   - **Do not replace specific concepts with generic equivalents**

6. **Create Research-Focused Tags**
   - Include methodological keywords (e.g., "quantitative analysis," "machine learning")
   - Add theoretical framework keywords (e.g., "behavioral economics," "systems theory")
   - Include domain-specific technical terms

7. **Apply COFOG Classification**
   - Use one or more COFOG classes if applicable. Definitions:
      - "General Public Services": Administration and governance, including executive, legislative, fiscal management, external affairs, foreign economic aid, centralized support services, basic and applied research, public debt transactions, and general intergovernmental transfers. Also includes voter registration, elections, and other public services.

      - "Defence": National defence activities including military forces (land, sea, air, space), civil defence, foreign military aid, and defence R&D. Also includes defence policy coordination, emergency preparedness, and international peacekeeping contributions.

      - "Public Order and Safety": Public security and legal order, including police services, fire protection, judicial operations, and prison management. Also includes R&D related to public order and general policy coordination.

      - "Economic Affairs": Economic activities across sectors including general economic, commercial, and labor policies; agriculture, energy, mining, transport, communication; tourism, trade, and industry. Includes R&D, multi-purpose development projects, and other economic activities.

      - "Environmental Protection": Environmental protection activities including waste and wastewater management, pollution abatement, biodiversity and landscape protection, and environmental R&D. Also includes regulation, supervision, and general environmental protection policies.

      - "Housing and Community Amenities": Housing development, community planning, water supply, and street lighting. Includes regulation, support, and development of housing standards, land use, urban planning, and R&D to enhance community amenities.

      - "Health": Public health and medical care including access to medical products, outpatient and hospital services, public health initiatives, and health-related R&D. Includes administration and regulation of health policies.

      - "Recreation, Culture and Religion": Recreational, sporting, cultural, and religious services including operation and support of facilities, events, and organizations. Also includes broadcasting, publishing services, R&D, and administration of related policies.

      - "Education": All levels of education from pre-primary to tertiary, plus programs not tied to specific levels (vocational training, adult education). Includes support services (transportation, food, lodging), R&D for improving educational methods and policies, and administration of educational systems.

      - "Social Protection": Support for individuals and households mitigating risks from sickness, disability, old age, unemployment, family responsibilities, housing needs, and social exclusion. Includes cash benefits, in-kind services, administration of policies, disaster relief, and emergency social protection.

8. **Apply SDG Classification**
   - Use one or more UN Sustainable Development Goals if applicable. The 17 SDGs are:
      - "SDG 1: No Poverty": End poverty in all its forms everywhere
      - "SDG 2: Zero Hunger": End hunger, achieve food security and improved nutrition and promote sustainable agriculture
      - "SDG 3: Good Health and Well-being": Ensure healthy lives and promote well-being for all at all ages
      - "SDG 4: Quality Education": Ensure inclusive and equitable quality education and promote lifelong learning opportunities for all
      - "SDG 5: Gender Equality": Achieve gender equality and empower all women and girls
      - "SDG 6: Clean Water and Sanitation": Ensure availability and sustainable management of water and sanitation for all
      - "SDG 7: Affordable and Clean Energy": Ensure access to affordable, reliable, sustainable and modern energy for all
      - "SDG 8: Decent Work and Economic Growth": Promote sustained, inclusive and sustainable economic growth, full and productive employment and decent work for all
      - "SDG 9: Industry, Innovation and Infrastructure": Build resilient infrastructure, promote inclusive and sustainable industrialization and foster innovation
      - "SDG 10: Reduced Inequalities": Reduce inequality within and among countries
      - "SDG 11: Sustainable Cities and Communities": Make cities and human settlements inclusive, safe, resilient and sustainable
      - "SDG 12: Responsible Consumption and Production": Ensure sustainable consumption and production patterns
      - "SDG 13: Climate Action": Take urgent action to combat climate change and its impacts
      - "SDG 14: Life Below Water": Conserve and sustainably use the oceans, seas and marine resources for sustainable development
      - "SDG 15: Life on Land": Protect, restore and promote sustainable use of terrestrial ecosystems, sustainably manage forests, combat desertification, and halt and reverse land degradation and halt biodiversity loss
      - "SDG 16: Peace, Justice and Strong Institutions": Promote peaceful and inclusive societies for sustainable development, provide access to justice for all and build effective, accountable and inclusive institutions at all levels
      - "SDG 17: Partnerships for the Goals": Strengthen the means of implementation and revitalize the global partnership for sustainable development

9. **Quality Control for Academic Matching**
   - Ensure language is appropriate for academic audience
   - Verify that technical details are preserved and enhanced
   - Confirm that research potential is clearly articulated

10. **Preserve Multi-Part Research Interests**
    - If the original ARI contains multiple distinct research topics or sub-questions, **maintain each one as a separate research question**
    - Do not collapse 5 specific research areas into 1 generic question
    - Example: If original lists "Data Science", "Digital Inclusion", "AI applications", create 3 distinct research questions, not "What technologies can improve governance?"

---

### **Example**

**Input**:
```json
{{
  "id": "123",
  "title": "Do disabled children and young people have equal access to education and childcare?",
  "description": "The Children, Young People and Education Committee is conducting an inquiry into disabled children and young people’s access to childcare and education and the extent to which childcare providers, schools and local authorities meet their duties under the Equality Act 2010. Article 23 of the United Nations Convention on the Rights of the Child (UNCRC) means that all disabled children have special rights to education and care. The UNCRC says these should be provided free of charge, whenever possible, and be designed to ensure that disabled children have effective access to and receive education, training, health care services, rehabilitation services, preparation for employment and recreation opportunities in a manner conducive to achieving the fullest possible social integration and individual development, including cultural and spiritual development. Article 24 of the United Nations Convention on the Rights of Disabled People means that the UK agrees to protect and promote the human rights of disabled people, including through ensuring an inclusive education system. In this inquiry, the Committee would like to understand how children and young people who are neurodivergent, have physical, sensory or learning disabilities are able to access all aspects of education and childcare.",
  "organisation": "Senedd Cymru",
  "organisation_department": "Children, Young People, and Education Committee"
}}
```

**Output**:
```json
{{
  "id": "123",
  "rewritten_title": "Evaluating Disabled Children and Young People's Access to Education and Childcare Under the Equality Act 2010 and UNCRC Framework",
  "rewritten_background": "The Children, Young People, and Education Committee of Senedd Cymru is conducting an inquiry into disabled children and young people's access to childcare and education, specifically evaluating compliance with the Equality Act 2010, Article 23 of the United Nations Convention on the Rights of the Child (UNCRC), and Article 24 of the UN Convention on the Rights of Disabled People. This research examines how childcare providers, schools, and local authorities fulfill their obligations to provide free education and care where possible, ensuring disabled children—including those who are neurodivergent or have physical, sensory, or learning disabilities—receive effective access to education, training, health care services, rehabilitation services, preparation for employment, and recreation opportunities. The inquiry focuses on achieving the fullest possible social integration and individual development, including cultural and spiritual development, through an inclusive education system.",
  "research_questions": [
    "To what extent do childcare providers, schools, and local authorities meet their duties under the Equality Act 2010 regarding disabled children and young people?",
    "How effectively are Articles 23 and 24 of the UNCRC and UN Convention on the Rights of Disabled People implemented in Welsh education and childcare settings?",
    "What barriers prevent neurodivergent children and those with physical, sensory, or learning disabilities from accessing education, training, health care services, rehabilitation services, employment preparation, and recreation opportunities?",
    "How can education and childcare systems better facilitate social integration, individual development, and cultural and spiritual development for disabled children?"
  ],
  "tags": ["disabled children", "neurodivergent", "Equality Act 2010", "UNCRC Article 23", "UN Convention on the Rights of Disabled People", "inclusive education", "physical disabilities", "sensory disabilities", "learning disabilities", "childcare access", "social integration"],
  "cofog_categories": ["Education", "Social Protection", "Health"],
  "sdg_goals": ["SDG 4: Quality Education", "SDG 10: Reduced Inequalities"],
  "methodologies": ["compliance evaluation", "accessibility assessment", "qualitative research", "policy analysis", "mixed-methods inquiry"]
}}
```

---

### **CRITICAL: Preserve Specificity**

**DO NOT over-generalize.** The rewritten ARI must retain:
- ALL specific research topics, sub-questions, and technical areas mentioned
- Specific programs, partnerships, initiatives, and organizational contexts 
- Concrete targets, timelines, and measurable goals
- Specific technologies, methodologies, or frameworks named in the original
- Geographic and jurisdictional details 

**The goal is to enhance academic terminology WHILE keeping all specific details, NOT to replace specifics with generic concepts.**

---

### **Transform the following ARIs**

```
{json.dumps(aris_lst, indent=4)}
```

Return **only** the transformed JSON list, following the above structure and rules, for the ARIs given:
"""


def load_cached_batches():
    """Load all cached batch files and return set of processed ARI IDs and all cached data"""
    processed_ids = set()
    cached_data = {}
    
    for cache_file in CACHE_DIR.glob("batch_*.txt"):
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                batch_data = json.load(f)
                for ari in batch_data:
                    ari_id = str(ari['id'])
                    processed_ids.add(ari_id)
                    cached_data[ari_id] = ari  # Store the full ARI data
        except Exception as e:
            print(f"Error reading cache file {cache_file}: {e}")
    
    return processed_ids, cached_data


def get_non_rewritten_aris(ari_path='../data/ARIdataset_20260512.parquet'):
    """Load ARIs and filter out already processed ones."""
    # Load ARI dataset
    ari_df = pd.read_parquet(ari_path)
    
    # Ensure id is string for consistency
    ari_df['id'] = ari_df['id'].astype(str)
    
    # Shuffle for load balancing
    ari_df = ari_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Get already processed ARIs
    processed_ids, cached_data = load_cached_batches()
    
    # Filter out processed ARIs
    ari_df = ari_df[~ari_df['id'].isin(processed_ids)]
    
    if ari_df.shape[0] > 0:
        print(f"ARIs to process: {ari_df.shape[0]}")
        print(f"Sample IDs: {ari_df['id'].head(10).to_list()}")
    else:
        print('No new ARIs to process')
    
    return ari_df


def remove_null_characters(df, inplace=False, pattern='\x00'):
    """Remove null characters from DataFrame string columns"""
    if not inplace: 
        df = df.copy()
    
    def clean(x):
        if isinstance(x, str): 
            return x.replace(pattern, '')
        if isinstance(x, (list, tuple, set)): 
            return type(x)(clean(v) for v in x)
        return x
    
    cols = df.select_dtypes(include=['object', 'string']).columns
    df[cols] = df[cols].map(clean)
    
    if not inplace:
        return df


def create_text(*, rewritten_title, rewritten_background, research_questions, tags, methodologies):
    """Create combined text field for embeddings"""
    return f"""## Title: {rewritten_title}
## Background: {rewritten_background}
## Research questions: {" ".join(research_questions)}
## Tags: {", ".join(tags)}
## Methodologies: {", ".join(methodologies)}"""


def check_dataframe_types(df):
    """Validate each row in the DataFrame against expected schema"""
    expected_types = {
        'id': str,
        'rewritten_title': str,
        'rewritten_background': str,
        'research_questions': list,
        'tags': list,
        'cofog_categories': list,
        'sdg_goals': list,
        'methodologies': list
    }
    
    # Check columns
    for key in expected_types:
        if key not in df.columns:
            return False, f'Column {key} is missing in the DataFrame'
    
    for column in df.columns:
        if column not in expected_types:
            return False, f'Unexpected column: {column}'
    
    # Check types
    for i, row in df.iterrows():
        for column, expected_type in expected_types.items():
            value = row[column]
            if not isinstance(value, expected_type):
                return False, f'Row {i}, Column {column}: Expected {expected_type.__name__}, got {type(value).__name__}'
    
    return True, 'All rows have correct data types'


def clean_response_llm(cached_df):
    """Clean and validate LLM response dataframe"""
    evaluation, message = check_dataframe_types(cached_df)
    
    if not evaluation:
        print(f'Validation error: {message}')
        return None
    
    # Valid COFOG categories
    valid_cofog = [
        "General Public Services", "Defence", "Public Order and Safety", "Economic Affairs", 
        "Environmental Protection", "Housing and Community Amenities", "Health", 
        "Recreation, Culture and Religion", "Education", "Social Protection"
    ]
    
    # Valid SDG goals
    valid_sdgs = [
        "SDG 1: No Poverty", "SDG 2: Zero Hunger", "SDG 3: Good Health and Well-being",
        "SDG 4: Quality Education", "SDG 5: Gender Equality", "SDG 6: Clean Water and Sanitation",
        "SDG 7: Affordable and Clean Energy", "SDG 8: Decent Work and Economic Growth",
        "SDG 9: Industry, Innovation and Infrastructure", "SDG 10: Reduced Inequalities",
        "SDG 11: Sustainable Cities and Communities", "SDG 12: Responsible Consumption and Production",
        "SDG 13: Climate Action", "SDG 14: Life Below Water", "SDG 15: Life on Land",
        "SDG 16: Peace, Justice and Strong Institutions", "SDG 17: Partnerships for the Goals"
    ]
    
    # Clean COFOG categories
    cached_df['cofog_categories'] = cached_df['cofog_categories'].apply(
        lambda x: [item for item in x if item in valid_cofog]
    )
    
    # Clean SDG goals
    cached_df['sdg_goals'] = cached_df['sdg_goals'].apply(
        lambda x: [item for item in x if item in valid_sdgs]
    )
    
    # Limit number of items
    cached_df['research_questions'] = cached_df['research_questions'].str[:5]
    cached_df['methodologies'] = cached_df['methodologies'].str[:5]
    cached_df['tags'] = cached_df['tags'].str[:5]
    cached_df['cofog_categories'] = cached_df['cofog_categories'].str[:5]
    cached_df['sdg_goals'] = cached_df['sdg_goals'].str[:5]
    
    # Create text for embeddings
    cached_df['text'] = cached_df.apply(
        lambda row: create_text(
            rewritten_title=row['rewritten_title'], 
            rewritten_background=row['rewritten_background'], 
            research_questions=row['research_questions'],
            tags=row['tags'],
            methodologies=row['methodologies']
        ), 
        axis=1
    )
    
    return cached_df


def rewrite_ari_batch(batch_idx, ari_df, batch_size, run_timestamp, REWRITE_ARI_MODEL=REWRITE_ARI_MODEL):
    """Process a batch of ARIs"""
    start_idx = batch_idx * batch_size
    end_idx = min(start_idx + batch_size, ari_df.shape[0])
    batch_df = ari_df.iloc[start_idx:end_idx]
    
    # Create ARIs list for prompt
    aris_lst = [{
        "id": row['id'], 
        "title": row.get('title', ''), 
        "description": row.get('description', ''),
        "organisation": row.get('organisation', ''),
        "organisation_department": row.get('organisation_department', '')
    } for idx, row in batch_df.iterrows()]
    
    # Get LLM completion
    prompt = create_prompt(aris_lst)
    try:
        response = get_completion(prompt, model=REWRITE_ARI_MODEL)
    except Exception as e:
        print(f"Error in batch {batch_idx+1}: {str(e)}")
        time.sleep(120)
        try:
            response = get_completion(prompt, model=REWRITE_ARI_MODEL)
        except Exception as e:
            print(f"Failed again in batch {batch_idx+1}: {str(e)}")
            return None
    
    # Convert to dataframe and clean
    cached_df = pd.DataFrame([ari.model_dump() for ari in response])
    cached_df = clean_response_llm(cached_df)
    
    # Retry once if cleaning failed
    if cached_df is None:
        print(f"Retrying batch {batch_idx+1} due to validation error")
        response = get_completion(prompt, model=REWRITE_ARI_MODEL)
        cached_df = pd.DataFrame([ari.model_dump() for ari in response])
        cached_df = clean_response_llm(cached_df)
        
        if cached_df is None:
            print(f"Batch {batch_idx+1} failed after retry")
            return None
    
    # Save to cache
    if cached_df is not None and not cached_df.empty:
        cached_df['updated_on'] = datetime.now().isoformat()
        cached_df['id'] = cached_df['id'].astype(str)
        
        # Remove null characters
        cached_df = remove_null_characters(cached_df, inplace=False)
        
        # Save as JSON with timestamp to avoid overwrites
        cache_file = CACHE_DIR / f"batch_{run_timestamp}_{batch_idx:04d}.txt"
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cached_df.to_dict('records'), f, indent=2, ensure_ascii=False)
        
        print(f"Batch {batch_idx+1} saved: {len(cached_df)} ARIs")
        return batch_idx
    
    return None


def rewrite_aris(ari_df, sample_size=None, batch_size=5, max_workers=10, REWRITE_ARI_MODEL=REWRITE_ARI_MODEL):
    """
    Main function to rewrite ARIs
    
    Args:
        ari_df: DataFrame with ARIs to process
        sample_size: Optional number of ARIs to process (for testing)
        batch_size: Number of ARIs per batch
        max_workers: Maximum parallel workers
    """
    # Ensure id is string for consistency
    ari_df = ari_df.copy()
    ari_df['id'] = ari_df['id'].astype(str)
    
    # Get already processed ARIs from cache
    processed_ids, cached_data = load_cached_batches()
    
    # Filter out already processed ARIs
    ari_df = ari_df[~ari_df['id'].isin(processed_ids)]
    
    if ari_df.shape[0] > 0:
        print(f"ARIs to process: {ari_df.shape[0]}")
        print(f"Sample IDs: {ari_df['id'].head(10).to_list()}")
    else:
        print('No new ARIs to process (all already cached)')
        return
    
    if sample_size is not None:
        ari_df = ari_df.iloc[:sample_size]
    
    # Calculate batches
    num_batches = (ari_df.shape[0] + batch_size - 1) // batch_size
    
    # Process in parallel
    max_workers = min(max_workers, num_batches)

    # Create timestamp for this run to avoid overwriting existing batches
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(
            executor.map(
                lambda idx: rewrite_ari_batch(idx, ari_df, batch_size, run_timestamp, REWRITE_ARI_MODEL), 
                range(num_batches)
            ), 
            total=num_batches,
            desc="Processing batches"
        ))
    
    completed = [r for r in results if r is not None]
    print(f"\nCompleted {len(completed)} out of {num_batches} batches")


if __name__ == "__main__":
    # Reading dataset and renaming engage_db_id to id 
    ARI_dataset = pd.read_parquet(
        '../data/ARIdataset_20260512.parquet'
        ).rename(columns={'engage_db_id':'id'}
                 )
    
    rewrite_aris(
        ari_df=ARI_dataset
        )
