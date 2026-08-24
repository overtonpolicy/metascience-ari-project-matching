"""
LLM calling utilities for the Metascience 2025 project.

Contains the two functions that were copy-pasted across 5 scripts:
    - call_openai_api: API call with retry logic
    - parse_llm_response: JSON parsing with repair fallback
"""

import json
import time
import json_repair

def call_openai_api(
        client,
        prompt, 
        model="gpt-5-nano",
        temperature=0.1, 
        max_retries=3
        ):
    """Call OpenAI API with retry logic"""
    sys="You are an expert research evaluator. Return only valid JSON arrays, no markdown formatting."
    messages=[{"role":"system","content":sys},{"role":"user","content":prompt}]
    for attempt in range(max_retries):
        try:
            if model.startswith("gpt-5"):
                r=client.chat.completions.create(model=model,messages=messages)
            else:
                r=client.chat.completions.create(model=model,messages=messages,temperature=temperature)
            return r.choices[0].message.content
        except Exception:
            if attempt<max_retries-1: time.sleep(5)
            else: raise


def parse_llm_response(response_text):
    """Parse LLM response and clean up markdown"""
    # Remove markdown code blocks if present
    if "```json" in response_text:
        response_text = response_text.split("```json")[1].split("```")[0].strip()
    elif "```" in response_text:
        response_text = response_text.split("```")[1].split("```")[0].strip()
    
    # Try standard JSON first, fall back to repair
    try:
        data = json.loads(response_text)
    except json.JSONDecodeError:
        data = json_repair.loads(response_text)
    
    # Handle both array and object with array inside
    if isinstance(data, dict):
        for key in ['evaluations', 'results', 'projects', 'labels']:
            if key in data and isinstance(data[key], list):
                return data[key]
        return [data]
    elif isinstance(data, list):
        return data
    else:
        return [data]