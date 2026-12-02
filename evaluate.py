import json
import re
import time
import os
from langchain_groq import ChatGroq

def laod_agent_from_notebook(notebook_path="answer.ipynb"):
    """Reads the JSON structure of the notebook and executes the code cells in memory."""
    if not os.path.exists(notebook_path):
        raise FileNotFoundError(f"could  not find {notebook_path}. Make sure it is in the same folder")

    with open(notebook_path, "r", encoding="utf-8")as f:
        notebook = json.load(f)

    code_cells = []
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            clean_lines = [line for line in cell.get("source", []) if not line.strip().startswith(("%","!"))]
            code_cells.append("".join(clean_lines))

    exec("\n".join(code_cells), globals())

print("Extracting backend logic from answer.ipynb...")
laod_agent_from_notebook("answer.ipynb")


evaluation_dataset = [
    {
        "id": 1,
        "question": "What is the highway fuel economy of the Apex Aura Sedan?",
        "expected_facts": ["37 MPG Highway", "Apex Aura"]
    },
    {
        "id": 2,
        "question": "What is the driving range of the VoltZen Pure EV on a full charge?",
        "expected_facts": ["310 miles", "VoltZen Pure EV"]
    },
    {
        "id": 3,
        "question": "What is the rear cargo capacity of the EcoPulse H2 Hybrid?",
        "expected_facts": ["22.5 cubic feet", "EcoPulse H2"]
    },
    {
        "id": 4,
        "question": "What is the EV Federal Tax Credit rebate and which IRS form is required?",
        "expected_facts": ["$7,500", "IRS Form 15400"]
    },
    {
        "id": 5,
        "question": "How often should AWD vehicles have their tires rotated?",
        "expected_facts": ["5,000 miles", "AWD"]
    }
]

eval_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

SYSTEM_PROMPT = """Check whether each target fact is present (exact or semantically equivalent) in the AI Response.
Return ONLY valid JSON:
{{
    "facts_checked": [{{"fact": "...", "captured": true}}],
    "completeness_score": 0.0
}}

Target Facts: {expected_facts}
AI Response: {ai_response}
"""


def _invoke_with_retry(fn, *args, max_retries=4, base_delay=60):
    for attempt in range(max_retries):
        try:
            return fn(*args)
        except Exception as e:
            msg = str(e).lower()
            is_rate_limit = any(
                k in msg for k in ("rate_limit", "rate limit", "429", "tokens", "too many requests")
            )
            if is_rate_limit and attempt < max_retries - 1:
                print(f"Rate limit hit, waiting {base_delay}s for TPM window reset...")
                time.sleep(base_delay)
            else:
                raise


def run_evaluation():
    results = []
    total_score = 0.0

    print("Running Evaluation pipeline...")
    for idx, item in enumerate(evaluation_dataset):
        if idx > 0:
            time.sleep(15)

        print(f"\n[Evaluating Question ID {item['id']}]")

        start_time = time.time()
        output = _invoke_with_retry(
            agent_executor.invoke,
            {"input": item["question"], "chat_history": []}
        )
        latency = round(time.time() - start_time, 2)

        ai_response = output["output"]

        formatted_prompt = SYSTEM_PROMPT.format(
            expected_facts=json.dumps(item["expected_facts"]),
            ai_response=ai_response
        )
        try:
            judge_response = _invoke_with_retry(eval_llm.invoke, formatted_prompt)
            raw = re.sub(r"```(?:json)?|```", "", judge_response.content).strip()
            metrices = json.loads(raw)
            score = float(metrices.get("completeness_score", 0.0))
        except Exception:
            matched = sum(1 for f in item["expected_facts"] if f.lower() in ai_response.lower())
            score = round(matched / len(item["expected_facts"]), 2)
            metrices = {"fallback_applied": True}

        total_score += score
        results.append({
            "id": item["id"],
            "question": item["question"],
            "ai_response": ai_response,
            "latency_seconds": latency,
            "completeness_score": score, 
            "details": metrices
        })

        print(f"Score: {score} | Time: {latency}s")

    avg_score = round(total_score / len (evaluation_dataset), 2)
    print(f"\nEvaluation Completed. Average completeness: {avg_score * 100}%")

    with open("eval_results.json", "w") as f:
        json.dump({"avg_completeness": avg_score, "runs": results}, f, indent=2)

if __name__ == "__main__":
    run_evaluation()