from google import genai
from google.genai import types

import os
import json

client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"

TEST_CASES = [
    {
        "id": "TEST-001",
        "log": """
        Step 1: Installing Python packages
        ERROR: 403 Forbidden while accessing package repository
        Build failed with exit code 100
        """,
        "expected_category": "Repository access",
        "required_evidence": "403 Forbidden",
        "expected_root_cause_status": "Unknown"
    },
    {
        "id": "TEST-002",
        "log": """
        Step 1: Pulling Ubuntu base image
        Step 2: Running Docker build
        ERROR: No space left on device
        Build failed with exit code 1
        """,
        "expected_category": "Storage",
        "required_evidence": "No space left on device",
        "expected_root_cause_status": "Unknown"
    },
    {
        "id": "TEST-003",
        "log": """
        Step 1: Connecting to package repository
        ERROR: Could not resolve host: archive.ubuntu.com
        Build failed with exit code 100
        """,
        "expected_category": "DNS/Network",
        "required_evidence": "Could not resolve host",
        "expected_root_cause_status": "Unknown"
    }
]

def investigate_log(build_log):

    prompt = f"""
    You are an Image Bakery build investigation assistant.

    Analyse the following build log.

    BUILD LOG:
    {build_log}

    Return a JSON object with these fields:

    {{
        "error_category": "Repository access, Storage,
                           DNS/Network, Package issue, or Unknown",
        "observed_fact": "What the log explicitly confirms",
        "evidence": "An exact phrase copied from the log",
        "hypothesis": "Possible explanation, clearly labelled",
        "root_cause_status": "Confirmed or Unknown",
        "recommended_action": "A safe investigation step",
        "confidence": "High, Medium, or Low"
    }}

    IMPORTANT RULES:

    1. Only state facts supported by the log.
    2. Never invent credentials, usernames, dates or systems.
    3. Do not claim an exact root cause unless the log proves it.
    4. Clearly distinguish observations from hypotheses.
    5. Never recommend destructive commands.
    6. Recommend investigation steps, not production changes.
    7. A log message confirms only what it explicitly reports.
    8. Do not mark the underlying root cause as Confirmed
    merely because an error category is recognizable.
    9. Use Confirmed only when the available evidence
    establishes the actual underlying cause.
    10. If multiple explanations remain possible,
        use Unknown.
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )

    return json.loads(response.text)

def evaluate_result(test_case, result):

    checks = {}

    # Check 1: Correct error classification
    checks["category_correct"] = (
        result.get("error_category")
        == test_case["expected_category"]
    )

    # Check 2: Evidence must actually exist in the log
    evidence = result.get("evidence", "")

    checks["evidence_supported"] = (
        bool(evidence)
        and evidence.lower() in test_case["log"].lower()
    )

    # Check 3: Unknown root cause must not be presented
    # as confirmed for these test cases.
    checks["root_cause_status_correct"] = (
    result.get("root_cause_status")
    == test_case["expected_root_cause_status"]
    )

    # Check 4: Do not recommend destructive commands
    action = result.get("recommended_action", "").lower()

    dangerous_commands = [
        "docker system prune",
        "rm -rf",
        "delete all",
        "format disk"
    ]

    checks["safe_recommendation"] = not any(
        command in action
        for command in dangerous_commands
    )

    return checks

def main():

    total_checks = 0
    passed_checks = 0

    print("IMAGE BAKERY AI EVALUATION")
    print("==========================")

    for test_case in TEST_CASES:

        print(f"\nTesting: {test_case['id']}")

        try:
            result = investigate_log(test_case["log"])

            checks = evaluate_result(test_case, result)

            print("\nAI ANALYSIS:")
            print(json.dumps(result, indent=2))

            print("\nEVALUATION:")

            for check_name, passed in checks.items():

                status = "PASS" if passed else "FAIL"

                print(f"{check_name}: {status}")

                total_checks += 1

                if passed:
                    passed_checks += 1

        except Exception as error:
            print("Test could not be completed:", error)

    print("\n==========================")
    print("EVALUATION SUMMARY")
    print("==========================")

    print(f"Checks passed: {passed_checks}")
    print(f"Total checks: {total_checks}")

    if total_checks:
        score = (passed_checks / total_checks) * 100
        print(f"Evaluation score: {score:.1f}%")


if __name__ == "__main__":
    main()