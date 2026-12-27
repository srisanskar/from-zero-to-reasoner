import random
import re

def generate(level, n, seed=0):
    rng = random.Random(f"multiplication-{level}-{seed}")
    problems = []

    for _ in range(n):
        if level == 1:
            a, b = rng.randint(10, 99), rng.randint(10, 99)
        else:
            a, b = rng.randint(100, 999), rng.randint(10, 99)

        problems.append({
            "question": f"What is {a} multiplied by {b}? Show your working and put only the final integer inside <answer></answer>.",
            "answer": a * b
        })

    return problems

def reward(problem, completion):
    matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", completion, re.DOTALL)

    if matches:
        candidate = matches[-1]
    else:
        numbers = re.findall(r"(?<![\w.])-?\d[\d,]*", completion)
        if not numbers:
            return 0.0
        candidate = numbers[-1]

    try:
        return float(int(candidate.replace(",", "").strip()) == problem["answer"])
    except ValueError:
        return 0.0
