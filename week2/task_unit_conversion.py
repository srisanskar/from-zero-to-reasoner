import random
import re

def generate(level, n, seed=0):
    rng = random.Random(f"unit-conversion-{level}-{seed}")
    problems = []

    for _ in range(n):
        if level == 1:
            bottles = rng.randint(2, 8)
            per_bottle = rng.randint(2, 9)
        else:
            bottles = rng.randint(5, 20)
            per_bottle = rng.randint(10, 50)

        liters = bottles * per_bottle
        answer = per_bottle * 1000

        problems.append({
            "question": f"A container holds {liters} liters of water. The water is poured equally into {bottles} bottles. How many milliliters of water does each bottle contain? Show your working and put only the final integer inside <answer></answer>.",
            "answer": answer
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
