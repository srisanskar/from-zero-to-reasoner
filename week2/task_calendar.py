import random
import re
from datetime import date, timedelta
import calendar

def generate(level, n, seed=0):
    rng = random.Random(f"calendar-{level}-{seed}")
    problems = []

    for _ in range(n):
        year = rng.randint(2000, 2030)
        month = rng.randint(1, 12)
        day = rng.randint(1, calendar.monthrange(year, month)[1])

        start = date(year, month, day)
        offset = rng.randint(1, 30) if level == 1 else rng.randint(31, 365)
        target = start + timedelta(days=offset)
        answer = target.strftime("%A")

        problems.append({
            "question": f"Today is {start.strftime('%A, %d %B %Y')}. What day of the week will it be {offset} days from today? Put only the weekday name inside <answer></answer>.",
            "answer": answer
        })

    return problems

def reward(problem, completion):
    matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", completion, re.DOTALL)

    if matches:
        candidate = matches[-1].strip()
    else:
        days = re.findall(
            r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",
            completion,
            re.IGNORECASE
        )
        if not days:
            return 0.0
        candidate = days[-1]

    return float(candidate.strip().lower().rstrip(".,!?") == problem["answer"].lower())
