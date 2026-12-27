# Week 2 Results

## Task Evaluation

I tested the three tasks using Qwen2.5-0.5B-Instruct at level 1, with 50 problems and 4 samples per problem.

| Task | Level | Accuracy | All Wrong | All Right | Mixed Groups | Avg. Length |
|---|---:|---:|---:|---:|---:|---:|
| Multiplication | 1 | 40% | 32% | 16% | 52% | 56 tokens |
| Calendar | 1 | 11% | 68% | 0% | 32% | 3 tokens |
| Unit Conversion | 1 | 53% | 6% | 10% | 84% | 123 tokens |
| Unit Conversion | 2 | 38% | 26% | 6% | 68% | 132 tokens |

All evaluations used 50 problems with 4 samples per problem.

## Task Selection

I decided to go with the unit conversion task for the next part of the project.

It had the highest accuracy among the three tasks at level 1, but more importantly, 84% of the problems had a mix of correct and incorrect responses. This is useful for GRPO because it gives the model different responses to compare and learn from.

I also tested it at level 2. Accuracy dropped to 38%, and mixed groups were still present in 68% of the problems. This suggests that the task becomes harder without becoming completely impossible for the model.

## Observations

- **Multiplication:** The model could solve some problems but made arithmetic mistakes on others. It sometimes gave an incorrect final answer even when its working looked reasonable.
- **Calendar:** The model struggled with calculating weekdays. Its accuracy was quite low, and it often gave incorrect weekday names.
- **Unit conversion:** The model handled simpler conversions reasonably well, but made mistakes when converting liters to milliliters or dividing the volume equally between bottles. At higher difficulty, errors in both conversion and division became more noticeable.
- Some responses did not follow the requested `<answer>` tag format. The reward checker can still extract an answer from the response in these cases, so the accuracy scores measure answer correctness and not strict formatting.
- A few responses were cut off before completion, although truncation was relatively low.

## Final Choice

**Selected task: Unit Conversion**

I chose this task because it provides a reasonable balance between the model getting some answers right and still making enough mistakes for reinforcement learning to improve. It also has a high percentage of mixed groups at both tested difficulty levels, making it a suitable choice for the upcoming GRPO implementation.
