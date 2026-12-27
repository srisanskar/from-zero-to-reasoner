# Week 2 Results

## Task comparison

All level 1 evaluations used 50 problems and 4 samples per problem.

| Task | Level | Accuracy | All wrong | All right | Mixed groups | Avg. completion length |
|---|---:|---:|---:|---:|---:|---:|
| Multiplication | 1 | 40% | 32% | 16% | 52% | 56 tokens |
| Calendar | 1 | 11% | 68% | 0% | 32% | 3 tokens |
| Unit conversion | 1 | 53% | 6% | 10% | 84% | 123 tokens |
| Unit conversion | 2 | 38% | 26% | 6% | 68% | 132 tokens |

## Chosen task: Unit conversion

I chose unit conversion as the task for the next stage. At level 1, the model gets 53% accuracy, which is within the target range. More importantly, 84% of the groups have a mix of correct and incorrect responses, giving GRPO useful learning signal.

At level 2, accuracy drops to 38%, but 68% of groups are still mixed. This suggests that the task can be made harder while retaining useful variation in rewards.

## Failure observations

- **Multiplication:** The model makes arithmetic mistakes, sometimes uses incorrect multiplication steps, and occasionally gives an incorrect final answer despite showing working.
- **Calendar:** The model struggles to calculate weekdays, even for relatively small day offsets. Most responses are incorrect.
- **Unit conversion:** The model sometimes forgets the conversion factor of 1000, makes division errors, or confuses liters with milliliters. Some responses contain contradictory calculations, while others give a correct result after incorrect initial reasoning. A few responses are truncated or do not follow the requested answer-tag format.

## Final decision

Unit conversion is the best candidate because it has a suitable starting accuracy and the highest proportion of mixed groups at level 1. Level 2 also provides a useful increase in difficulty without eliminating the mixed-group signal.
