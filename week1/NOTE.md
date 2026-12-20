# Week 1 - REINFORCE on CartPole

This week, I implemented REINFORCE on the CartPole-v1 environment and then added a value network to use as a baseline.

In the vanilla version, I used discounted returns to calculate the policy update. I also normalized the returns before using them as advantages. For the baseline version, I created a separate value network that takes the CartPole state as input and predicts its expected return. I used the difference between the actual return and the predicted value to calculate the advantage. The value network was trained using mean squared error loss.

I ran both versions for 500 episodes with three different random seeds (0, 1 and 2), giving six experiments in total. I plotted all six learning curves together using a 20-episode moving average.

**Observations:**

- Both versions learned to balance the pole, and all runs reached high episode lengths during training.
- Some runs reached the maximum episode length of 500, although performance was not always consistent throughout training.
- The results varied across random seeds. Some runs learned faster than others, even when using the same algorithm.
- The baseline did not perform better in every run. It helped in some cases, but the learning curves still showed fluctuations.

This week helped me understand how REINFORCE updates a policy using rewards collected from complete episodes. Implementing the value network also made the idea of a baseline and advantage clearer to me. Comparing multiple seeds showed me that one successful run is not enough to judge an RL algorithm.
