[Thompson sampling](https://www.geeksforgeeks.org/machine-learning/introduction-to-thompson-sampling-reinforcement-learning/)

Keep a probability distribution over each template’s expected reward (e.g. a Beta distribution if reward is pass/fail detection), sample from each distribution, and pick the best sample. This explores more efficiently than epsilon-greedy because it naturally focuses on arms that still have uncertain payoff.
