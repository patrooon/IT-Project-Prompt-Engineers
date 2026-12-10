import random
from typing import List


class GeneticAlgorithmControl:
    max_generations = 20
    elitism = 2  # number between 0 and 4 that controls how many of the best 4 algorithms are directly sent to the next generation
    mutation_rate = 0.5  # number between 0 and 1 the higher this is the more mutation, the lower it is the more crossover

    # between 0 and 4 prompts are kept (elitism)
    # between 0 and 6 prompts are combined
    # between 6 and 16 prompts are created via mutation
    def should_mutate(self) -> bool:
        return random.random() <= self.mutation_rate

    def select_elite_prompts(self, prompts: List[str]) -> List[str]:
        result: List[str] = []
        for i in range(self.elitism):
            result.append(prompts[i])
        return result

    def get_mutation_combinations(self, prompts: List[str]) -> List[List[str]]:
        result: List[List[str]] = []
        for i in range(len(prompts)):
            for j in range(i + 1, len(prompts)):
                if self.should_mutate():
                    result.append([prompts[i], prompts[j]])
        return result
