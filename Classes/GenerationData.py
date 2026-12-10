from typing import List


class GenerationData:
    current_generation = 0
    best_values = []
    median_values = []
    worst_values = []

    def add_generation(self, generation: List[float]):
        self.current_generation += 1
        generation.sort()
        print(generation)
        self.best_values.append(generation[len(generation) - 1])
        self.worst_values.append(generation[0])
        if len(generation) % 2 == 0:
            self.median_values.append(
                0.5 * (generation[len(generation) // 2] + generation[-1 + (len(generation) // 2)]))
        else:
            self.median_values.append(generation[(len(generation)-1) // 2])
