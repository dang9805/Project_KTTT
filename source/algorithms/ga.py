import time
import random
from source.utils.fitness import calculate_tour_distance
from source.utils.initialization import create_random_solution


class GeneticAlgorithm:
    def __init__(self, distance_matrix, population_size=100, generations=500, 
                 mutation_rate=0.02, crossover_rate=0.8, elite_size=20):
        self.distance_matrix = distance_matrix
        self.num_cities = len(distance_matrix)
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_size = elite_size
        self.best_solution = None
        self.best_distance = float('inf')
        self.initial_solution = None
        self.initial_distance = float('inf')

    def solve(self):

        start_time = time.time()

        population = [create_random_solution(self.num_cities) for _ in range(self.population_size)]
        
        pop_with_fitness = [(sol, self._calculate_fitness(sol)) for sol in population]
        
        best_in_pop = min(pop_with_fitness, key=lambda item: item[1])
        self.initial_solution = self.best_solution = list(best_in_pop[0])
        self.initial_distance = self.best_distance = best_in_pop[1]

        for generation in range(self.generations):
            pop_with_fitness.sort(key=lambda item: item[1])

            if pop_with_fitness[0][1] < self.best_distance:
                self.best_solution = list(pop_with_fitness[0][0])
                self.best_distance = pop_with_fitness[0][1]

            new_population = [sol for sol, fit in pop_with_fitness[:self.elite_size]]

            while len(new_population) < self.population_size:
                parent1 = self._tournament_selection(pop_with_fitness)
                parent2 = self._tournament_selection(pop_with_fitness)

                if random.random() < self.crossover_rate:
                    child = self._ordered_crossover(parent1, parent2)
                else:
                    child = list(parent1) 

                if random.random() < self.mutation_rate:
                    child = self._swap_mutation(child)
                
                new_population.append(child)
            
            population = new_population
            pop_with_fitness = [(sol, self._calculate_fitness(sol)) for sol in population]

        end_time = time.time()
        execution_time = end_time - start_time
        
        return {
            'initial_solution': self.initial_solution,
            'final_solution': self.best_solution,
            'initial_distance': self.initial_distance,
            'final_distance': self.best_distance,
            'execution_time': execution_time
        }


    def _calculate_fitness(self, solution):
        return calculate_tour_distance(solution, self.distance_matrix)

    def _tournament_selection(self, pop_with_fitness, k=5):

        selection = random.sample(pop_with_fitness, k)
        best_of_k = min(selection, key=lambda item: item[1])
        return best_of_k[0] 

    def _ordered_crossover(self, parent1, parent2):

        size = self.num_cities
        child = [None] * size
        
        start, end = sorted(random.sample(range(size), 2))
        
        child[start:end+1] = parent1[start:end+1]
        
        pointer = (end + 1) % size
        for city in parent2:
            if city not in child:
                while child[pointer] is not None:
                    pointer = (pointer + 1) % size
                child[pointer] = city
        
        return child

    def _swap_mutation(self, solution):
        idx1, idx2 = random.sample(range(self.num_cities), 2)
        solution[idx1], solution[idx2] = solution[idx2], solution[idx1]
        return solution