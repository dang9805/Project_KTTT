import random


def create_random_solution(num_cities):
    solution = list(range(num_cities))
    random.shuffle(solution)
    return solution


def create_greedy_solution(distance_matrix):
    num_cities = len(distance_matrix)
    unvisited = set(range(1, num_cities))
    current = 0
    tour = [current]
    
    while unvisited:
        nearest = min(unvisited, key=lambda city: distance_matrix[current][city])
        tour.append(nearest)
        unvisited.remove(nearest)
        current = nearest
    
    return tour