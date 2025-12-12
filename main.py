import os
import sys
from source.algorithms import GeneticAlgorithm
from source.utils import load_distance_matrix, initialize_result_csv, write_result_to_csv
from source.config import OUTPUT_FILE


def run_algorithm(algorithm_class, algorithm_name, distance_matrix, data_file_name, **kwargs):
    print(f'Running {algorithm_name}...')
    
    algorithm = algorithm_class(distance_matrix, **kwargs)
    result = algorithm.solve()
    
    print(f'{algorithm_name} completed in {result["execution_time"]:.4f} seconds')
    print(f'Initial distance: {result["initial_distance"]:.2f}')
    print(f'Final distance: {result["final_distance"]:.2f}')
    print()
    
    write_result_to_csv(
        algorithm_name=algorithm_name,
        data_file_name=data_file_name,
        initial_solution=result['initial_solution'],
        final_solution=result['final_solution'],
        initial_distance=result['initial_distance'],
        final_distance=result['final_distance'],
        execution_time=result['execution_time'],
        output_file=OUTPUT_FILE
    )


def main():
    print('TSP Optimization Project')
    print('=' * 50)
    print()
    
    data_file = 'data/att48.txt'
    distance_matrix_file = 'preprocess/distance_matrix_att48.txt'
    
    if not os.path.exists(distance_matrix_file):
        print('Distance matrix not found. Generating...')
        from preprocessing.generate_matrices import main as generate_matrices
        generate_matrices()
        print()
    
    print('Loading distance matrix...')
    distance_matrix = load_distance_matrix(distance_matrix_file)
    print(f'Distance matrix loaded: {distance_matrix.shape[0]} cities')
    print()
    
    initialize_result_csv(OUTPUT_FILE)
    
    run_algorithm(GeneticAlgorithm, 'Genetic algorithm', distance_matrix, data_file,
                  population_size=100, generations=500, mutation_rate=0.02, 
                  crossover_rate=0.8, elite_size=20)
    print('All algorithms completed!')
    print(f'Results saved to {OUTPUT_FILE}')


if __name__ == '__main__':
    main()