import csv
import os


def write_result_to_csv(algorithm_name, data_file_name, initial_solution, final_solution, 
                        initial_distance, final_distance, execution_time, output_file='result/result_att48.csv'):
    file_exists = os.path.exists(output_file)
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'a', newline='') as csvfile:
        fieldnames = ['algorithm', 'data_file_name', 'initial_global_optimal_solution', 
                     'final_global_optimal_solution', 'initial_global_optimal_distance', 
                     'final_global_optimal_distance', 'executing_time']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader()
        
        initial_solution_str = '-'.join(map(str, [x + 1 for x in initial_solution]))
        final_solution_str = '-'.join(map(str, [x + 1 for x in final_solution]))
        
        writer.writerow({
            'algorithm': algorithm_name,
            'data_file_name': data_file_name,
            'initial_global_optimal_solution': initial_solution_str,
            'final_global_optimal_solution': final_solution_str,
            'initial_global_optimal_distance': f'{initial_distance:.2f}',
            'final_global_optimal_distance': f'{final_distance:.2f}',
            'executing_time': f'{execution_time:.4f}'
        })


def initialize_result_csv(output_file='result/result_att48.csv'):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    if os.path.exists(output_file):
        os.remove(output_file)
    
    with open(output_file, 'w', newline='') as csvfile:
        fieldnames = ['algorithm', 'data_file_name', 'initial_global_optimal_solution', 
                     'final_global_optimal_solution', 'initial_global_optimal_distance', 
                     'final_global_optimal_distance', 'executing_time']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()