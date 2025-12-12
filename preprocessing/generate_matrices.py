# create distance matrix from input data if needed

import numpy as np
import math
import os


def att_distance(x1, y1, x2, y2):
    xd = x1 - x2
    yd = y1 - y2
    rij = math.sqrt((xd * xd + yd * yd) / 10.0)
    tij = int(round(rij))
    if tij < rij:
        dij = tij + 1
    else:
        dij = tij
    return dij


def read_tsp_file(filename):
    coordinates = []
    reading_coords = False
    
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('NODE_COORD_SECTION'):
                reading_coords = True
                continue
            elif line.startswith('TOUR_SECTION') or line.startswith('EOF'):
                break
            
            if reading_coords and line:
                parts = line.split()
                if len(parts) >= 3:
                    node_id = int(parts[0])
                    x = float(parts[1])
                    y = float(parts[2])
                    coordinates.append((node_id, x, y))
    
    return coordinates


def generate_distance_matrix(coordinates):
    n = len(coordinates)
    distance_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            if i != j:
                x1, y1 = coordinates[i][1], coordinates[i][2]
                x2, y2 = coordinates[j][1], coordinates[j][2]
                distance_matrix[i][j] = att_distance(x1, y1, x2, y2)
    
    return distance_matrix


def save_distance_matrix(distance_matrix, filename):
    np.savetxt(filename, distance_matrix, fmt='%d')


def main():
    data_dir = 'data'
    preprocess_dir = 'preprocess'
    
    if not os.path.exists(preprocess_dir):
        os.makedirs(preprocess_dir)
    
    tsp_files = [f for f in os.listdir(data_dir) if f.endswith('.txt')]
    
    for tsp_file in tsp_files:
        input_path = os.path.join(data_dir, tsp_file)
        output_filename = f'distance_matrix_{tsp_file}'
        output_path = os.path.join(preprocess_dir, output_filename)
        
        print(f'Processing {tsp_file}...')
        coordinates = read_tsp_file(input_path)
        distance_matrix = generate_distance_matrix(coordinates)
        save_distance_matrix(distance_matrix, output_path)
        print(f'Distance matrix saved to {output_path}')


if __name__ == '__main__':
    main()