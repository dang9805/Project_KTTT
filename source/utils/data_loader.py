import numpy as np
import os


def load_distance_matrix(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Distance matrix file not found: {filepath}")
    
    distance_matrix = np.loadtxt(filepath)
    return distance_matrix


def get_data_files(data_dir='data'):
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    data_files = [f for f in os.listdir(data_dir) if f.endswith('.txt')]
    return data_files