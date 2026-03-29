import csv
import math
import random
import os
import sys
import time
import statistics
from collections import defaultdict

# NumPy ve gelişmiş modeller için gerekli paketler (bu paketleri yüklemeniz gerekiyor)
# pip install numpy xgboost scikit-learn

# NumPy'ı kontrol et
NUMPY_AVAILABLE = False
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    print("Uyarı: NumPy kütüphanesi bulunamadı. Temel işlevler çalışacak ancak bazı gelişmiş özellikler devre dışı kalacak.")
    print("NumPy'ı yüklemek için: pip install numpy")

# Gelişmiş modeller için gerekli paketleri kontrol et
ADVANCED_MODELS_AVAILABLE = False
if NUMPY_AVAILABLE:
    try:
        import xgboost as xgb
        from sklearn.svm import SVR
        from sklearn.ensemble import GradientBoostingRegressor
        ADVANCED_MODELS_AVAILABLE = True
    except ImportError:
        print("Uyarı: Gelişmiş modeller (xgboost, scikit-learn) kullanılamıyor.")
        print("Gelişmiş modelleri kullanmak için şunu çalıştırın: pip install xgboost scikit-learn")

# Sabitler
RANDOM_SEED = 42  # Rastgele sayı üreteci için tohum değeri
K_FOLDS = 5  # Çapraz doğrulama için kıvrım sayısı

def load_data_from_csv(file_path):
    """
    Veri dosyasını CSV'den yükle
    CSV dosyasından verileri okur ve bir liste olarak döndürür
    """
    print(f"\nVeriler {file_path} dosyasından yükleniyor...")

    try:
        # Check if file exists
        if not os.path.exists(file_path):
            print(f"Error: File not found at path: {file_path}")
            print("Please check if the file exists and the path is correct.")
            return [], []
        
        # Load the CSV file
        print(f"Attempting to load CSV file: {file_path}")
        
        # First, try to detect the file format
        with open(file_path, 'r', encoding='utf-8-sig') as f:
            first_line = f.readline().strip()
            
        # Check if the file uses semicolons as separators
        if ';' in first_line:
            delimiter = ';'
            print(f"Detected semicolon-separated CSV file")
        else:
            delimiter = ','
            print(f"Detected comma-separated CSV file")
        
        # Read the data with the detected delimiter
        data = []
        with open(file_path, 'r', encoding='utf-8-sig') as csvfile:
            reader = csv.reader(csvfile, delimiter=delimiter)
            headers = next(reader)  # Skip header row
            
            print(f"Headers found: {headers}")
            
            # Check if we have enough columns
            if len(headers) < 7:  # We need at least 7 columns (X1-X6 and Y)
                print(f"Error: CSV file has {len(headers)} columns, but expected at least 7")
                
                # Try to parse the first row manually in case it's a single column with delimiters
                if len(headers) == 1 and delimiter in headers[0]:
                    print("Attempting to parse headers manually...")
                    headers = headers[0].split(delimiter)
                    print(f"Manually parsed headers: {headers}")
                    
                    if len(headers) >= 7:
                        print("Manual parsing successful!")
                        
                        # Read the rest of the file manually
                        with open(file_path, 'r', encoding='utf-8-sig') as f:
                            lines = f.readlines()
                        
                        # Skip the header line
                        for line in lines[1:]:
                            row = line.strip().split(delimiter)
                            if len(row) >= 7:
                                data.append(row)
                    else:
                        print("Manual parsing failed. Not enough columns found.")
                        return [], []
            else:
                # Read the rest of the data normally
                for row in reader:
                    if len(row) >= 7:
                        data.append(row)
        
        # Check if we have enough data
        if len(data) < 100:
            print(f"Error: Not enough data rows. Expected at least 100 rows, but found {len(data)}")
            return [], []
        
        # Split into training and test data
        training_data = []
        test_data = []
        
        # Process training data (rows 1-100)
        for i in range(100):
            if i < len(data):
                row = data[i]
                if len(row) >= 7:  # Make sure we have all columns
                    try:
                        # Determine which columns to use based on headers
                        # If the first column is a sample number, skip it
                        start_idx = 0
                        if headers[0].lower() in ['sampleno', 'sample', 'id', 'index']:
                            start_idx = 1
                        
                        # Find the indices for X1-X6 and Y
                        x_indices = []
                        y_index = -1
                        
                        for j, header in enumerate(headers):
                            header_lower = header.lower()
                            if header_lower.startswith('x') and len(header_lower) > 1:
                                try:
                                    x_num = int(header_lower[1:])
                                    if 1 <= x_num <= 6:
                                        x_indices.append(j)
                                except ValueError:
                                    pass
                            elif header_lower == 'y':
                                y_index = j
                        
                        # If we couldn't identify the columns by name, use default positions
                        if len(x_indices) != 6 or y_index == -1:
                            print("Could not identify all columns by name, using default positions")
                            if start_idx == 1:  # If we're skipping the first column
                                x_indices = list(range(start_idx, start_idx + 6))
                                y_index = start_idx + 6
                            else:
                                x_indices = list(range(6))
                                y_index = 6
                        
                        # Extract and convert the values
                        x_values = []
                        for idx in x_indices:
                            if idx < len(row):
                                # Replace commas with dots for decimal numbers
                                value = row[idx].replace(',', '.')
                                # Remove any non-numeric characters
                                value = ''.join(c for c in value if c.isdigit() or c in ['.', '-', '+'])
                                if value:
                                    x_values.append(float(value))
                                else:
                                    x_values.append(0.0)  # Default value for empty or invalid entries
                            else:
                                x_values.append(0.0)  # Default value if column is missing
                        
                        # Extract and convert Y value
                        if y_index < len(row):
                            # Replace commas with dots for decimal numbers
                            y_value = row[y_index].replace(',', '.')
                            # Remove any non-numeric characters
                            y_value = ''.join(c for c in y_value if c.isdigit() or c in ['.', '-', '+'])
                            if y_value:
                                y_value = float(y_value)
                            else:
                                y_value = 0.0  # Default value for empty or invalid entries
                        else:
                            y_value = 0.0  # Default value if column is missing
                        
                        # Combine X and Y values
                        training_data.append(x_values + [y_value])
                        
                    except ValueError as e:
                        print(f"Error converting values in row {i+1}: {e}")
                        print(f"Row data: {row}")
                        continue
        
        # Process test data (rows 101-120)
        for i in range(100, min(120, len(data))):
            if i < len(data):
                row = data[i]
                if len(row) >= 6:  # Make sure we have enough columns for X1-X6
                    try:
                        # Determine which columns to use based on headers
                        # If the first column is a sample number, skip it
                        start_idx = 0
                        if headers[0].lower() in ['sampleno', 'sample', 'id', 'index']:
                            start_idx = 1
                        
                        # Find the indices for X1-X6
                        x_indices = []
                        
                        for j, header in enumerate(headers):
                            header_lower = header.lower()
                            if header_lower.startswith('x') and len(header_lower) > 1:
                                try:
                                    x_num = int(header_lower[1:])
                                    if 1 <= x_num <= 6:
                                        x_indices.append(j)
                                except ValueError:
                                    pass
                        
                        # If we couldn't identify the columns by name, use default positions
                        if len(x_indices) != 6:
                            print("Could not identify all columns by name, using default positions")
                            if start_idx == 1:  # If we're skipping the first column
                                x_indices = list(range(start_idx, start_idx + 6))
                            else:
                                x_indices = list(range(6))
                        
                        # Extract and convert the values
                        x_values = []
                        for idx in x_indices:
                            if idx < len(row):
                                # Replace commas with dots for decimal numbers
                                value = row[idx].replace(',', '.')
                                # Remove any non-numeric characters
                                value = ''.join(c for c in value if c.isdigit() or c in ['.', '-', '+'])
                                if value:
                                    x_values.append(float(value))
                                else:
                                    x_values.append(0.0)  # Default value for empty or invalid entries
                            else:
                                x_values.append(0.0)  # Default value if column is missing
                        
                        # Add to test data
                        test_data.append(x_values)
                        
                    except ValueError as e:
                        print(f"Error converting values in row {i+1}: {e}")
                        print(f"Row data: {row}")
                        continue
        
        # Check for NaN or infinite values in the data
        for i, row in enumerate(training_data):
            for j, val in enumerate(row):
                if math.isnan(val) or math.isinf(val):
                    print(f"Warning: Found NaN or infinite value at row {i+1}, column {j+1}")
                    print(f"Replacing with 0.0")
                    row[j] = 0.0
        
        for i, row in enumerate(test_data):
            for j, val in enumerate(row):
                if math.isnan(val) or math.isinf(val):
                    print(f"Warning: Found NaN or infinite value at row {i+101}, column {j+1}")
                    print(f"Replacing with 0.0")
                    row[j] = 0.0
        
        print(f"Data loaded successfully with {len(training_data)} training rows and {len(test_data)} test rows")
        return training_data, test_data
    except Exception as e:
        print(f"Error loading data: {e}")
        import traceback
        traceback.print_exc()
        return [], []

def is_number(s):
    """
    Bir metnin sayıya dönüştürülebilir olup olmadığını kontrol et
    """
    try:
        float(s.replace(',', '.'))
        return True
    except ValueError:
        return False

def make_features_same_size(X_train, X_test):
    """
    Özellikleri Ölçeklendirme
    Özellikleri sıfır ortalama ve birim varyansa sahip olacak şekilde ölçeklendirir
    Bu işlem, farklı ölçeklerdeki özelliklerin model eğitiminde eşit ağırlığa sahip olmasını sağlar
    """
    print("\nÖzellikler ölçeklendiriliyor...")
    
    # Her özellik için minimum ve maksimum değerleri hesapla
    n_features = len(X_train[0])
    feature_mins = [min(X_train[i][j] for i in range(len(X_train))) for j in range(n_features)]
    feature_maxs = [max(X_train[i][j] for i in range(len(X_train))) for j in range(n_features)]
    
    # Scale training data
    X_train_scaled = []
    for row in X_train:
        scaled_row = []
        for j, val in enumerate(row):
            # Avoid division by zero
            if feature_maxs[j] == feature_mins[j]:
                scaled_row.append(0.0)
            else:
                scaled_row.append((val - feature_mins[j]) / (feature_maxs[j] - feature_mins[j]))
        X_train_scaled.append(scaled_row)
    
    # Scale test data
    X_test_scaled = []
    for row in X_test:
        scaled_row = []
        for j, val in enumerate(row):
            # Avoid division by zero
            if feature_maxs[j] == feature_mins[j]:
                scaled_row.append(0.0)
            else:
                scaled_row.append((val - feature_mins[j]) / (feature_maxs[j] - feature_mins[j]))
        X_test_scaled.append(scaled_row)
    
    return X_train_scaled, X_test_scaled, feature_mins, feature_maxs

def engineer_features(X):
    """
    Create new features from existing ones
    """
    print("\nEngineering features...")
    
    X_engineered = []
    for row in X:
        # Original features
        new_row = row.copy()
        
        # Add polynomial features (squares)
        for i in range(len(row)):
            new_row.append(row[i] ** 2)
        
        # Add interaction terms (products of pairs)
        for i in range(len(row)):
            for j in range(i+1, len(row)):
                new_row.append(row[i] * row[j])
        
        X_engineered.append(new_row)
    
    print(f"Expanded features from {len(X[0])} to {len(X_engineered[0])}")
    return X_engineered

def make_better_features(X):
    """
    Daha gelişmiş özellik mühendisliği
    Mevcut özelliklerden yeni ve daha karmaşık özellikler oluşturur
    Logaritmik ve trigonometrik dönüşümler kullanarak modelin performansını artırır
    """
    print("\nGelişmiş özellik mühendisliği yapılıyor...")
    
    # Minimum değerleri hesapla (NumPy olmadan)
    min_values = []
    for i in range(len(X[0])):
        min_val = float('inf')
        for row in X:
            if row[i] < min_val:
                min_val = row[i]
        min_values.append(min_val)
    
    X_engineered = []
    for row in X:
        new_row = row.copy()
        
        # Kare özellikler
        for i in range(len(row)):
            new_row.append(row[i] ** 2)
        
        # Logaritmik dönüşümler (sıfır ve negatif değerler için ofset kullanılır)
        for i in range(len(row)):
            offset = abs(min(0, min_values[i])) + 1
            new_row.append(math.log(row[i] + offset))
        
        # Etkileşim terimleri (her özellik çiftinin çarpımı)
        for i in range(len(row)):
            for j in range(i+1, len(row)):
                new_row.append(row[i] * row[j])
        
        # Trigonometrik dönüşümler (döngüsel özellikler için)
        for i in range(len(row)):
            new_row.append(math.sin(row[i]))
            new_row.append(math.cos(row[i]))
        
        X_engineered.append(new_row)
    
    print(f"Expanded features from {len(X[0])} to {len(X_engineered[0])}")
    return X_engineered

def handle_outliers(X, y, threshold=3.0):
    """
    Detect and handle outliers using Z-score method
    """
    print("\nDetecting outliers...")
    
    # Calculate mean and standard deviation of y
    y_mean = sum(y) / len(y)
    y_std = math.sqrt(sum((val - y_mean) ** 2 for val in y) / len(y))
    
    # Identify outliers
    outlier_indices = []
    for i, val in enumerate(y):
        z_score = abs((val - y_mean) / y_std) if y_std > 0 else 0
        if z_score > threshold:
            outlier_indices.append(i)
            print(f"Outlier detected at index {i}: y = {val}, z-score = {z_score:.2f}")
    
    # Handle outliers (here we're just removing them)
    if outlier_indices:
        print(f"Removing {len(outlier_indices)} outliers from dataset")
        X_filtered = [X[i] for i in range(len(X)) if i not in outlier_indices]
        y_filtered = [y[i] for i in range(len(y)) if i not in outlier_indices]
        return X_filtered, y_filtered
    else:
        print("No outliers detected")
        return X, y

def find_bad_datas(X, y):
    """Birden fazla yöntem kullanarak aykırı değerleri tespit etme
    Z-skor ve IQR yöntemlerini kullanarak veri setindeki aykırı değerleri bulur ve temizler
    Bu işlem, modelin daha doğru tahminler yapmasını sağlar
    """
    print("\nGelişmiş aykırı değer tespiti yapılıyor...")
    
    # Z-score method (already implemented)
    X_filtered, y_filtered = handle_outliers(X, y, threshold=3.0)
    
    # IQR method - using built-in statistics module if NumPy is not available
    if NUMPY_AVAILABLE:
        y_np = np.array(y_filtered)
        y_q1 = np.percentile(y_np, 25)
        y_q3 = np.percentile(y_np, 75)
    else:
        # Sort the data
        sorted_y = sorted(y_filtered)
        n = len(sorted_y)
        # Calculate quartiles manually
        q1_idx = n // 4
        q3_idx = (3 * n) // 4
        y_q1 = sorted_y[q1_idx]
        y_q3 = sorted_y[q3_idx]
    
    y_iqr = y_q3 - y_q1
    lower_bound = y_q1 - 1.5 * y_iqr
    upper_bound = y_q3 + 1.5 * y_iqr
    
    print(f"IQR bounds: lower={lower_bound:.2f}, upper={upper_bound:.2f}")
    
    outlier_indices = []
    for i, val in enumerate(y_filtered):
        if val < lower_bound or val > upper_bound:
            outlier_indices.append(i)
            print(f"IQR outlier detected at index {i}: y = {val}")
    
    # Remove additional outliers found by IQR method
    if outlier_indices:
        print(f"Removing {len(outlier_indices)} additional outliers using IQR method")
        X_filtered = [X_filtered[i] for i in range(len(X_filtered)) if i not in outlier_indices]
        y_filtered = [y_filtered[i] for i in range(len(y_filtered)) if i not in outlier_indices]
    
    print(f"Original data size: {len(X)}")
    print(f"After outlier removal: {len(X_filtered)}")
    
    return X_filtered, y_filtered

def analyze_data(training_data):
    """
    Analyze the dataset to understand relationships
    """
    print("\n--- Data Analysis ---")
    
    # Extract features and target
    X = [row[:-1] for row in training_data]  # All columns except Y
    y = [row[-1] for row in training_data]   # Only Y column
    
    # Calculate basic statistics
    n_features = len(X[0])
    feature_means = [sum(X[i][j] for i in range(len(X))) / len(X) for j in range(n_features)]
    feature_mins = [min(X[i][j] for i in range(len(X))) for j in range(n_features)]
    feature_maxs = [max(X[i][j] for i in range(len(X))) for j in range(n_features)]
    target_mean = sum(y) / len(y)
    target_min = min(y)
    target_max = max(y)
    
    print("\nFeature Statistics:")
    for i in range(n_features):
        print(f"X{i+1}: Mean = {feature_means[i]:.2f}, Min = {feature_mins[i]:.2f}, Max = {feature_maxs[i]:.2f}")
    
    print(f"\nTarget (Y) Statistics: Mean = {target_mean:.2f}, Min = {target_min:.2f}, Max = {target_max:.2f}")
    
    # Calculate correlation with Y
    correlations = []
    for j in range(n_features):
        x_values = [X[i][j] for i in range(len(X))]
        correlation = calculate_correlation(x_values, y)
        correlations.append((j+1, correlation))
    
    # Sort by absolute correlation value
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    
    print("\nFeature Correlations with Y (sorted by importance):")
    for feature_idx, corr in correlations:
        print(f"X{feature_idx}: {corr:.4f}")
    
    return correlations

def calculate_correlation(x, y):
    """
    Calculate Pearson correlation coefficient between two variables
    """
    n = len(x)
    if n != len(y):
        raise ValueError("Input vectors must have the same length")
    
    # Calculate means
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    
    # Calculate covariance and standard deviations
    covariance = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
    std_dev_x = math.sqrt(sum((val - mean_x) ** 2 for val in x))
    std_dev_y = math.sqrt(sum((val - mean_y) ** 2 for val in y))
    
    # Calculate correlation
    if std_dev_x == 0 or std_dev_y == 0:
        return 0  # Avoid division by zero
    
    return covariance / (std_dev_x * std_dev_y)

def train_linear_regression(X, y):
    """
    Train a simple multiple linear regression model
    """
    try:
        # Check for NaN or infinite values
        for i, row in enumerate(X):
            for j, val in enumerate(row):
                if math.isnan(val) or math.isinf(val):
                    print(f"Warning: Found NaN or infinite value in X at row {i}, column {j}")
                    print(f"Replacing with 0.0")
                    row[j] = 0.0
        
        for i, val in enumerate(y):
            if math.isnan(val) or math.isinf(val):
                print(f"Warning: Found NaN or infinite value in y at index {i}")
                print(f"Replacing with 0.0")
                y[i] = 0.0
        
        # Add a column of 1s for the intercept term
        X_with_intercept = [[1] + row for row in X]
        
        # Number of features (including intercept)
        n_features = len(X_with_intercept[0])
        
        # Initialize coefficients with zeros
        coefficients = [0] * n_features
        
        # Hyperparameters
        learning_rate = 0.001  # Reduced learning rate for stability
        n_iterations = 2000    # Increased iterations
        
        # Gradient descent with early stopping
        prev_loss = float('inf')
        for iteration in range(n_iterations):
            # Calculate predictions
            predictions = [sum(coefficients[j] * X_with_intercept[i][j] for j in range(n_features)) 
                          for i in range(len(X))]
            
            # Calculate errors
            errors = [predictions[i] - y[i] for i in range(len(y))]
            
            # Calculate loss (MSE)
            loss = sum(error ** 2 for error in errors) / len(errors)
            
            # Early stopping if loss is not improving
            if abs(prev_loss - loss) < 1e-6:
                print(f"Early stopping at iteration {iteration} with loss {loss:.6f}")
                break
            
            prev_loss = loss
            
            # Update coefficients
            for j in range(n_features):
                gradient = sum(errors[i] * X_with_intercept[i][j] for i in range(len(X))) / len(X)
                coefficients[j] -= learning_rate * gradient
                
                # Check for NaN or infinite values in coefficients
                if math.isnan(coefficients[j]) or math.isinf(coefficients[j]):
                    print(f"Warning: Coefficient {j} became NaN or infinite")
                    print(f"Resetting to 0.0")
                    coefficients[j] = 0.0
        
        # Extract intercept and feature coefficients
        intercept = coefficients[0]
        feature_coefficients = coefficients[1:]
        
        print(f"Linear Regression trained with intercept: {intercept:.4f}")
        print(f"Coefficients: {[f'{coef:.4f}' for coef in feature_coefficients]}")
        
        return intercept, feature_coefficients
    except Exception as e:
        print(f"Error in linear regression training: {e}")
        import traceback
        traceback.print_exc()
        # Return default values
        return 0.0, [0.0] * len(X[0])

def train_ridge_model(X, y, alpha=1.0):
    """
    Ridge regresyon modeli eğitimi
    L2 regularization kullanarak ridge regresyon modeli eğitir
    Bu fonksiyon, veri noktalarını en iyi şekilde temsil eden doğruyu bulmaya çalışır
    """
    try:
        # Check for NaN or infinite values
        for i, row in enumerate(X):
            for j, val in enumerate(row):
                if math.isnan(val) or math.isinf(val):
                    print(f"Warning: Found NaN or infinite value in X at row {i}, column {j}")
                    print(f"Replacing with 0.0")
                    row[j] = 0.0
        
        for i, val in enumerate(y):
            if math.isnan(val) or math.isinf(val):
                print(f"Warning: Found NaN or infinite value in y at index {i}")
                print(f"Replacing with 0.0")
                y[i] = 0.0
        
        # Add a column of 1s for the intercept term
        X_with_intercept = [[1] + row for row in X]
        
        # Number of features (including intercept)
        n_features = len(X_with_intercept[0])
        
        # Initialize coefficients with zeros
        coefficients = [0] * n_features
        
        # Hyperparameters
        learning_rate = 0.001
        n_iterations = 2000
        
        # Gradient descent with early stopping
        prev_loss = float('inf')
        for iteration in range(n_iterations):
            # Calculate predictions
            predictions = [sum(coefficients[j] * X_with_intercept[i][j] for j in range(n_features)) 
                          for i in range(len(X))]
            
            # Calculate errors
            errors = [predictions[i] - y[i] for i in range(len(y))]
            
            # Calculate loss (MSE + L2 regularization)
            mse = sum(error ** 2 for error in errors) / len(errors)
            l2_penalty = alpha * sum(coef ** 2 for coef in coefficients[1:])  # Skip intercept
            loss = mse + l2_penalty
            
            # Early stopping if loss is not improving
            if abs(prev_loss - loss) < 1e-6:
                print(f"Early stopping at iteration {iteration} with loss {loss:.6f}")
                break
            
            prev_loss = loss
            
            # Update coefficients
            for j in range(n_features):
                # Calculate gradient (with L2 regularization for non-intercept terms)
                if j == 0:  # Intercept term (no regularization)
                    gradient = sum(errors[i] * X_with_intercept[i][j] for i in range(len(X))) / len(X)
                else:  # Feature terms (with regularization)
                    gradient = (sum(errors[i] * X_with_intercept[i][j] for i in range(len(X))) / len(X)) + (alpha * coefficients[j])
                
                coefficients[j] -= learning_rate * gradient
                
                # Check for NaN or infinite values in coefficients
                if math.isnan(coefficients[j]) or math.isinf(coefficients[j]):
                    print(f"Warning: Coefficient {j} became NaN or infinite")
                    print(f"Resetting to 0.0")
                    coefficients[j] = 0.0
        
        # Extract intercept and feature coefficients
        intercept = coefficients[0]
        feature_coefficients = coefficients[1:]
        
        print(f"Ridge Regression trained with intercept: {intercept:.4f}")
        print(f"Coefficients: {[f'{coef:.4f}' for coef in feature_coefficients]}")
        
        return intercept, feature_coefficients
    except Exception as e:
        print(f"Error in ridge regression training: {e}")
        import traceback
        traceback.print_exc()
        return 0.0, [0.0] * len(X[0])

def train_knn_regression(X_train, y_train, k=5):
    """
    Train a k-nearest neighbors regression model
    """
    # No actual training needed for KNN, just return the training data
    return X_train, y_train, k

def predict_linear_regression(X_test, intercept, coefficients):
    """
    Make predictions using linear regression model
    """
    try:
        predictions = []
        for i in range(len(X_test)):
            # Calculate prediction
            prediction = intercept
            for j in range(len(coefficients)):
                prediction += coefficients[j] * X_test[i][j]
            
            # Check for NaN or infinite values
            if math.isnan(prediction) or math.isinf(prediction):
                print(f"Warning: Prediction for row {i} is NaN or infinite")
                print(f"Using mean of training data instead")
                prediction = 0.0  # Will be replaced with mean in the calling function
            
            predictions.append(prediction)
        
        return predictions
    except Exception as e:
        print(f"Error in linear regression prediction: {e}")
        import traceback
        traceback.print_exc()
        # Return default values
        return [0.0] * len(X_test)

def predict_knn_regression(X_test, X_train, y_train, k):
    """
    Make predictions using KNN regression model
    """
    predictions = []
    
    for test_point in X_test:
        # Calculate distances to all training points
        distances = []
        for i, train_point in enumerate(X_train):
            distance = math.sqrt(sum((test_point[j] - train_point[j]) ** 2 for j in range(len(test_point))))
            distances.append((distance, i))
        
        # Sort by distance and get k nearest neighbors
        distances.sort()
        nearest_neighbors = distances[:k]
        
        # Calculate prediction as the average of k nearest neighbors
        prediction = sum(y_train[idx] for _, idx in nearest_neighbors) / k
        predictions.append(prediction)
    
    return predictions

def train_decision_tree(X, y, feature_indices, max_depth=None, min_samples_split=2, depth=0):
    """
    Train a simple decision tree for regression
    """
    n_samples = len(X)
    
    # Base case: if all samples have the same target value
    if len(set(y)) == 1:
        return {"value": y[0], "is_leaf": True}
    
    # Base case: if max depth is reached or not enough samples
    if (max_depth is not None and depth >= max_depth) or n_samples < min_samples_split:
        return {"value": sum(y) / len(y), "is_leaf": True}
    
    # Find the best feature and split point
    best_feature = None
    best_split = None
    best_mse = float('inf')
    
    for feature_idx in feature_indices:
        # Get unique values for this feature
        feature_values = sorted(set(X[i][feature_idx] for i in range(n_samples)))
        
        # Try each value as a split point
        for i in range(len(feature_values) - 1):
            split_value = (feature_values[i] + feature_values[i+1]) / 2
            
            # Split the data
            left_indices = [j for j in range(n_samples) if X[j][feature_idx] <= split_value]
            right_indices = [j for j in range(n_samples) if X[j][feature_idx] > split_value]
            
            # Skip if split is too unbalanced
            if len(left_indices) < 2 or len(right_indices) < 2:
                continue
            
            # Calculate MSE for this split
            left_y = [y[j] for j in left_indices]
            right_y = [y[j] for j in right_indices]
            
            left_mean = sum(left_y) / len(left_y)
            right_mean = sum(right_y) / len(right_y)
            
            left_mse = sum((val - left_mean) ** 2 for val in left_y) / len(left_y)
            right_mse = sum((val - right_mean) ** 2 for val in right_y) / len(right_y)
            
            # Weighted MSE
            mse = (len(left_y) * left_mse + len(right_y) * right_mse) / n_samples
            
            if mse < best_mse:
                best_mse = mse
                best_feature = feature_idx
                best_split = split_value
    
    # If no good split was found, return a leaf
    if best_feature is None:
        return {"value": sum(y) / len(y), "is_leaf": True}
    
    # Split the data
    left_indices = [i for i in range(n_samples) if X[i][best_feature] <= best_split]
    right_indices = [i for i in range(n_samples) if X[i][best_feature] > best_split]
    
    # Create subtrees
    left_X = [X[i] for i in left_indices]
    left_y = [y[i] for i in left_indices]
    right_X = [X[i] for i in right_indices]
    right_y = [y[i] for i in right_indices]
    
    left_tree = train_decision_tree(left_X, left_y, feature_indices, max_depth, min_samples_split, depth + 1)
    right_tree = train_decision_tree(right_X, right_y, feature_indices, max_depth, min_samples_split, depth + 1)
    
    return {
        "feature": best_feature,
        "split": best_split,
        "left": left_tree,
        "right": right_tree,
        "is_leaf": False
    }

def predict_decision_tree(x, tree):
    """
    Make a prediction using a decision tree
    """
    if tree["is_leaf"]:
        return tree["value"]
    
    if x[tree["feature"]] <= tree["split"]:
        return predict_decision_tree(x, tree["left"])
    else:
        return predict_decision_tree(x, tree["right"])

def train_random_forest(X, y, n_trees=10, max_depth=None, min_samples_split=2):
    """
    Simple implementation of Random Forest regression
    """
    print("\nTraining Random Forest with", n_trees, "trees...")
    
    random.seed(RANDOM_SEED)
    forest = []
    n_samples = len(X)
    n_features = len(X[0])
    
    for i in range(n_trees):
        # Bootstrap sampling
        indices = [random.randint(0, n_samples-1) for _ in range(n_samples)]
        X_bootstrap = [X[i] for i in indices]
        y_bootstrap = [y[i] for i in indices]
        
        # Feature selection (random subset)
        n_features_subset = max(1, int(math.sqrt(n_features)))
        feature_indices = random.sample(range(n_features), n_features_subset)
        
        # Train a decision tree
        tree = train_decision_tree(X_bootstrap, y_bootstrap, feature_indices, max_depth, min_samples_split)
        forest.append((tree, feature_indices))
        
        if (i+1) % 5 == 0 or i+1 == n_trees:
            print(f"  Trained {i+1}/{n_trees} trees")
    
    return forest

def predict_random_forest(X, forest):
    """
    Make predictions using Random Forest
    """
    predictions = []
    for x in X:
        # Get predictions from all trees
        tree_predictions = []
        for tree, feature_indices in forest:
            # Get prediction from this tree
            pred = predict_decision_tree(x, tree)
            tree_predictions.append(pred)
        
        # Average predictions from all trees
        avg_prediction = sum(tree_predictions) / len(tree_predictions)
        predictions.append(avg_prediction)
    
    return predictions

def evaluate_model(y_true, y_pred):
    """
    Evaluate model performance
    """
    try:
        # Check for NaN or infinite values
        for i in range(len(y_pred)):
            if math.isnan(y_pred[i]) or math.isinf(y_pred[i]):
                print(f"Warning: Prediction {i} is NaN or infinite")
                print(f"Replacing with mean of true values")
                y_pred[i] = sum(y_true) / len(y_true)
        
        # Calculate Mean Squared Error (MSE)
        mse = sum((y_true[i] - y_pred[i]) ** 2 for i in range(len(y_true))) / len(y_true)
        
        # Calculate Root Mean Squared Error (RMSE)
        rmse = math.sqrt(mse)
        
        # Calculate R-squared
        mean_y = sum(y_true) / len(y_true)
        ss_total = sum((y - mean_y) ** 2 for y in y_true)
        ss_residual = sum((y_true[i] - y_pred[i]) ** 2 for i in range(len(y_true)))
        
        r_squared = 1 - (ss_residual / ss_total) if ss_total != 0 else 0
        
        return mse, rmse, r_squared
    except Exception as e:
        print(f"Error in model evaluation: {e}")
        import traceback
        traceback.print_exc()
        # Return default values
        return float('nan'), float('nan'), float('nan')

def cross_validate(X, y, model_func, k_folds=5, **model_params):
    """
    Çapraz doğrulama yapma
    Modelin performansını değerlendirmek için veriyi k parçaya böler
    """
    print(f"\n{k_folds}-katlı çapraz doğrulama yapılıyor...")
        
    # Veriyi karıştır
    combined = list(zip(X, y))
    random.seed(RANDOM_SEED)
    random.shuffle(combined)
    X_shuffled, y_shuffled = zip(*combined)
    X_shuffled, y_shuffled = list(X_shuffled), list(y_shuffled)
        
    # Ölçümleri başlat
    mse_sum = 0
    rmse_sum = 0
    r2_sum = 0
    metrics = []
        
    fold_size = len(X) // k_folds
    for i in range(k_folds):
        # Eğitim ve test verilerini ayır
        start = i * fold_size
        end = (i + 1) * fold_size if i < k_folds - 1 else len(X)
        X_test = X_shuffled[start:end]
        y_test = y_shuffled[start:end]
        X_train = X_shuffled[:start] + X_shuffled[end:]
        y_train = y_shuffled[:start] + y_shuffled[end:]
            
        # Modeli eğit ve tahmin yap
        if model_func == train_linear_regression or model_func == train_ridge_model:
            intercept, coefficients = model_func(X_train, y_train, **model_params)
            y_pred = predict_linear_regression(X_test, intercept, coefficients)
        elif model_func == train_knn_regression:
            X_train_knn, y_train_knn, k_neighbors = model_func(X_train, y_train, **model_params)
            y_pred = predict_knn_regression(X_test, X_train_knn, y_train_knn, k_neighbors)
        elif model_func == train_random_forest:
            forest = model_func(X_train, y_train, **model_params)
            y_pred = predict_random_forest(X_test, forest)
        else:
            # Varsayılan durum
            intercept, coefficients = train_linear_regression(X_train, y_train)
            y_pred = predict_linear_regression(X_test, intercept, coefficients)
        
        # Performans ölçümlerini hesapla
        mse, rmse, r2 = evaluate_model(y_test, y_pred)
        metrics.append((mse, rmse, r2))
        mse_sum += mse
        rmse_sum += rmse
        r2_sum += r2
        print(f"    Kıvrım {i+1} - MSE: {mse:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")
    
    # Ortalama ölçümleri hesapla
    avg_mse = mse_sum / k_folds
    avg_rmse = rmse_sum / k_folds
    avg_r2 = r2_sum / k_folds
    
    print(f"Çapraz doğrulama sonuçları - MSE: {avg_mse:.4f}, RMSE: {avg_rmse:.4f}, R²: {avg_r2:.4f}")
    
    return avg_mse, avg_rmse, avg_r2

def check_model_good(X, y, model_func, k_folds=10, **model_params):
    """Daha güçlü çapraz doğrulama
    Daha fazla kıvrım kullanarak modelin performansını daha güvenilir şekilde değerlendirir
    Tüm tahminleri kaydederek genel performans ölçümlerini hesaplar
    """
    print(f"\n{k_folds}-katlı güçlü çapraz doğrulama yapılıyor...")
    
    # Veriyi karıştır
    combined = list(zip(X, y))
    random.seed(RANDOM_SEED)
    random.shuffle(combined)
    X_shuffled, y_shuffled = zip(*combined)
    X_shuffled, y_shuffled = list(X_shuffled), list(y_shuffled)
    
    # Ölçümleri başlat
    mse_sum = 0
    rmse_sum = 0
    r2_sum = 0
    all_predictions = []
    all_actuals = []
    
    fold_size = len(X) // k_folds
    for i in range(k_folds):
        # Eğitim ve test verilerini ayır
        start = i * fold_size
        end = (i + 1) * fold_size if i < k_folds - 1 else len(X)
        X_test = X_shuffled[start:end]
        y_test = y_shuffled[start:end]
        X_train = X_shuffled[:start] + X_shuffled[end:]
        y_train = y_shuffled[:start] + y_shuffled[end:]
        
        # Modeli eğit ve tahmin yap
        if model_func == train_linear_regression or model_func == train_ridge_model:
            intercept, coefficients = model_func(X_train, y_train, **model_params)
            y_pred = predict_linear_regression(X_test, intercept, coefficients)
        elif model_func == train_knn_regression:
            X_train_knn, y_train_knn, k_neighbors = model_func(X_train, y_train, **model_params)
            y_pred = predict_knn_regression(X_test, X_train_knn, y_train_knn, k_neighbors)
        elif model_func == train_random_forest:
            forest = model_func(X_train, y_train, **model_params)
            y_pred = predict_random_forest(X_test, forest)
        elif ADVANCED_MODELS_AVAILABLE and model_func == train_xgboost_tree_model:
            model = model_func(X_train, y_train, **model_params)
            y_pred = make_xgboost_predictions(X_test, model)
        elif ADVANCED_MODELS_AVAILABLE and model_func == train_svm:
            model = model_func(X_train, y_train, **model_params)
            y_pred = predict_svm(X_test, model)
        else:
            # Varsayılan durum
            intercept, coefficients = train_linear_regression(X_train, y_train)
            y_pred = predict_linear_regression(X_test, intercept, coefficients)
        
        # Store all predictions and actuals for later analysis
        all_predictions.extend(y_pred)
        all_actuals.extend(y_test)
        
        # Evaluate
        fold_mse, fold_rmse, fold_r2 = evaluate_model(y_test, y_pred)
        mse_sum += fold_mse
        rmse_sum += fold_rmse
        r2_sum += fold_r2
        
        print(f"Fold {i+1} - MSE: {fold_mse:.4f}, RMSE: {fold_rmse:.4f}, R²: {fold_r2:.4f}")
    
    # Calculate averages
    avg_mse = mse_sum / k_folds
    avg_rmse = rmse_sum / k_folds
    avg_r2 = r2_sum / k_folds
    
    # Calculate overall metrics on all predictions
    overall_mse, overall_rmse, overall_r2 = evaluate_model(all_actuals, all_predictions)
    
    print(f"Average across folds - MSE: {avg_mse:.4f}, RMSE: {avg_rmse:.4f}, R²: {avg_r2:.4f}")
    print(f"Overall metrics - MSE: {overall_mse:.4f}, RMSE: {overall_rmse:.4f}, R²: {overall_r2:.4f}")
    
    return avg_mse, avg_rmse, avg_r2

def train_xgboost_tree_model(X, y, n_estimators=100, learning_rate=0.1, max_depth=3):
    """XGBoost ağaç modeli eğitimi
    Gelişmiş gradyan artırma ağaçları kullanarak regresyon modeli eğitir
    Çok sayıda ağaç kullanarak daha doğru tahminler yapar
    """
    if not NUMPY_AVAILABLE:
        print("NumPy kütüphanesi bulunamadı. XGBoost için NumPy gereklidir.")
        return None
        
    if not ADVANCED_MODELS_AVAILABLE:
        print("XGBoost kütüphanesi bulunamadı. Lütfen gerekli paketleri yükleyin.")
        return None
    
    try:
        # Convert to numpy arrays for XGBoost
        X_np = np.array(X)
        y_np = np.array(y)
        
        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=RANDOM_SEED
        )
        model.fit(X_np, y_np)
        return model
    except Exception as e:
        print(f"Error training XGBoost model: {e}")
        import traceback
        traceback.print_exc()
        return None

def make_xgboost_predictions(X, model):
    """XGBoost modeli ile tahmin yapma
    Eğitilmiş XGBoost modelini kullanarak yeni veri noktaları için tahminler yapar
    """
    if model is None:
        print("No XGBoost model provided.")
        return [0.0] * len(X)
    
    try:
        X_np = np.array(X)
        return model.predict(X_np).tolist()
    except Exception as e:
        print(f"Error predicting with XGBoost: {e}")
        return [0.0] * len(X)

def train_svm(X, y, C=1.0, epsilon=0.1, kernel='rbf'):
    """Train SVM regression model"""
    if not ADVANCED_MODELS_AVAILABLE:
        print("SVM is not available. Please install required packages.")
        return None
    
    try:
        X_np = np.array(X)
        y_np = np.array(y)
        
        model = SVR(C=C, epsilon=epsilon, kernel=kernel)
        model.fit(X_np, y_np)
        return model
    except Exception as e:
        print(f"Error training SVM model: {e}")
        import traceback
        traceback.print_exc()
        return None

def predict_svm(X, model):
    """Make predictions with SVM"""
    if model is None:
        print("No SVM model provided.")
        return [0.0] * len(X)
    
    try:
        X_np = np.array(X)
        return model.predict(X_np).tolist()
    except Exception as e:
        print(f"Error predicting with SVM: {e}")
        return [0.0] * len(X)

def tune_hyperparameters(X, y):
    """
    Simple grid search for hyperparameter tuning
    """
    print("\n--- Hyperparameter Tuning ---")
    
    # Define hyperparameter grids
    knn_params = {'k': [3, 5, 7, 9, 11]}
    ridge_params = {'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]}
    rf_params = {'n_trees': [10, 20], 'max_depth': [None, 5, 10]}
    
    # Evaluate models with different hyperparameters
    best_model = None
    best_params = None
    best_rmse = float('inf')
    
    # KNN tuning
    print("\nTuning KNN model...")
    for k_value in knn_params['k']:
        print(f"  Testing k={k_value}")
        mse, rmse, r2 = cross_validate(X, y, train_knn_regression, k_folds=3, k=k_value)
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = 'KNN'
            best_params = {'k': k_value}
    
    # Ridge tuning
    print("\nTuning Ridge Regression model...")
    for alpha in ridge_params['alpha']:
        print(f"  Testing alpha={alpha}")
        mse, rmse, r2 = cross_validate(X, y, train_ridge_model, k_folds=3, alpha=alpha)
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = 'Ridge'
            best_params = {'alpha': alpha}
    
    # Random Forest tuning
    print("\nTuning Random Forest model...")
    for n_trees in rf_params['n_trees']:
        for max_depth in rf_params['max_depth']:
            print(f"  Testing n_trees={n_trees}, max_depth={max_depth}")
            mse, rmse, r2 = cross_validate(X, y, train_random_forest, k_folds=3, 
                                          n_trees=n_trees, max_depth=max_depth)
            if rmse < best_rmse:
                best_rmse = rmse
                best_model = 'RandomForest'
                best_params = {'n_trees': n_trees, 'max_depth': max_depth}
    
    print(f"\nBest model: {best_model} with parameters {best_params}")
    print(f"Best RMSE: {best_rmse:.4f}")
    
    return best_model, best_params

def find_important_features(X, y):
    """En önemli özellikleri bulma ve seçme
    Random Forest modeli kullanarak özelliklerin önem derecelerini hesaplar
    En önemli özellikleri seçerek model performansını artırır
    """
    print("\n--- Özellik Önemi Analizi ---")
    
    if not NUMPY_AVAILABLE:
        print("NumPy kütüphanesi bulunamadı. Özellik önemi analizi için NumPy gereklidir.")
        # Return all features as important if NumPy is not available
        return list(range(len(X[0])))
    
    if not ADVANCED_MODELS_AVAILABLE:
        print("Gelişmiş modeller (scikit-learn) bulunamadı. Özellik önemi analizi için scikit-learn gereklidir.")
        # Return all features as important if we can't analyze
        return list(range(len(X[0])))
    
    try:
        # Convert to numpy arrays
        X_np = np.array(X)
        y_np = np.array(y)
        
        # Import RandomForestRegressor from sklearn if available
        from sklearn.ensemble import RandomForestRegressor
        
        # Train a Random Forest model
        rf = RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED)
        rf.fit(X_np, y_np)
        
        # Get feature importances
        importances = rf.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Print feature ranking
        print("\u00d6zellik sıralaması:")
        for i in range(X_np.shape[1]):
            print(f"{i+1}. Özellik {indices[i]} - Önem: {importances[indices[i]]:.4f}")
        
        # Select top features (e.g., top 80% of cumulative importance)
        cumulative_importance = 0.0
        selected_features = []
        for i in range(X_np.shape[1]):
            cumulative_importance += importances[indices[i]]
            selected_features.append(indices[i])
            if cumulative_importance >= 0.8:
                break
        
        print(f"Selected {len(selected_features)} features with cumulative importance of {cumulative_importance:.2f}")
        return selected_features
    
    except Exception as e:
        print(f"Error during feature importance analysis: {e}")
        import traceback
        traceback.print_exc()
        # Return all features if there's an error
        return list(range(len(X[0])))

def advanced_hyperparameter_tuning(X, y):
    """
    More comprehensive hyperparameter tuning
    """
    print("\n--- Advanced Hyperparameter Tuning ---")
    
    # Define expanded parameter grids
    knn_params = {'k': [3, 5, 7, 9, 11, 13, 15, 17]}
    ridge_params = {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}
    rf_params = {
        'n_trees': [10, 50, 100], 
        'max_depth': [None, 5, 10, 15],
        'min_samples_split': [2, 5, 10]
    }
    
    # Initialize best model tracking
    best_model = None
    best_params = None
    best_rmse = float('inf')
    
    # KNN tuning
    print("\nTuning KNN model with expanded parameters...")
    for k_value in knn_params['k']:
        print(f"  Testing k={k_value}")
        mse, rmse, r2 = cross_validate(X, y, train_knn_regression, k_folds=5, k=k_value)
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = 'KNN'
            best_params = {'k': k_value}
    
    # Ridge tuning
    print("\nTuning Ridge Regression model with expanded parameters...")
    for alpha in ridge_params['alpha']:
        print(f"  Testing alpha={alpha}")
        mse, rmse, r2 = cross_validate(X, y, train_ridge_model, k_folds=5, alpha=alpha)
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = 'Ridge'
            best_params = {'alpha': alpha}
    
    # Random Forest tuning
    print("\nTuning Random Forest model with expanded parameters...")
    for n_trees in rf_params['n_trees']:
        for max_depth in rf_params['max_depth']:
            for min_samples in rf_params['min_samples_split']:
                print(f"  Testing n_trees={n_trees}, max_depth={max_depth}, min_samples_split={min_samples}")
                mse, rmse, r2 = cross_validate(X, y, train_random_forest, k_folds=5, 
                                              n_trees=n_trees, max_depth=max_depth, min_samples_split=min_samples)
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = 'RandomForest'
                    best_params = {'n_trees': n_trees, 'max_depth': max_depth, 'min_samples_split': min_samples}
    
    # XGBoost tuning (if available)
    if ADVANCED_MODELS_AVAILABLE:
        xgb_params = {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'max_depth': [3, 5, 7]
        }
        
        print("\nTuning XGBoost model...")
        for n_estimators in xgb_params['n_estimators']:
            for learning_rate in xgb_params['learning_rate']:
                for max_depth in xgb_params['max_depth']:
                    print(f"  Testing n_estimators={n_estimators}, learning_rate={learning_rate}, max_depth={max_depth}")
                    
                    # Define a wrapper function for XGBoost
                    def train_xgb_wrapper(X, y, n_estimators=100, learning_rate=0.1, max_depth=3):
                        model = train_xgboost(X, y, n_estimators, learning_rate, max_depth)
                        return model
                    
                    def predict_xgb_wrapper(X, model):
                        return predict_xgboost(X, model)
                    
                    # Custom cross-validation for XGBoost
                    try:
                        mse_sum = 0
                        rmse_sum = 0
                        r2_sum = 0
                        k_folds = 5
                        
                        # Prepare data
                        combined = list(zip(X, y))
                        random.seed(RANDOM_SEED)
                        random.shuffle(combined)
                        X_shuffled, y_shuffled = zip(*combined)
                        X_shuffled, y_shuffled = list(X_shuffled), list(y_shuffled)
                        
                        fold_size = len(X) // k_folds
                        for i in range(k_folds):
                            # Create train/test split
                            start = i * fold_size
                            end = (i + 1) * fold_size if i < k_folds - 1 else len(X)
                            X_test = X_shuffled[start:end]
                            y_test = y_shuffled[start:end]
                            X_train = X_shuffled[:start] + X_shuffled[end:]
                            y_train = y_shuffled[:start] + y_shuffled[end:]
                            
                            # Train and predict
                            model = train_xgb_wrapper(X_train, y_train, n_estimators, learning_rate, max_depth)
                            if model is not None:
                                y_pred = predict_xgb_wrapper(X_test, model)
                                fold_mse, fold_rmse, fold_r2 = evaluate_model(y_test, y_pred)
                                mse_sum += fold_mse
                                rmse_sum += fold_rmse
                                r2_sum += fold_r2
                        
                        # Calculate averages
                        mse = mse_sum / k_folds
                        rmse = rmse_sum / k_folds
                        r2 = r2_sum / k_folds
                        
                        print(f"    MSE: {mse:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")
                        
                        if rmse < best_rmse:
                            best_rmse = rmse
                            best_model = 'XGBoost'
                            best_params = {
                                'n_estimators': n_estimators,
                                'learning_rate': learning_rate,
                                'max_depth': max_depth
                            }
                    except Exception as e:
                        print(f"Error during XGBoost cross-validation: {e}")
        
        # SVM tuning
        svm_params = {
            'C': [0.1, 1.0, 10.0],
            'epsilon': [0.01, 0.1, 0.2],
            'kernel': ['linear', 'rbf']
        }
        
        print("\nTuning SVM model...")
        for C in svm_params['C']:
            for epsilon in svm_params['epsilon']:
                for kernel in svm_params['kernel']:
                    print(f"  Testing C={C}, epsilon={epsilon}, kernel={kernel}")
                    
                    # Define wrapper functions for SVM
                    def train_svm_wrapper(X, y, C=1.0, epsilon=0.1, kernel='rbf'):
                        model = train_svm(X, y, C, epsilon, kernel)
                        return model
                    
                    def predict_svm_wrapper(X, model):
                        if model is None:
                            return [0.0] * len(X)
                        X_np = np.array(X)
                        return model.predict(X_np).tolist()
                    
                    # Custom cross-validation for SVM (similar to XGBoost above)
                    try:
                        mse_sum = 0
                        rmse_sum = 0
                        r2_sum = 0
                        k_folds = 5
                        
                        # Prepare data
                        combined = list(zip(X, y))
                        random.seed(RANDOM_SEED)
                        random.shuffle(combined)
                        X_shuffled, y_shuffled = zip(*combined)
                        X_shuffled, y_shuffled = list(X_shuffled), list(y_shuffled)
                        
                        fold_size = len(X) // k_folds
                        for i in range(k_folds):
                            # Create train/test split
                            start = i * fold_size
                            end = (i + 1) * fold_size if i < k_folds - 1 else len(X)
                            X_test = X_shuffled[start:end]
                            y_test = y_shuffled[start:end]
                            X_train = X_shuffled[:start] + X_shuffled[end:]
                            y_train = y_shuffled[:start] + y_shuffled[end:]
                            
                            # Train and predict
                            model = train_svm_wrapper(X_train, y_train, C, epsilon, kernel)
                            if model is not None:
                                y_pred = predict_svm_wrapper(X_test, model)
                                fold_mse, fold_rmse, fold_r2 = evaluate_model(y_test, y_pred)
                                mse_sum += fold_mse
                                rmse_sum += fold_rmse
                                r2_sum += fold_r2
                        
                        # Calculate averages
                        mse = mse_sum / k_folds
                        rmse = rmse_sum / k_folds
                        r2 = r2_sum / k_folds
                        
                        print(f"    MSE: {mse:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")
                        
                        if rmse < best_rmse:
                            best_rmse = rmse
                            best_model = 'SVM'
                            best_params = {
                                'C': C,
                                'epsilon': epsilon,
                                'kernel': kernel
                            }
                    except Exception as e:
                        print(f"Error during SVM cross-validation: {e}")
    
    print(f"\nBest model: {best_model} with parameters {best_params}")
    print(f"Best RMSE: {best_rmse:.4f}")
    
    return best_model, best_params

def save_results(predictions, file_path='predictions.csv'):
    """
    Save predictions to a CSV file
    """
    try:
        with open(file_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Index', 'Y_predicted'])
            for i, pred in enumerate(predictions):
                writer.writerow([i+101, pred])  # Start index at 101
        
        print(f"Predictions saved to {file_path}")
        return True
    except Exception as e:
        print(f"Error saving results: {e}")
        return False

def main():
    print("=== Advanced Y Value Prediction Project ===")
    
    # Set the file path directly
    file_path = "/Users/sidelya/ödev/Project Dataset & Instructions (2) 2.csv"
    
    # Verify file exists
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        print("Please check the file path and try again.")
        
        # Ask for file path if the default one doesn't exist
        file_path = input("Enter the path to your CSV data file: ")
        
        if not file_path:
            print("No file path provided. Exiting.")
            return
        
        if not os.path.exists(file_path):
            print(f"Error: File not found at {file_path}")
            return
    else:
        print(f"Found project dataset at: {file_path}")
    
    # Load data
    training_data, test_data = load_data_from_csv(file_path)
    
    if not training_data or not test_data:
        print("Error: Could not load data. Exiting.")
        return
    
    # Analyze data
    feature_correlations = analyze_data(training_data)
    
    # Extract features and target
    X_train = [row[:-1] for row in training_data]  # All columns except Y
    y_train = [row[-1] for row in training_data]   # Only Y column
    X_test = test_data  # Test data already has only X features
    
    # Handle outliers
    print("\n--- Outlier Detection ---")
    X_train, y_train = handle_outliers(X_train, y_train, threshold=3.0)
    
    # Scale features
    X_train_scaled, X_test_scaled, feature_mins, feature_maxs = make_features_same_size(X_train, X_test)
    
    # Engineer features
    X_train_engineered = engineer_features(X_train_scaled)
    X_test_engineered = engineer_features(X_test_scaled)
    
    # Tune hyperparameters to find the best model
    best_model, best_params = tune_hyperparameters(X_train_engineered, y_train)
    
    print("\n--- Final Model Training ---")
    
    # Train the best model on all training data
    if best_model == 'KNN':
        print(f"Training final KNN model with k={best_params['k']}...")
        X_train_knn, y_train_knn, k = train_knn_regression(X_train_engineered, y_train, k=best_params['k'])
        test_predictions = predict_knn_regression(X_test_engineered, X_train_knn, y_train_knn, k)
    elif best_model == 'Ridge':
        print(f"Training final Ridge Regression model with alpha={best_params['alpha']}...")
        intercept, coefficients = train_ridge_regression(X_train_engineered, y_train, alpha=best_params['alpha'])
        test_predictions = predict_linear_regression(X_test_engineered, intercept, coefficients)
    elif best_model == 'RandomForest':
        print(f"Training final Random Forest model with n_trees={best_params['n_trees']}, max_depth={best_params['max_depth']}...")
        forest = train_random_forest(X_train_engineered, y_train, n_trees=best_params['n_trees'], max_depth=best_params['max_depth'])
        test_predictions = predict_random_forest(X_test_engineered, forest)
    else:
        # Fallback to standard linear regression
        print("Training final Linear Regression model...")
        intercept, coefficients = train_linear_regression(X_train_engineered, y_train)
        test_predictions = predict_linear_regression(X_test_engineered, intercept, coefficients)
    
    print("\n--- Making Predictions on Test Data ---")
    print("Predictions for rows 101-120:")
    for i, pred in enumerate(test_predictions):
        print(f"Row {i+101}: {pred:.2f}")
    
    # Save predictions automatically
    output_file = "predictions.csv"
    print(f"\nAutomatically saving predictions to: {output_file}")
    
    save_results(test_predictions, output_file)
    
    print("\n=== Project Complete ===")
    print(f"Best model: {best_model}")
    if best_model == 'KNN':
        print(f"Best parameters: k={best_params['k']}")
    elif best_model == 'Ridge':
        print(f"Best parameters: alpha={best_params['alpha']}")
    elif best_model == 'RandomForest':
        print(f"Best parameters: n_trees={best_params['n_trees']}, max_depth={best_params['max_depth']}")
    print(f"Predictions saved to: {output_file}")

if __name__ == "__main__":
    main()
