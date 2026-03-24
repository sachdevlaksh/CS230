from sklearn.preprocessing import StandardScaler
import numpy as np

# Sample data
data = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])

# Initialize the StandardScaler
scaler = StandardScaler()

# Fit and transform the data
scaled_data = scaler.fit_transform(data)
print(scaled_data)