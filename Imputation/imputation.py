from sklearn.impute import SimpleImputer
import numpy as np

# Sample data with missing values
data = [[7, 2, np.nan], [4, np.nan, np.nan], [10, 5, 1]]

# Create imputer object with a strategy to replace missing values with the mean
imputer = SimpleImputer(strategy='mean')

# Fit the imputer on the data and transform it
imputed_data = imputer.fit_transform(data)
print(imputed_data)