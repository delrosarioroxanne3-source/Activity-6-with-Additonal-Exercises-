# %%
import numpy as np

# =========================
# 1. YEARS OF EXPERIENCE
# =========================
years_exp = np.array([1, 3, 5, 7, 10, 12, 15])

print("Years of Experience:")
print(years_exp)
print("Count:", len(years_exp))


# =========================
# 2. SALARY MATRIX
# =========================
salaries = np.array([
    [50, 60, 70],
    [80, 90, 100],
    [110, 120, 130]
])

print("\nSalary Matrix (in thousands):")
print(salaries)
print("Shape:", salaries.shape)


# =========================
# 3. ZEROS AND ONES
# =========================
zeros_array = np.zeros((2, 2))
ones_array = np.ones((2, 3))

print("\nZeros Array:")
print(zeros_array)

print("\nOnes Array:")
print(ones_array)


# =========================
# 4. IDENTITY MATRIX (SAFE CHECK)
# =========================
size = 3

if size > 0:
    identity_matrix = np.eye(size)
    print("\nIdentity Matrix:")
    print(identity_matrix)
else:
    print("Invalid matrix size")


# =========================
# 5. BASIC VALIDATION (SAFETY CHECK)
# =========================
if years_exp.ndim != 1:
    print("Warning: years_exp should be 1D array")

if salaries.ndim != 2:
    print("Warning: salaries should be 2D matrix")


# %%
import numpy as np

# Base array (experience)
years_exp = np.array([1, 3, 5, 7, 10, 12, 15])

# =========================
# 1. ELEMENT-WISE ADDITION
# =========================
exp_plus_5 = years_exp + 5
print("Years + 5:", exp_plus_5)

# =========================
# 2. ELEMENT-WISE MULTIPLICATION
# =========================
exp_times_2 = years_exp * 2
print("\nYears * 2:", exp_times_2)

# =========================
# 3. ELEMENT-WISE SUBTRACTION (TRY IT)
# =========================
exp_minus_2 = years_exp - 2
print("\nYears - 2:", exp_minus_2)

# =========================
# 4. ELEMENT-WISE DIVISION (TRY IT)
# =========================
exp_div_2 = years_exp / 2
print("\nYears / 2:", exp_div_2)

# =========================
# 5. DOT PRODUCT
# =========================
sample1 = np.array([1, 2, 3])
sample2 = np.array([4, 5, 6])

dot_result = np.dot(sample1, sample2)
print("\nDot Product:", dot_result)

# =========================
# 6. EXPONENTIAL FUNCTION (TRY IT)
# =========================
exp_values = np.exp(years_exp)
print("\nExponential (e^x):", exp_values)

# =========================
# 7. LOG FUNCTION (TRY IT)
# =========================
log_values = np.log(years_exp)
print("\nNatural Log (ln x):", log_values)

# %%
import numpy as np

# Base data
years_exp = np.array([1, 3, 5, 7, 10, 12, 15])

salaries = np.array([
    [50, 60, 70],
    [80, 90, 100],
    [110, 120, 130]
])

# =========================
# 1. ACCESS SINGLE ELEMENT
# =========================
print("First year of experience:", years_exp[0])

# =========================
# 2. BASIC SLICING (1D)
# =========================
print("\nFirst two years of experience:", years_exp[:2])

# =========================
# 3. 2D ARRAY SLICING
# =========================
print("\nFirst two salaries (row 0):", salaries[0, :2])

# =========================
# 4. COLUMN ACCESS
# =========================
print("\nSecond column salaries:", salaries[:, 1])

# =========================
# 5. NEGATIVE INDEXING
# =========================
print("\nLast year of experience:", years_exp[-1])

# =========================
# 6. REVERSE ARRAY (TRY IT)
# =========================
print("\nReversed years of experience:", years_exp[::-1])

# =========================
# 7. REVERSE 2D ARRAY (TRY IT)
# =========================
print("\nReversed salary rows:\n", salaries[::-1])

# =========================
# 8. SUBGROUP SLICING (TRY IT)
# =========================
print("\nSubgroup (first 2 rows, first 2 columns):\n", salaries[:2, :2])

print("\nSubgroup (last 2 rows):\n", salaries[-2:, :])

# %%
import numpy as np

# =========================
# 1. RESHAPE 1D → 2D MATRIX
# =========================
reshaped_exp = np.reshape(np.arange(1, 7), (2, 3))
print("Reshaped Experience Array:\n", reshaped_exp)

# =========================
# 2. FLATTEN BACK TO 1D
# =========================
flattened_exp = reshaped_exp.flatten()
print("\nFlattened Array:", flattened_exp)

# =========================
# 3. TRANSPOSE MATRIX
# =========================
print("\nTransposed Array:\n", reshaped_exp.T)

# =========================
# 4. TRY IT: DIFFERENT RESHAPES (MODELING STYLE)
# =========================

# 1 column dataset format (like feature vector)
reshape_col = np.reshape(np.arange(1, 7), (6, 1))
print("\nReshaped (6x1 Column Vector):\n", reshape_col)

# 3D-like mini batch simulation (very common in ML)
reshape_batch = np.reshape(np.arange(1, 13), (2, 2, 3))
print("\nReshaped (2x2x3 Batch Data):\n", reshape_batch)

# Flatten again for preprocessing step
print("\nFlattened Batch Data:", reshape_batch.flatten())

# %%
import numpy as np

# Base salary matrix
salaries = np.array([
    [50, 60, 70],
    [80, 90, 100],
    [110, 120, 130]
])

# =========================
# 1. ADD BONUS USING BROADCASTING
# =========================
bonus = np.array([5, 10, 15])

salaries_with_bonus = salaries + bonus
print("Salaries after bonus:\n", salaries_with_bonus)

# =========================
# 2. TRY IT: SCALING FACTOR (MULTIPLICATION)
# =========================
scale_factor = np.array([1.1, 1.2, 1.3])

scaled_salaries = salaries * scale_factor
print("\nScaled Salaries:\n", scaled_salaries)

# =========================
# 3. EXTRA SAFE CHECK (OPTIONAL UNDERSTANDING)
# =========================
print("\nOriginal Shape:", salaries.shape)
print("Bonus Shape:", bonus.shape)
print("Scale Factor Shape:", scale_factor.shape)

# %%
import numpy as np

# Base data
years_exp = np.array([1, 3, 5, 7, 10, 12, 15])

salaries = np.array([
    [50, 60, 70],
    [80, 90, 100],
    [110, 120, 130]
])

# =========================
# 1. MEAN
# =========================
print("Mean experience:", np.mean(years_exp))

# =========================
# 2. STANDARD DEVIATION
# =========================
print("Std deviation of experience:", np.std(years_exp))

# =========================
# 3. MAX AND MIN
# =========================
print("Max salary:", np.max(salaries))
print("Min salary:", np.min(salaries))

# =========================
# 4. SUM OF ALL SALARIES
# =========================
print("Sum of all salaries:", np.sum(salaries))

# =========================
# 5. TRY IT: MEDIAN
# =========================
print("\nMedian experience:", np.median(years_exp))

# =========================
# 6. TRY IT: PERCENTILES
# =========================
print("25th percentile:", np.percentile(years_exp, 25))
print("50th percentile (median):", np.percentile(years_exp, 50))
print("75th percentile:", np.percentile(years_exp, 75))

# =========================
# 7. BONUS: SALARY STATISTICS
# =========================
print("\nMean salary:", np.mean(salaries))
print("Median salary:", np.median(salaries))

# %%
import numpy as np

# Base data
salaries = np.array([
    [50, 60, 70],
    [80, 90, 100],
    [110, 120, 130]
])

# =========================
# 1. TRIGONOMETRIC FUNCTIONS
# =========================
angles = np.array([0, np.pi/4, np.pi/2])

print("Sine of angles:", np.sin(angles))
print("Cosine of angles:", np.cos(angles))

# =========================
# 2. SUM ALONG ROWS
# =========================
salary_sums = np.apply_along_axis(np.sum, 1, salaries)
print("\nSum of Salaries per person:", salary_sums)

# =========================
# 3. TRY IT: SQUARE ROOT TRANSFORMATION
# =========================
print("\nSquare Root of Salaries:\n", np.sqrt(salaries))

# =========================
# 4. TRY IT: LOG TRANSFORMATION
# =========================
print("\nLog of Salaries:\n", np.log(salaries))

# =========================
# 5. TRY IT: CUSTOM FUNCTION WITH apply_along_axis
# =========================

# Example custom function: difference between max and min per row
def range_func(row):
    return np.max(row) - np.min(row)

row_ranges = np.apply_along_axis(range_func, 1, salaries)

print("\nSalary Range per Person:", row_ranges)

# %%
import numpy as np
import pandas as pd

# =========================
# 1. CREATE NUMPY DATA
# =========================
data = np.random.randint(1, 50, size=(5, 3))

# =========================
# 2. CONVERT TO DATAFRAME
# =========================
df_data = pd.DataFrame(data, columns=['X', 'Y', 'Z'])

print("Generated Data:\n", df_data)

# =========================
# 3. NUMPY TRANSFORMATIONS
# =========================
df_data['Log_X'] = np.log(df_data['X'])
df_data['Sqrt_Y'] = np.sqrt(df_data['Y'])

print("\nDataFrame with NumPy Transformations:\n", df_data)

# =========================
# 4. CORRELATION MATRIX
# =========================
print("\nCorrelation Matrix:\n", df_data.corr())

# =========================
# 5. TRY IT: COLUMN STATISTICS
# =========================
print("\nColumn Means:\n", np.mean(df_data[['X', 'Y', 'Z']], axis=0))
print("\nColumn Medians:\n", np.median(df_data[['X', 'Y', 'Z']], axis=0))

# =========================
# 6. TRY IT: SQUARE TRANSFORMATION
# =========================
df_data['Square_X'] = np.square(df_data['X'])
print("\nSquare of X:\n", df_data['Square_X'])

# =========================
# 7. TRY IT: EXPONENTIAL TRANSFORMATION
# =========================
df_data['Exp_Z'] = np.exp(df_data['Z'])
print("\nExponential of Z:\n", df_data['Exp_Z'])

# %%
import numpy as np
import pandas as pd

# =========================
# 1. CREATE SAMPLE DATA
# =========================
data = np.random.randint(1, 50, size=(5, 3))
df_data = pd.DataFrame(data, columns=['X', 'Y', 'Z'])

print("Original DataFrame:\n", df_data)

# =========================
# 2. SAVE TO CSV
# =========================
df_data.to_csv('sample_data.csv', index=False)
print("\nData saved to 'sample_data.csv'.")

# =========================
# 3. LOAD CSV BACK
# =========================
df_imported = pd.read_csv('sample_data.csv')
print("\nImported DataFrame:\n", df_imported)

# =========================
# 4. SUMMARY STATISTICS
# =========================
summary_stats = df_imported.describe()
print("\nSummary Statistics:\n", summary_stats)

# =========================
# 5. COLUMN MEANS & STD
# =========================
print("\nColumn Means:\n", df_imported.mean(numeric_only=True))
print("\nColumn Standard Deviations:\n", df_imported.std(numeric_only=True))

# =========================
# 6. TRY IT: NEW CALCULATED COLUMN
# =========================
df_imported['Sum_XY'] = df_imported['X'] + df_imported['Y']
print("\nWith New Column (Sum_XY):\n", df_imported)

# =========================
# 7. TRY IT: SAVE MODIFIED DATA
# =========================
df_imported.to_csv('modified_sample_data.csv', index=False)
print("\nModified Data saved to 'modified_sample_data.csv'.")


# %%
import numpy as np
import pandas as pd

# =========================
# 1. SAFE LOAD (LIMIT ROWS TO PREVENT CRASH)
# =========================
try:
    df_kaggle = pd.read_csv("survey_results_public.csv", nrows=2000)
    print("✅ Dataset loaded successfully")
    print(df_kaggle.head())
except FileNotFoundError:
    print("❌ File not found. Put survey_results_public.csv in this folder.")
    exit()

# =========================
# 2. SELECT COLUMNS SAFELY
# =========================
required_cols = ['Country', 'EdLevel', 'YearsCodePro', 'ConvertedComp']

df_subset = df_kaggle[required_cols].dropna()

print("\n📌 Subset:\n", df_subset.head())

# =========================
# 3. CONVERT DATA SAFELY
# =========================
df_subset['YearsCodePro'] = pd.to_numeric(df_subset['YearsCodePro'], errors='coerce')
df_subset['ConvertedComp'] = pd.to_numeric(df_subset['ConvertedComp'], errors='coerce')

df_subset = df_subset.dropna()

# =========================
# 4. EXPERIENCE CATEGORY
# =========================
df_subset['ExperienceLevel'] = np.where(
    df_subset['YearsCodePro'] >= 10,
    'Senior',
    'Junior'
)

# =========================
# 5. GROUP BY COUNTRY + EXPERIENCE (MEAN)
# =========================
grouped_data = df_subset.groupby(
    ['Country', 'ExperienceLevel']
)['ConvertedComp'].mean().reset_index()

print("\n🏆 Grouped Data (Country + Experience):\n", grouped_data.head())

# =========================
# 6. TRY IT: GROUP BY EdLevel (MEAN)
# =========================
edu_mean = df_subset.groupby('EdLevel')['ConvertedComp'].mean()
print("\n📊 Education Mean Salary:\n", edu_mean.head())

# =========================
# 7. TRY IT: MEDIAN + STD
# =========================
edu_median = df_subset.groupby('EdLevel')['ConvertedComp'].median()
edu_std = df_subset.groupby('EdLevel')['ConvertedComp'].std()

print("\n📈 Median Salary:\n", edu_median.head())
print("\n📉 Std Dev Salary:\n", edu_std.head())

# =========================
# 8. TOP 10 COUNTRIES
# =========================
top_countries = df_subset.groupby('Country')['ConvertedComp'].mean().sort_values(ascending=False).head(10)

print("\n🌍 Top 10 Countries by Salary:\n", top_countries)
# %%
# Import necessary libraries
import pandas as pd
import numpy as np

# ---------------------------------------------------
# PART 1: IMPORTING AND SUMMARIZING DATA
# ---------------------------------------------------

# Step 1: Create sample DataFrame
df_data = pd.DataFrame({
    'X': [1, 2, 3, 4, 5],
    'Y': [5, 6, 7, 8, 9]
})

print("Original DataFrame:\n")
print(df_data)

# Step 2: Save DataFrame to CSV
df_data.to_csv('sample_data.csv', index=False)
print("\nData saved to 'sample_data.csv'.")

# Step 3: Load CSV file into a new DataFrame
df_imported = pd.read_csv('sample_data.csv')

print("\nImported DataFrame:\n")
print(df_imported)

# Step 4: Generate summary statistics
summary_stats = df_imported.describe()

print("\nSummary Statistics:\n")
print(summary_stats)

# Step 5: Display column means
print("\nColumn Means:\n")
print(df_imported.mean())

# Step 6: Display column standard deviations
print("\nColumn Standard Deviations:\n")
print(df_imported.std())

# Step 7: Add a new calculated column
df_imported['Sum_XY'] = df_imported['X'] + df_imported['Y']

print("\nDataFrame with New Column:\n")
print(df_imported)

# Step 8: Save modified DataFrame
df_imported.to_csv('modified_sample_data.csv', index=False)

print("\nModified DataFrame saved to 'modified_sample_data.csv'.")

# ---------------------------------------------------
# PART 2: DATA GROUPING AND AGGREGATION
# ---------------------------------------------------

# Sample dataset (instead of Stack Overflow dataset)
df_kaggle = pd.DataFrame({
    'Country': ['USA', 'USA', 'Canada', 'Canada', 'Japan', 'Japan'],
    'EdLevel': ['Bachelor', 'Master', 'Bachelor', 'PhD', 'Master', 'Bachelor'],
    'YearsCodePro': [12, 5, 15, 3, 8, 20],
    'ConvertedComp': [120000, 80000, 95000, 70000, 85000, 150000]
})

print("\nLoaded Dataset:\n")
print(df_kaggle)

# Step 1: Select relevant columns
df_subset = df_kaggle[['Country', 'EdLevel', 'YearsCodePro', 'ConvertedComp']]

print("\nSubset of Data:\n")
print(df_subset)

# Step 2: Remove missing values
df_clean = df_subset.dropna()

print("\nCleaned Data:\n")
print(df_clean)

# Step 3: Categorize experience level
df_clean['ExperienceLevel'] = np.where(
    df_clean['YearsCodePro'] >= 10,
    'Senior',
    'Junior'
)

print("\nData with Experience Level:\n")
print(df_clean)

# Step 4: Group by Country and ExperienceLevel
grouped_data = df_clean.groupby(
    ['Country', 'ExperienceLevel']
)['ConvertedComp'].mean()

print("\nGrouped Average Salary:\n")
print(grouped_data)

# Step 5: Reset index for readability
grouped_data = grouped_data.reset_index()

print("\nFormatted Grouped Data:\n")
print(grouped_data)

# ---------------------------------------------------
# EXTRA ACTIVITIES
# ---------------------------------------------------

# Group by Education Level
grouped_ed = df_clean.groupby('EdLevel')['ConvertedComp'].mean()

print("\nAverage Salary by Education Level:\n")
print(grouped_ed)

# Median salary by country
median_salary = df_clean.groupby('Country')['ConvertedComp'].median()

print("\nMedian Salary by Country:\n")
print(median_salary)

# Standard deviation of salary by country
std_salary = df_clean.groupby('Country')['ConvertedComp'].std()

print("\nSalary Standard Deviation by Country:\n")
print(std_salary)

# Top countries by average compensation
top_countries = df_clean.groupby('Country')['ConvertedComp'] \
.mean() \
.sort_values(ascending=False) \
.head(10)

print("\nTop Countries by Average Compensation:\n")
print(top_countries)
# %%
import numpy as np 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924
 
np.random.seed(STUDENT_ID) 
data = np.random.randint(1, STUDENT_ID % 100 + 50, size=10) 
print(f"{STUDENT_NAME}'s Array:", data) 
 
mean_val = np.mean(data) 
std_val = np.std(data) 
print("Mean:", mean_val, "Std Dev:", std_val)
# %%
import numpy as np 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924
 
np.random.seed(STUDENT_ID) 
matrix = np.random.randint(1, STUDENT_ID % 50 + 20, size=(3,4)) 
print(f"{STUDENT_NAME}'s Matrix:\n", matrix) 
 
row_sums = np.sum(matrix, axis=1) 
col_sums = np.sum(matrix, axis=0) 
print("Row sums:", row_sums) 
print("Column sums:", col_sums)
# %%
import numpy as np 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924
 
np.random.seed(STUDENT_ID) 
arr3d = np.random.randint(0, STUDENT_ID % 20 + 10, size=(3,3,3)) 
print(f"{STUDENT_NAME}'s 3D Array:\n", arr3d) 
 
slice_mid = arr3d[:,1,:] 
print("Slice[:,1,:]:\n", slice_mid) 
# %%
import numpy as np 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924
 
np.random.seed(STUDENT_ID) 
x = np.random.randint(1, STUDENT_ID % 100 + 50, size=10) 
filtered = x[(x>STUDENT_ID%50) & (x<STUDENT_ID%100)] 
print(f"{STUDENT_NAME}'s Original:", x) 
print("Filtered subset:", filtered)
# %%
import numpy as np 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924
 
np.random.seed(STUDENT_ID) 
A = np.random.randint(1, STUDENT_ID % 50 + 20, size=(2,2)) 
B = np.random.randint(1, STUDENT_ID % 50 + 20, size=(2,2)) 
print("Matrix A:\n", A) 
print("Matrix B:\n", B) 
 
product = A @ B 
det_A = np.linalg.det(A) 
print("A @ B:\n", product) 
print("Determinant of A:", det_A) 
# %%
import numpy as np 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924
 
angles = np.linspace(0, 2*np.pi, 8) 
sine_vals = np.sin(angles) 
cos_vals = np.cos(angles) 
print(f"{STUDENT_NAME}'s Angles:", angles) 
print("Sine:", sine_vals) 
print("Cosine:", cos_vals) 
# %%
import numpy as np 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
arr = np.random.randint(1, STUDENT_ID % 50 + 20, size=(4,4)) 
arr[::2, ::2] = 0 
print(f"{STUDENT_NAME}'s Modified 4x4 Array:\n", arr) 
# %%
import numpy as np 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
scores = np.random.randint(0, STUDENT_ID % 100 + 50, 10) 
grades = np.where(scores>=STUDENT_ID%70,'Pass','Fail') 
print(f"{STUDENT_NAME}'s Scores:", scores) 
print("Grades:", grades) 
# %%
import numpy as np 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
arr = np.random.randint(1, STUDENT_ID % 50 + 20, size=(3,4)) 
flat_arr = arr.flatten() 
transposed_arr = arr.T 
print("Original array:\n", arr) 
print("Flattened:", flat_arr) 
print("Transposed:\n", transposed_arr) 
# %%
import numpy as np 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
arr = np.random.randint(1, STUDENT_ID % 50 + 20, (3,3)) 
mask = arr % 2 == 0 
arr[mask] = -1 
print("Array with conditional replacements:\n", arr)
# %%
import numpy as np 
import pandas as pd 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
df = pd.DataFrame({ 
    'Name': [STUDENT_NAME]*5, 
    'Score': np.random.randint(STUDENT_ID%50, 
STUDENT_ID%100+50,5), 
    'YearsCodePro': np.random.randint(0, STUDENT_ID%20+10,5) 
}) 
print(df) 
# %%
import numpy as np 
import pandas as pd 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
df = pd.DataFrame({ 
    'EdLevel': ['Bachelor','Master','PhD','Bachelor','Master'], 
    # Corrected to use a functional salary range, e.g., 40000 to 150000 
    'ConvertedComp': np.random.randint(40000, 150000, 5)  
}) 
avg_salary = df.groupby('EdLevel')['ConvertedComp'].mean() 
print(avg_salary) 
# %%
import numpy as np 
import pandas as pd 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
 
df = pd.DataFrame({ 
    'Country': ['Philippines','USA','UK','Canada','Germany'], 
    'ConvertedComp': np.random.randint(40000, 150000, 5)  
}) 
 
top5 = df.sort_values(by='ConvertedComp', ascending=False) 
print(top5) 
# %%
import numpy as np 
import pandas as pd 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
df = pd.DataFrame({ 
    'Name':[STUDENT_NAME]*5, 
    'YearsCodePro': np.random.randint(0, STUDENT_ID%20+10,5) 
}) 
high_exp = df[df['YearsCodePro']>STUDENT_ID%10] 
print(high_exp) 
# %%
import numpy as np 
import pandas as pd 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
 
df = pd.DataFrame({'ConvertedComp': np.random.randint(40000, 
150000, 5)}) 
 
bins = [0, 50000, 100000, 150000, 200000] 
labels = ['0-50k', '50-100k', '100-150k', '>150k'] 
 
df['Bracket'] = pd.cut(df['ConvertedComp'], bins=bins, labels=labels) 
print(df)
# %%
import numpy as np 
import pandas as pd 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
 
# Original Code Issue:  
# np.random.randint(STUDENT_ID%40000, STUDENT_ID%150000, 5)  
# -> np.random.randint(12345, 12345, 5) which is a zero-length range. 
 
# Corrected Code: Using a functional salary range (40000 to 150000) 
df = pd.DataFrame({'ConvertedComp': np.random.randint(40000, 
150000, 5)}) 
 
df['LogComp'] = np.log(df['ConvertedComp']) 
print(df)
# %%
import numpy as np 
import pandas as pd 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
 
df = pd.DataFrame({ 
    'YearsCodePro': np.random.randint(0, STUDENT_ID%20+10, 5), 
    'ConvertedComp': np.random.randint(40000, 150000, 5)  
}) 
 
corr_matrix = df.corr() 
print(corr_matrix) 
# %%
import numpy as np 
import pandas as pd 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
 
df = pd.DataFrame({ 
    'EdLevel':['Bachelor','Master','PhD','Bachelor','Master'], 
    'ConvertedComp': np.random.randint(40000, 150000, 5)  
}) 
 
# Calculate mean, median, and standard deviation for each 'EdLevel' 
summary = 
df.groupby('EdLevel')['ConvertedComp'].agg(['mean','median','std']).rese
t_index() 
print(summary) 
# %%
import numpy as np 
import pandas as pd 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
 
# Generate salaries: [100727, 136195, 130612, 100727, 95233] 
df = pd.DataFrame({'ConvertedComp': np.random.randint(40000, 
150000, 5)}) 
 
threshold = 110000 
 
# Create the 'HighPay' column using np.where() 
df['HighPay'] = np.where(df['ConvertedComp'] > threshold, 'Yes', 'No') 
 
print(df) 
# %%
import numpy as np 
import pandas as pd 
STUDENT_NAME = "Roxanne Del Rosario" 
STUDENT_ID = 20250924 
 
np.random.seed(STUDENT_ID) 
 
df = pd.DataFrame({ 
    'Country': ['Philippines','USA','UK','Canada','Germany'], 
    'ConvertedComp': np.random.randint(40000, 150000, 5) 
}) 
 
# Group by 'Country' and calculate the mean and max 'ConvertedComp' 
top_countries = 
df.groupby('Country')['ConvertedComp'].agg(['mean','max']) 
print(top_countries)
# %%
