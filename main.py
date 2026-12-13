# Before working with the data, 
# we download and prepare all features
import numpy as np
from matplotlib import pyplot as plt

# load all examples from the file
data = np.genfromtxt('wine.csv', delimiter=";", skip_header=1)

print("data:", data.shape)

# Prepare for proper training
np.random.shuffle(data)  # randomly sort examples

# take the first 3000 examples for training
# (remember array slicing from last week)
X_train = data[:3000, :11]  # all features except last column
y_train = data[:3000, 11]  # quality column

# and the remaining examples for testing
X_test = data[3000:, :11]  # all features except last column
y_test = data[3000:, 11]  # quality column

print("First example:")
print("Features:", X_train[0])
print("Quality:", y_train[0])

# plt.hist(X_train[:,0], bins = 50)
# plt.xlabel("Volatile acidity")
# plt.ylabel("Frequency")
# plt.show()

plt.scatter(X_train[:, 7], y_train)
plt.show()

fa = np.corrcoef(X_train[:, 0], y_train)[0,1]
va = np.corrcoef(X_train[:, 1], y_train)[0,1]
ca = np.corrcoef(X_train[:, 2], y_train)[0,1]
rs = np.corrcoef(X_train[:, 3], y_train)[0,1]
ch = np.corrcoef(X_train[:, 4], y_train)[0,1]
fsd = np.corrcoef(X_train[:, 5], y_train)[0,1]
tsd = np.corrcoef(X_train[:, 6], y_train)[0,1]
d = np.corrcoef(X_train[:, 7], y_train)[0,1]
ph = np.corrcoef(X_train[:, 8], y_train)[0,1]
s = np.corrcoef(X_train[:, 9], y_train)[0,1]
alcohol = np.corrcoef(X_train[:, 10], y_train)[0,1]

#print(fa, va, ca, rs, ch)
#print(fsd, tsd, d, ph, s, alcohol)

A = X_train.T @ X_train
B = np.linalg.inv(A)
C = X_train.T @ y_train
w = B @ C

#print(w)

y = X_test @ w
#print(y)
#print(y_test)

print(np.corrcoef(y, y_test)[0, 1])

plt.scatter(y, y_test)
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.show()


