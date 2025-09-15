import numpy as np
import projectLib as lib
import matplotlib.pyplot as plt

# shape is movie,user,rating
training = lib.getTrainingData()
validation = lib.getValidationData()

#some useful stats
trStats = lib.getUsefulStats(training)
vlStats = lib.getUsefulStats(validation)
rBar = np.mean(trStats["ratings"])

# we get the A matrix from the training dataset
def getA(training):
    A = np.zeros((trStats["n_ratings"], trStats["n_movies"] + trStats["n_users"]))
    # fill A based on movie-user data for each rating
    for idx, (movie, user, rating) in enumerate(training):
        A[idx, movie] = 1 # set the position for movie id to 1
        A[idx, trStats["n_movies"] + user] = 1 # set the position for the user ID (offset by num_movies) to 1
    return A

# we also get c
def getc(rBar, ratings):
    # ???
    return np.array(ratings) - rBar

# apply the functions
A = getA(training)
c = getc(rBar, trStats["ratings"])

# compute the estimator b
def param(A, c):
    # ???
    b = np.linalg.inv(A.T @ A) @ A.T @ c
    return b

# compute the estimator b with a regularisation parameter l
# note: lambda is a Python keyword to define inline functions
#       so avoid using it as a variable name!
def param_reg(A, c, l):
    # ???
    I = np.eye(A.shape[1])
    b = np.linalg.inv(A.T @ A + l * I) @ A.T @ c
    return b

# from b predict the ratings for the (movies, users) pair
def predict(movies, users, rBar, b):
    n_predict = len(users)
    p = np.zeros(n_predict)
    for i in range(0, n_predict):
        rating = rBar + b[movies[i]] + b[trStats["n_movies"] + users[i]]
        if rating > 5: rating = 5.0
        if rating < 1: rating = 1.0
        p[i] = rating
    return p

# Unregularised version (<=> regularised version with l = 0)
# b = param(A, c)

# # Regularised version
# l = 1
# b = param_reg(A, c, l)

# print("Linear regression, l = %f" % l)
# print("RMSE for training %f" % lib.rmse(predict(trStats["movies"], trStats["users"], rBar, b), trStats["ratings"]))
# print("RMSE for validation %f" % lib.rmse(predict(vlStats["movies"], vlStats["users"], rBar, b), vlStats["ratings"]))

# range of the regularization parameter
lambda_values = np.linspace(0.001, 5, 1000)
train_rmse_list = []
val_rmse_list = []

def calculate_rmse(predictions, actuals):
    return np.sqrt(np.mean((predictions - actuals) ** 2))

# train for every lambda value and calculate rmse
for l in lambda_values:
    b = param_reg(A, c, l)
    train_rmse = calculate_rmse(predict(trStats["movies"], trStats["users"], rBar, b), trStats["ratings"])
    val_rmse = calculate_rmse(predict(vlStats["movies"], vlStats["users"], rBar, b), vlStats["ratings"])
    train_rmse_list.append(train_rmse)
    val_rmse_list.append(val_rmse)
    
    print(f"Lambda: {l:.4f} - Train RMSE: {train_rmse:.7f}, Validation RMSE: {val_rmse:.7f}")

plt.figure(figsize=(10, 6))
plt.plot(lambda_values, train_rmse_list, label="Training RMSE", color="purple")
plt.plot(lambda_values, val_rmse_list, label="Validation RMSE", color="orange")
plt.xlabel("Lambda")
plt.ylabel("RMSE")
plt.title("Training and Validation RMSE vs. Lambda")
plt.legend(loc="upper left")
plt.grid()
plt.show()

optimal_lambda = lambda_values[np.argmin(val_rmse_list)]
print(f"Optimal Lambda: {optimal_lambda}")
b_optimal = param_reg(A, c, optimal_lambda)

optimal_train_rmse = calculate_rmse(predict(trStats["movies"], trStats["users"], rBar, b_optimal), trStats["ratings"])
optimal_val_rmse = calculate_rmse(predict(vlStats["movies"], vlStats["users"], rBar, b_optimal), vlStats["ratings"])

print(f"Training RMSE at Optimal Lambda: {optimal_train_rmse:.7f}")
print(f"Validation RMSE at Optimal Lambda: {optimal_val_rmse:.7f}")

num_movies = trStats["n_movies"]
movie_biases = b_optimal[:num_movies]
user_biases = b_optimal[num_movies:]

np.savetxt("movie_biases.txt", movie_biases, fmt="%.4f", header="Movie Biases")
np.savetxt("user_biases.txt", user_biases, fmt="%.4f", header="User Biases")
print("Movie and user biases have been saved.")