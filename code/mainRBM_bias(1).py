import numpy as np
import rbm_bias_try
import projectLib as lib
from tqdm import tqdm
import matplotlib.pyplot as plt


NEIGHBORHOOD = False ### FOR NEIGHBORHOOD METHOD, CHOOSE "True"


if NEIGHBORHOOD == False:

    training = lib.getTrainingData()
    validation = lib.getValidationData()
    # You could also try with the chapter 4 data
    # training = lib.getChapter4Data()

    trStats = lib.getUsefulStats(training)
    vlStats = lib.getUsefulStats(validation)

    allUsersRatings = lib.getAllUsersRatings(trStats["u_users"], training)

    K = 5
    F = 19 #This is the tuned hyper parameter of number of hidden nodes
    lambda_reg = 0.0008
    initial_learning_rate = 0.15

    milestones = [50,70,90,120,140,300,1000,1500,2200,3000]
    MILESTONE_METHOD = True
    gamma = [0.9, 0.9, 0.8, 0.8, 0.8,0.8,0.9,0.9,0.9,0.9]

    momentum = 0.15  #This is the best hyper parameter after carefully tuning.
    epochs = 4300
    learning_rate_decay = 0.9 #Adaptive learning rate decay rate
    decay_steps = 5
    min_learning_rate = 0.001
    patience = epochs  ##Used for early stopping. Can change accordingly. Here we set patience = epochs meaning that we do not use early stopping.
    current_learning_rate = initial_learning_rate
    # Initialise all our arrays
    W = rbm_bias_try.getInitialWeights(trStats["n_movies"], F, K)
    h_b = rbm_bias_try.getInitialBiasH(F)
    v_b = rbm_bias_try.getInitialBiasV(trStats["n_movies"], K)
    print(f'>>> h_b & v_b =\n{h_b.shape,v_b.shape}')
    grad = np.zeros(W.shape)
    grad_hb = np.zeros(h_b.shape)
    grad_vb = np.zeros(v_b.shape)
    posprods = np.zeros(W.shape)
    negprods = np.zeros(W.shape)

    train_rmse_list = []
    val_rmse_list = []

    velocity = np.zeros(W.shape)
    velocity = np.zeros([100, F, K])
    velocity_hb = np.zeros(h_b.shape)
    velocity_vb = np.zeros(v_b.shape)
    best_val_rmse = float('inf')
    no_improve_epochs = 0

    pbar = tqdm(range(1, epochs + 1))
    for epoch in pbar:
        visitingOrder = np.array(trStats["u_users"])
        np.random.shuffle(visitingOrder)

        for user in visitingOrder:
            ratingsForUser = allUsersRatings[user]
            v = rbm_bias_try.getV(ratingsForUser)
            weightsForUser = W[ratingsForUser[:, 0], :, :]
            vb_ForUser = v_b[ratingsForUser[:, 0], :]

            ### LEARNING ###
            posHiddenProb = rbm_bias_try.visibleToHiddenVec(v, weightsForUser, h_b)
            # note that we only update the movies that this user has seen!
            posprods[ratingsForUser[:, 0], :, :] = rbm_bias_try.probProduct(v, posHiddenProb)
            pos_vb = v.sum(axis = 0)
            pos_hb = posHiddenProb.sum(axis = 0)
            ### UNLEARNING ###
            # sample from hidden distribution
            sampledHidden = rbm_bias_try.sample(posHiddenProb)
            # propagate back to get "negative data"
            negData = rbm_bias_try.hiddenToVisible(sampledHidden, weightsForUser, vb_ForUser)
            # propagate negative data to hidden units
            negHiddenProb = rbm_bias_try.visibleToHiddenVec(negData, weightsForUser, h_b)
            # get negative gradient
            # note that we only update the movies that this user has seen!
            negprods[ratingsForUser[:, 0], :, :] = rbm_bias_try.probProduct(negData, negHiddenProb)
            # we average over the number of users in the batch (if we use mini-batch)
            neg_vb = negData.sum(axis = 0)
            neg_hb = negHiddenProb.sum(axis = 0)

            grad[ratingsForUser[:, 0], :, :] = current_learning_rate * (posprods[ratingsForUser[:, 0], :, :] - negprods[ratingsForUser[:, 0], :, :])
            grad[ratingsForUser[:, 0], :, :] -= lambda_reg * W[ratingsForUser[:, 0], :, :]
            # grad_vb[ratingsForUser[:, 0]] = current_learning_rate * (pos_vb - neg_vb)
            # grad_hb = current_learning_rate * (pos_hb - neg_hb)
            grad_vb[ratingsForUser[:, 0], :] = v - negData
            grad_hb = posHiddenProb - negHiddenProb
            velocity[ratingsForUser[:, 0], :, :] = momentum * velocity[ratingsForUser[:, 0], :, :] + grad[ratingsForUser[:, 0], :, :]
            W[ratingsForUser[:, 0], :, :] += velocity[ratingsForUser[:, 0], :, :]

            # Momentum update for visible biases
            velocity_vb[ratingsForUser[:, 0], :] = momentum * velocity_vb[ratingsForUser[:, 0], :] + grad_vb[ratingsForUser[:, 0], :]
            v_b[ratingsForUser[:, 0], :] += velocity_vb[ratingsForUser[:, 0], :]

            # Momentum update for hidden biases
            velocity_hb = momentum * velocity_hb + grad_hb
            h_b += velocity_hb


        # Print the current RMSE for training and validation sets
        # this allows you to control for overfitting e.g
        # # We predict over the training set
        # if epoch % decay_steps == 0 and current_learning_rate > min_learning_rate:
        #     current_learning_rate = max(current_learning_rate * learning_rate_decay, min_learning_rate)
        
        ## MILESTONE METHOD:
        if epoch in milestones and current_learning_rate > min_learning_rate:
            MILESTONE_METHOD = True
            milestone_index = milestones.index(epoch)
            current_learning_rate = max(current_learning_rate * gamma[milestone_index], min_learning_rate)

        tr_r_hat = rbm_bias_try.predict(trStats["movies"], trStats["users"], W, allUsersRatings, h_b, v_b)
        trRMSE = lib.rmse(trStats["ratings"], tr_r_hat)
        train_rmse_list.append(trRMSE)

        # We predict over the validation set
        vl_r_hat = rbm_bias_try.predict(vlStats["movies"], vlStats["users"], W, allUsersRatings, h_b, v_b)
        vlRMSE = lib.rmse(vlStats["ratings"], vl_r_hat)
        val_rmse_list.append(vlRMSE)

        # print(f"Epoch {epoch}, F={F}, Learning rate={gradientLearningRate}")
        # print(f"Training RMSE: {trRMSE}")
        # print(f"Validation RMSE: {vlRMSE}")
        if vlRMSE < best_val_rmse:
            best_val_rmse = vlRMSE
            best_ep = epoch
            ### SAVE THE BEST RESULTS OF THE VAL
            if best_val_rmse <= 0.64107:
                predictedRatings = np.array([rbm_bias_try.predictForUser(user, W, allUsersRatings, h_b, v_b) for user in trStats["u_users"]])
                np.savetxt(f"results_correct/predictedRatings{best_val_rmse:.4f}.txt", predictedRatings)
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
        if no_improve_epochs >= patience:
            print("Early stopping triggered")
            epochs = epoch
            break

        pbar.set_postfix({"lr": f"{current_learning_rate:.4f}", "T": f"{trRMSE:.3f}", "V": f"{vlRMSE:.3f}", "Bst": f"{best_val_rmse:.3f}", "at": f"{best_ep}"})    
        # print(f"Epoch {epoch}, F={F}, lambda={lambda_reg}, Initial lr={initial_learning_rate}, momentum={momentum}, Learning rate={current_learning_rate:.5f}, Training RMSE={trRMSE:.5f}, Validation RMSE={vlRMSE:.5f}")
    print(f"Best rmse: {best_val_rmse} At: {best_ep}")

    ### END ###
    # This part you can write on your own

    # predictedRatings = np.array([rbm_bias_try.predictForUser(user, W, allUsersRatings, h_b, v_b) for user in trStats["u_users"]])
    # np.savetxt("predictedRatings.txt", predictedRatings)


    predictedRatings = np.array([rbm_bias_try.predictForUser(user, W, allUsersRatings, h_b, v_b) for user in trStats["u_users"]])
    # for pred in predictedRatings:
    #     print(pred)
    print('>>>FINAL SAVED SHAPE',predictedRatings.shape)
    np.savetxt(f"results_correct/predictedRatings_last_{best_val_rmse:.4f}.txt", predictedRatings)


    # Plot the training and validation RMSEs
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), train_rmse_list, label='Training RMSE')
    plt.plot(range(1, epochs + 1), val_rmse_list, label='Validation RMSE')
    plt.xlabel('Epochs')
    plt.ylabel('RMSE')
    if MILESTONE_METHOD:
        plt.title(f'InLR={initial_learning_rate},lmd={lambda_reg},ms={milestones},gm={gamma},F={F},FinalLR={current_learning_rate:.4f},Min={best_val_rmse:.5f}({best_ep})')
    else:
        plt.title(f'InitLR={initial_learning_rate},LRdec={learning_rate_decay},DecSt={decay_steps},F={F},FinalLR={current_learning_rate:.4f},Min={best_val_rmse:.5f}({best_ep})')
    plt.legend()
    plt.grid()
    plt.show()


else:
    

    training = lib.getTrainingData()
    validation = lib.getValidationData()

    trStats = lib.getUsefulStats(training)
    vlStats = lib.getUsefulStats(validation)

    allUsersRatings = lib.getAllUsersRatings(trStats["u_users"], training)

    ##############################
    ### Compute item-item similarities ###
    ##############################
    def cosine_similarity(matrix):
    # Implement cosine similarity manually
    # matrix shape: (n_samples, n_features)
        norms = np.sqrt(np.sum(matrix**2, axis=1, keepdims=True))
        similarity = (matrix @ matrix.T) / (norms @ norms.T)
        return similarity
    # Build mappings from user IDs to indices
    user_ids = np.unique(training[:, 0])  # Assuming training[:,0] is user IDs
    user_id_to_index = {user_id: idx for idx, user_id in enumerate(user_ids)}
    n_users = len(user_ids)

    # Build mappings from movie IDs to indices
    movie_ids = np.unique(training[:, 1])  # Assuming training[:,1] is movie IDs
    movie_id_to_index = {movie_id: idx for idx, movie_id in enumerate(movie_ids)}
    n_movies = len(movie_ids)

    # Create the ratings matrix
    ratings_matrix = np.full((n_movies, n_users), np.nan)

    # Fill the ratings matrix with training data
    for rating in training:
        user_id = rating[0]
        movie_id = rating[1]
        rating_value = rating[2]
        user_idx = user_id_to_index[user_id]
        movie_idx = movie_id_to_index[movie_id]
        ratings_matrix[movie_idx, user_idx] = rating_value

    ##############################
    ### Fill NaNs with mean ratings ###
    ##############################

    # Compute the mean rating for each item, ignoring NaNs
    item_mean_ratings = np.nanmean(ratings_matrix, axis=1)

    # Fill NaNs with the mean rating for each item
    ratings_matrix_filled = np.where(
        np.isnan(ratings_matrix),
        item_mean_ratings[:, np.newaxis],
        ratings_matrix
    )

    ##############################
    ### End
    ##############################

    # Compute the item-item similarity matrix
    item_similarity = cosine_similarity(ratings_matrix_filled)

    ##############################
    ### End
    ##############################

    K = 5
    F = 19  # This is the tuned hyperparameter for the number of hidden nodes
    lambda_reg = 0.0008
    initial_learning_rate = 0.15

    milestones = [57, 90, 120, 300, 800, 1000, 12000]
    MILESTONE_METHOD = True
    gamma = [0.95, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]

    momentum = 0.15
    epochs = 1500
    learning_rate_decay = 0.9
    decay_steps = 5
    min_learning_rate = 0.001
    patience = epochs
    current_learning_rate = initial_learning_rate
    # Initialize all our arrays
    W = rbm_bias_try.getInitialWeights(trStats["n_movies"], F, K)
    h_b = rbm_bias_try.getInitialBiasH(F)
    v_b = rbm_bias_try.getInitialBiasV(trStats["n_movies"], K)
    print(f'>>> h_b & v_b =\n{h_b.shape,v_b.shape}')
    grad = np.zeros(W.shape)
    grad_hb = np.zeros(h_b.shape)
    grad_vb = np.zeros(v_b.shape)
    posprods = np.zeros(W.shape)
    negprods = np.zeros(W.shape)

    train_rmse_list = []
    val_rmse_list = []

    velocity = np.zeros(W.shape)
    velocity = np.zeros([100, F, K])
    velocity_hb = np.zeros(h_b.shape)
    velocity_vb = np.zeros(v_b.shape)
    best_val_rmse = float('inf')
    no_improve_epochs = 0

    ##############################
    ### Function predict_with_neighborhood ###
    ##############################

    def predict_with_neighborhood(user_id, item_id, k=10):
        if user_id not in user_id_to_index or item_id not in movie_id_to_index:
            return np.nan
        user_idx = user_id_to_index[user_id]
        item_idx = movie_id_to_index[item_id]

        # Get the similarities between item i and all other items
        similarities = item_similarity[item_idx, :]

        # Get the indices of items rated by the user
        user_rated_items = np.where(~np.isnan(ratings_matrix[:, user_idx]))[0]

        # Exclude the target item
        user_rated_items = user_rated_items[user_rated_items != item_idx]

        # If the user hasn't rated any other items, return NaN
        if len(user_rated_items) == 0:
            return np.nan

        # Get the similarities and ratings for the items rated by the user
        sim_scores = similarities[user_rated_items]
        ratings = ratings_matrix[user_rated_items, user_idx]

        # Get top k similar items
        if k > 0 and k < len(sim_scores):
            top_k_idx = np.argsort(-np.abs(sim_scores))[:k]
            sim_scores = sim_scores[top_k_idx]
            ratings = ratings[top_k_idx]

        # Compute the weighted sum
        numerator = np.sum(sim_scores * ratings)
        denominator = np.sum(np.abs(sim_scores))

        if denominator > 0:
            pred_rating = numerator / denominator
        else:
            pred_rating = np.nanmean(ratings_matrix[:, user_idx])  # Default to user's mean rating

        return pred_rating

    ##############################
    ### End
    ##############################

    pbar = tqdm(range(1, epochs + 1))
    for epoch in pbar:
        visitingOrder = np.array(trStats["u_users"])
        np.random.shuffle(visitingOrder)

        for user in visitingOrder:
            ratingsForUser = allUsersRatings[user]
            v = rbm_bias_try.getV(ratingsForUser)
            weightsForUser = W[ratingsForUser[:, 0], :, :]
            vb_ForUser = v_b[ratingsForUser[:, 0], :]

            ### LEARNING ###
            posHiddenProb = rbm_bias_try.visibleToHiddenVec(v, weightsForUser, h_b)
            # Note that we only update the movies that this user has seen!
            posprods[ratingsForUser[:, 0], :, :] = rbm_bias_try.probProduct(v, posHiddenProb)
            pos_vb = v.sum(axis=0)
            pos_hb = posHiddenProb.sum(axis=0)
            ### UNLEARNING ###
            # Sample from hidden distribution
            sampledHidden = rbm_bias_try.sample(posHiddenProb)
            # Propagate back to get "negative data"
            negData = rbm_bias_try.hiddenToVisible(sampledHidden, weightsForUser, vb_ForUser)
            # Propagate negative data to hidden units
            negHiddenProb = rbm_bias_try.visibleToHiddenVec(negData, weightsForUser, h_b)
            # Get negative gradient
            # Note that we only update the movies that this user has seen!
            negprods[ratingsForUser[:, 0], :, :] = rbm_bias_try.probProduct(negData, negHiddenProb)
            # We average over the number of users in the batch (if we use mini-batch)
            neg_vb = negData.sum(axis=0)
            neg_hb = negHiddenProb.sum(axis=0)

            grad[ratingsForUser[:, 0], :, :] = current_learning_rate * (
                posprods[ratingsForUser[:, 0], :, :] - negprods[ratingsForUser[:, 0], :, :]
            )
            grad[ratingsForUser[:, 0], :, :] -= lambda_reg * W[ratingsForUser[:, 0], :, :]
            grad_vb[ratingsForUser[:, 0], :] = v - negData
            grad_hb = posHiddenProb - negHiddenProb
            velocity[ratingsForUser[:, 0], :, :] = (
                momentum * velocity[ratingsForUser[:, 0], :, :] + grad[ratingsForUser[:, 0], :, :]
            )
            W[ratingsForUser[:, 0], :, :] += velocity[ratingsForUser[:, 0], :, :]

            # Momentum update for visible biases
            velocity_vb[ratingsForUser[:, 0], :] = (
                momentum * velocity_vb[ratingsForUser[:, 0], :] + grad_vb[ratingsForUser[:, 0], :]
            )
            v_b[ratingsForUser[:, 0], :] += velocity_vb[ratingsForUser[:, 0], :]

            # Momentum update for hidden biases
            velocity_hb = momentum * velocity_hb + grad_hb
            h_b += velocity_hb

        ## MILESTONE METHOD:
        if epoch in milestones and current_learning_rate > min_learning_rate:
            MILESTONE_METHOD = True
            milestone_index = milestones.index(epoch)
            current_learning_rate = max(current_learning_rate * gamma[milestone_index], min_learning_rate)

        ##############################
        ### Adjust predicted ratings using neighborhood method ###
        ##############################

        # predict over the training set
        tr_r_hat = rbm_bias_try.predict(trStats["movies"], trStats["users"], W, allUsersRatings, h_b, v_b)

        # Adjust the predicted ratings
        alpha = 0.5  # Weighting parameter between RBM and neighborhood method
        adjusted_tr_r_hat = []
        for idx, (user_id, item_id, rbm_rating) in enumerate(
            zip(trStats["users"], trStats["movies"], tr_r_hat)
        ):
            neighborhood_rating = predict_with_neighborhood(user_id, item_id)
            if np.isnan(neighborhood_rating):
                adjusted_rating = rbm_rating
            else:
                adjusted_rating = alpha * rbm_rating + (1 - alpha) * neighborhood_rating
            adjusted_tr_r_hat.append(adjusted_rating)
        adjusted_tr_r_hat = np.array(adjusted_tr_r_hat)

        trRMSE = lib.rmse(trStats["ratings"], adjusted_tr_r_hat)
        train_rmse_list.append(trRMSE)

        # predict over the validation set
        vl_r_hat = rbm_bias_try.predict(vlStats["movies"], vlStats["users"], W, allUsersRatings, h_b, v_b)

        # Adjust the predicted ratings
        adjusted_vl_r_hat = []
        for idx, (user_id, item_id, rbm_rating) in enumerate(
            zip(vlStats["users"], vlStats["movies"], vl_r_hat)
        ):
            neighborhood_rating = predict_with_neighborhood(user_id, item_id)
            if np.isnan(neighborhood_rating):
                adjusted_rating = rbm_rating
            else:
                adjusted_rating = alpha * rbm_rating + (1 - alpha) * neighborhood_rating
            adjusted_vl_r_hat.append(adjusted_rating)
        adjusted_vl_r_hat = np.array(adjusted_vl_r_hat)

        vlRMSE = lib.rmse(vlStats["ratings"], adjusted_vl_r_hat)
        val_rmse_list.append(vlRMSE)

        ##############################
        ### End ###
        ##############################

        if vlRMSE < best_val_rmse:
            best_val_rmse = vlRMSE
            best_ep = epoch
            # SAVE THE BEST RESULTS OF THE VAL
            if best_val_rmse <= 0.64107:
                predictedRatings = np.array(
                    [
                        rbm_bias_try.predictForUser(user, W, allUsersRatings, h_b, v_b)
                        for user in trStats["u_users"]
                    ]
                )
                np.savetxt(f"results_correct/predictedRatings{best_val_rmse:.4f}.txt", predictedRatings)
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
        if no_improve_epochs >= patience:
            print("Early stopping triggered")
            epochs = epoch
            break

        pbar.set_postfix(
            {
                "lr": f"{current_learning_rate:.4f}",
                "T": f"{trRMSE:.3f}",
                "V": f"{vlRMSE:.3f}",
                "Bst": f"{best_val_rmse:.3f}",
                "at": f"{best_ep}",
            }
        )
    print(f"Best rmse: {best_val_rmse} At: {best_ep}")

    ### END ###

    predictedRatings = np.array(
        [rbm_bias_try.predictForUser(user, W, allUsersRatings, h_b, v_b) for user in trStats["u_users"]]
    )
    print(">>>FINAL SAVED SHAPE", predictedRatings.shape)
    np.savetxt(f"results_correct/predictedRatings_last_{best_val_rmse:.4f}.txt", predictedRatings)

    # Plot the training and validation RMSEs
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), train_rmse_list, label="Training RMSE")
    plt.plot(range(1, epochs + 1), val_rmse_list, label="Validation RMSE")
    plt.xlabel("Epochs")
    plt.ylabel("RMSE")
    if MILESTONE_METHOD:
        plt.title(
            f"InLR={initial_learning_rate},lmd={lambda_reg},ms={milestones},gm={gamma},F={F},FinalLR={current_learning_rate:.4f},Min={best_val_rmse:.5f}({best_ep})"
        )
    else:
        plt.title(
            f"InitLR={initial_learning_rate},LRdec={learning_rate_decay},DecSt={decay_steps},F={F},FinalLR={current_learning_rate:.4f},Min={best_val_rmse:.5f}({best_ep})"
        )
    plt.legend()
    plt.grid()
    plt.show()