#Multi-Perceptron class

#Importing nessesary libraries
import matplotlib.pyplot as plt
import numpy as np

#No clue if seed carry over to classes but this is just in case
np.random.seed(67)

#Defining MLP
class MultiLayeredPerceptron:

    #Initialising values
    def __init__(self, input_size, hidden_count, node_count, output_size, learning_rate=0.01, max_itr=1000, starting_b = 0, set_epoch_for_data=100, decay_rate=0, alpha=0.01, batch_norm=False):
        self.input_size = input_size
        self.hidden_count = hidden_count
        self.node_count = node_count
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.max_itr = max_itr
        self.starting_b = starting_b
        self.set_epoch_for_data = set_epoch_for_data

        #Variable for preventing division by zero
        self.e = 1e-10

        #used in leaky relu, preventing dead nodes
        self.alpha = alpha

        #Deep neural network technqiues

        #set the decay rate for weight decay
        self.decay_rate = decay_rate

        #Set a boolean for batch normalisation activation
        self.batch_norm = batch_norm

        #initialize batch normalisation variables
        self.gamma = []
        self.beta = []
        self.running_var = []
        self.running_mean = []

        #Sets a empty array for weights of all layers
        self.weights = []
        self.bias = []

        #Saving values for graph
        self.epoch_data = []
        self.accuracy_data = []
        self.loss_data = []
        self.validation_accuracy_data = []
        self.validation_loss_data = []


        #Initialising weights and bias for each layer
        #sets bias and random weights (scaled by using HE initialisation) for input layer to first hidden layer 
        input_weights = np.random.randn(input_size, node_count) * np.sqrt(2.0 / input_size)
        input_bias = np.full((1, node_count), starting_b, dtype=np.float64)
        self.weights.append(input_weights)
        self.bias.append(input_bias)

        #checking if batch_norm is true and setting pararmters to the first layer
        if self.batch_norm == True:
            print("running batch norms")
            self.gamma.append(np.ones((1, node_count)))
            self.beta.append(np.zeros((1, node_count)))
            self.running_mean.append(np.zeros((1, node_count)))
            self.running_var.append(np.ones((1, node_count)))

        #loops through the amount of hidden layers to add in the weights and biases 
        if hidden_count > 1:
            #input_weights to output_weights already create 1 hidden layer (-1) prevent an additional layer.
            for i in range(hidden_count-1):
                temp_hidden_weights = np.random.randn(node_count, node_count) * np.sqrt(2.0 / node_count)
                temp_hidden_bias = np.full((1, node_count), starting_b, dtype=np.float64)
                self.weights.append(temp_hidden_weights)
                self.bias.append(temp_hidden_bias)
                #print(temp_hidden_weights)

                #Doing the same between hidden layers
                if self.batch_norm == True:
                    self.gamma.append(np.ones((1, node_count)))
                    self.beta.append(np.zeros((1, node_count)))
                    self.running_mean.append(np.zeros((1, node_count)))
                    self.running_var.append(np.ones((1, node_count)))
                
        #sets bias and random weights for outer layer
        output_weights = np.random.randn(node_count, output_size) * np.sqrt(2.0 / node_count)
        output_bias = np.full((1, output_size), starting_b, dtype=np.float64)
        self.weights.append(output_weights)
        self.bias.append(output_bias)

    def forwards_Pass(self, X, training=True):

        #calculation and total and activation of input layer to the first hidden layer weights
        input_to_hidden = np.dot(X, self.weights[0]) + self.bias[0]

        #normalise batch if enabled
        if self.batch_norm == 1:
            input_to_hidden = self.batch_normalisation(input_to_hidden, self.gamma[0], self.beta[0], self.running_var[0], self.running_mean[0], training=training, current_layer=0)

        input_to_hidden_output = self.leaky_ReLU(input_to_hidden)
           
        #Activated outputs array
        activated_outputs = []
        activated_outputs.append(input_to_hidden_output)

        nonactivated_updates = []
        nonactivated_updates.append(input_to_hidden)

        #calculation for hidden layers (if there is any)
        if self.hidden_count > 1:
            for i in range (self.hidden_count-1):

                #activated_output[i] inditcates the values of the previous layers predictions and then bias is added on top
                total = np.dot(activated_outputs[i], self.weights[i+1]) + self.bias[i+1]

                #normalise batch if enabled
                if self.batch_norm == 1:
                    total = self.batch_normalisation(total, self.gamma[i+1], self.beta[i+1], self.running_var[i+1], self.running_mean[i+1], training=True, current_layer=i+1)
                
                total_output = self.leaky_ReLU(total)

                #print("activated outputs", np.shape(activated_outputs[i]), "weights", np.shape(self.weights[i+1]))

                #Continuing the example of the previous comment, now output_with_bias[1] or i = 1 will equal the output of the first layer to the second layer allowing calculation for the third layer in the next loop.
                activated_outputs.append(total_output)

                nonactivated_updates.append(total)

        #print("activated outputs", np.shape(activated_outputs[-1]), "weights", np.shape(self.weights[-1]))

        #calulated weights of last hidden layer to output layer via selecting the most recent element of activated_outputs (The last element of the list)
        hidden_to_output = np.dot(activated_outputs[-1], self.weights[-1]) + self.bias[-1]
        final_output = self.softmax(hidden_to_output)
        
        return final_output, activated_outputs, nonactivated_updates
    
    def backwards_Pass(self, X, y):

        #Runs X through forward pass to get final outputs and the outputs of all layers
        final_output, activated_outputs, nonactivated_updates = self.forwards_Pass(X, training=True)
        m = X.shape[0]

        y_hot = self.one_hot_encode(y , self.output_size)

        #empty arrays for changes in weight and bias
        dweights = []
        dbias= []

        #empty arrays for back propapgation
        dgammas = []
        dbetas = []
        
        #calculation for updating the output weights and bias
        delta_output = final_output - y_hot
        output_to_hidden = delta_output

        #print("shape of y", np.shape(y))
        #print("shape of final output", np.shape(final_output))

        dweights_output = np.dot(activated_outputs[-1].T, output_to_hidden) / m
        dbias_output = np.sum(output_to_hidden, axis=0, keepdims=True) / m 

        dweights_output = np.clip(dweights_output, -5, 5)

        #since there is multiple layers there need to be an array of weights and bias udpates so it can be added after so it doesn't intervine during back propagation
        dweights.append(dweights_output)
        dbias.append(dbias_output)
        
        #Save the current updates for the next calculations
        previous_layer_updates = output_to_hidden

        if self.hidden_count > 1:
            for i in range (self.hidden_count-1):

                #self.weights[-(i+1)] is to count backwards
                delta = np.dot(previous_layer_updates, self.weights[-(i+1)].T)

                #[-(i+1)] This is to skip the output updates while going backwards-+-
                hidden_to_hidden = delta * self.leaky_ReLU_derivative(nonactivated_updates[-(i+2)])

                if self.batch_norm == True:
                    current_layer = self.hidden_count - i - 1
                    hidden_to_hidden, gamma, beta = self.batch_backpropapation(hidden_to_hidden, current_layer)
                    dgammas.append(gamma)
                    dbetas.append(beta)
                
                #calculate weights and bias
                dweights_hidden = np.dot(activated_outputs[-(i+2)].T, hidden_to_hidden) / m

                dbias_hidden = np.sum(hidden_to_hidden, axis=0, keepdims=True) / m

                dweights.append(dweights_hidden)
                dbias.append(dbias_hidden)

                #update the previous layer to current delta caluclation
                previous_layer_updates = hidden_to_hidden

        #calculation for the first layer to X train
        delta_input = np.dot(previous_layer_updates, self.weights[1].T)

        hidden_to_inputs = delta_input * self.leaky_ReLU_derivative(nonactivated_updates[0])

        if self.batch_norm == True:
                    current_layer = self.hidden_count - i - 1
                    hidden_to_inputs, gamma, beta = self.batch_backpropapation(hidden_to_inputs, current_layer)
                    dgammas.append(gamma)
                    dbetas.append(beta)

        dweights_inputs = np.dot(X.T, hidden_to_inputs) / m
        dbias_inputs = np.sum(hidden_to_inputs, axis=0, keepdims=True) / m

        
        dweights.append(dweights_inputs)
        dbias.append(dbias_inputs)

        #updating weights and bias (dweights and bias are backwards so indexing with be done negativly)
        for i in range(len(self.weights)):
            #print(self.weights[0])c

            #checks for weight decay parameter change. 
            if self.decay_rate > 0:

                #Make sure weights are pushed towards zero making them harder to become bloated. This is (L2 weight decay)
                self.weights[i] -= self.learning_rate * (dweights[-(i+1)] + self.decay_rate * self.weights[i])
            else:
                self.weights[i] -= self.learning_rate * dweights[-(i+1)]

            self.bias[i] -= self.learning_rate * dbias[-(i+1)]

    #fit data
    def fit(self, X, y, X_validation, y_validation):
        for epoch in range(self.max_itr):
            self.backwards_Pass(X, y)
            
            #running epoch to see loss over time
            if epoch % self.set_epoch_for_data == 0:

                #Calculating loss via cross_entropy
                y_hot = self.one_hot_encode(y, self.output_size)
                loss = self.cross_entropy_loss(self.forwards_Pass(X, training=False)[0], y_hot)

                #Implementing accuracy
                y_pred = self.prediction(X)
                accuracy = np.mean(y_pred == y)

                #one hot encode y validation and then start validation loss calculations
                y_validation_hot = self.one_hot_encode(y_validation , self.output_size)
                validation_loss = self.cross_entropy_loss(self.forwards_Pass(X_validation, training=False)[0], y_validation_hot)

                #validation accuracy
                val_pred = self.prediction(X_validation)
                val_accuracy = np.mean(val_pred == y_validation)

                print("Epoch", epoch, "Loss: ", loss, "Accuracy: ", accuracy, " | ", "Validation Loss: " , validation_loss, "Validation Accuracy: ", val_accuracy)

                #save data for graph
                self.epoch_data.append(epoch)
                self.accuracy_data.append(accuracy)
                self.loss_data.append(loss)
                self.validation_accuracy_data.append(val_accuracy)
                self.validation_loss_data.append(validation_loss)
        
        #plot data for viewing after training

        #graph for accuracy
        plt.subplot(1, 2, 1)
        plt.plot(self.epoch_data, self.accuracy_data, label="Accuracy")
        plt.plot(self.epoch_data, self.validation_accuracy_data, label="Validation Accuracy")
        plt.title("Accuracy Graph")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        
        #graph for loss
        plt.subplot(1, 2, 2)
        plt.plot(self.epoch_data, self.loss_data, label="Loss")
        plt.plot(self.epoch_data, self.validation_loss_data, label="Validation Loss")
        plt.title("Loss Graph")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")

        #show both graphs
        plt.legend()
        plt.show()

    #Funtion that runs the x_test through forward propagation once
    def prediction(self, X):

        #Returns the final output
        final_output = self.forwards_Pass(X)[0]

        #selects the highest probablility
        predicted_class = np.argmax(final_output, axis=1)

        return predicted_class
    
    #Encode y for multi classification
    def one_hot_encode(self, y, num_classes):
        return np.eye(num_classes)[y]

    #Activation for layers before output layer
    def leaky_ReLU(self, X):

         #leaky ReLU function (same as prelu)
        return np.where(X >= 0, X, self.alpha * X)
    
    def leaky_ReLU_derivative(self, X):
        
        #The Derivative of the relu Function
        return np.where(X > 0, 1, self.alpha)
    
    #basic implementation of softmax for multiclass classification
    def softmax(self, X):
        
        #subtract by max for stability
        exp_values = np.exp(X - np.max(X, axis=1, keepdims=True))
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    #implementation of cross_entropy_loss
    def cross_entropy_loss(self, y_pred, y_true):
        m = y_true.shape[0]

        # prevent division by 0
        y_pred = np.clip(y_pred, self.e, 1 - self.e)  
        loss = -np.sum(y_true * np.log(y_pred)) / m
        return loss
    
    def batch_normalisation(self, X, gamma, beta, running_varience, running_mean, training = True, current_layer=0):
        if training == True:

            #Getting the mean and the variance of the current batch (outputs of previous layer)
            batch_mean = np.mean(X, axis=0, keepdims=True)
            batch_variance = np.var(X, axis=0, keepdims=True)

            #implementing batch normalisation formula and updating the running variance and mean for inference use
            normalised_batch = (X - batch_mean) / np.sqrt(batch_variance + self.e)
            self.running_var[current_layer] = 0.9 * self.running_var[current_layer] + 0.1 * batch_variance
            self.running_mean[current_layer] = 0.9 * self.running_mean[current_layer] + 0.1 * batch_mean
            
            #caching values for back propagation
            self.cache_mean = batch_mean
            self.cache_variance = batch_variance
            self.cache_normailised = normalised_batch
            self.cache_X = X

        else:

            normalised_batch = (X - running_mean) / np.sqrt(running_varience + self.e)

        #apply gamma and beta to the normalised_batch
        output = (gamma * normalised_batch) + beta

        return output
    
    def batch_backpropapation(self, dX, current_layer):

        #grab shape for calculation
        m = dX.shape[0]

        #take all the cache values from batch normalisation
        normalised_batch = self.cache_normailised
        batch_var = self.cache_variance
        batch_mean = self.cache_mean
        cached_X = self.cache_X
        gamma = self.gamma[current_layer]

        #get gradient of gamma and beta
        dgamma = np.sum(dX * cached_X, axis=0, keepdims=True)
        dbeta = np.sum(dX , axis=0, keepdims=True)

        #find gradient of the normalised batch, variance, mean and X
        dnormalised_batch = dX * gamma

        dbatch_var = np.sum(dnormalised_batch * (cached_X - batch_mean) * -0.5 * np.power(batch_var + self.e, -1.5), axis=0, keepdims=True)

        dmean = np.sum(dnormalised_batch * -1 / np.sqrt(batch_var + self.e), axis=0, keepdims=True)
        dmean += dbatch_var * np.sum(-2 * (cached_X - batch_mean), axis=0, keepdims=True) / m

        dcached_X = normalised_batch / np.sqrt(batch_var + self.e)
        dcached_X += dbatch_var * 2 * (cached_X - batch_mean) / m
        dcached_X += dmean / m

        return dX, dgamma, dbeta
    