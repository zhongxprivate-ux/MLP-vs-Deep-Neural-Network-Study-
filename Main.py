import numpy as np
from MLP import MultiLayeredPerceptron 
import pickle
from sklearn.model_selection import train_test_split

#This is so i can turn off one of the networks to skip them.
mlp_on = False
deep_network_on = True

#setting seed for reproducable results
current_seed = 67
np.random.seed(current_seed)
classes_used = [1, 3, 4, 5, 6] # this is to use plane, bird, cat, deer and dog

def unpickle(file):
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict


#Arrays for data and labesl of cifar-10
batch_labels = []
batch_data = []

#loop to add all batch data in
for i in range(1, 6):
    current_batch = unpickle(f"cifar-10-batches-py/data_batch_{i}")
    batch_labels.append(current_batch[b"labels"])
    batch_data.append(current_batch[b"data"])
    print("Data added")

#combining all batches to be used
combined_labels = np.hstack(batch_labels)
combined_data = np.vstack(batch_data)

#filtering the data to classes_used array
mask = np.isin(combined_labels, classes_used)
filtered_data = combined_data[mask]
filtered_labels = combined_labels[mask]

# Remap labels to 0-4 range
label_mapping = {1: 0, 3: 1, 4: 2, 5: 3, 6: 4}
filtered_labels = np.array([label_mapping[label] for label in filtered_labels])

#checking the shape to see if the data is filtered correctly
print("shape of labels", np.shape(filtered_labels))
print("shape of data", np.shape(filtered_data))

#shuffle the data using the random seed and sequence mask.
sequence_mask = np.arange(len(filtered_data))
np.random.shuffle(sequence_mask)

#applying sequence mask to shuffle data
X_train = filtered_data[sequence_mask]

#MLP was running extremely slow so, and the pixel range of 255 maybe to large for MLP to process so a binary 0 or 1 should make it more efficient and faster
X_train = X_train / 255
y_train = filtered_labels[sequence_mask]

#Importing test_batch
test_batch = unpickle(f"cifar-10-batches-py/test_batch")
test_labels = np.array(test_batch[b"labels"])
test_data = test_batch[b"data"]

#Also filtering all the classes not used via np.isin
test_mask = np.isin(test_labels, classes_used)
X_test = test_data[test_mask]
y_test = test_labels[test_mask]

#remaping the labels to start from 0 instead of 1
X_test = X_test / 255
y_test = np.array([label_mapping[label] for label in y_test])

#print(len(X_train[2]))
#print(len(np.unique(y_train)))

X_train, X_valdiation, y_train, y_validation = train_test_split(X_train, y_train, test_size=0.2, random_state=current_seed)


#====== MLP ======

#Model seems to be having some instabilty during training as we see dips in performance of loss and accuracy from 300-400 epochs despite decent final accuracy. This is probably due to either not enough layers or more importantly not enough nodes to gather enough information on patterns
#parameters at hidden_count = 3, node_count = 25, learning_rate = 0.01, starting_bias = 0
#Epoch 0 Loss:  1.755642494423607 Accuracy:  0.1854  |  Validation Loss:  1.7522337504980987 Validation Accuracy:  0.1826
#Epoch 100 Loss:  1.5786022385592404 Accuracy:  0.28435  |  Validation Loss:  1.5842645506819926 Validation Accuracy:  0.2814
#Epoch 200 Loss:  1.5620816095777286 Accuracy:  0.32585  |  Validation Loss:  1.5814545097211767 Validation Accuracy:  0.3172
#Epoch 300 Loss:  1.5007161916724283 Accuracy:  0.3666  |  Validation Loss:  1.5270679792910318 Validation Accuracy:  0.358
#Epoch 400 Loss:  3.744855740345991 Accuracy:  0.20915  |  Validation Loss:  3.72363938837002 Validation Accuracy:  0.2086
#Accuracy:  37.74 %

#Good training. Thought instalbilty due to overfitting at the early epochs then becomes fine but underfits near the end i think.
#parameters at hidden_count = 3, node_count = 50, learning_rate = 0.01, starting_bias = 0
#Epoch 0 Loss:  1.6505805011979213 Accuracy:  0.22325  |  Validation Loss:  1.650786699351517 Validation Accuracy:  0.2238
#Epoch 100 Loss:  1.8307848353401721 Accuracy:  0.2593  |  Validation Loss:  1.8424709624735716 Validation Accuracy:  0.2562
#Epoch 200 Loss:  1.5846345452234596 Accuracy:  0.31005  |  Validation Loss:  1.5993277822804082 Validation Accuracy:  0.304
#Epoch 300 Loss:  1.495916434149584 Accuracy:  0.3342  |  Validation Loss:  1.5132317882207205 Validation Accuracy:  0.3318
#Epoch 400 Loss:  1.5006544025104316 Accuracy:  0.35565  |  Validation Loss:  1.5195276511266937 Validation Accuracy:  0.337
#Accuracy:  40.5 %

#Despite having almost he same accuracy as half the node count, during training it has slight instability in training. Can be due to over-fitting however since both loss in training and validation are the same so i doubt it.
#parameters at hidden_count = 3 ,node_count = 100, learning_rate = 0.01, starting_b = 0
#Epoch 0 Loss:  1.8031026758220083 Accuracy:  0.1814  |  Validation Loss:  1.8011615592210244 Validation Accuracy:  0.1822
#Epoch 100 Loss:  1.6219646822731755 Accuracy:  0.2692  |  Validation Loss:  1.617828788238591 Validation Accuracy:  0.2746
#Epoch 200 Loss:  1.5754909013306446 Accuracy:  0.31795  |  Validation Loss:  1.5732505340655942 Validation Accuracy:  0.3124
#Epoch 300 Loss:  1.7417318480158837 Accuracy:  0.31105  |  Validation Loss:  1.7367909163183166 Validation Accuracy:  0.3096
#Epoch 400 Loss:  1.5222323401375193 Accuracy:  0.3763  |  Validation Loss:  1.5325590615882003 Validation Accuracy:  0.3678
#Accuracy:  39.86 %

#Best
#Lowering the learning rate for better stability. and it performed better with smooth stat increase that slowly plateu. There could be slight over-ftting due to the validation loss slowly becoming slightly worse than training loss. This might be at the height of base mlp
#parameters at hidden_count = 3 ,node_count = 100, learning_rate = 0.005, starting_b = 0
#Epoch 0 Loss:  1.7970319169396884 Accuracy:  0.1847  |  Validation Loss:  1.7945521387932801 Validation Accuracy:  0.1856
#Epoch 100 Loss:  1.542877437528361 Accuracy:  0.2857  |  Validation Loss:  1.5502037909799768 Validation Accuracy:  0.271
#Epoch 200 Loss:  1.4662188402136154 Accuracy:  0.36335  |  Validation Loss:  1.4729934839838665 Validation Accuracy:  0.358
#Epoch 300 Loss:  1.4198312272999298 Accuracy:  0.39885  |  Validation Loss:  1.4289598272870054 Validation Accuracy:  0.3954
#Epoch 400 Loss:  1.3925590659731943 Accuracy:  0.4183  |  Validation Loss:  1.4029414298043932 Validation Accuracy:  0.4118
#Accuracy:  40.54 %

#From last training results i decide to increase node count and layer by 1 as it does plateu in training near the end. Raising in theory should help the model understand more complex patterns as i think depth might be the problem. However that is not the case raising the depth now creates problem in training stablitity 
#parameters hidden_count = 4 ,node_count = 200, learning_rate = 0.005, starting_b = 0
#Epoch 0 Loss:  1.6817826940197749 Accuracy:  0.1936  |  Validation Loss:  1.6842173751468497 Validation Accuracy:  0.1984
#Epoch 100 Loss:  1.5912052573075368 Accuracy:  0.25445  |  Validation Loss:  1.5950733853437882 Validation Accuracy:  0.2518
#Epoch 200 Loss:  1.5149379653002548 Accuracy:  0.32945  |  Validation Loss:  1.5207591756700292 Validation Accuracy:  0.3204
#Epoch 300 Loss:  1.6981431398794569 Accuracy:  0.2972  |  Validation Loss:  1.6998399027303228 Validation Accuracy:  0.3004
#Epoch 400 Loss:  1.545210592457148 Accuracy:  0.3802  |  Validation Loss:  1.5628724713762432 Validation Accuracy:  0.3714
#Accuracy:  38.78 %

if mlp_on == True:
    #node under 50 is learning too slow and the data is too complex. raising node count works. weight is done using (HE init = sqrt(2/3072) because ReLu is being used forcing 50% of the nodes being weakened by alpha (im using leaky relu) HE insitiasation is designed for it
    mlp = MultiLayeredPerceptron(3072, hidden_count=4 ,node_count= 200, output_size=5, max_itr=500, learning_rate=0.005, starting_b=0)

    print("Running MLP training...")
    mlp.fit(X_train, y_train, X_valdiation, y_validation)

    y_pred = mlp.prediction(X_test)

    #Calculating accuracy
    accuracy =  np.mean(y_pred == y_test)
    print("Accuracy: ", accuracy * 100, "%")

#====== Deep Neural Network ======

#I start using MLP's best parameters as a baseline but at 10 layers with weight decay and batch normalisation. DNN seems to be learning very slowly but somewhat steadily
#parameters at hidden_count = 10 ,node_count = 100, learning_rate = 0.005, starting_b = 0, decay_rate = 0.0001, With batch_norm
#Epoch 0 Loss:  1.9879810070381838 Accuracy:  0.20795  |  Validation Loss:  2.006754595187041 Validation Accuracy:  0.2036
#Epoch 100 Loss:  1.784174269523931 Accuracy:  0.2161  |  Validation Loss:  1.7990106947929907 Validation Accuracy:  0.2166
#Epoch 200 Loss:  1.7208831237023223 Accuracy:  0.23255  |  Validation Loss:  1.7500558226435048 Validation Accuracy:  0.2188
#Epoch 300 Loss:  1.6790834419204297 Accuracy:  0.24325  |  Validation Loss:  1.695917355350715 Validation Accuracy:  0.2332
#Epoch 400 Loss:  1.650000022991006 Accuracy:  0.2599  |  Validation Loss:  1.6589934430024034 Validation Accuracy:  0.25
#Accuracy:  27.38 %

#I decide to increase the learning rate and also decrease the decay rate so the neural network can be closer to overfitting the data and learn it.
#The network now learns more of the patterns but still not enough. Since the training is steady i can continue to increase learning rate
#parameters at hidden_count = 10 ,node_count = 100, learning_rate = 0.01, starting_b = 0, decay_rate = 0.00001, With batch_norm
#Epoch 0 Loss:  1.9842351609685567 Accuracy:  0.20805  |  Validation Loss:  2.002315249850602 Validation Accuracy:  0.2022
#Epoch 100 Loss:  1.722221171977504 Accuracy:  0.23185  |  Validation Loss:  1.7455597890466699 Validation Accuracy:  0.2206
#Epoch 200 Loss:  1.6485149200492055 Accuracy:  0.25865  |  Validation Loss:  1.6546001696210726 Validation Accuracy:  0.2596
#Epoch 300 Loss:  1.595739274457073 Accuracy:  0.2848  |  Validation Loss:  1.606483421809923 Validation Accuracy:  0.281
#Epoch 400 Loss:  1.5647683986184486 Accuracy:  0.298  |  Validation Loss:  1.5744511191410149 Validation Accuracy:  0.2934
#Accuracy:  30.459999999999997 %

#Increasing Learning rate again. Causing instability but DNN is learning better as better training acc is shown despite still low final acc. However trainig does slow down and loss validation becomes very unstable. Possible overfitting at epoch 200
#parameters at hidden_count = 10 ,node_count = 100, learning_rate = 0.1, starting_b = 0, decay_rate = 0.00001, With batch_norm
#Epoch 0 Loss:  1.9214947690110915 Accuracy:  0.2112  |  Validation Loss:  1.929435721497418 Validation Accuracy:  0.2024
#Epoch 100 Loss:  1.4606199883681295 Accuracy:  0.3561  |  Validation Loss:  1.4712182538381702 Validation Accuracy:  0.344
#Epoch 200 Loss:  1.368139372919426 Accuracy:  0.39515  |  Validation Loss:  1.3873298066844686 Validation Accuracy:  0.382
#Epoch 300 Loss:  1.4486833347695443 Accuracy:  0.4055  |  Validation Loss:  1.4615342485789478 Validation Accuracy:  0.3892
#Epoch 400 Loss:  1.6736394539412232 Accuracy:  0.3946  |  Validation Loss:  1.6497217825789645 Validation Accuracy:  0.3798
#Accuracy:  31.259999999999998 %

#Higher node count and lower learning rate for stability as i think the model still struggles to grab patterns. Higher weight decay to prevent over-fitting
#parameters at hidden_count = 10 ,node_count = 200, learning_rate = 0.05, starting_b = 0, decay_rate = 0.0001, With batch_norm
#Epoch 0 Loss:  1.943491422746412 Accuracy:  0.1988  |  Validation Loss:  1.9433313043726823 Validation Accuracy:  0.1966
#Epoch 100 Loss:  1.521857572466026 Accuracy:  0.32825  |  Validation Loss:  1.5379808620437116 Validation Accuracy:  0.3224
#Epoch 200 Loss:  1.429572069517301 Accuracy:  0.3715  |  Validation Loss:  1.4523466919198393 Validation Accuracy:  0.3696
#Epoch 300 Loss:  1.3656762055445368 Accuracy:  0.41415  |  Validation Loss:  1.3969362707499284 Validation Accuracy:  0.3974
#Epoch 400 Loss:  1.3286698652319704 Accuracy:  0.42575  |  Validation Loss:  1.3614155356071822 Validation Accuracy:  0.4138
#Accuracy:  42.72 %


if deep_network_on == True:

    #New mlp object with higher layer count and involvemnet of dropout and weight decay. (HE init = sqrt(2/3072)
    deep_network = MultiLayeredPerceptron(3072, hidden_count=10 ,node_count= 200, output_size=5, max_itr=500, learning_rate=0.05, starting_b=0, decay_rate=0.0001, batch_norm=True)

    print("Running Deep network training...")
    deep_network.fit(X_train, y_train, X_valdiation, y_validation)

    y_pred_deep_network = deep_network.prediction(X_test)

    #Calculating accuracy
    accuracy =  np.mean(y_pred_deep_network == y_test)
    print("Accuracy: ", accuracy * 100, "%")