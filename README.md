# ASD3-machine-learning

Monsoon scripts used in the 2016-2023 machine learning tests





You will need the dataset output from the prep repository:

ASD3-machine-learning-prep



run the file:

ml-final-prep.R file



This will handle missing cases one hot encode the data and prepare the final datasets you will need:



2016\_2023\_SOAK.csv

2016\_2023\_SOAK\_categories.csv



Be sure these files are in the root once you make them, also copy them into the 2016\_2023\_fairness\_SOAK directory and add 'fairness' to the name so that you get:



2016\_2023\_fairness\_SOAK.csv

2016\_2023\_fairness\_SOAK\_categories.csv



You will need to run the rest of this code on Monsoon or rework it to run on your machine but the general order these scripts are run:



ml\_to\_registry.sh

registry\_to\_rds.sh

rds\_to\_viz.sh



You will need a plots folder to hold the output of rds\_to\_viz.sh



Once you have the models complete you can run get\_shap.sh to get shapley scores out of the xgboost models.

You can run shap\_interactions.sh but we didn't get any significant results and it takes the full allotted time to run 5days, which isn't worth waiting for unless you are just trying to reproduce the numbers.



The test\_shap\_alignment.sh file is just an old utility file I used to check two shapley datasets to be sure my methods were working right, you shouldn't need to run it.







Inside of the 2016\_2023\_fairness\_SOAK directory you will see the same structure of scripts:



ml\_to\_registry.sh

registry\_to\_rds.sh

rds\_to\_viz.sh



run these in the same order, these are just the algorithmic fairness tests and they only run glmnet models.





The shap\_kmeans\_analysis directory requires the shapley values to have been generated, once you have shap values you can run the scripts in this directory.



The order in which to run the scripts:



kmeans\_shap.sh

best\_k.sh



These files will test k = 2-30 for the best k,

then you can run these:



k4\_stability.sh

pick\_k4\_seed.sh



These files will check if the labels for the 4 clusters are stable across several seeds

Lastly you can run this to produce the final cluster analysis on k=4 seed=1



k4\_cluster\_final.sh





In the root you will see a directory called: variable\_name\_conversion\_maps

This contains the original stata .do.var files which some of the scripts use to convert the highly unreadable one hot encoded features back into the survey questions and responses using descriptions and short names instead of the coded variables, its just for readability.

