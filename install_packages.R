pkgs <- c('ranger','glmnet','nnet','rpart','xgboost','lightgbm')
for(p in pkgs) if(!requireNamespace(p,quietly=TRUE)) install.packages(p,repos='https://cloud.r-project.org')
