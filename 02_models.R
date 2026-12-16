fit_samme <- function(x, outcome, rounds = 100L) {

  d <- as.data.frame(x)
  d$.outcome <- outcome

  n <- nrow(d)
  K <- nlevels(outcome)
  w <- rep(1 / n, n)

  trees <- list()
  alpha <- numeric()

  for (b in seq_len(rounds)) {

    tree <- rpart::rpart(
      .outcome ~ ., data = d, weights = w,
      method = "class",
      control = rpart::rpart.control(
        maxdepth = 2L, minsplit = 20L, cp = 0, xval = 0L
      )
    )

    cls <- predict(tree, newdata = d, type = "class")
    wrong <- as.character(cls) != as.character(outcome)
    err <- sum(w[wrong]) / sum(w)

    if (err >= 1 - 1 / K - 1e-12) break

    a <- log((1 - max(err, 1e-12)) / max(err, 1e-12)) + log(K - 1)

    trees[[length(trees) + 1L]] <- tree
    alpha <- c(alpha, a)

    if (err <= 1e-12) break

    logw <- log(w) + a * wrong
    w <- exp(logw - max(logw))
    w <- w / sum(w)
  }

  if (!length(trees)) stop("AdaBoost failed to fit a weak learner.")

  list(trees = trees, alpha = alpha, levels = levels(outcome))
}

predict_samme <- function(fit, x) {

  votes <- matrix(0, nrow(x), length(fit$levels))
  d <- as.data.frame(x)

  for (b in seq_along(fit$trees)) {
    cls <- predict(fit$trees[[b]], newdata = d, type = "class")
    j <- match(as.character(cls), fit$levels)
    pos <- cbind(seq_len(nrow(d)), j)
    votes[pos] <- votes[pos] + fit$alpha[b]
  }

  fit$levels[max.col(votes, ties.method = "first")]
}




fit_one <- function(name, x, outcome, model_seed) {

  set.seed(model_seed)
  if(ncol(x)==0L) return(list(prevalence=as.numeric(prop.table(table(outcome)))))
  x <- as.matrix(x)
  K <- nlevels(outcome)
  label <- as.integer(outcome) - 1L

  if (name == "Logistic") {


    center <- colMeans(x)
    scale_value <- apply(x, 2, stats::sd)
    if (any(scale_value <= 0)) stop("Constant predictor.")

    z <- as.data.frame(scale(x, center = center, scale = scale_value))
    z$.outcome <- outcome

    model <- nnet::multinom(
      .outcome ~ ., data = z, trace = FALSE,
      decay = 0, maxit = 1500L, MaxNWts = 10000L
    )

    if (model$convergence != 0L) stop("Multinomial regression did not converge.")

    return(list(model = model, center = center, scale = scale_value))
  }

  if (name == "RF") {
    return(ranger::ranger(
      x = as.data.frame(x), y = outcome,
      probability = TRUE, num.trees = 500L,
      mtry = max(1L, floor(sqrt(ncol(x)))),
      min.node.size = 5L, num.threads = 2L, seed = model_seed
    ))
  }

  if (name == "XGBoost") {
    dm <- xgboost::xgb.DMatrix(x, label = label)

    return(xgboost::xgb.train(
      params = list(
        objective = "multi:softprob", num_class = K,
        eval_metric = "mlogloss", eta = 0.05, max_depth = 3L,
        min_child_weight = 1, subsample = 1, colsample_bytree = 1,
        nthread = 2L, seed = model_seed
      ),
      data = dm, nrounds = 150L, verbose = 0
    ))
  }

  if (name == "LightGBM") {
    ds <- lightgbm::lgb.Dataset(data = x, label = label)

    return(lightgbm::lgb.train(
      params = list(
        objective = "multiclass", num_class = K,
        metric = "None", learning_rate = 0.05,
        num_leaves = 15L, max_depth = 4L,
        min_data_in_leaf = 20L, num_threads = 2L,
        seed = model_seed, deterministic = TRUE,
        force_col_wise = TRUE, verbosity = -1L
      ),
      data = ds, nrounds = 150L
    ))
  }

  if (name == "AdaBoost") return(fit_samme(x, outcome))

  stop("Unknown model:", name)
}

probability <- function(name,fit,x) {
  if(is.list(fit) && !is.null(fit$prevalence)) return(matrix(rep(fit$prevalence, each=nrow(x)), nrow=nrow(x)))
  x <- as.matrix(x); k <- 5L
  if(name=='Logistic') p <- predict(fit$model,newdata=as.data.frame(scale(x,center=fit$center,scale=fit$scale)),type='probs')
  if(name=='RF') p <- predict(fit,data=as.data.frame(x))$predictions[,as.character(0:4),drop=FALSE]
  if(name=='XGBoost') p <- predict(fit,xgboost::xgb.DMatrix(x))
  if(name=='LightGBM') p <- predict(fit,x,type='response')
  if(name=='AdaBoost') {
    votes <- matrix(0,nrow(x),k)
    for(i in seq_along(fit$trees)) { j <- match(predict(fit$trees[[i]],newdata=as.data.frame(x),type='class'),fit$levels); ix <- cbind(seq_len(nrow(x)),j); votes[ix] <- votes[ix]+fit$alpha[i] }
    votes <- votes/(k-1); p <- exp(votes-apply(votes,1,max)); p <- p/rowSums(p)
  }
  if(is.null(dim(p))) p <- matrix(p,ncol=k,byrow=TRUE)
  stopifnot(identical(dim(p),c(nrow(x),k)),all(is.finite(p)),all(p>=0),max(abs(rowSums(p)-1))<1e-5)
  p
}
