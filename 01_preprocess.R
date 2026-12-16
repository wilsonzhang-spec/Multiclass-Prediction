preprocess <- function(a,b,seed) {
  keep <- names(a)[vapply(a,function(x) length(unique(na.omit(x)))>1,logical(1))]
  a <- a[keep]; b <- b[keep]; logs <- character()
  for(v in setdiff(keep,c('SEX','SMOKE'))) {
    x <- na.omit(a[[v]]); s <- sd(x); skew <- mean(((x-mean(x))/s)^3)
    if(is.finite(skew) && skew>=1) { logs <- c(logs,v); a[[v]] <- sign(a[[v]])*log1p(abs(a[[v]])); b[[v]] <- sign(b[[v]])*log1p(abs(b[[v]])) }
  }
  ma <- is.na(a); mb <- is.na(b)
  for(v in keep) {
    x <- na.omit(a[[v]]); init <- if(v %in% c('SEX','SMOKE')) as.numeric(names(which.max(table(x)))) else median(x)
    a[[v]][ma[,v]] <- init; b[[v]][mb[,v]] <- init
  }
  for(iter in seq_len(if(smoke) 1L else 5L)) for(v in names(sort(colMeans(ma)))) {
    if(!any(ma[,v]) && !any(mb[,v])) next
    other <- setdiff(keep,v); target <- a[[v]][!ma[,v]]
    if(v %in% c('SEX','SMOKE')) target <- factor(target)
    fit <- ranger::ranger(x=a[!ma[,v],other,drop=FALSE],y=target,num.trees=if(smoke) 20L else 500L,num.threads=2,seed=seed+iter*1000+match(v,keep))
    if(any(ma[,v])) a[[v]][ma[,v]] <- as.numeric(as.character(predict(fit,data=a[ma[,v],other,drop=FALSE])$predictions))
    if(any(mb[,v])) b[[v]][mb[,v]] <- as.numeric(as.character(predict(fit,data=b[mb[,v],other,drop=FALSE])$predictions))
  }
  stopifnot(!anyNA(a),!anyNA(b)); kept <- names(a); removed <- character()
  repeat {
    q <- qr(scale(as.matrix(a[kept])),tol=1e-9)
    if(q$rank<length(kept)) { drop <- kept[q$pivot[q$rank+1L]] } else {
      vif <- setNames(numeric(length(kept)),kept); vif[q$pivot] <- (nrow(a)-1)*rowSums(backsolve(qr.R(q),diag(length(kept)))^2)
      if(max(vif)<=5) break
      drop <- names(which.max(vif))
    }
    removed <- c(removed,drop); kept <- setdiff(kept,drop)
    if(!length(kept)) stop('No predictors survive VIF screening.')
  }
  list(train=a[kept], valid=b[kept], logs=logs, vif=vif, removed=removed)
}

# Fixed absolute lambda grid, shared across independently prepared inner folds.
prepare <- function(a,b,y,seed) {
  grid <- 10^seq(0,-4,length.out=if(smoke) 30L else 80L)
  set.seed(seed+10000L)
  fold <- integer(length(y))
  for(ix in split(seq_along(y),y)) fold[ix] <- sample(rep(1:5,length.out=length(ix)))
  stopifnot(all(table(fold,y)>0))
  loss <- matrix(NA_real_,5,length(grid))
  fit_path <- function(x,y) glmnet::glmnet(as.matrix(x),y,family='multinomial',
    type.multinomial='grouped',alpha=1,standardize=TRUE,lambda=grid,maxit=200000)
  for(k in 1:5) {
    message('  Inner fold ',k,'/5')
    tr <- which(fold!=k); va <- which(fold==k)
    pp <- preprocess(a[tr,,drop=FALSE],a[va,,drop=FALSE],seed+100000L*k)
    f <- fit_path(pp$train,y[tr])
    for(j in seq_along(f$lambda)) {
      g <- match(f$lambda[j],grid); if(is.na(g)) next
      p <- predict(f,newx=as.matrix(pp$valid),s=f$lambda[j],type='response')[,,1]
      p <- p[,levels(y),drop=FALSE]
      loss[k,g] <- -mean(log(pmax(p[cbind(seq_along(va),as.integer(y[va]))],1e-15)))
    }
  }
  ok <- which(colSums(is.finite(loss))==5L)
  if(length(ok)<2L) stop('Insufficient common converged lambda values.')
  avg <- colMeans(loss[,ok,drop=FALSE]); se <- apply(loss[,ok,drop=FALSE],2,sd)/sqrt(5)
  best <- which.min(avg); eligible <- which(avg<=avg[best]+se[best]); chosen <- eligible[which.max(grid[ok[eligible]])]
  lambda <- grid[ok[chosen]]
  if(best %in% c(1L,length(ok))) warning('Minimum inner loss at grid boundary.')
  cv <- data.frame(lambda=grid,mean_loss=NA_real_,se=NA_real_,selected=grid==lambda, t(loss))
  cv$mean_loss[ok] <- avg; cv$se[ok] <- se
  pp <- preprocess(a,b,seed)
  xx <- as.matrix(pp$train); kept <- colnames(xx)
  fit <- fit_path(xx,y)
  if(!lambda %in% fit$lambda) stop('Full training fit did not reach selected lambda.')
  coefs <- coef(fit,s=lambda)
  beta <- do.call(cbind,lapply(coefs,function(z) as.numeric(z[-1,1])))
  importance <- setNames(sqrt(rowSums((beta*apply(xx,2,sd))^2)),kept)
  active <- names(importance)[importance>0]; active <- active[order(-importance[active],active)]
  vars <- head(active,10L)
  audit <- data.frame(variable=active,log=active %in% pp$logs,VIF=unname(pp$vif[active]),importance=unname(importance[active]),selected=active %in% vars)
  summary <- data.frame(lambda_1se=lambda,lambda_min=grid[ok[best]],n_active=length(active),n_selected=length(vars),boundary=best %in% c(1L,length(ok)))
  list(train=pp$train[vars],valid=pp$valid[vars],audit=audit,summary=summary,cv=cv)
}
