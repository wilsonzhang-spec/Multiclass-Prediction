metrics <- function(y,p) {
 k <- 5; j <- as.integer(y); pred <- max.col(p,ties.method='first'); cm <- table(factor(j,levels=1:k),factor(pred,levels=1:k)); tp <- diag(cm); rec <- tp/rowSums(cm); prec <- ifelse(colSums(cm)>0,tp/colSums(cm),0); f <- ifelse(prec+rec>0,2*prec*rec/(prec+rec),0)
 c(accuracy=mean(j==pred),macro_precision=mean(prec),macro_recall=mean(rec),macro_F1=mean(f),logloss=-mean(log(pmax(p[cbind(seq_along(j),j)],1e-15))),Brier=mean(rowSums((p-diag(k)[j,])^2)))
}
evaluate <- function(y,p,out,winner) {
 j <- as.integer(y); pred <- max.col(p,ties.method='first'); write.csv(data.frame(model=winner,t(metrics(y,p))),file.path(out,'test_metrics.csv'),row.names=FALSE); write.csv(table(truth=y,prediction=factor(pred-1,levels=0:4)),file.path(out,'test_confusion.csv'),row.names=FALSE)
 colnames(p) <- paste0('P_',0:4); write.csv(data.frame(truth=y,prediction=pred-1,p),file.path(out,'test_probabilities.csv'),row.names=FALSE)
 set.seed(3030); boot <- replicate(if(smoke) 20 else 1000,{i <- unlist(lapply(split(seq_along(y),y),function(a) sample(a,length(a),replace=TRUE))); metrics(y[i],p[i,])}); write.csv(t(apply(boot,1,quantile,c(.025,.975))),file.path(out,'test_bootstrap_CI.csv'))
 png(file.path(out,'calibration.png'),width=1200,height=900,res=140); par(mfrow=c(2,3)); cal <- list()
 for(k in 1:5) { obs <- as.integer(j==k); pr <- p[,k]; lp <- qlogis(pmin(1-1e-6,pmax(1e-6,pr))); f <- glm(obs~lp,family=binomial()); ci <- glm(obs~1+offset(lp),family=binomial()); cal[[k]] <- data.frame(class=k-1,intercept=coef(ci)[1],slope=coef(f)[2],Brier=mean((obs-pr)^2),mean_p1mp=mean(pr*(1-pr))); bins <- cut(pr,breaks=seq(0,1,.1),include.lowest=TRUE); plot(tapply(pr,bins,mean),tapply(obs,bins,mean),xlim=c(0,1),ylim=c(0,1),xlab='Predicted',ylab='Observed',main=paste('Class',k-1)); abline(0,1,lty=2) }; dev.off(); write.csv(do.call(rbind,cal),file.path(out,'calibration.csv'),row.names=FALSE)
}
