# Supplemental summaries from saved test probabilities; no refitting.
out <- "outputs"
d <- read.csv(file.path(out,"test_probabilities.csv"))
y <- as.integer(d$truth)
p <- as.matrix(d[paste0("P_",0:4)])
auc <- function(y,p) { n <- sum(y); m <- length(y)-n; (sum(rank(p)[y])-n*(n+1)/2)/(n*m) }
a <- sapply(0:4,function(k) auc(y==k,p[,k+1]))
write.csv(data.frame(class=c(as.character(0:4),"macro","micro"),AUC=c(a,mean(a),auc(as.vector(outer(y,0:4,`==`)),as.vector(p)))),file.path(out,"test_auc.csv"),row.names=FALSE)
cm <- table(factor(y,levels=0:4),factor(d$prediction,levels=0:4))
rec <- diag(cm)/rowSums(cm); prec <- ifelse(colSums(cm)>0,diag(cm)/colSums(cm),0)
write.csv(data.frame(class=0:4,support=rowSums(cm),precision=prec,recall=rec,F1=ifelse(prec+rec>0,2*prec*rec/(prec+rec),0)),file.path(out,"test_class_metrics.csv"),row.names=FALSE)
