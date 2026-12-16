smoke <- Sys.getenv('SMOKE_TEST','0')=='1'
source('01_preprocess.R'); source('02_models.R'); source('03_evaluate.R')
set.seed(2026); d <- read.csv('synthetic_data.csv',check.names=FALSE); y <- factor(d$GROUP,levels=0:4); x <- d[setdiff(names(d),c('GROUP','LOS','DEATH','APTT_CONTROL'))]
if(smoke) { ix <- unlist(lapply(split(seq_len(nrow(d)),y),function(i) sample(i,min(100,length(i))))); x <- x[ix,]; y <- y[ix] }
test <- unlist(lapply(split(seq_along(y),y),function(i) sample(i,round(.3*length(i))))); tr <- setdiff(seq_along(y),test); fold <- integer(length(y)); for(i in split(tr,y[tr])) fold[i] <- sample(rep(1:5,length.out=length(i)))
out <- if(smoke) 'outputs_smoke' else 'outputs'; dir.create(out,showWarnings=FALSE); models <- c('Logistic','XGBoost','RF','LightGBM','AdaBoost'); oof <- setNames(lapply(models,function(m) matrix(NA_real_,length(y),5)),models); audits <- list(); summaries <- list()
write.csv(data.frame(class=levels(y),train=as.integer(table(y[tr])),test=as.integer(table(y[test]))),file.path(out,'split_counts.csv'),row.names=FALSE)
write.csv(data.frame(variable=names(x),missing=colMeans(is.na(x[tr,]))),file.path(out,'training_missingness.csv'),row.names=FALSE)
write.csv(cor(x[tr,],use='pairwise.complete.obs',method='spearman'),file.path(out,'training_spearman.csv'))
for(k in 1:5) {
 message("Outer fold ",k,"/5")
 a <- tr[fold[tr]!=k]; b <- tr[fold[tr]==k]; prep <- prepare(x[a,],x[b,],y[a],2026+k); audits[[k]] <- cbind(prep$audit,fold=rep(k,nrow(prep$audit))); summaries[[k]] <- transform(prep$summary,fold=k)
 write.csv(prep$cv,file.path(out,paste0("inner_cv_fold_",k,".csv")),row.names=FALSE)
 for(m in models) { fit <- fit_one(m,prep$train,y[a],2026+k); oof[[m]][b,] <- probability(m,fit,prep$valid) }
}
write.csv(do.call(rbind,audits),file.path(out,'fold_selection.csv'),row.names=FALSE)
write.csv(do.call(rbind,summaries),file.path(out,'fold_selection_summary.csv'),row.names=FALSE)
all_audit <- do.call(rbind,audits)
freq <- table(factor(all_audit$variable[all_audit$selected],levels=names(x)))
write.csv(data.frame(variable=names(freq),selected_folds=as.integer(freq)),file.path(out,'selection_frequency.csv'),row.names=FALSE)
score <- do.call(rbind,lapply(models,function(m) data.frame(model=m,t(metrics(y[tr],oof[[m]][tr,])))))
write.csv(score,file.path(out,'oof_metrics.csv'),row.names=FALSE); winner <- score$model[order(-score$macro_F1,score$logloss)][1]
for(m in models) write.csv(data.frame(row=tr,truth=y[tr],fold=fold[tr],oof[[m]][tr,]),file.path(out,paste0('oof_',m,'.csv')),row.names=FALSE)
prep <- prepare(x[tr,],x[test,],y[tr],3026); write.csv(prep$audit,file.path(out,'final_selection.csv'),row.names=FALSE); write.csv(prep$summary,file.path(out,'final_selection_summary.csv'),row.names=FALSE)
write.csv(prep$cv,file.path(out,"inner_cv_final.csv"),row.names=FALSE)
fit <- fit_one(winner,prep$train,y[tr],3026); p <- probability(winner,fit,prep$valid); evaluate(y[test],p,out,winner); writeLines(capture.output(sessionInfo()),file.path(out,'session_info.txt'))

if(winner=="LightGBM" && !(is.list(fit) && !is.null(fit$prevalence))) lightgbm::lgb.save(fit,file.path(out,"final_model.txt")) else if(winner=="XGBoost" && !(is.list(fit) && !is.null(fit$prevalence))) xgboost::xgb.save(fit,file.path(out,"final_model.ubj")) else saveRDS(fit,file.path(out,"final_model.rds"))

# Generate supplemental metrics and all figures after model evaluation.
Sys.setenv(RESULT_DIR=out, FIGURE_DIR=file.path(out,"figures"))
source("05_visualization.R")
