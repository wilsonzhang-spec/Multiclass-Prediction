# Recreate all figures and supplemental metrics from saved predictions.
# Base R only. No model fitting or feature selection is performed.
visualize_results <- function(result_dir = 'outputs', figure_dir = file.path(result_dir, 'figures')) {
  read <- function(f) read.csv(file.path(result_dir, f), check.names = FALSE)
  cv_files <- c(paste0('inner_cv_fold_', 1:5, '.csv'), 'inner_cv_final.csv')
  required <- c(cv_files, 'oof_metrics.csv', 'final_selection.csv', 'fold_selection.csv', 'test_probabilities.csv')
  absent <- required[!file.exists(file.path(result_dir, required))]
  if(length(absent)) stop('Missing results: ', paste(absent, collapse=', '))
  dir.create(figure_dir, recursive=TRUE, showWarnings=FALSE)
  blue <- '#356A96'; grey <- '#B9C3CC'; palette <- c('#356A96','#C15C39','#43866A','#8A659D','#B18A32')
  draw <- function(name, code, w=1800, h=1200) {
    png(file.path(figure_dir,name), width=w,height=h,res=180)
    on.exit(dev.off(), add=TRUE)
    par(mar=c(5,5,3,1), las=1, family='sans')
    force(code)
  }
  d <- read('test_probabilities.csv'); y <- as.integer(as.character(d$truth)); pred <- as.integer(as.character(d$prediction)); p <- as.matrix(d[paste0('P_',0:4)])
  stopifnot(all(y %in% 0:4), all(pred %in% 0:4), all(is.finite(p)), all(p>=0 & p<=1), max(abs(rowSums(p)-1))<1e-6, all(table(factor(y,levels=0:4))>0))
  cm <- table(factor(y,levels=0:4),factor(pred,levels=0:4)); tp <- diag(cm); rec <- tp/rowSums(cm); prec <- ifelse(colSums(cm)>0,tp/colSums(cm),0)
  roc <- function(obs, score) {
    o <- order(score,decreasing=TRUE); obs <- obs[o]; score <- score[o]; ends <- c(which(diff(score)!=0),length(score)); tpr <- c(0,cumsum(obs)[ends]/sum(obs)); fpr <- c(0,cumsum(!obs)[ends]/sum(!obs)); list(x=fpr,y=tpr,auc=sum(diff(fpr)*(head(tpr,-1)+tail(tpr,-1))/2))
  }
  curves <- lapply(0:4,function(k) roc(y==k,p[,k+1])); a <- vapply(curves,function(z) z$auc,numeric(1)); micro <- roc(as.vector(outer(y,0:4,`==`)),as.vector(p))
  write.csv(data.frame(class=c(as.character(0:4),'macro','micro'),AUC=c(a,mean(a),micro$auc)),file.path(result_dir,'test_auc.csv'),row.names=FALSE)
  write.csv(data.frame(class=0:4,support=as.integer(rowSums(cm)),precision=as.numeric(prec),recall=as.numeric(rec),F1=as.numeric(ifelse(prec+rec>0,2*prec*rec/(prec+rec),0))),file.path(result_dir,'test_class_metrics.csv'),row.names=FALSE)
  m <- read('oof_metrics.csv'); m <- m[order(m$macro_F1,decreasing=TRUE),]
  draw('model_comparison.png', {par(mfrow=c(1,2),mar=c(7,4,3,1)); barplot(t(as.matrix(m[c('accuracy','macro_F1')])),beside=TRUE,names.arg=m$model,col=c(blue,grey),las=2,ylim=c(0,1),main='OOF classification'); legend('topright',c('Accuracy','Macro-F1'),fill=c(blue,grey),bty='n',cex=.8); barplot(t(as.matrix(m[c('logloss','Brier')])),beside=TRUE,names.arg=m$model,col=c(blue,grey),las=2,main='OOF probability error',ylim=c(0,max(m$logloss,m$Brier)*1.25)); legend('topright',c('Log loss','Brier'),fill=c(blue,grey),bty='n',cex=.8)})
  draw('lasso_cv.png', {par(mfrow=c(2,3),mar=c(4,4,3,1)); for(i in seq_along(cv_files)) {z <- read(cv_files[i]); z <- z[is.finite(z$mean_loss)&is.finite(z$se)&z$lambda>0,]; x <- log10(z$lambda); plot(x,z$mean_loss,type='b',pch=16,cex=.45,col=blue,ylim=range(z$mean_loss-z$se,z$mean_loss+z$se),xlab='log10(lambda)',ylab='Mean log loss',main=if(i==6)'Full development' else paste('Outer fold',i)); segments(x,z$mean_loss-z$se,x,z$mean_loss+z$se,col=grey); points(x[z$selected],z$mean_loss[z$selected],pch=19,col='#C15C39',cex=1.4) }},w=2100,h=1400)
  s <- read('final_selection.csv'); s <- s[is.finite(s$importance)&s$importance>0,]; s <- s[order(s$importance),]
  draw('variable_importance.png', {par(mar=c(5,9,3,1)); if(nrow(s)) barplot(s$importance,names.arg=s$variable,horiz=TRUE,col=ifelse(s$selected,blue,grey),xlab='Standardized coefficient L2 norm',main='Active LASSO predictors',cex.names=.75) else {plot.new(); title('No active predictors')}},h=max(1200, 48*nrow(s)+300))
  f <- read('fold_selection.csv'); vars <- sort(unique(f$variable[f$selected])); mat <- matrix(0,length(vars),5,dimnames=list(vars,1:5)); for(i in seq_len(nrow(f))) if(isTRUE(f$selected[i])) mat[f$variable[i],as.character(f$fold[i])] <- 1
  draw('selection_stability.png', {par(mar=c(5,9,3,1)); if(length(vars)) {mat <- mat[order(rowSums(mat),rownames(mat)),,drop=FALSE]; image(1:5,seq_len(nrow(mat)),t(mat),col=c('#E6EBEF',blue),breaks=c(-.5,.5,1.5),axes=FALSE,xlab='Outer fold',ylab='',main='Feature selection stability'); axis(1,1:5); axis(2,seq_len(nrow(mat)),rownames(mat),las=1,cex.axis=.8); box()} else {plot.new(); title('No selected predictors')}})
  draw('confusion_matrix.png', {image(0:4,0:4,t(cm[5:1,]),col=colorRampPalette(c('white',blue))(100),axes=FALSE,xlab='Predicted class',ylab='Observed class',main='Held-out confusion matrix'); axis(1,0:4); axis(2,0:4,4:0); for(i in 1:5) for(j in 1:5) text(j-1,5-i,cm[i,j],col=if(cm[i,j]>.55*max(cm)) 'white' else 'black'); box()})
  draw('class_recall.png', {b <- barplot(rec,names.arg=0:4,col=blue,ylim=c(0,1.1),xlab='Class',ylab='Recall',main='Held-out class recall'); text(b,rec+.04,sprintf('%.1f%%',100*rec),cex=.9)})
  draw('test_roc.png', {plot(0:1,0:1,type='n',xlab='False positive rate',ylab='True positive rate',main='Held-out one-vs-rest ROC',asp=1); abline(0,1,lty=2,col=grey); for(k in 1:5) lines(curves[[k]]$x,curves[[k]]$y,col=palette[k],lwd=2); lines(micro$x,micro$y,lty=2,lwd=2); legend('bottomright',c(sprintf('Class %d: %.3f',0:4,a),sprintf('Micro: %.3f',micro$auc)),col=c(palette,'black'),lty=c(rep(1,5),2),lwd=2,bty='n',cex=.8)})
  draw('calibration.png', {par(mfrow=c(2,3),mar=c(4,4,3,1)); for(k in 1:5) {pr <- p[,k]; obs <- y==k-1; bins <- cut(pr,seq(0,1,.1),include.lowest=TRUE); xp <- tapply(pr,bins,mean); yp <- tapply(obs,bins,mean); plot(xp,yp,xlim=c(0,1),ylim=c(0,1),pch=19,col=palette[k],xlab='Predicted probability',ylab='Observed fraction',main=paste('Class',k-1)); abline(0,1,lty=2,col=grey)}},w=2100,h=1400)
  message('Figures saved in ',figure_dir)
  invisible(list(auc=a,recall=rec))
}
# Source this file directly after setting RESULT_DIR if needed.
visualize_results(Sys.getenv('RESULT_DIR', 'outputs'), Sys.getenv('FIGURE_DIR', file.path(Sys.getenv('RESULT_DIR','outputs'),'figures')))
