# Supplementary Table 9: measurement invariance (configural, metric, scalar) by multi-group CFA
# Run after section 10 of Sociodemographic_Analysis_v2.ipynb, in the same folder.
# install.packages(c("lavaan", "jsonlite"))
library(lavaan)
d  <- read.csv("invariance_input.csv", check.names = FALSE)
I  <- names(d)[1:31]
nm <- jsonlite::fromJSON("invariance_names.json")

# Final 29-item model (Same Behaviour and Self-esteem, items 19-20, removed)
model <- paste0("BB  =~ ", paste(I[1:13],  collapse = " + "), "\n",
                "NB  =~ ", paste(I[14:18], collapse = " + "), "\n",
                "CB =~ ", paste(I[21:31], collapse = " + "))
FI <- c("chisq.scaled", "df.scaled", "cfi.robust", "rmsea.robust", "srmr")

out <- do.call(rbind, lapply(seq_along(nm), function(i) {
  g  <- paste0("g", i)
  x  <- d[!is.na(d[[g]]) & d[[g]] != "", ]                       # not reported excluded
  tb <- table(x[[g]])
  fits <- lapply(list("", "loadings", c("loadings", "intercepts")), function(eq)
    fitMeasures(cfa(model, data = x, group = g, estimator = "MLR", group.equal = eq), FI))
  do.call(rbind, lapply(1:3, function(k) data.frame(
    Variable = nm[i], Groups = paste0(names(tb), " (", tb, ")", collapse = " vs "), N = nrow(x),
    Model = c("Configural", "Metric", "Scalar")[k],
    Chisq = round(fits[[k]][1], 2), df = fits[[k]][2],
    CFI = round(fits[[k]][3], 3), RMSEA = round(fits[[k]][4], 3), SRMR = round(fits[[k]][5], 3),
    dCFI   = if (k == 1) NA else round(fits[[k]][3] - fits[[k - 1]][3], 3),
    dRMSEA = if (k == 1) NA else round(fits[[k]][4] - fits[[k - 1]][4], 3))))
}))
# Invariance supported when dCFI >= -.010 and dRMSEA <= .015 (Chen, 2007)
out$Invariant <- ifelse(is.na(out$dCFI), "", ifelse(out$dCFI >= -0.010 & out$dRMSEA <= 0.015, "Yes", "No"))
print(out, row.names = FALSE)
write.csv(out, "Supplementary_Table_9_invariance.csv", row.names = FALSE)
cat("\nSaved Supplementary_Table_9_invariance.csv\n")
