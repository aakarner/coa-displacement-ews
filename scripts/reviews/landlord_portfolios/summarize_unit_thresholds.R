# Run after compare_clusters.R. The inventory covers the full EWS footprint.
# Each model's observed-unit denominator is narrower and is reported separately.
suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})
setDTthreads(4)
out <- "output/landlord_portfolio_review"
cache <- "data/raw_parcels/ownership_research/landlord_mapper"
hex <- fread(file.path(out,"hex_indicators.csv"))
comparisons <- fread(file.path(out,"cluster_comparison.csv"))
cutoffs <- sort(as.integer(sub("private_units_","",grep("^private_units_[0-9]+$",names(hex),value=TRUE))))
stopifnot(all(c(50L,100L) %in% cutoffs))
inventory <- fread(file.path(out,"sector_portfolios.csv"))[sector=="presumed_private"]

# Use full-precision unit estimates before testing any threshold. Look up the
# corporate flag separately on each member parcel, including mixed portfolios.
portfolios <- list()
for (m in unique(inventory$method)) for (y in unique(inventory$tax_year)) {
  members <- readRDS(file.path(cache,sprintf("sector_members_%s_%s.rds",y,m)))[
    sector=="presumed_private" & !is.na(sector_portfolio_id)]
  parcels <- readRDS(file.path(cache,sprintf("members_%s_%s.rds",y,m)))
  evidence <- merge(members,parcels[,.(parcel_id,residential_units,is_corporate_owned)],by="parcel_id")
  stopifnot(nrow(evidence)==nrow(members),!anyDuplicated(evidence$parcel_id))
  totals <- evidence[,.(units=first(sector_portfolio_units),properties=first(sector_portfolio_properties),
                        corporate_units=sum(residential_units[is_corporate_owned %in% TRUE])),
                     by=sector_portfolio_id]
  audit <- merge(totals,inventory[tax_year==y & method==m],by="sector_portfolio_id",all=TRUE)
  stopifnot(all(abs(audit$units.x-audit$units.y)<1e-7),all(audit$properties.x==audit$properties.y))
  portfolios[[paste(m,y)]] <- totals[, `:=`(method=m,tax_year=y)]
}
p <- rbindlist(portfolios)
setorder(p,method,tax_year,units,sector_portfolio_id)
breaks <- c(0,5,10,25,50,75,100,250,500,1000,Inf)
band_names <- c("Under 5","5 to <10","10 to <25","25 to <50","50 to <75","75 to <100",
                "100 to <250","250 to <500","500 to <1,000","1,000+")
p[, band:=cut(units,breaks,right=FALSE,labels=band_names)]
stopifnot(!anyNA(p$band))
bands <- p[,.(portfolios=.N,properties=sum(properties),units=sum(units),
              single_property_portfolios=sum(properties==1),
              portfolios_with_corporate_parcel=sum(corporate_units>0),
              corporate_flagged_units=sum(corporate_units)),by=.(tax_year,method,band)]
bands[, `:=`(pct_linked_portfolios=100*portfolios/sum(portfolios),
            pct_linked_units=100*units/sum(units)),by=.(tax_year,method)]
fwrite(bands[order(tax_year,method,band)],file.path(out,"private_portfolio_size_bands.csv"))

# Compare whole-inventory shares with the fixed eligible samples used in the fits.
thresholds <- rbindlist(lapply(cutoffs,function(cutoff) {
  size <- p[,.(linked_portfolios=.N,linked_units=sum(units),median_portfolio_units=median(units),
               unit_weighted_median_portfolio_units=units[which(cumsum(units)>=sum(units)/2)[1L]],
               qualifying_portfolios=sum(units>=cutoff),
               qualifying_units=sum(units[units>=cutoff])),by=.(tax_year,method)]
  size[, `:=`(threshold=cutoff,pct_linked_portfolios=100*qualifying_portfolios/linked_portfolios,
             pct_linked_units=100*qualifying_units/linked_units)]
  column <- paste0("private_units_",cutoff)
  model <- hex[,.(model_hexes=.N,model_observed_units=sum(units),
      model_qualifying_units=sum(units*get(column)/100),
      model_unit_share=weighted.mean(get(column),units),
      hexes_with_indicator_difference=sum(abs(get(column)-private_units_100)>1e-8),
      hexes_difference_at_least_5pp=sum(abs(get(column)-private_units_100)>=5-1e-8),
      largest_abs_difference_pp=max(abs(get(column)-private_units_100))),by=.(method,sample)]
  model[, tax_year:=fifelse(sample=="paired_2025",2024L,2025L)]
  result <- merge(size,model,by=c("method","tax_year"))
  if(cutoff==100L) {
    result[, `:=`(hexes_reassigned_vs_100=0L,ari_vs_100=1)]
  } else {
    fits <- comparisons[variant==paste0(sub("_private_units_100$","",reference),"_private_units_",cutoff) &
                        endsWith(reference,"_private_units_100"),
        .(method=sub("_private_units_100$","",reference),sample,hexes_reassigned_vs_100=changed,ari_vs_100=ari)]
    result <- merge(result,fits,by=c("method","sample"),all.x=TRUE)
  }
  stopifnot(!anyNA(result),nrow(result)==uniqueN(hex[,.(method,sample)]))
  result
}),use.names=TRUE)
stopifnot(all(thresholds$threshold %in% cutoffs),
          !anyDuplicated(thresholds[,.(method,sample,threshold)]),
          all(abs(thresholds$model_qualifying_units/thresholds$model_observed_units*100-thresholds$model_unit_share)<1e-8),
          all(thresholds[order(threshold),all(diff(model_unit_share)<=1e-8 & diff(qualifying_units)<=1e-8),
                         by=.(method,sample)]$V1))
fwrite(thresholds[order(tax_year,method,sample,threshold)],file.path(out,"private_unit_thresholds.csv"))

latest_year <- max(bands$tax_year)
current <- bands[tax_year==latest_year & method=="archived_filings"]
display <- melt(current,id.vars="band",measure.vars=c("pct_linked_portfolios","pct_linked_units"),
                variable.name="measure",value.name="pct")
display[, measure:=factor(measure,levels=c("pct_linked_portfolios","pct_linked_units"),
                          labels=c("Share of portfolios","Share of homes in those portfolios"))]
display[, band:=factor(band,levels=rev(band_names))]
fig <- ggplot(display,aes(x=pct,y=band)) +
  geom_col(aes(fill=measure),width=.64,show.legend=FALSE) +
  geom_text(aes(label=sprintf("%.1f%%",pct)),hjust=-.15,size=3.4) +
  facet_wrap(~measure,nrow=1) +
  scale_x_continuous(limits=c(0,88),breaks=c(0,25,50,75),labels=function(v) paste0(v,"%"),
                     expand=expansion(mult=c(0,0))) +
  scale_fill_manual(values=c("#21545f","#a54829")) +
  labs(title="Private landlord portfolios by estimated unit count",
       subtitle=sprintf("Austin EWS footprint, %d appraisal records    |    %s linked portfolios, %s estimated homes",
                        latest_year,scales::comma(sum(current$portfolios)),scales::comma(round(sum(current$units)))),
       y="Estimated homes per portfolio",x=NULL,
       caption="Each portfolio counts once on the left. Each estimated home in a linked private portfolio counts once on the right.") +
  theme_minimal(base_size=12) +
  theme(panel.grid.major.y=element_blank(),panel.grid.minor=element_blank(),
        strip.text=element_text(face="bold"),plot.title=element_text(face="bold"),
        plot.title.position="plot",plot.caption.position="plot",plot.caption=element_text(hjust=0),
        panel.spacing.x=grid::unit(1,"lines"),plot.margin=margin(12,18,12,12))
ggsave(file.path(out,"private_portfolio_unit_distribution.png"),fig,width=9.6,height=5.7,dpi=170,bg="white")
