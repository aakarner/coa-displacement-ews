# Run at repository root after building the v2 request file and the Part 1 baseline.
suppressPackageStartupMessages(library(data.table))
source("R/part2_event_scoring.R")
out <- "output/part1/split_311"
dir.create(out, showWarnings=FALSE, recursive=TRUE)
save_table <- function(x, file) fwrite(x, file.path(out, paste0(file, ".csv")))
cutoff <- as.Date("2026-04-01")
base <- fread(file.path(out,"prior_seven","baseline_cluster_assignments.csv"))
support <- as.data.table(readRDS("output/part1/measurement/current_measurement.rds"))
events <- fread("output/part2/311/2026-04-01/311_event_window_membership.csv")
events <- events[contributes_to_feature == TRUE]
calls <- fread("output/311_code_history_v2_calls.csv", select=c("sr_number","category","investigator_reported"))
stopifnot(!anyDuplicated(calls$sr_number), !anyDuplicated(events$sr_number),
          setequal(base$hex_id, support[primary_cluster_eligible == TRUE,hex_id]))
events <- calls[events,on="sr_number"]
events[is.na(category),category:="absent_from_v2_call_file"]
save_table(events[hex_id %in% base$hex_id, .(calls=.N, investigator=sum(investigator_reported %in% TRUE)),
                  by=.(event_window,category)], "event_counts")
components <- part2_event_components("sr_311_pressure_index")
streams <- c("structure_condition","property_abatement")
for (stream in c("aggregate",streams)) {
  e <- if (stream=="aggregate") events else events[category==stream]
  counts <- e[,.(recent=sum(event_window=="recent"),previous=sum(event_window=="previous")),by=hex_id]
  d <- counts[support,on="hex_id"]
  for (col in c("recent","previous")) set(d,which(is.na(d[[col]])),col,0L)
  d[sr_311_poc_coverage_usable!=TRUE | is.na(sr_311_poc_coverage_usable),`:=`(recent=NA_integer_,previous=NA_integer_)]
  d[, (components) := list(100*recent/sr_311_rate_units_denominator,recent/area_km2,
                           100*(recent-previous)/sr_311_rate_units_denominator)]
  scaling <- part2_fit_event_scaling(d,components,"sr_311_pressure_index",cutoff)
  idx <- part2_apply_event_scaling(d,scaling)$features$sr_311_pressure_index
  rows <- match(base$hex_id,d$hex_id)
  if (stream=="aggregate") {
    stopifnot(isTRUE(all.equal(idx[rows],base$sr_311_pressure_index,tolerance=1e-9)))
  } else {
    base[, (stream) := idx[rows]]
    base[, (paste0(stream,"_recent")) := d$recent[rows]]
    base[, (paste0(stream,"_previous")) := d$previous[rows]]
  }
}
stopifnot(all(is.finite(as.matrix(base[,..streams]))))
base[, baseline := tentative_name]
save_table(base,"hex_features")
indices <- c("rent_pressure_citywide_index","demographic_vulnerability_index","demolition_pressure_index",
             "eviction_pressure_index","ownership_pressure_index","amenity_change_index")
standardized <- scale(as.matrix(base[,c(indices,streams),with=FALSE]))
adjusted_rand <- function(a,b) {
  pairs <- function(n) sum(n*(n-1)/2)
  t <- table(a,b)
  pa <- pairs(rowSums(t)); pb <- pairs(colSums(t))
  expected <- pa*pb/pairs(sum(t))
  (pairs(t)-expected)/((pa+pb)/2-expected)
}
# Paired spatial holdouts. Fit scaling and centers using the remaining H3 blocks.
blocks <- h3jsr::get_parent(base$h3_index,res=7)
sizes <- table(blocks)
holdouts <- lapply(1:40,function(i) {
  set.seed(2030+i)
  perm <- sample(names(sizes))
  last <- which.min(abs(cumsum(sizes[perm])-0.2*nrow(base)))
  which(blocks %in% perm[seq_len(last)])
})
old <- fread(file.path(out,"prior_seven","amenity_cluster_assignments.csv"))[specification=="amenity_augmented"]
specs <- c("aggregate","split_equal","split_shared")
results <- lapply(specs,function(spec) {
  cols <- if(spec=="aggregate") c(indices,"sr_311_pressure_index") else c(indices,streams)
  raw <- as.matrix(base[,..cols])
  wt <- rep(1,length(cols))
  if(spec=="split_shared") wt[cols %in% streams] <- 1/sqrt(2)
  weighted <- function(x) sweep(x,2,wt,"*")
  m <- weighted(scale(raw))
  distance <- dist(m)
  lapply(2:12,function(k) {
    target_k <- k
    set.seed(42+k)
    reference <- old[which(old$k == target_k)]
    y0 <- reference$cluster[match(base$hex_id,reference$hex_id)]
    stopifnot(!anyNA(y0))
    y <- if(spec=="aggregate") y0 else kmeans(m,k,nstart=100,iter.max=500,algorithm="Lloyd")$cluster
    stability <- if(k %in% 5:10) rbindlist(lapply(seq_along(holdouts),function(i) {
      test <- holdouts[[i]]
      train <- scale(raw[-test,,drop=FALSE])
      held <- scale(raw[test,,drop=FALSE],center=attr(train,"scaled:center"),scale=attr(train,"scaled:scale"))
      set.seed(20000+i*100+k)
      centers <- kmeans(weighted(train),k,nstart=20,iter.max=500,algorithm="Lloyd")$centers
      x <- weighted(held)
      nearest <- max.col(2*tcrossprod(x,centers)-matrix(rowSums(centers^2),nrow(x),k,byrow=TRUE),ties.method="first")
      tab <- table(factor(y[test],levels=seq_len(k)),factor(nearest,levels=seq_len(k)))
      union_sizes <- outer(rowSums(tab),colSums(tab),"+") - tab
      overlap <- apply(tab/pmax(union_sizes,1),1,max)
      data.table(replicate=i,cluster=seq_len(k),ari=adjusted_rand(y[test],nearest),
                 best_jaccard=ifelse(rowSums(tab)>0,overlap,NA_real_))
    })) else data.table()
    ari <- if(nrow(stability)) stability[cluster==1,ari] else numeric(0)
    recovery <- if(nrow(stability)) stability[,.(median_jaccard=median(best_jaccard,na.rm=TRUE),
                         p10_jaccard=quantile(best_jaccard,0.1,na.rm=TRUE)),by=cluster][, `:=`(spec=spec,k=k)]
    list(metrics=data.table(spec,k,silhouette=mean(cluster::silhouette(y,distance)[,3]),
                            smallest=min(table(y)),ari_to_aggregate_same_k=adjusted_rand(y,y0),
                            stability_median=if(length(ari)) median(ari) else NA_real_,
                            stability_p10=if(length(ari)) unname(quantile(ari,.10)) else NA_real_),
         recovery=recovery,
         profile=as.data.table(standardized)[,lapply(.SD,mean),by=.(cluster=y)][, `:=`(spec=spec,k=k)],
         assignment=data.table(spec,k,hex_id=base$hex_id,cluster=y))
  })
})
all_fits <- do.call(c,results)
for (part in c("metrics","profile","assignment","recovery")) save_table(rbindlist(lapply(all_fits,"[[",part)),part)

# Describe the first detailed equal-weight fit with two complaint-led groups.
suppressPackageStartupMessages({library(sf); library(ggplot2)})
eight <- fread(file.path(out,"assignment.csv"))[spec=="split_equal" & k==8]
centers <- fread(file.path(out,"profile.csv"))[spec=="split_equal" & k==8]
labels <- c("Higher rents","Demolition permits","Eviction filings","Corporate ownership",
            "Amenity activity","Structure condition","Property abatement")
anchor_cols <- c(indices[c(1,3,4,5,6)],streams)
anchor_ids <- vapply(anchor_cols,function(nm) centers$cluster[which.max(centers[[nm]])],integer(1))
stopifnot(!anyDuplicated(anchor_ids))
centers[, group:=labels[match(cluster,anchor_ids)]]
centers[is.na(group),group:="Lower measured pressure"]
eight[centers,on="cluster",group:=i.group]
chosen <- merge(base,eight[,.(hex_id,split_cluster=cluster,group)],by="hex_id")
save_table(chosen[,.(hex_id,h3_index,baseline,split_cluster,group,structure_condition,
                     property_abatement,structure_condition_recent,property_abatement_recent)],"selected_hexes")
save_table(chosen[,.N,by=.(baseline,group)],"baseline_crosswalk")
grid <- readRDS("output/hex_grid.rds")
grid <- grid[match(chosen$hex_id,grid$hex_id),]
areas <- st_make_valid(st_read("data/neighborhood_reporting_areas.geojson",quiet=TRUE))
points <- st_as_sf(st_drop_geometry(grid),coords=c("longitude","latitude"),crs=4326)
hits <- st_within(points,st_transform(areas,4326))
stopifnot(all(lengths(hits)<=1L))
chosen$neighborhood <- areas$neighname[vapply(hits,function(h) if(length(h)) h else NA_integer_,integer(1))]
by_area <- chosen[,.(hexes=.N,units=sum(residential_units)),by=.(neighborhood,group)]
by_area[,share_of_eligible_hexes:=hexes/sum(hexes),by=neighborhood]
save_table(by_area[order(group,-hexes,neighborhood)],"neighborhoods")
sizes <- chosen[,.N,by=group]
means <- merge(centers,sizes,by="group")
save_table(means,"selected_profiles")
long <- melt(means,id.vars=c("group","N"),measure.vars=c(indices,streams))
names_for_plot <- c("Rent","Vulnerability","Demolitions","Evictions","Ownership","Amenities","Structure\ncondition","Property\nabatement")
long[,domain:=factor(variable,levels=c(indices,streams),labels=names_for_plot)]
row_names <- c("Structure condition","Property abatement","Eviction filings","Corporate ownership",
               "Demolition permits","Amenity activity","Higher rents","Lower measured pressure")
row_labels <- sprintf("%s  (%d)",row_names,sizes$N[match(row_names,sizes$group)])
long[,row:=factor(group,levels=rev(row_names),labels=rev(row_labels))]
plot <- ggplot(long,aes(domain,row,fill=value)) + geom_tile(color="white",linewidth=.8) +
  geom_text(aes(label=sprintf("%.1f",round(value,1)+0),color=value>2.0),size=3.7,show.legend=FALSE) +
  scale_color_manual(values=c("FALSE"="#172733","TRUE"="white")) +
  scale_fill_gradient2(low="#72aebd",mid="#f4f4ee",high="#963d29",midpoint=0,
                       limits=c(-1,3.8),oob=scales::squish,name="Mean z-score") +
  scale_x_discrete(position="top") +
  labs(title="Complaint patterns across the eight Austin clusters",
       subtitle="Mean index in standard deviations above or below the eligible-hex average. Hex counts in parentheses.",
       x=NULL,y=NULL,caption="Part 1 sensitivity  |  April 1, 2026  |  2,694 eligible hexes  |  Equal weight per indicator") +
  theme_minimal(base_size=12) + theme(panel.grid=element_blank(),legend.position="bottom",
    axis.text=element_text(color="#23353b"),plot.title=element_text(face="bold"),
    plot.title.position="plot",plot.caption.position="plot",plot.margin=margin(14,20,12,12))
ggsave(file.path(out,"cluster_profiles.png"),plot,width=10.6,height=5.6,dpi=160)

orientation <- readRDS("output/map_orientation_reference.rds")
grid$stream_group <- factor(ifelse(chosen$group %in% c("Structure condition","Property abatement"),
                                  chosen$group,"Other eligible hexes"),
                            levels=c("Structure condition","Property abatement","Other eligible hexes"))
bb <- st_bbox(st_transform(grid,3083))
map <- ggplot() +
  geom_sf(data=grid,aes(fill=stream_group),color=NA) +
  geom_sf(data=orientation$roads[orientation$roads$feature_id %in% c("i35","mopac","us183","sh71"),],
          color="#69777d",linewidth=.22,alpha=.65) +
  geom_sf(data=orientation$water,color="#417ca1",linewidth=.55) +
  coord_sf(crs=3083,xlim=bb[c("xmin","xmax")],ylim=bb[c("ymin","ymax")],expand=FALSE,datum=NA) +
  scale_fill_manual(values=c("Structure condition"="#803d86","Property abatement"="#d26e18","Other eligible hexes"="#dce2e1"),
                    name=NULL) +
  labs(title="Where the two complaint groups occur",
       subtitle="Austin  |  Eight clusters with equal weight per indicator",
       caption="Gray lines show major roads. Blue marks the Colorado River.\nApril 1, 2026  |  2,694 eligible hexes") +
  theme_void(base_size=12) + theme(plot.title=element_text(face="bold",size=17),legend.position="bottom",
    plot.caption=element_text(hjust=0,color="#42545d"),plot.margin=margin(14,16,12,16))
ggsave(file.path(out,"complaint_groups_map.png"),map,width=7.2,height=7.5,dpi=170,bg="white")
