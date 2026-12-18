# Compare the all-filings eviction group with the highest-rate split-model group.
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(sf)
})
root <- "output/eviction_repeat_clusters"
cells <- readr::read_csv(file.path(root,"assignments_by_hex.csv"), show_col_types=FALSE)
grid <- st_as_sf(readRDS("output/hex_grid.rds"))
areas <- st_read("data/neighborhood_reporting_areas.geojson", quiet=TRUE) |>
  transmute(neighborhood=neighname) |> st_make_valid()
points <- st_as_sf(st_drop_geometry(grid), coords=c("longitude","latitude"), crs=4326)
hits <- st_within(points,areas)
stopifnot(all(lengths(hits)<=1L))
key <- data.frame(hex_id=points$hex_id, neighborhood=vapply(hits, function(i)
  if (length(i)) areas$neighborhood[i] else "Outside reporting areas", character(1)))
places <- left_join(cells,key,by="hex_id",relationship="many-to-one") |>
  group_by(sample,neighborhood) |>
  summarise(eligible=n(),old_eviction=sum(old_eviction),split_high_rate=sum(split_high_rate),
            retained=sum(high_rate_change=="Retained"),left=sum(high_rate_change=="Left"),
            entered=sum(high_rate_change=="Entered"),.groups="drop")
readr::write_csv(places,file.path(root,"neighborhood_comparison.csv"))

panels <- c(current_2026="Current · April 2026", paired_2025="Paired · April 2025",
            paired_2026_fixed="Paired · April 2026")
mapped <- inner_join(grid,filter(cells,sample %in% names(panels)),by="hex_id",relationship="one-to-many") |>
  st_transform(3083) |> mutate(panel=factor(panels[sample],levels=unname(panels)))
palette <- c(Retained="#293e54",Left="#c15125",Entered="#177c83")
anchors <- st_transform(areas,3083) |> filter(neighborhood %in% c("DOWNTOWN","NORTH LAMAR","RIVERSIDE"))
anchors <- suppressWarnings(st_point_on_surface(anchors))
anchors$label <- c(DOWNTOWN="Downtown","NORTH LAMAR"="N. Lamar",RIVERSIDE="Riverside")[anchors$neighborhood]
chart <- ggplot() +
  geom_sf(data=mapped,fill="#e2e5e4",color=NA) +
  geom_sf(data=filter(mapped,high_rate_change!="Neither"),aes(fill=high_rate_change),
          color="white",linewidth=.08) +
  geom_sf(data=anchors,color="#313841",size=.65) +
  geom_sf_text(data=anchors,aes(label=label),nudge_x=-420,nudge_y=250,hjust=1,size=2.45,
               color="#202a32") +
  facet_wrap(~panel,nrow=1) +
  scale_fill_manual(name=NULL,values=palette,breaks=names(palette),
                    labels=c("In both groups","All-filings group only","Split-model group only")) +
  coord_sf(datum=NA) +
  labs(title="Where high eviction-filing rates cluster in Austin",
       subtitle="All-filings eviction cluster compared with the highest-rate group after separating filing types",
       caption=paste("Gray hexes are eligible in that panel. Each color compares two models at the same date.",
                     "The paired April 2026 panel uses the April 2025 centers.",sep="\n")) +
  theme_void(base_size=12) +
  theme(legend.position="bottom",plot.title=element_text(face="bold",size=17),
        strip.text=element_text(face="bold",size=11,margin=margin(b=6,t=9)),
        plot.subtitle=element_text(size=11,margin=margin(t=3,b=5)),
        plot.caption=element_text(hjust=0,color="#404951",size=9),
        plot.margin=margin(13,15,12,15),plot.background=element_rect(fill="white",color=NA))
ggsave(file.path(root,"eviction_cluster_shift.png"),chart,width=11.4,height=6.2,dpi=165,bg="white")
