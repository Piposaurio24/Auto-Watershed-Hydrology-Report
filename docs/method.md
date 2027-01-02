# Method notes

What each calculation does, where it comes from, and what to watch for. Units are inches, feet, hours, square miles and cfs.

Sources, by short name:

- **TR-55**: NRCS, *Urban Hydrology for Small Watersheds*, 2nd ed., June 1986
- **NEH 4, 9, 10, 15, 16**: NRCS, *National Engineering Handbook*, Part 630, by chapter. Read for these notes: chapter 4 (August 2019), 9 (July 2004), 15 (May 2010) and 16 (March 2007). Chapter 10 is still to be read.

## 1. Terrain (USGS 3DEP)

`src/hydroreport/dem.py` reads the 1/3 arc-second DEM around the outlet, projects it to the study's State Plane zone with 30 ft cells, converts metres to US survey feet and makes it drain with WhiteboxTools.

- **Breach first, fill what is left.** Each pit is drained by the least costly cut, searched up to 100 cells away. Pits that can't be drained that way are filled.
- **Look at large edits.** `large_edits` lists every change over 20 ft. A real hollow, such as a quarry, gets drained like a false one, and then its water counts toward the flood when it shouldn't.
- **File format matters.** WhiteboxTools misreads GeoTIFFs compressed with a predictor and reports no error, so the files are written without one and read back to check. The drained terrain needs 64-bit numbers: 32 bits round away the slight slopes given to flats.

## 2. Watershed (D8)

`src/hydroreport/delineate.py`. Each cell drains to the steepest of its eight neighbours, and the basin is every cell whose path reaches the outlet.

- **Breach, don't just fill.** With filling alone, Lena Gulch's basin is 0.22 sq mi instead of 8.24, because road embankments act as ridges.
- **The outlet moves to the nearest stream cell** (0.1 sq mi or more, within 100 m). Another stream that close, with 5% or more of the basin's area, gives a warning.
- **Closed hollows.** Land listed under `hollows` in a study file drains into a pit that keeps its water. The basin's full area and its contributing area are both reported. **Decided:** floods use the contributing area. Lena Gulch's quarry holds about 3,050 acre-ft; all of the 100-year rain on its 227 acres is 227 x 4.71 / 12 = 89.
- **Towns.** Terrain doesn't show storm drains. Lena Gulch comes out 6.3% below StreamStats for that reason or a similar one; which outline is right has not been settled. **Decided:** keep the traced area and state the gap.

## 3. Shape and slope

`src/hydroreport/morph.py`.

    Compactness        K = P / (2 (pi A)^0.5)            (1 for a circle)
    10-85% slope       (E85 - E10) / (0.75 L)            (ft per mile, heights above 10% and 85% of the path)
    Ground slope       mean of ((dz/dx)^2 + (dz/dy)^2)^0.5 (from the cells on either side)
    Hypsometric        share of the basin above each height; integral = (mean - lowest) / (highest - lowest)

- **Smooth before measuring length.** Edges and flow paths made of 30 ft cells zigzag. Corners within 45 ft of a straight line are dropped. Without that, perimeters are up to 41% too long and flow paths 3 to 10% longer than the USGS's mapped streams.
- **Average slope depends on cell size.** Big Arroyo is 6.7% with 30 ft cells and 6.3% with 60 ft ones. Quote the cell size with the slope, and don't compare slopes from different terrain.
- **Everything describes the whole basin,** closed hollows included, except the flow path, which starts on land that reaches the outlet.

## 4. Runoff from rainfall (NEH 10, TR-55 chapter 2)

    S  = 1000 / CN - 10
    Ia = 0.2 S
    Q  = (P - Ia)^2 / (P - Ia + S)     when P > Ia, otherwise 0

P is the rain so far, Q the runoff so far, S the most the ground can hold back and Ia what is lost before runoff starts. For a hydrograph, apply it to the *cumulative* rain at each time step and take differences. Applying it to each step's rain alone gives far too little runoff.

- The curve numbers in TR-55 assume Ia = 0.2 S and average moisture (AMC II). Changing the ratio means changing the curve numbers too.
- The method is weakest when runoff is under about half an inch, which here means the 2-year storm at Big Arroyo and Rock Creek.

## 5. Curve number (TR-55 table 2-2, NEH 9)

One value per combination of land cover and hydrologic soil group, weighted by area. `src/hydroreport/cover.py` holds the tables and matches each NLCD class to a row:

| NLCD class | TR-55 row |
|---|---|
| Grassland | Herbaceous (2-2d) |
| Shrubland | Set by the study: `shrub_cover` |
| Evergreen forest | Woods (2-2c), or pinyon-juniper: `evergreen_cover` |
| Deciduous forest | Oak-aspen (2-2d) |
| Mixed forest, woody wetlands | Woods |
| Developed, all four | Open space in good condition, plus pavement at CN 98 from the impervious layer |
| Barren | Fallow, bare soil |
| Pasture; crops | Pasture; small grain in straight rows |
| Emergent wetlands; water | Meadow; CN 98 |

- **Shrubland differs by place.** Big Arroyo's is mostly juniper (LANDFIRE), Rock Creek's a mix in which Gambel oak is the main shrub, Lena Gulch's grass with about 14% shrubs, so they use pinyon-juniper, oak-aspen and herbaceous.
- **Conifer forest has no semiarid row.** "Woods" comes from wetter regions. Rock Creek is 93% evergreen, so its curve number rests on that row.

- **Semiarid land has its own table.** Table 2-2d covers herbaceous range, oak-aspen, pinyon-juniper, sagebrush and desert shrub. Table 2-2c's "pasture, grassland or range" is for humid regions. Table 2-2d has no group A values except for desert shrub, so those rows use group B's value there. That errs toward more runoff. Even at CN 30 instead, no test basin's composite would change by as much as 1.
- **"Good" condition is a strong assumption on the plains.** In table 2-2d it means more than 70% ground cover. For herbaceous range on group B soil, good is CN 62 and fair (30 to 70% cover) is CN 71. So Big Arroyo uses its measured cover, and the other basins good. Satellite estimates (Rangeland Analysis Platform, 1986–2024) put Big Arroyo's grassland at 66 to 84% cover, median 75.5%, with an error of about 10 points. The composite is 81.8 in fair condition and 74.6 in good.
- **Don't count pavement twice.** TR-55's urban districts already include their pavement. Use either those, or the impervious layer with CN 98 plus open space for the rest.
- Dual soil groups (A/D, B/D, C/D) count as D unless the land is drained.
- **Count every soil in a map unit.** `src/hydroreport/soils.py` keeps the share of each group in a SSURGO unit, from its components' percentages; components with no group are left out. The dominant group alone calls 98.5% of Rock Creek D, but 19% is B, which is worth about 4 curve numbers in forest.
- **Surveys don't always agree.** Rock Creek lies across two, El Paso County (CO625) and Pikes Peak (CO640), and the share of group B changes abruptly where they meet. The composite is 66.6 on one side and 73.0 on the other.
- **A measured ground cover can be used directly.** NEH 9 figures 9-1 and 9-2 draw CN against cover density for herbaceous, oak-aspen, juniper and sage. Table 2-2d's poor, fair and good rows are those lines read at 15, 50 and 85%. `cn.numbers` interpolates between them. **Decided:** Big Arroyo uses 75.5% for its grassland and 80.9% for its juniper, which gives 76.0, and the report shows fair as the cautious case. If the cover were 10 points lower, the satellites' error, it would be about 78. The study option is `ground_cover`.
- **Decided: average the runoff, not the curve numbers.** NEH 10 says weighting each part's runoff "always gives the correct result (in terms of the given data)", while weighting CN "either under- or over-estimates" it when the parts differ. WinTR-55 and WinTR-20 weight CN. Weighting runoff gives 27% more at Lena Gulch and 32% more at Rock Creek in the 2-year storm, and 3 to 4% more in the 100-year. `src/hydroreport/cn.py` gives both.
- **Dry and wet ground (AMC I and III)** come from NEH 10 table 10-1, applied to each part's curve number.
- **All pavement counts as connected** to the streams (NEH 9 equation 9-1). With none of it connected (equation 9-2), Lena Gulch's composite falls from 82.3 to 79.4.
- **Only land that reaches the outlet counts.** Lena Gulch's quarry is left out.

## 6. Design rainfall (NEH 4, NOAA Atlas 14 volume 8)

Atlas 14 depths for 5 minutes to 24 hours, 2- to 100-year (partial duration series), averaged over about 14 points spread across the basin. The average is within 1% of the value at the centroid in all three test basins. `data/test_basins/rain.csv` holds the centroid values.

**Decided: the storm is built from the site's own Atlas 14 depths.** The plan called for the Type II distribution. NEH 4 (page 4-27) says that using it with Atlas 14 depths "could introduce errors", and concludes that its use "be discontinued in areas covered by NOAA Atlas 14 data". Colorado is covered. The share of the 24-hour depth that falls in the wettest hour shows why:

| Basin | 2-year | 10-year | 100-year | Type II |
|---|---|---|---|---|
| Big Arroyo | 0.54 | 0.59 | 0.61 | 0.45 |
| Rock Creek | 0.47 | 0.48 | 0.45 | 0.45 |
| Lena Gulch | 0.39 | 0.44 | 0.47 | 0.45 |

**Building the storm** (`src/hydroreport/rain.py`):

1. *Smooth the depths* (NEH 4, 630.0406). Atlas 14 analyses each duration by itself, which can leave kinks. The rate at which rain is added from one duration to the next is made to follow one straight line on log paper from 5 minutes to 1 hour and another from there to 24 hours. The 1-hour and 24-hour depths are kept. The handbook says the fit minimises the differences in rate, but its printed examples only come out by minimising the differences in depth, so that is what the code does.
2. *Reduce them for area*, below.
3. *Nest them* (NEH 4, 630.0407, as in WinTR-20): every duration centred on noon, joined by the handbook's curves in steps of 0.1 hour. `tests/test_rain.py` checks this against figures 4-65 to 4-69. The study option `rainfall_distribution` picks one: `atlas14`, the default, or `type_ii`, for comparison with older studies.

**Areal reduction (decided: applied).** Atlas 14 gives depths at a point, and a storm's average over a basin is lower. Its manual (volume 8, section 4.6) says to multiply the average of the points by a factor, and names Weather Bureau Technical Paper 29:

    factor = 1 - exp(-1.1 D^0.25) + exp(-1.1 D^0.25 - 0.01 A)      D in hours, A in sq mi

- At Big Arroyo it is 0.95 for 1 hour and 0.99 for 24 hours. TP-29 has no curve under 30 minutes, so shorter bursts get the 30-minute factor.
- The curves are from the 1950s and mostly wetter places. Storms on the plains can be smaller, which would mean a larger reduction.
- Many manuals skip the reduction below 5 or 10 sq mi. Here it is applied at every size, so there is no jump. The study option `areal_reduction: false` turns it off.

**Uncertainty.** The 90% confidence range of the 100-year, 24-hour depth runs from about 25% below to 35% above the estimate in all three basins.

## 7. Time of concentration (NEH 15)

Tc is the sum of the travel times along the longest flow path.

    Sheet flow            Tt = 0.007 (n L)^0.8 / (P2^0.5 s^0.4)
    Shallow concentrated  V = k s^0.5, k by land cover from table 15-3: 2.516 (wet brush) to 20.328 (paved)
    Channel               V = 1.49 r^(2/3) s^0.5 / n, flowing bank-full
    Lag                   L = 0.6 Tc
    Lag equation          Tc = l^0.8 (1000/CN - 9)^0.7 / (1140 Y^0.5), Y the land slope in percent

- **Sheet flow stops at 100 ft.** TR-55 (1986) allowed 300 ft; NEH 15 (2010) lowered it. It also gives the McCuen-Spiess limit, 100 s^0.5 / n, which is often shorter: 77 ft for range (n = 0.13) at a 1% slope.
- **Shallow flow** uses NEH 15's seven equations instead of TR-55's two. Range takes short-grass pasture (6.962 s^0.5) and streets take pavement. It runs until the path drains 0.1 sq mi, where the streams of section 2 begin.
- **The channel is taken 1,000 ft at a time.** Width and depth when full come from the area drained, by Bieger and others' curves (2015, areas in km2, sizes in m): plains 2.56 A^0.351 and 0.38 A^0.191, mountains 1.24 A^0.435 and 0.23 A^0.225. `channel_region` in the study file picks the set. The section is taken as a rectangle.
- **Roughness.** Natural channels in the mountain set use Jarrett's equation for Colorado's steep streams (USGS WRIR 85-4004), `n = 0.39 S^0.38 R^-0.16`. It was made on slopes of 0.2 to 4%, and 93% of Rock Creek's channel and 44% of Lena Gulch's is steeper, so S is held at 0.04 there. Without that limit Rock Creek would take 3.8 h and Lena Gulch 3.2 h. Plains channels, and reaches where more than half the land within 500 ft is developed, use `channel_n`, 0.04.
- **No faster than critical flow,** as Jarrett recommends for natural streams.
- **Cross-check: the lag equation** (NEH 15, eq. 15-4b). It sees only length, curve number and land slope, and can't tell a rough channel from a smooth one.
- **Kirpich is only listed.** It was fitted to seven Tennessee farm basins of 1.25 to 112 acres. The test basins have 4,000 to 10,000.

| Hours | Flow path | Lag equation | Kirpich | Flow path, n 0.03 to 0.05 |
|---|---|---|---|---|
| Big Arroyo | 3.75 | 5.60 | 3.21 | 3.07 to 4.46 |
| Rock Creek | 3.04 | 1.55 | 0.90 | 3.04 |
| Lena Gulch | 2.79 | 2.08 | 1.29 | 2.69 to 2.99 |

**Check against real floods** (`scripts/flood_timing.py`). The unit hydrograph of section 8 stays above half its peak for 0.76 Tc, and rain that lasts only widens a flood. So a flood that rises from the whole basin puts a ceiling of about 1.3 times its width on Tc. `data/test_basins/flood_timing.csv` has the floods of May to September since 2013.

- *Rock Creek:* the narrowest of 12, a small one of 44 cfs, was 2.2 h wide, a ceiling of 2.8 h. The four above 400 cfs were 3.0 to 7.6 h wide. That is close to the flow path's 3.0 h. Nothing was as narrow as the 1.2 h that the lag equation allows.
- *Lena Gulch:* six of the eight largest were 0.75 to 1.7 h wide, ceilings of 1.0 to 2.2 h, mostly below both methods. They went from half to full in 5 to 35 minutes, which fits a storm over the paved lower part, where the flow path takes 1.0 h. A single Tc can't describe both halves. Step 13 should test splitting the basin.
- *Big Arroyo:* only daily flows were kept, so there is no such check.

The limit on S was set after seeing these floods, though its value is the edge of Jarrett's data and was not fitted to them. No flood peak was used.

## 8. Hydrograph (NEH 16)

    D  = 1 minute            (time step; the handbook allows up to 0.17 Tc)
    Tp = D / 2 + 0.6 Tc
    qp = 484 A / Tp          (cfs per inch of runoff)

The unit hydrograph follows table 16-1, scaled so it holds exactly one inch. Multiply it by each step's runoff and add the results, each one step later than the last.

- **The step is one minute.** NEH 16 suggests 0.133 Tc, which here is 22 to 30 minutes. But D is part of Tp, so a longer step lowers the peak: 15 minutes took 4 to 5% off in the test basins. A minute is within 0.4% of the limit.
- **A step's unit hydrograph starts when the step starts.** NEH 16's example 16-1 settles this, and `tests/test_hydro.py` reproduces it: 2,356 cfs at hour 6.3.
- 484 is an average. NEH 16 reports values from below 100 to more than 600, higher in steep land. `peak_rate_factor` changes it, from 100 to 600. The shape is then the gamma curve of equation 16-1 and not table 16-1.
- **Left out:** base flow, losses into the streambed, and storage.
- NEH 16 suggests no subarea above 20 sq mi, which is also this version's limit.

**What moves the 100-year peak** (`data/test_basins/flood_choices.csv`), in percent:

| | Big Arroyo | Rock Creek | Lena Gulch |
|---|---|---|---|
| Dry or wet ground before the storm (AMC I, III) | −57, +53 | −58, +51 | −37, +30 |
| Atlas 14's 90% range of rain | −44, +64 | −41, +67 | −38, +53 |
| Peak rate factor 300 or 600 | −35, +20 | −32, +18 | −31, +18 |
| Tc 1.5 times as long, or as short | −29, +39 | −26, +33 | −26, +34 |
| Type II storm | −20 | −5 | −4 |
| One average curve number | −2 | −3 | +1 |

In the 2-year storm the ground matters far more, −94 to +177% at Rock Creek, and averaging the curve numbers first takes off 15 to 33%.

**The arithmetic was checked** against a separate loop over every minute, which gives the same peaks, and against TR-55's graphical method (appendix F) with the same Type II storm, which is 2 to 4% higher.

## 9. What the results are checked against

**HEC-HMS** with the same inputs tests the arithmetic, not the method. A match within 2% says the code is right, not that the flow is.

**USGS regression equations** (used by StreamStats) and **gauge frequency** (Bulletin 17C) test the method. Both are loose:

| 100-year peak (cfs) | Regression | Gauge record |
|---|---|---|
| Big Arroyo | 4,960 | 2,560 |
| Rock Creek | 494 | 1,430 |
| Lena Gulch | 1,970 | not yet computed |

Rock Creek lies 75% in the mountain region and 25% in the foothills. The mountain equation gives 168 cfs, the foothills one 1,470, and StreamStats weights them by area. The gauge agrees with the foothills equation, so the report should show both and not only the blend.

The regression's own standard error is 88% in the foothills region and 36% in the mountains. It describes natural basins, so it is only a rough guide for Lena Gulch, which is about a quarter paved. The gauge figures are the USGS's, from SIR 2016-5099, appendix 3.

**Where the program stands before step 13** (peaks in cfs):

| | Program, average ground | Program, dry ground | Gauge record |
|---|---|---|---|
| Big Arroyo, 2-year | 830 | 119 | 56 |
| Big Arroyo, 10-year | 2,230 | 584 | 518 |
| Big Arroyo, 100-year | 5,590 | 2,380 | 2,560 |
| Rock Creek, 2-year | 344 | 22 | 40 |
| Rock Creek, 10-year | 931 | 201 | 260 |
| Rock Creek, 100-year | 2,750 | 1,150 | 1,430 |

Average ground gives about twice the gauges' 100-year floods, and 9 to 15 times their 2-year ones. Dry ground comes within a quarter from the 10-year flood up. That is a lead to test on evidence other than these same gauges, not a reason to switch.
