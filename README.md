# Aspens of the Front Range

A 24×48 in wall map (1:175,000) of the largest aspen areas east of the Continental Divide, Nederland to Cripple Creek.

Finished map: `output/front-range-aspens-24x48.jpg` and `.pdf` (300 dpi).

## Rebuild
Raw inputs go in `data/raw/` (not committed): Sentinel-2 L2A COGs (dates in `scripts/02_aspen.py`), USGS 3DEP 1/3″, NHD, Transportation, GovUnits and GNIS for Colorado, LANDFIRE LF2024 EVT, NLCD 2021, USFS wilderness.

1. `01_stack.py`: warp rasters to one 10 m UTM 13N grid (NLCD is warped the same way to `data/proc/NLCD.npy`)
2. `02_aspen.py train`, then `OMP_NUM_THREADS=1 02_aspen.py pred 0..3`: aspen classifier
3. `03_groves.py`, then `03b_landforms.py`: aspen mask, then aspen grouped by hill or creek basin (needs scikit-image)
4. `04_layers.py`: habitat, water, roads
5. `05a_base.py`, then `05_map.py 300`: render and label QA (`05_map.py 100` for a preview)

## Aspen areas
Each named area holds the aspen on one hill or in one creek basin. Hills are the ground climbing to a named summit or ridge; basins are the ground draining to a named stream. Landforms with at least 250 acres of aspen and 4% aspen cover qualify, densest first, and any solid stand of 100 acres or more is named even where its landform is mostly bare. Where a hill and a basin share ground, one of them gets it, so an area can hold less than its whole hill or watershed. Stands crossing a boundary are kept whole.

## Limits
Aspen is modeled, not surveyed. Held-out blocks score precision 0.985 and recall 0.967, but only against pixels where LANDFIRE and NLCD already agree, so real accuracy is lower. Streamside willow, some Gambel oak and irrigated strips can be mistaken for aspen.

Acreages are aspen canopy only. Summit elevations are read from the 3DEP model and can run 10–20 ft low. Areas are groups of stands, not single groves or clones.
