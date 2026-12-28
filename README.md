# Atmospheric River Lifecycle Detection (ARLiD)

This repository contains the code used for atmospheric river identification and tracking by Kerns and Chen (2025a,b).

## Organization

The code is divided into four directories:
- **data_download:** Scripts for downloading ERA-5 data
- **blob_detection:** Calculating the AR blobs and tropical moisture extent from the ERA-5 data
- **scripts_for_lpt:** Python scripts used with the Large Scale Precipitation Tracking (LPT, https://github.com/uwincm/lpt-python-public) code for tracking the ARs in time
- **figures:** Scripts used to generate figures for the manuscript

## Python Environment

The Python packages for the `blob_detection` and `figures` code are listed
in the `requirements.txt` files in those directories. Those files were used
for the original publication (Kerns and Chen 2025a). They do not pin package
versions.

**For reproducibility, using [Pixi](https://pixi.sh) is recommended.**
The `pixi.toml` and `pixi.lock` files at the top level of this repository
specify the exact versions of Python and all packages, for Linux and macOS.
After [installing Pixi](https://pixi.sh/latest/installation/), run the
following from the top level of the repository:
```
pixi install   # Create the environment (in .pixi/) from pixi.lock
pixi shell     # Activate the environment
```
Or run a single command in the environment without activating it, e.g.:
```
cd blob_detection
pixi run python generate_ar_object_masks.era5.py 2020010100 2020010100
```
The LPT code used by `scripts_for_lpt` is not included in this environment.
See the LPT repository (https://github.com/uwincm/lpt-python-public) for that.

## References

Kerns, B. , and S. S. Chen, 2025: Global Atmospheric River Lifecycle Detection Using Integrated Water Vapor and Vapor Transport, Sci. Data, revised.

Kerns, B. W. J., & Chen, S. (2025). ARLiD: Atmospheric River Lifecycle Detection (scidata_v1) [Data set]. In Nature Scientific Data (Version 1). Zenodo. https://doi.org/10.5281/zenodo.16787789
