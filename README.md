# Waypoint
Finding locations on Earth that resemble Martian sites (Gale Crater, Jezero Crater, Arcadia Planitia) using NASA GLDAS data and machine learning. NASA Space Apps Challenge 2026.

Presentation Slides: Waypoint.pdf

## Run it
pip install numpy pandas xarray netCDF4 scikit-learn matplotlib
python analog_finder.py data output

## Data
NASA GLDAS Noah 1.0° monthly (v2.0 rainfall, v2.1 temperature, snow depth, soil temperature), 2014, via NASA Giovanni.

## Limitations*
- 1° grid (~110 km): small sites get blurred
- One year of data (2014)
- Climate only, no geology: geology-based analogs (Rio Tinto, Mauna Kea) score low
- No data south of 60°S, so no Antarctica analogs or findings
- Only 8 labeled analogs: the ML model can't rediscover one-of-a-kind sites (Devon Island, Iceland) in leave-one-out validation

*A more detailed list of to-be improved limitations can be found under Issues.
  
## AI use
Code and text were written with assistance from Claude (Anthropic).
