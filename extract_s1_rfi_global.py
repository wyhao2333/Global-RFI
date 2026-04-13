# -*- coding: utf-8 -*-
"""
Global Sentinel-1 Radio Frequency Interference (RFI) Extractor
Based on the dual-threshold statistical detection algorithm.
"""

import sys
import ee

# ================= 1. User Configuration =================

# [IMPORTANT] Replace with your own Google Cloud / GEE Project ID
USER_PROJECT = "your-gee-project-id"

# Task Configuration
START_DATE = '2023-01-01'
END_DATE = '2023-12-31'
YEAR = 2023
DRIVE_FOLDER = f"Global_RFI_S1A_{YEAR}_valid_count"  # Output folder in Google Drive

# Core Algorithm Thresholds (v8 Standard)
VH_THRESHOLD = -13.0          # VH P99 threshold (dB)
RFII_THRESHOLD = -0.5         # RFII P95 threshold
MIN_SIGNAL_THRESHOLD = -20.0  # VV Signal-to-Noise threshold (dB)
TOL_THRESHOLD_DB = -23.01     # VH Tolerance threshold (linear equivalent ~0.005)

# Statistical Parameters
SAMPLE_SCALE = 500        # Spatial resolution for statistics (leverages GEE image pyramids)
MIN_VALID_PIXELS = 200    # Minimum valid pixels (~50km²), ignores small isolated artifacts

# ================= 2. Core Utility Functions =================

def initialize_gee(project_id):
    """Standard authentication and initialization for Google Earth Engine."""
    print("Initializing Google Earth Engine...")
    try:
        ee.Initialize(project=project_id)
        print(f"[SUCCESS] GEE Initialized (Project: {project_id})")
    except Exception as e:
        print("[INFO] Authentication required. Opening browser...")
        try:
            ee.Authenticate()
            ee.Initialize(project=project_id)
            print(f"[SUCCESS] GEE Authenticated and Initialized (Project: {project_id})")
        except Exception as auth_e:
            print(f"[ERROR] Initialization failed: {auth_e}")
            print("Please ensure you have a valid GEE account and correct project ID.")
            sys.exit(1)

# ================= 3. Core RFI Algorithm (Triple Mask + Sample Check) =================

def get_land_mask():
    """Retrieves ESA WorldCover dataset and creates a water mask (excludes class 80)."""
    world_cover = ee.ImageCollection("ESA/WorldCover/v200").first()
    return world_cover.neq(80)

def process_image(image):
    """
    Single-scene processing function: 
    Applies the dual-threshold statistical detection algorithm at a 500m scale.
    """
    land_mask = get_land_mask()
    
    # --- 1. Construct Triple Mask ---
    # Mask 1: Land only (exclude water bodies)
    mask1 = land_mask
    # Mask 2: VV SNR > -20dB (prevents division by near-zero in RFII calculation)
    mask2 = image.select('VV').gt(MIN_SIGNAL_THRESHOLD)
    # Mask 3: VH Tolerance > -23.01dB (prevents vegetation/ocean false alarms)
    mask3 = image.select('VH').gt(TOL_THRESHOLD_DB)
    
    # Final valid area
    final_mask = mask1.And(mask2).And(mask3)
    masked_img = image.select(['VH', 'VV']).updateMask(final_mask)
    
    # --- 2. Calculate RFII (Raw) ---
    vh_lin = ee.Image.constant(10).pow(masked_img.select('VH').divide(10))
    vv_lin = ee.Image.constant(10).pow(masked_img.select('VV').divide(10))
    rfii_raw = vh_lin.subtract(vv_lin).divide(vv_lin).rename('RFII_Raw')
    
    # --- 3. Extract Statistical Indicators (Combined Reducer for speed) ---
    
    # Combine VH P99 and Pixel Count reducers
    reducer_vh = ee.Reducer.percentile([99]).combine(
        reducer2=ee.Reducer.count(), 
        sharedInputs=True
    )
    
    # reduceRegion automatically leverages image pyramids at 500m scale
    stats_vh = masked_img.select('VH').reduceRegion(
        reducer=reducer_vh,
        geometry=image.geometry(),
        scale=SAMPLE_SCALE,
        maxPixels=1e13,
        bestEffort=True
    )
    
    # Retrieve results
    vh_p99_val = stats_vh.get('VH_p99')
    valid_count_val = stats_vh.get('VH_count')
    
    # Separately calculate RFII P95
    stats_rfii = rfii_raw.reduceRegion(
        reducer=ee.Reducer.percentile([95]),
        geometry=image.geometry(),
        scale=SAMPLE_SCALE,
        maxPixels=1e13,
        bestEffort=True
    )
    rfii_p95_val = stats_rfii.get('RFII_Raw')
    
    # --- 4. Detection Logic & Safe Value Handling ---
    
    # Handle potential None values (-9999 used for internal boolean logic only)
    vh_safe = ee.Number(ee.Algorithms.If(vh_p99_val, vh_p99_val, -9999))
    rfii_safe = ee.Number(ee.Algorithms.If(rfii_p95_val, rfii_p95_val, -9999))
    count_safe = ee.Number(ee.Algorithms.If(valid_count_val, valid_count_val, 0))
    
    # Core RFI detection conditions
    is_bright = vh_safe.gt(VH_THRESHOLD)
    is_anomaly = rfii_safe.gt(RFII_THRESHOLD)
    is_sample_sufficient = count_safe.gt(MIN_VALID_PIXELS) # Key: Prevents false alarms on small islands
    
    # Final verdict: High Intensity AND Polarization Anomaly AND Sufficient Valid Pixels
    has_rfi = is_bright.And(is_anomaly).And(is_sample_sufficient)
    
    # --- 5. Return Results ---
    return image.set({
        'has_rfi': has_rfi,
        'valid_pixels': count_safe, 
        'date_str': image.date().format('yyyy-MM-dd'),
        'relative_orbit': image.get('relativeOrbitNumber_start'),
        'orbit_pass': image.get('orbitProperties_pass'),
        'system_time': image.get('system:time_start')
    })

def get_hemisphere_regions():
    """Returns spatial bounding boxes for Western and Eastern hemispheres."""
    return [
        {
            'name': 'Western_Hemisphere',
            'geometry': ee.Geometry.Rectangle([-180, -85, 0, 85], None, False)
        },
        {
            'name': 'Eastern_Hemisphere',
            'geometry': ee.Geometry.Rectangle([0, -85, 180, 85], None, False)
        }
    ]

# ================= 4. Main Execution =================

def main():
    # 1. Initialize GEE
    initialize_gee(USER_PROJECT)
    
    # 2. Get regions (split by hemisphere to avoid memory limits)
    regions = get_hemisphere_regions()
    print("\n[INFO] Task Mode: Automatic export split by hemispheres (West / East)")
    print("[INFO] Algorithm Version: v8 (Pyramid Scale + Triple Mask + Count Check)")
    
    # 3. Process and submit tasks
    for idx, region in enumerate(regions):
        region_name = region['name']
        region_geo = region['geometry']
        
        print(f"\n>>> [{idx+1}/{len(regions)}] Building task for: {region_name}")
        
        try:
            # 3.1 Filter Sentinel-1 Image Collection
            s1_col = ee.ImageCollection('COPERNICUS/S1_GRD')\
                .filterBounds(region_geo)\
                .filterDate(START_DATE, END_DATE)\
                .filter(ee.Filter.eq('instrumentMode', 'IW'))\
                .filter(ee.Filter.eq('platform_number', 'A'))\
                .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))\
                .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
            
            # 3.2 Map algorithm over collection
            processed_col = s1_col.map(process_image)
            
            # 3.3 Construct Monitoring Stations (Seed Points based on first 13 days)
            # This generates central reference points for the orbital frames
            seed_start = ee.Date(START_DATE)
            seed_images = s1_col.filterDate(seed_start, seed_start.advance(13, 'day'))
            
            def map_to_station(img):
                return ee.Feature(img.geometry().centroid(), {
                    'orbit_ref': img.get('relativeOrbitNumber_start'),
                    'pass_ref': img.get('orbitProperties_pass'),
                    'seed_id': img.id()
                })
            
            stations = ee.FeatureCollection(seed_images).map(map_to_station)
            
            # 3.4 Spatial-Temporal Join
            # Joins the entire processed collection to the stationary seed points
            spatial_filter = ee.Filter.intersects(leftField='.geo', rightField='.geo', maxError=100)
            orbit_filter = ee.Filter.And(
                ee.Filter.equals(leftField='orbit_ref', rightField='relative_orbit'),
                ee.Filter.equals(leftField='pass_ref', rightField='orbit_pass')
            )
            combined_filter = ee.Filter.And(spatial_filter, orbit_filter)
            
            save_all_join = ee.Join.saveAll(matchesKey='history')
            joined_stations = save_all_join.apply(stations, processed_col, combined_filter)
            
            # 3.5 Compute final statistics per station
            def compute_stats(station):
                history = ee.List(station.get('history'))
                total_obs = history.size()
                
                # Filter records where RFI was detected
                rfi_matches = history.filter(ee.Filter.eq('has_rfi', 1))
                rfi_count = rfi_matches.size()
                freq = ee.Number(rfi_count).divide(total_obs)
                
                # Extract dates
                def get_date(item): return ee.Feature(item).get('date_str')
                date_list = rfi_matches.map(get_date)
                dates_str = date_list.join(',')
                
                coords = station.geometry().coordinates()
                
                return ee.Feature(None, {
                    'Longitude': coords.get(0),
                    'Latitude': coords.get(1),
                    'Orbit_Number': station.get('orbit_ref'),
                    'Orbit_Pass': station.get('pass_ref'),
                    'Total_Observations': total_obs,
                    'RFI_Count': rfi_count,
                    'RFI_Frequency': freq,
                    'RFI_Dates': dates_str
                })
            
            final_table = joined_stations.map(compute_stats).filter(ee.Filter.gt('Total_Observations', 0))
            
            # 3.6 Submit Export Task to Google Drive
            task_desc = f"RFI_S1A_{YEAR}_valid_count_{region_name}"
            
            task = ee.batch.Export.table.toDrive(
                collection=final_table,
                description=task_desc,
                folder=DRIVE_FOLDER,
                fileFormat='CSV',
                selectors=['Longitude', 'Latitude', 'Orbit_Number', 'Orbit_Pass', 
                           'Total_Observations', 'RFI_Count', 'RFI_Frequency', 'RFI_Dates']
            )
            
            task.start()
            print(f"  --> Task Submitted: {task_desc}")
            print(f"  --> Task ID: {task.id}")
            
        except Exception as e:
            print(f"  --> [ERROR] Failed processing region {region_name}: {e}")

    print("\n[SUCCESS] All tasks submitted!")
    print(f"Please check your Google Earth Engine Code Editor (Tasks tab) or your Google Drive folder: '{DRIVE_FOLDER}'")

if __name__ == "__main__":
    main()