from FITSImage import FITSImage,generate_linear_representation,evaluate_linear_model,normalize_fits
from render import show_fitsimage
import os
def load_fits_images(root_dir="data"):
    fits_data = {}

    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Find all FITS files in this directory
        fits_files = [f for f in filenames if f.lower().endswith(".fit") or f.lower().endswith(".fits")]
        if not fits_files:
            continue

        # Determine subpath relative to data/
        rel_path = os.path.relpath(dirpath, root_dir)
        parts = rel_path.split(os.sep)

        # Walk dictionary structure to correct depth
        target = fits_data
        for p in parts:
            if p not in target:
                target[p] = {}
            target = target[p]

        # Load all FITS files into array
        target["images"] = []
        for file in sorted(fits_files):
            path = os.path.join(dirpath, file)
            try:
                img = FITSImage.from_file(path)
                target["images"].append(img)
            except Exception as e:
                print(f"[WARN] Failed to load {path}: {e}")

    return fits_data




A = FITSImage.from_file("Entered Coordinates_B_1x1_5.000secs_-15.02C_00021224.fit")
print(A)
# show_fitsimage(A, window="FITS Image", stretch="linear", percent=(0.5, 99.5), gamma=0.8, cmap="gray", resize_to=(625,500 ))
if __name__ == "__main__":
    all_data = load_fits_images("data")

    # Example: access the dark frames
    darks = all_data["Dark"]["images"]
    print(f"Loaded {len(darks)} dark frames")

    # Example: access flat g-band frames
    flats_g = all_data["Flat"]["g"]["images"]
    print(f"Loaded {len(flats_g)} g-band flats")

    # Example: access science images for 'g' filter
    science_g = all_data["g"]["images"]
    print(f"Loaded {len(science_g)} g-band science frames")

    
    flats_g_median_old = FITSImage.reduce(flats_g, func="median",)
    
    
    show_fitsimage(flats_g_median_old, window="flats_g no darkness comp",wait=False,)
    darks, biases = generate_linear_representation(darks, header_key="EXPTIME")
    print("generated darks,biases")

    median_g = FITSImage.reduce(science_g, func="median")
    exp_len = median_g.header["EXPTIME"]

    show_fitsimage(median_g, window="median G",wait=False,)
    virtual_master_dark = evaluate_linear_model(darks,biases,exp_len)
    
    
    
    flats_adjusted = []
    for flat in flats_g:
        dark_fixed_flat = (flat-virtual_master_dark)
        
        flats_adjusted.append(dark_fixed_flat/dark_fixed_flat.average())
   

    flats_g_median = FITSImage.reduce(flats_adjusted, func="median",)
    
    flats_g_median_normalized = flats_g_median.normalized()
    # flats_g_median_normalized_biase_fixed = (flats_g_median-virtual_master_dark).normalized()
    
    
    
    test_flat_result = flats_g_median/flats_g_median_normalized
    print(test_flat_result)
    
    # show_fitsimage(test_flat_result, window="test_flat_result",wait=False)
    print("generated flats and science")
    show_fitsimage(flats_g_median_normalized, window="flats_g",wait=False,)
    print("interpolated darks")
    final = (median_g-virtual_master_dark)/flats_g_median_normalized
    # final_flat_fix = (median_g-virtual_master_dark)/flats_g_median_normalized_biase_fixed
    print("final image produce")
    print(final)
    # show_fitsimage(final_flat_fix-final, window="flat fix final",wait=False,)

    show_fitsimage(final, window="Predicted Image")


