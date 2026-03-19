import numpy as np
import pickle
from ultralytics import YOLO
import os

# Load the YOLO model (adjust the model path if needed)
model = YOLO("/media/vipuser/2b59b97e-998d-476a-ab36-59111a936872/rsar/rsar/SAR_OBB_Project/7_2_split/runs/obb/sar_20251103_20572/weights/epoch50.pt")  # Load an official YOLOv8 model

# Predict on a directory containing images (adjust the image directory path)
image_dir = r"/media/vipuser/2b59b97e-998d-476a-ab36-59111a936872/rsar/rsar/test_b/test_B_images/images"
results = model(image_dir, save=True, device='0', batch=8, workers=0,  imgsz=640, save_txt=True, save_conf=True)  # Perform inference on all images in the directory

# Prepare a list to store the result data
result_data = []

# Process each result
for result in results:
    image_name = result.path.split(os.sep)[-1]  # Extract the image name from the path
    # Extract the detection data
    poly = result.obb.xyxyxyxy  # Get polygon coordinates (4 points)
    scores = result.obb.conf  # Confidence scores
    labels = [result.names[cls.item()] for cls in result.obb.cls.int()]  # Class names

    # Ensure the poly tensor is moved to the CPU and then convert to numpy
    poly = poly.cpu().numpy()

    # Prepare a list for the polygons for this image
    poly_list = []

    # For each detected object, flatten and round the coordinates to 14 significant digits
    for p in poly:
        poly_flat = p.flatten()  # Flatten to 1D array of 8 coordinates
        poly_rounded = np.array([float(f"{x:.14f}") for x in poly_flat])  # Round to 14 significant digits
        poly_list.append(poly_rounded)  # Add the rounded polygon

    # Round scores to 18 significant digits
    scores_rounded = [round(score.item(), 18) for score in scores]

    # Store the result as a dictionary
    result_data.append({
        'image': image_name,
        'ploy': np.array(poly_list),  # Store the list of rounded polygons (2D array)
        'scores': scores_rounded,  # Rounded scores
        'labels': labels
    })

# Save the results to a pickle file
with open('rsar_results_50.pkl', 'wb') as f:
    pickle.dump(result_data, f)

print("Inference results saved to rsar_results.pkl with the specified precision.")
