import os

import cv2

import numpy as np



def sanitize_medical_images(base_path):

    target_size = (224, 224)

    processed_count = 0

    

    print(f"\n India-MedScan-3D: Starting Clinical Preprocessing...")

    print("-" * 45)

    

    # Define the structure to walk through

    for root, dirs, files in os.walk(base_path):

        for file in files:

            if file.lower().endswith(('.jpg', '.png', '.jpeg')):

                img_path = os.path.join(root, file)

                

                # 1. Load in Grayscale (Medical Standard)

                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                

                if img is not None:

                    # 2. Resize to 224x224 (Standard for ResNet/MedicalNet)

                    resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

                    

                    # 3. Normalization (0-255 -> 0.0-1.0)

                    # This helps the Neural Network converge much faster

                    normalized = resized.astype(np.float32) / 255.0

                    

                    # 4. Save the "Clean" version back to the same path

                    # Converting back to 0-255 for storage, but it's now perfectly sized

                    cv2.imwrite(img_path, (normalized * 255).astype(np.uint8))

                    

                    processed_count += 1

                    if processed_count % 500 == 0:

                        print(f" Processed {processed_count} images...")



    print(f"\n Success! {processed_count} images are now standardized to 224x224 Grayscale.")

    print(" Your dataset is officially 'Model-Ready' for India-MedScan-3D.")



if __name__ == "__main__":

    sanitize_medical_images(r"data\India_Rural_Medical_Imaging\Knee")