import os

# Define the path to your knee data
base_path = r"data\India_Rural_Medical_Imaging\Knee"
folders = ['train', 'val', 'test']

print("\n India-MedScan-3D: Dataset Summary")
print("-" * 35)

if not os.path.exists(base_path):
    print(f" Error: Path not found: {base_path}")
else:
    for folder in folders:
        folder_path = os.path.join(base_path, folder)
        if os.path.exists(folder_path):
            print(f"\n Sector: {folder.upper()}")
            # Get only folders (0, 1, 2, 3, 4)
            try:
                subdirs = [d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))]
                for grade in sorted(subdirs):
                    grade_path = os.path.join(folder_path, grade)
                    count = len(os.listdir(grade_path))
                    print(f"   KL Grade {grade}: {count} images")
            except Exception as e:
                print(f" Could not read folder: {e}")

print("\n Exploration complete. Ready for preprocessing.")