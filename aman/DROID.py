import tensorflow_datasets as tfds     

path = "/run/media/aman/New Volume/Both/Project/algoverse/algoverse-research/aman/dataset/droid_first_100"
builder = tfds.builder_from_directory(path)
ds = builder.as_dataset(split="train")

for episode in ds.take(100):
    for step in episode["steps"]:
        image = step["observation"]["exterior_image_1_left"]
        wrist_image = step["observation"]["wrist_image_left"]
        action = step["action"]
        instruction = step["language_instruction"]
        
