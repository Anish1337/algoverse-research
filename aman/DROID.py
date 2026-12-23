import tensorflow_datasets as tfds     

ds = tfds.load("droid", 
    data_dir="gs://gresearch/robotics", split="train")

for episode in ds.take(5):
    for step in episode["steps"]:
        image = step["observation"]["exterior_image_1_left"]
        wrist_image = step["observation"]["wrist_image_left"]
        action = step["action"]
        instruction = step["language_instruction"]