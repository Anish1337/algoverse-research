"""Run python replay_droid.py 1 to open a self-contained episode replay."""
import argparse
import base64
import json
import struct
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "droid_first_100"


def read_episode(number):
    # Skip preceding TFRecords without decoding their images into memory.
    import tensorflow as tf

    for shard in sorted(DATA.glob("*-train.tfrecord-*")):
        with shard.open("rb") as stream:
            while header := stream.read(12):
                size = struct.unpack_from("<Q", header)[0]
                if number == 1:
                    return tf.train.Example.FromString(stream.read(size)).features.feature
                stream.seek(size + 4, 1)
                number -= 1
    raise ValueError("Episode missing from the local shards")


def export(number):
    features = read_episode(number)
    cameras = ["exterior_image_1_left", "exterior_image_2_left", "wrist_image_left"]
    obs = "steps/observation/"
    frames = [[base64.b64encode(jpg).decode("ascii")
               for jpg in features[obs + camera].bytes_list.value] for camera in cameras]
    n = len(frames[0])
    data = dict(number=number, frames=frames,
                task=features["steps/language_instruction"].bytes_list.value[0].decode(),
                command=list(features["steps/action"].float_list.value),
                pose=list(features[obs + "cartesian_position"].float_list.value),
                grip=list(features[obs + "gripper_position"].float_list.value))
    if not n or any(len(cam) != n for cam in frames) or (
        len(data["command"]), len(data["pose"]), len(data["grip"])
    ) != (7*n, 6*n, n):
        raise ValueError("Camera and robot data are out of sync")
    template = (ROOT / "replay_template.html").read_text()
    output = DATA.parent / f"episode_{number:03d}.html"
    output.write_text(template.replace("__DATA__", json.dumps(data).replace("<", r"\u003c")))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", nargs="?", type=int, default=1)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    info = json.loads((DATA / "dataset_info.json").read_text())
    count = sum(map(int, info["splits"][0]["shardLengths"]))
    if not 1 <= args.episode <= count:
        parser.error(f"Choose an episode from 1 to {count}")
    output = export(args.episode)
    print(output)
    if not args.no_open:
        webbrowser.open(output.as_uri())
