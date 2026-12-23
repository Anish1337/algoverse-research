"""Save the first 500 DROID episodes in source shard order for local TFDS use."""
import json
import struct
from pathlib import Path
from urllib.request import urlopen

from tqdm import tqdm

SOURCE = "https://storage.googleapis.com/gresearch/robotics/droid/1.0.1"
EPISODES = 100
DEST = Path(__file__).resolve().parent / "dataset" / f"droid_first_{EPISODES}"


def copy_episode(source, out):
    # A TFRecord has a length, a length checksum, the payload and its checksum.
    header = source.read(12)
    if len(header) != 12:
        raise EOFError("Incomplete DROID episode header")
    out.write(header)
    remaining = struct.unpack_from("<Q", header)[0] + 4
    while remaining:
        chunk = source.read(min(remaining, 1024 * 1024))
        if not chunk:
            raise EOFError("Incomplete DROID episode")
        out.write(chunk)
        remaining -= len(chunk)


def download():
    if DEST.exists():
        print(f"Already present at {DEST}")
        return

    # Keep completed shards between runs if the connection drops.
    folder = DEST.with_suffix(".partial")
    folder.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{SOURCE}/dataset_info.json", timeout=30) as response:
        info = json.load(response)
    with urlopen(f"{SOURCE}/features.json", timeout=30) as response:
        (folder / "features.json").write_bytes(response.read())

    train = next(split for split in info["splits"] if split["name"] == "train")
    lengths = list(map(int, train["shardLengths"]))
    if not 0 < EPISODES <= sum(lengths):
        raise ValueError(f"EPISODES must be between 1 and {sum(lengths)}")

    counts = []
    remaining = EPISODES
    for length in lengths:
        counts.append(min(length, remaining))
        remaining -= counts[-1]
        if remaining == 0:
            break

    prefix = f"{info['name']}-train.tfrecord-"
    total_bytes = 0
    with tqdm(total=EPISODES, desc="Saving episodes") as progress:
        for index, count in enumerate(counts):
            remote = f"{SOURCE}/{prefix}{index:05d}-of-{len(lengths):05d}"
            shard = folder / f"{prefix}{index:05d}-of-{len(counts):05d}"
            if shard.exists():
                progress.update(count)
            else:
                temp = shard.with_name(shard.name + ".part")
                with urlopen(remote, timeout=60) as source, temp.open("wb") as out:
                    for _ in range(count):
                        copy_episode(source, out)
                        progress.update(1)
                temp.rename(shard)
            total_bytes += shard.stat().st_size

    train.update(shardLengths=list(map(str, counts)), numBytes=str(total_bytes))
    info["splits"] = [train]
    (folder / "dataset_info.json").write_text(json.dumps(info, indent=2))
    folder.rename(DEST)
    print(f"Saved to {DEST}")


if __name__ == "__main__":
    download()
