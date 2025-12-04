#%%
import random
import os
from google.cloud import storage

BUCKET_NAME = "shorts-hdr-dataset"  # or whatever the real bucket name is
PREFIX = "videos/sdr/"              # path inside the bucket
LOCAL_DIR = "./downloaded_videos"

os.makedirs(LOCAL_DIR, exist_ok=True)

client = storage.Client()
bucket = client.get_bucket(BUCKET_NAME)

# list all blobs under the prefix
blobs = list(bucket.list_blobs(prefix=PREFIX))

# choose 100 at random (or fewer if there are <100 videos)
selected = random.sample(blobs, min(100, len(blobs)))

for blob in selected:
    # derive local filename — here: folder structure stripped
    local_path = os.path.join(LOCAL_DIR, os.path.basename(blob.name))
    blob.download_to_filename(local_path)
    print("Downloaded", blob.name, "to", local_path)
