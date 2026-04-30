import time
import os
import requests
from dotenv import load_dotenv
from s3_utils import list_objects

# Load environment variables
load_dotenv()

SERVER = "http://localhost:8000"
S3_BUCKET = os.environ.get("S3_BUCKET")
S3_PREFIX = os.environ.get("S3_PREFIX", "")

def process_image(key):
    print(f"\n[+] New image detected: {key}")
    print("Triggering processing...")
    
    try:
        # Instead of manual steps, we can just call the server's existing tools
        # Or we can just call our own trigger but pass the specific key.
        # Let's use the invoke endpoints!
        
        print("  1. Segmentation & CPS++...")
        seg_res = requests.post(f"{SERVER}/invoke/cnn_compute_cps", json={"params": {"key": key}}).json()
        if "cps_score" in seg_res:
            print(f"     -> CPS++ Score: {seg_res['cps_score']:.2f}")
        else:
            print(f"     -> Error: {seg_res}")
            
        print("  2. PD-L1 Prediction...")
        pdl1_res = requests.post(f"{SERVER}/invoke/cnn_predict_pdl1", json={"params": {"key": key}}).json()
        if "prediction" in pdl1_res:
            print(f"     -> PD-L1: {pdl1_res['prediction']} (Score: {pdl1_res['pdl1_score']:.4f})")
        else:
            print(f"     -> Error: {pdl1_res}")
            
        print("[✓] Finished processing:", key)
    except Exception as e:
        print(f"[!] Error processing {key}: {e}")

def watch_bucket(interval=10):
    print(f"Starting automatic S3 watcher on bucket: '{S3_BUCKET}'")
    print(f"Checking every {interval} seconds...\n")
    
    # Keep track of what we've already processed
    processed_keys = set()
    
    # Optional: If you want it to process ALL EXISTING images on startup, comment out this initial population:
    try:
        print("Fetching initial list of images to ignore already existing ones...")
        initial_objects = list_objects(S3_BUCKET, S3_PREFIX)
        for obj in initial_objects:
            if obj["key"].lower().endswith((".jpg", ".jpeg", ".png", ".svs", ".tif", ".tiff")):
                processed_keys.add(obj["key"])
        print(f"Found {len(processed_keys)} existing images. Waiting for NEW uploads...")
    except Exception as e:
        print(f"Could not fetch initial objects: {e}")
        return

    while True:
        try:
            current_objects = list_objects(S3_BUCKET, S3_PREFIX)
            for obj in current_objects:
                key = obj["key"]
                
                # Check if it's a valid image type and we haven't processed it yet
                if key.lower().endswith((".jpg", ".jpeg", ".png", ".svs", ".tif", ".tiff")):
                    if key not in processed_keys:
                        # New file found!
                        process_image(key)
                        processed_keys.add(key)
                        
        except Exception as e:
            print(f"[!] Error checking S3: {e}")
            
        # Wait before checking again
        time.sleep(interval)

if __name__ == "__main__":
    # Wait for the server to be up before starting the watcher loop
    print("Connecting to backend server...")
    while True:
        try:
            if requests.get(f"{SERVER}/tools").status_code == 200:
                break
        except:
            pass
        time.sleep(1)
        
    watch_bucket(interval=10)
