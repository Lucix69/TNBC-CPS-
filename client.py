# client.py
import requests
import json
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

SERVER = "http://127.0.0.1:8000"
S3_PREFIX = os.environ.get("S3_PREFIX", "slides/")

def list_tools():
    print("\n=== AVAILABLE TOOLS ===")
    r = requests.get(f"{SERVER}/tools")
    print(json.dumps(r.json(), indent=2))


def invoke(tool, params):
    print(f"\n=== INVOKING TOOL: {tool} ===")
    r = requests.post(f"{SERVER}/invoke/{tool}", json={"params": params})
    if r.status_code != 200:
        print(f"ERROR: Server returned {r.status_code}")
        try:
            error_detail = r.json()
            print(f"Error details: {json.dumps(error_detail, indent=2)}")
        except:
            print(f"Error response: {r.text}")
        r.raise_for_status()
    print(json.dumps(r.json(), indent=2))
    return r.json()

# ------------------------------------------
# Your WSI processing workflow
# ------------------------------------------
def wait_for_server(max_retries=10, delay=1):
    """Wait for server to be ready"""
    import time
    for i in range(max_retries):
        try:
            r = requests.get(f"{SERVER}/tools", timeout=2)
            if r.status_code == 200:
                print("Server is ready!")
                return True
        except Exception as e:
            print(f"Connection failed: {e}")
            pass
        print(f"Waiting for server... ({i+1}/{max_retries})")
        time.sleep(delay)
    return False

def main():
    print("Connecting to server...")
    if not wait_for_server():
        print("ERROR: Could not connect to server. Make sure it's running on port 8000.")
        return
    
    list_tools()

     # Step 1: list S3
    files = invoke("list_s3", {"prefix": S3_PREFIX})

    # Filter only image files
    image_files = [
        f for f in files
        if f["key"].lower().endswith(
            (".jpg", ".jpeg", ".png", ".svs", ".tif", ".tiff")
        )
    ]

    if not image_files:
        print("No image files found under prefix:", S3_PREFIX)
        return   # ✅ VALID because it is inside main()

    # Loop over all images
    for file_info in image_files:
        key = file_info["key"]
        print("\nProcessing image:", key)

        print("\nDownloading original image from server...")
        r_img = requests.get(f"{SERVER}/image/{key}", stream=True)
        if r_img.status_code == 200:
            local_filename = os.path.basename(key)
            with open(local_filename, 'wb') as f:
                for chunk in r_img.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"Original image downloaded locally to: {os.path.abspath(local_filename)}")
        else:
            print(f"Failed to download original image: {r_img.status_code}")

        result = invoke(
            "summarize_image",
            {
                "key": key,
                "prompt": "Summarize this pathology image briefly."
            }
        )

        print("\n=== FINAL SUMMARY ===")
        print(result["summary"])
        
        # Try CNN segmentation if available
        try:
            print("\n=== CNN TISSUE SEGMENTATION ===")
            cnn_model_path = os.environ.get("CNN_MODEL_PATH")
            if cnn_model_path:
                seg_result = invoke(
                    "cnn_segment_tissue",
                    {
                        "key": key,
                        "model_path": cnn_model_path
                    }
                )
                print(f"Segmentation saved to: {seg_result.get('segmentation_path', 'N/A')}")
                print(f"Tissue statistics:")
                for tissue_type, stats in seg_result.get('statistics', {}).items():
                    print(f"  {tissue_type}: {stats.get('percentage', 0):.2f}%")
                
                # Compute CPS++ score
                print("\n=== CPS++ SCORING ===")
                cps_result = invoke(
                    "cnn_compute_cps",
                    {
                        "key": key,
                        "segmentation_path": seg_result.get('segmentation_path'),
                        "model_path": cnn_model_path
                    }
                )
                print(f"CPS++ Score: {cps_result.get('cps_score', 0):.2f}")
            else:
                print("CNN_MODEL_PATH not set. Skipping CNN analysis.")
                
            # Try PD-L1 prediction if available
            pdl1_model_path = os.environ.get("PDL1_MODEL_PATH")
            if pdl1_model_path:
                print("\n=== PD-L1 PREDICTION ===")
                pdl1_result = invoke(
                    "cnn_predict_pdl1",
                    {
                        "key": key,
                        "pdl1_model_path": pdl1_model_path
                    }
                )
                print(f"PD-L1 Prediction: {pdl1_result.get('prediction', 'Unknown')} (Score: {pdl1_result.get('pdl1_score', 0):.4f})")
            else:
                print("PDL1_MODEL_PATH not set. Skipping PD-L1 prediction.")
                
        except Exception as e:
            print(f"CNN analysis skipped: {e}")

if __name__ == "__main__":
    main()
