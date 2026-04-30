# server.py
import os
import tempfile
import uuid
import zipfile

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from fastapi.responses import FileResponse

from s3_utils import download_file, list_objects
from wsi_utils import get_thumbnail, iterate_tiles
from llm_models import summarize_image_with_llm

# Try to import CNN utilities (optional)
try:
    from cnn_utils import get_cnn_engine, is_cnn_available, CNNInferenceEngine
    from pdl1_utils import get_pdl1_engine, PDL1_AVAILABLE
    CNN_ENABLED = is_cnn_available()
except ImportError:
    CNN_ENABLED = False
    PDL1_AVAILABLE = False
    print("Warning: CNN utilities not available")

# --------------------------------------------------
# Init
# --------------------------------------------------
load_dotenv()

app = FastAPI(title="WSI-MCP Server")
S3_BUCKET = os.environ.get("S3_BUCKET", "my-bucket")

# In-memory tile cache: tile_id -> file path
TILE_CACHE = {}

class InvokeRequest(BaseModel):
    params: dict = {}

TOOLS = {
    "list_s3": {"description": "List files under a prefix in S3"},
    "download_wsi": {"description": "Download WSI from S3"},
    "summarize_image": {"description": "Summarize image with LLM"},
    "get_thumbnail": {"description": "Generate thumbnail"},
    "get_tiles": {"description": "Extract tiles for CNN"},
    "cnn_segment_tissue": {"description": "Segment tissue into tumor/immune/stroma using CNN"},
    "cnn_compute_cps": {"description": "Compute CPS++ score from segmentation"},
    "cnn_predict_pdl1": {"description": "Predict PD-L1 status from H&E image"}
}

# --------------------------------------------------
# Tool listing
# --------------------------------------------------
@app.get("/tools")
def list_tools():
    return TOOLS

# --------------------------------------------------
# Tool invocation
# --------------------------------------------------
@app.post("/invoke/{tool_name}")
def invoke_tool(tool_name: str, req: InvokeRequest):
    params = req.params

    # --------------------
    # LIST S3
    # --------------------
    if tool_name == "list_s3":
        return list_objects(S3_BUCKET, params.get("prefix", ""))

    # --------------------
    # DOWNLOAD WSI
    # --------------------
    elif tool_name == "download_wsi":
        key = params["key"]
        tmp_dir = tempfile.gettempdir()
        local_path = os.path.join(tmp_dir, os.path.basename(key))
        download_file(S3_BUCKET, key, local_path)
        return {"local_path": local_path, "message": "Original image downloaded successfully"}

    # --------------------
    # THUMBNAIL
    # --------------------
    elif tool_name == "get_thumbnail":
        thumb = get_thumbnail(params["local_path"])
        f = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        thumb.save(f.name)
        return {"thumbnail_path": f.name}

    # --------------------
    # TILE EXTRACTION (FIXED)
    # --------------------
    elif tool_name == "get_tiles":
        key = params["key"]
        tile_size = params.get("tile_size", 256)
        max_tiles = params.get("max_tiles", 10)

        tmp_dir = tempfile.mkdtemp(prefix="tiles_")
        local_path = os.path.join(tmp_dir, os.path.basename(key))
        download_file(S3_BUCKET, key, local_path)

        TILE_CACHE.clear()
        tiles = []

        for tile in iterate_tiles(
            local_path,
            tile_size=tile_size,
            max_tiles=max_tiles
        ):
            tile_id = tile["tile_id"]
            tile_path = os.path.join(tmp_dir, f"tile_{tile_id}.jpg")

            # ✅ Correct: tile["image"] is PIL.Image
            tile["image"].save(tile_path)

            TILE_CACHE[tile_id] = tile_path

            tiles.append({
                "tile_id": tile_id,
                "x": tile["x"],
                "y": tile["y"],
                "level": tile["level"],
                "tile_size": tile["tile_size"]
            })

        return {
            "num_tiles": len(tiles),
            "tiles": tiles
        }

    # --------------------
    # IMAGE SUMMARY
    # --------------------
    elif tool_name == "summarize_image":
        key = params["key"]
        prompt = params.get("prompt", "Summarize this pathology image")

        tmp = tempfile.gettempdir()
        ext = os.path.splitext(key)[1] or ".jpg"
        path = os.path.join(tmp, f"img_{uuid.uuid4().hex}{ext}")
        download_file(S3_BUCKET, key, path)

        summary = summarize_image_with_llm(path, prompt)
        return {"summary": summary, "local_path": path}

    # --------------------
    # CNN TISSUE SEGMENTATION
    # --------------------
    elif tool_name == "cnn_segment_tissue":
        if not CNN_ENABLED:
            raise HTTPException(status_code=503, detail="CNN functionality not available")
        
        key = params.get("key")
        local_path = params.get("local_path")
        model_path = params.get("model_path", os.environ.get("CNN_MODEL_PATH"))
        
        if not local_path and not key:
            raise HTTPException(status_code=400, detail="Either 'key' or 'local_path' must be provided")
        
        # Download from S3 if key provided
        if key and not local_path:
            tmp = tempfile.gettempdir()
            ext = os.path.splitext(key)[1] or ".jpg"
            local_path = os.path.join(tmp, f"img_{uuid.uuid4().hex}{ext}")
            download_file(S3_BUCKET, key, local_path)
        
        if not os.path.exists(local_path):
            raise HTTPException(status_code=404, detail=f"Image not found: {local_path}")
        
        # Get or create CNN engine
        try:
            cnn_engine = get_cnn_engine(model_path, model_type='segmentation')
            if cnn_engine.model is None and model_path:
                cnn_engine.load_model(model_path, 'segmentation')
            
            # Run segmentation
            result = cnn_engine.segment_image(local_path)
            
            # Save segmentation mask
            mask_path = os.path.join(tempfile.gettempdir(), f"mask_{uuid.uuid4().hex}.png")
            cnn_engine.save_segmentation_mask(result['segmentation_map'], mask_path)
            
            return {
                "segmentation_path": mask_path,
                "statistics": result['statistics'],
                "original_shape": result['original_shape'],
                "segmentation_shape": result['segmentation_map'].shape
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"CNN segmentation failed: {str(e)}")

    # --------------------
    # CNN CPS++ SCORING
    # --------------------
    elif tool_name == "cnn_compute_cps":
        if not CNN_ENABLED:
            raise HTTPException(status_code=503, detail="CNN functionality not available")
        
        key = params.get("key")
        local_path = params.get("local_path")
        segmentation_path = params.get("segmentation_path")
        model_path = params.get("model_path", os.environ.get("CNN_MODEL_PATH"))
        
        # If segmentation_path not provided, run segmentation first
        if not segmentation_path:
            if not local_path and not key:
                raise HTTPException(status_code=400, detail="Either 'key' or 'local_path' must be provided")
            
            if key and not local_path:
                tmp = tempfile.gettempdir()
                ext = os.path.splitext(key)[1] or ".jpg"
                local_path = os.path.join(tmp, f"img_{uuid.uuid4().hex}{ext}")
                download_file(S3_BUCKET, key, local_path)
            
            # Run segmentation
            cnn_engine = get_cnn_engine(model_path, model_type='segmentation')
            if cnn_engine.model is None and model_path:
                cnn_engine.load_model(model_path, 'segmentation')
            
            seg_result = cnn_engine.segment_image(local_path)
            segmentation_map = seg_result['segmentation_map']
        else:
            # Load existing segmentation
            import cv2
            segmentation_map = cv2.imread(segmentation_path, cv2.IMREAD_GRAYSCALE)
            if segmentation_map is None:
                raise HTTPException(status_code=404, detail=f"Segmentation mask not found: {segmentation_path}")
        
        # Compute CPS++ score
        try:
            cnn_engine = get_cnn_engine(model_path, model_type='segmentation')
            cps_score = cnn_engine.compute_cps_score(segmentation_map)
            
            # Get statistics
            stats = cnn_engine._compute_compartment_statistics(segmentation_map)
            
            return {
                "cps_score": float(cps_score),
                "compartment_statistics": stats
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"CPS++ computation failed: {str(e)}")

    # --------------------
    # CNN PD-L1 PREDICTION
    # --------------------
    elif tool_name == "cnn_predict_pdl1":
        if not PDL1_AVAILABLE:
            raise HTTPException(status_code=503, detail="PD-L1 functionality not available")
        
        key = params.get("key")
        local_path = params.get("local_path")
        model_path = params.get("pdl1_model_path", os.environ.get("PDL1_MODEL_PATH"))
        
        if not local_path and not key:
            raise HTTPException(status_code=400, detail="Either 'key' or 'local_path' must be provided")
            
        if key and not local_path:
            tmp = tempfile.gettempdir()
            ext = os.path.splitext(key)[1] or ".jpg"
            local_path = os.path.join(tmp, f"img_{uuid.uuid4().hex}{ext}")
            download_file(S3_BUCKET, key, local_path)
            
        try:
            pdl1_engine = get_pdl1_engine(model_path)
            result = pdl1_engine.predict_image(local_path)
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"PD-L1 prediction failed: {str(e)}")

    # --------------------
    # UNKNOWN TOOL
    # --------------------
    raise HTTPException(status_code=404, detail="Tool not found")

# --------------------------------------------------
# TILE DELIVERY APIs
# --------------------------------------------------
@app.get("/tiles/{tile_id}")
def get_tile(tile_id: int):
    if tile_id not in TILE_CACHE:
        raise HTTPException(status_code=404)
    return FileResponse(TILE_CACHE[tile_id], media_type="image/jpeg")

@app.post("/tiles/batch")
def get_tiles_batch(tile_ids: list[int]):
    return {
        "tiles": [
            {"tile_id": tid, "url": f"http://localhost:8000/tiles/{tid}"}
            for tid in tile_ids if tid in TILE_CACHE
        ]
    }

@app.post("/tiles/batch/download")
def download_tiles_batch(tile_ids: list[int]):
    zip_path = tempfile.NamedTemporaryFile(suffix=".zip", delete=False).name
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for tid in tile_ids:
            if tid in TILE_CACHE:
                z.write(TILE_CACHE[tid], f"tile_{tid}.jpg")
    return FileResponse(zip_path, filename="tiles.zip")

# --------------------------------------------------
# ORIGINAL IMAGE DELIVERY API
# --------------------------------------------------
@app.get("/image/{key:path}")
def get_original_image(key: str):
    tmp_dir = tempfile.gettempdir()
    local_path = os.path.join(tmp_dir, os.path.basename(key))
    if not os.path.exists(local_path):
        download_file(S3_BUCKET, key, local_path)
    return FileResponse(local_path)

# --------------------------------------------------
# AUTOMATIC TRIGGER API
# --------------------------------------------------
@app.get("/trigger/process_latest")
def process_latest_s3_image():
    # 1. List objects and get the first/latest image
    try:
        objects = list_objects(S3_BUCKET, os.environ.get("S3_PREFIX", ""))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"S3 List Error: {e}")
    
    image_files = [
        f for f in objects
        if f["key"].lower().endswith((".jpg", ".jpeg", ".png", ".svs", ".tif", ".tiff"))
    ]
    
    if not image_files:
        raise HTTPException(status_code=404, detail="No images found in S3 bucket.")
        
    latest_image = image_files[0]
    key = latest_image["key"]
    
    # 2. Download original image (not in tiles)
    tmp_dir = tempfile.gettempdir()
    ext = os.path.splitext(key)[1] or ".jpg"
    local_path = os.path.join(tmp_dir, f"img_{uuid.uuid4().hex}{ext}")
    try:
        download_file(S3_BUCKET, key, local_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"S3 Download Error: {e}")
        
    results = {
        "message": "Automatic processing completed",
        "key": key,
        "local_path": local_path
    }
    
    # 3. Tissue Segmentation & CPS++ Score
    if CNN_ENABLED:
        try:
            cnn_model_path = os.environ.get("CNN_MODEL_PATH")
            cnn_engine = get_cnn_engine(cnn_model_path, model_type='segmentation')
            if cnn_engine.model is None and cnn_model_path:
                cnn_engine.load_model(cnn_model_path, 'segmentation')
                
            seg_result = cnn_engine.segment_image(local_path)
            segmentation_path = os.path.join(tmp_dir, f"mask_{uuid.uuid4().hex}.png")
            cnn_engine.save_segmentation_mask(seg_result['segmentation_map'], segmentation_path)
            
            results["tissue_segmentation"] = {
                "statistics": seg_result['statistics'],
                "segmentation_path": segmentation_path
            }
            
            cps_score = cnn_engine.compute_cps_score(seg_result['segmentation_map'])
            results["cps_score"] = float(cps_score)
        except Exception as e:
            results["tissue_segmentation_error"] = str(e)
            
    # 4. PD-L1 Prediction
    if PDL1_AVAILABLE:
        try:
            pdl1_model_path = os.environ.get("PDL1_MODEL_PATH")
            pdl1_engine = get_pdl1_engine(pdl1_model_path)
            pdl1_res = pdl1_engine.predict_image(local_path)
            results["pdl1_prediction"] = pdl1_res
        except Exception as e:
            results["pdl1_prediction_error"] = str(e)
            
    return results
