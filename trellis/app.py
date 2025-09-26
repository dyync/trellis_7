import uvicorn
import redis.asyncio as redis
import time
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from datetime import datetime
import os
import logging
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch
import requests
from io import BytesIO

# Configuration
LOG_PATH = './logs'
LOGFILE_CONTAINER = f'{LOG_PATH}/logfile_container_trellis.log'
os.makedirs(os.path.dirname(LOGFILE_CONTAINER), exist_ok=True)
logging.basicConfig(filename=LOGFILE_CONTAINER, level=logging.INFO, 
                   format='[%(asctime)s - %(name)s - %(levelname)s - %(message)s]')
logging.info(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] started logging in {LOGFILE_CONTAINER}')

# Global model variables
current_processor = None
current_model = None

def load_trellis_model():
    """Load the TRELLIS model from HuggingFace"""
    try:
        global current_processor, current_model
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_trellis_model] loading TRELLIS model...')
        
        if current_model is None:
            model_name = "microsoft/TRELLIS-image-large"
            
            # Load processor and model
            current_processor = AutoImageProcessor.from_pretrained(model_name)
            current_model = AutoModelForImageClassification.from_pretrained(model_name)
            
            # Move to GPU if available
            device = "cuda" if torch.cuda.is_available() else "cpu"
            current_model = current_model.to(device)
            
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_trellis_model] [success] TRELLIS model loaded on {device}!')
            return device
    
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_trellis_model] [error] Failed to load TRELLIS model: {e}')
        raise

def classify_image(image_path_or_url, top_k=5):
    """Classify an image using the TRELLIS model"""
    try:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [classify_image] classifying image: {image_path_or_url} ...')
        
        # Load model if not loaded
        device = load_trellis_model()
        
        start_time = time.time()
        
        # Load image
        if image_path_or_url.startswith(('http://', 'https://')):
            # Download image from URL
            response = requests.get(image_path_or_url)
            image = Image.open(BytesIO(response.content))
        else:
            # Load from local path
            image = Image.open(image_path_or_url)
        
        # Preprocess image
        inputs = current_processor(images=image, return_tensors="pt").to(device)
        
        # Run inference
        with torch.no_grad():
            outputs = current_model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # Get top predictions
        top_probs, top_indices = torch.topk(probabilities, top_k)
        
        # Prepare results
        results = []
        for i, (prob, idx) in enumerate(zip(top_probs[0], top_indices[0])):
            label = current_model.config.id2label[idx.item()]
            results.append({
                "rank": i + 1,
                "label": label,
                "confidence": round(prob.item() * 100, 2)
            })
        
        processing_time = time.time() - start_time
        
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [classify_image] finished classification in {processing_time:.2f}s')
        
        return {
            "predictions": results,
            "processing_time": round(processing_time, 2),
            "device_used": device
        }
        
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [classify_image] [error]: {e}')
        return {"error": str(e)}

# Redis connection (optional)
redis_connection = None

def start_redis(req_redis_port=6379):
    try:
        r = redis.Redis(host="redis", port=req_redis_port, db=0)
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [start_redis] Redis started successfully.')
        return r
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [start_redis] Failed to start Redis: {e}')
        return None

# FastAPI app
app = FastAPI(title="TRELLIS Image Classification API")

@app.get("/")
async def root():
    return {"message": "Hello from TRELLIS image classification server!"}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        load_trellis_model()
        return {"status": "healthy", "model_loaded": True}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}

@app.post("/classify")
async def classify_image_endpoint(request: Request):
    try:
        req_data = await request.json()
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [classify] req_data > {req_data}')
        logging.info(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [classify] req_data > {req_data}')

        if req_data["method"] == "status":
            return JSONResponse({"result_status": 200, "result_data": "ok"})

        if req_data["method"] == "classify":
            image_path = req_data.get("image_path")
            top_k = req_data.get("top_k", 5)
            
            if not image_path:
                return JSONResponse({"result_status": 400, "result_data": "image_path is required"})
            
            result = classify_image(image_path, top_k)
            
            if "error" in result:
                return JSONResponse({"result_status": 500, "result_data": result["error"]})
            else:
                return JSONResponse({"result_status": 200, "result_data": result})

    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return JSONResponse({"result_status": 500, "result_data": f'{e}'})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=f'{os.getenv("TRELLIS_IP")}', port=int(os.getenv("TRELLIS_PORT")))
    

