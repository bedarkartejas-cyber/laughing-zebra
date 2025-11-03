import os
import numpy as np
import faiss
import cv2
from flask import Flask, request, render_template, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input
from tensorflow.keras.preprocessing import image
import time
from pathlib import Path

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'static/results'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MAX_RESULTS = 10

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global variables for model and index
model = None
index = None
embeddings = None
image_paths = None
dataset_path = "/home/codespace/.cache/kagglehub/datasets/sapnilpatel/tanishq-jewellery-dataset/versions/1"

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def initialize_model():
    """Load model and build/load FAISS index"""
    global model, index, embeddings, image_paths
    
    print("🚀 Initializing model...")
    model = EfficientNetB0(weights='imagenet', include_top=False, pooling='avg')
    
    # Try loading cached embeddings
    if os.path.exists("embeddings.npy") and os.path.exists("image_paths.npy"):
        print("📂 Loading cached embeddings...")
        embeddings = np.load("embeddings.npy")
        image_paths = np.load("image_paths.npy", allow_pickle=True)
        print(f"✅ Loaded {len(image_paths)} cached embeddings")
    else:
        print("🔍 Generating embeddings for the first time...")
        generate_embeddings()
    
    # Build FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype('float32'))
    print("✅ FAISS index built successfully!")

def generate_embeddings():
    """Generate embeddings for all images in dataset"""
    global embeddings, image_paths
    
    # Collect all image paths
    all_image_paths = []
    for root, _, files in os.walk(dataset_path):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                all_image_paths.append(os.path.join(root, f))
    
    print(f"📸 Found {len(all_image_paths)} images in dataset")
    
    embeddings_list = []
    processed_paths = []
    batch_size = 64
    
    for i in range(0, len(all_image_paths), batch_size):
        batch_paths = all_image_paths[i:i + batch_size]
        imgs = []
        valid_paths = []
        
        for path in batch_paths:
            try:
                img = image.load_img(path, target_size=(224, 224))
                img_array = image.img_to_array(img)
                imgs.append(img_array)
                valid_paths.append(path)
            except Exception as e:
                print(f"⚠️ Skipping {os.path.basename(path)}: {e}")
                continue
        
        if imgs:
            imgs = np.array(imgs, dtype='float32')
            imgs = preprocess_input(imgs)
            batch_embeds = model.predict(imgs, verbose=0)
            embeddings_list.append(batch_embeds)
            processed_paths.extend(valid_paths)
        
        if (i // batch_size) % 10 == 0:
            print(f"⏳ Processed {i}/{len(all_image_paths)} images...")
    
    embeddings = np.vstack(embeddings_list)
    image_paths = np.array(processed_paths)
    
    # Normalize for cosine similarity
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    # Cache embeddings
    np.save("embeddings.npy", embeddings)
    np.save("image_paths.npy", image_paths)
    print(f"✅ Generated and cached {len(image_paths)} embeddings")

def search_similar(image_path, k=10):
    """Search for similar images"""
    try:
        img = image.load_img(image_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        query_embedding = model.predict(img_array, verbose=0)
        query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
        
        distances, indices = index.search(query_embedding.astype('float32'), k)
        similar_paths = [image_paths[i] for i in indices[0]]
        
        return similar_paths, distances[0]
    except Exception as e:
        print(f"❌ Error searching: {e}")
        return [], []

def copy_results_to_static(results, query_filename):
    """Copy result images to static folder for web display"""
    result_urls = []
    
    # Copy query image
    query_dest = os.path.join(RESULTS_FOLDER, f"query_{query_filename}")
    if os.path.exists(os.path.join(UPLOAD_FOLDER, query_filename)):
        import shutil
        shutil.copy(os.path.join(UPLOAD_FOLDER, query_filename), query_dest)
    
    # Copy result images
    for idx, img_path in enumerate(results):
        if os.path.exists(img_path):
            ext = os.path.splitext(img_path)[1]
            result_filename = f"result_{idx}_{int(time.time())}{ext}"
            result_dest = os.path.join(RESULTS_FOLDER, result_filename)
            import shutil
            shutil.copy(img_path, result_dest)
            result_urls.append(f"/static/results/{result_filename}")
    
    return f"/static/results/query_{query_filename}", result_urls

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp = int(time.time())
        unique_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        # Search for similar images
        start_time = time.time()
        results, scores = search_similar(filepath, k=MAX_RESULTS)
        search_time = time.time() - start_time
        
        if not results:
            return jsonify({'error': 'No similar images found'}), 404
        
        # Copy images to static folder
        query_url, result_urls = copy_results_to_static(results, unique_filename)
        
        # Prepare response
        response_data = {
            'query_image': query_url,
            'search_time': round(search_time, 2),
            'results': [
                {
                    'image_url': url,
                    'similarity': round(float(score * 100), 1),
                    'score': round(float(score), 3)
                }
                for url, score in zip(result_urls, scores)
            ]
        }
        
        return jsonify(response_data)
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    print("="*60)
    print("🚀 Starting Flask Image Similarity Search Application")
    print("="*60)
    
    initialize_model()
    
    print("\n" + "="*60)
    print("✅ Server ready! Access at http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)