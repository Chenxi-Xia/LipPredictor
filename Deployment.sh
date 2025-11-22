#!/bin/bash

# LIP Project Automated Deployment and Execution Script
# Project Structure:
# project/
# ├── dataset/
# │   ├── TR1000.fasta
# │   └── TE197.fasta
# ├── requirements.txt
# ├── Embedding_Generation.py
# ├── Model_Training.py
# ├── Prediction_Result_Generation.py
# ├── prot_t5_xl_uniref50/ (model directory)
# └── run_lip_pipeline.sh

set -e  # Exit immediately on error

echo "=== LIP Project Automated Deployment ==="

# Step 1: Check required files
echo "Step 1: Checking required files..."
check_files() {
    local required_files=(
        "dataset/TR1000.fasta"
        "dataset/TE197.fasta"
        "requirements.txt"
        "Embedding_Generation.py"
        "Model_Training.py"
        "Prediction_Result_Generation.py"
    )
    
    for file in "${required_files[@]}"; do
        if [ ! -f "$file" ]; then
            echo "Error: Cannot find file $file"
            exit 1
        fi
    done
    
    if [ ! -d "prot_t5_xl_uniref50" ]; then
        echo "Error: Cannot find model directory prot_t5_xl_uniref50"
        exit 1
    fi
    
    echo "✓ All required files exist"
}
check_files

# Step 2: Create Conda environment
echo "Step 2: Creating Conda environment..."
if conda env list | grep -q "LIP"; then
    echo "✓ LIP environment already exists, skipping creation"
else
    conda create --name LIP python=3.11 -y
    echo "✓ LIP environment created successfully"
fi

# Step 3: Activate environment and install dependencies
echo "Step 3: Installing dependencies..."
eval "$(conda shell.bash hook)"
conda activate LIP
pip install -r requirements.txt
echo "✓ Dependencies installed successfully"

# Step 4: Create necessary directories
echo "Step 4: Creating directory structure..."
mkdir -p embedding best_model prediction
echo "✓ Directories created successfully"

# Step 5: Generate training set embeddings
echo "Step 5: Generating training set embeddings..."
# Use temporary modification of Python file
cp Embedding_Generation.py Embedding_Generation.py.backup
sed -i "s|dataset_path = .*|dataset_path = 'dataset/TR1000.fasta'|" Embedding_Generation.py
sed -i "s|output_path = .*|output_path = 'embedding/train_embeddings.pkl'|" Embedding_Generation.py
python Embedding_Generation.py
mv Embedding_Generation.py.backup Embedding_Generation.py
echo "✓ Training set embeddings generated successfully"

# Step 6: Generate test set embeddings
echo "Step 6: Generating test set embeddings..."
# Modify file paths again
cp Embedding_Generation.py Embedding_Generation.py.backup
sed -i "s|dataset_path = .*|dataset_path = 'dataset/TE197.fasta'|" Embedding_Generation.py
sed -i "s|output_path = .*|output_path = 'embedding/test_embeddings.pkl'|" Embedding_Generation.py
python Embedding_Generation.py
mv Embedding_Generation.py.backup Embedding_Generation.py
echo "✓ Test set embeddings generated successfully"

# Step 7: Check if embedding files exist
echo "Step 7: Verifying embedding files..."
if [ ! -f "embedding/train_embeddings.pkl" ]; then
    echo "Error: Training set embedding file not found: embedding/train_embeddings.pkl"
    exit 1
fi

if [ ! -f "embedding/test_embeddings.pkl" ]; then
    echo "Error: Test set embedding file not found: embedding/test_embeddings.pkl"
    exit 1
fi
echo "✓ Embedding files verified successfully"

# Step 8: Train model
echo "Step 8: Training model..."
python Model_Training.py
echo "✓ Model training completed successfully"

# Step 9: Generate predictions
echo "Step 9: Generating predictions..."
python Prediction_Result_Generation.py
echo "✓ Predictions generated successfully"

echo ""
echo "=== All steps completed successfully! ==="
echo "Output files:"
echo "- Training embeddings: embedding/train_embeddings.pkl"
echo "- Test embeddings: embedding/test_embeddings.pkl" 
echo "- Trained model: best_model/best_model.pth"
echo "- Prediction results: prediction/test_predictions.fasta"