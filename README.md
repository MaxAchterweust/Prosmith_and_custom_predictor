# Prosmith_and_custom_predictor
Prosmith model of Kroll et al. (2024) with a predictor for a custom model
https://doi.org/10.1371/journal.pcbi.1012100 

# step 1: the training ProSmith part
Go to Krolls GitHub https://github.com/AlexanderKroll/ProSmith 

Download the github files as a Zip and download the data file from Zenodo. 

Follow the repository setup of Kroll

# step 2: the prediction part
Download the ESP_ProSmith.zip file from this link: [https://filesender.surf.nl/?s=download&token=1657ccb9-72fd-424a-97d2-37ceff8b9b58](https://filesender.surf.nl/?s=download&token=12809a48-57f7-41e6-a738-b27010e07e97) (only available till 29 may 2026). ESP is the enzyme substrate predictor application that uses the trained prosmith model to make the actual predictions

The ESP_ProSmith folder can be put in the above kroll repository where you find convenient. I added it to: data/storage_prosmith_a10_500g/ProSmith/data/ESP_ProSmith

# step 3: making the environment
Via the environment and package manager Micromamba we can make the environment that contains the programming language, neural network framework and libraries.

This project uses [Micromamba](https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html) for fast and efficient environment management. Follow the steps below to install Micromamba and configure the project environment.

### 3.1. Install Micromamba

First, download the Micromamba executable for Linux (64-bit) and make it executable:

```bash
# Download the executable
wget [https://github.com/mamba-org/micromamba-releases/releases/download/2.1.0-0/micromamba-linux-64](https://github.com/mamba-org/micromamba-releases/releases/download/2.1.0-0/micromamba-linux-64)

# Make it executable
chmod +x micromamba-linux-64

```


Next, move the executable to your user binary directory and add it to your system's PATH.

Run the commands step-by-step:

```Bash

mkdir -p ~/bin
mv micromamba-linux-64 ~/bin/micromamba
echo 'export PATH="$HOME/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

Note: Alternatively, you can run this as a single one-liner:
```bash
    mkdir -p ~/bin && mv micromamba-linux-64 ~/bin/micromamba && echo 'export PATH="$HOME/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc
```

Verify that the installation was successful:
```Bash

micromamba --version
```
### 3.2. build the environment

Once Micromamba is installed, you can create the project environment using the provided YAML file.

```Bash

# Create the environment
micromamba env create -f environment.yml

# Initialize the shell hook (for bash)
eval "$(micromamba shell hook --shell bash)"

# Activate the environment
micromamba activate prosmith
```
### 3.3. install the required dependencies

With the prosmith environment activated, install the remaining Python requirements and specific mathematical libraries:
```Bash

# Install Python dependencies via pip
pip install -r requirements.txt

# Install the specific MKL version via conda-forge
micromamba install "mkl=2024.0" -c conda-forge
```

Configue CUDA to enable using the GPU
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```


# Step 4: training a new model or using an existing trained model to make predictions? Decision!
Decide what you want to do: 

retrain prosmith with a new dataset? Go to step 5.

Use an earlier trained model to do predictions? Go to step x.

# Step 5: Preprocessing a .csv file to use as input data for training a prosmith model
These steps are copied from Krolls github prosmith page, heading: "How to train and evaluate a model"

## 5.1 Preprocessing the .csv files to calculate input representations for proteins and small molecules

```bash
python code/preprocessing/preprocessing.py \
  --train_val_path data/training_data/ESP/train_val \
  --outpath data/training_data/ESP/embeddings \
  --smiles_emb_no 2000 \
  --prot_emb_no 2000
```
Krolls info: "-"train_val_path": specifies, where all training and validation files are stored (with all protein sequences and SMILES strings) -"outpath": specifies, where the calculated ESM-1b and ChemBERTa2 embeddings will be stored -"smiles_emb_no" & "prot_emb_no": specify how many ESM-1b and ChemBERTa2 embeddings are stored in 1 file. 2000 for each variable worked well on a PC with 16GB RAM. Increased numbers might lead to better performance during model training."

Note that train_val is a folder with training, testing and validation csv files. It is advised to only edit the training CSV to for example add extra training info.

## 5.2 Training the ProSmith Transformer Network:
Kroll: "To train the ProSmith Transformer Network (code is an example to train for the ESP task)"
```bash
python code/training/training.py \
    --train_dir data/training_data/ESP/train_val/ESP_train_df.csv \
    --val_dir data/training_data/ESP/train_val/ESP_train_df.csv \
    --save_model_path data/training_data/ESP/saved_model \
    --embed_path data/training_data/ESP/embeddings \
    --pretrained_model data/training_data/BindingDB/saved_model/pretraining_IC50_6gpus_bs144_1.5e-05_layers6.txt.pkl \
    --learning_rate 1e-5 \
    --num_hidden_layers 6 \
    --batch_size 24 \
    --binary_task True \
    --log_name ESP \
    --num_train_epochs 100
```
Note: the training.py file might need to be edited because of two errors, regarding state_dict and os.path.exists... block. Another training.py file is added to this github. 

## 5.3 Gradient boosting
In the training_GB.py file, make an adjustment
Gpu = 0 has to be: gpu=device.index (line 142)

```bash
python code/training/training_GB.py --train_dir \
data/training_data/ESP/train_val/ESP_train_df.csv \
    --val_dir data/training_data/ESP/train_val/ESP_val_df.csv \
    --test_dir data/training_data/ESP/train_val/ESP_test_df.csv \
    --pretrained_model data/training_data/ESP/saved_model/ESP_2gpus_bs48_1e-05_layers6.txt.pkl \
    --embed_path data/training_data/ESP/embeddings \
    --save_pred_path data/training_data/ESP/saved_predictions \
    --num_hidden_layers 6 --num_iter 500 --log_name ESP --binary_task True
```

## 5.4 mapping

```bash
import numpy as np
import pandas as pd
from os.path import join
#loading predictions and test set:
y_pred = np.load(join(data/training_data/ESP/saved_predictions/y_test_pred.npy))
y_pred_ind = np.load(join(data/training_data/ESP/saved_predictions/test_indices.npy))
test_df = pd.read_csv(data/training_data/ESP/train_val/ESP_test_df.csv))
#Mapping predictions to test set:
test_df["y_pred"] = np.nan
for k, ind in enumerate(y_pred_ind):
    test_df["y_pred"][ind] = y_pred[k]
```

## 5.5 interpreting the data
Via excel an image was made. See excel file. 

# step 6: prediction with the kroll model or a custom model
Using the zip file downloaded in step 2, a folder "ESP_ProSmith" filled with files can be extracted. In this folder, two .ipynb files (jupyter notebook files) can be found, that use .py files in the code folder. When the custom .ipynb is used, the custom predict and inference python files are used, which load a different training file. Unfortunately, the gradient boosting python file in step 5.3 does not yet result in a saved GB model file: only the output is saved. Can we adapt the gradient boosting model so that a saved model will be obtained that we can feed to the .ipynb file (tutorial for prediction). 

### 6.1. Install Micromamba (if you havent already)

First, download the Micromamba executable for Linux (64-bit) and make it executable:

```bash
# Download the executable
wget [https://github.com/mamba-org/micromamba-releases/releases/download/2.1.0-0/micromamba-linux-64](https://github.com/mamba-org/micromamba-releases/releases/download/2.1.0-0/micromamba-linux-64)

# Make it executable
chmod +x micromamba-linux-64
```

Next, move the executable to your user binary directory and add it to your system's PATH:
```Bash

# Set up the binary directory and update .bashrc
mkdir -p ~/bin
mv micromamba-linux-64 ~/bin/micromamba
echo 'export PATH="$HOME/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

    Tip: You can also run the above steps as a one-liner:
    ```bash
    mkdir -p ~/bin && mv micromamba-linux-64 ~/bin/micromamba && echo 'export PATH="$HOME/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc
    ```

To verify the installation, run:
```Bash

micromamba --version
```

### 6.2. Create and Configure the ESP Environment

Create the environment from the provided YAML file and initialize your shell:

```Bash

# Create the environment
micromamba env create -f environment.yml

# Initialize the shell hook and activate
eval "$(micromamba shell hook --shell bash)"
micromamba activate esp_prosmith
```

### 6.3. Install Dependencies and Jupyter Kernel

Once the environment is active, install the Python requirements and register the environment as a Jupyter kernel:
```Bash

# Install Python dependencies
pip install -r requirements.txt

# Install specific MKL version and ipykernel
micromamba install "mkl=2024.0" -c conda-forge
micromamba install ipykernel

# Register the environment as a Jupyter kernel
python -m ipykernel install --user --name esp_prosmith --display-name "Python (esp_prosmith)"
```

### 6.4 Select it in your jupyter notebook file
In JupyterLab:
	• Open your notebook
	• Top-right → Kernel
	• Select Python (esp_prosmith)
    
Your notebook now runs inside the micromamba environment

