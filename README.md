# Prosmith_and_custom_predictor
Prosmith model of Kroll et al. (2024) with a predictor for a custom model
https://doi.org/10.1371/journal.pcbi.1012100 

# step 1: the training ProSmith part
Go to Krolls GitHub https://github.com/AlexanderKroll/ProSmith 

Download the github files as a Zip and download the data file from Zenodo. 

Follow the repository setup of Kroll

# step 2: the prediction part
Download the ESP_ProSmith.zip file. ESP is the enzyme substrate predictor application that uses the trained prosmith model to make the actual predictions

The ESP_ProSmith folder can be put in the above kroll repository where you find convenient. I added it to: data/storage_prosmith_a10_500g/ProSmith/data/ESP_ProSmith

# step 3: making the environment
Via the environment and package manager Micromamba we can make the environment that contains the programming language, neural network framework and libraries.

##  Setup & Installation

This project uses [Micromamba](https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html) for fast and efficient environment management. Follow the steps below to install Micromamba and configure the project environment.

### 1. Install Micromamba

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

