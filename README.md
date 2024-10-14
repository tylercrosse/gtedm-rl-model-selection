# <a id="top"></a> EdX Clickstream Data: Guide for Researchers

## Contents

1. [Getting Started](#getting-started)

## Overview
This guide is meant to help researchers:

- get access to the Edx Clickstream dataset
- get started querying this data on their own computer
- understand the dataset's structure and uses
- understand the courses represented in the dataset

## <a id="getting-started"></a> Getting Started
[Back to top](#top)

### 1. Setting up your computer
1. Clone this repo.
1. Set up your Python environment. Using Anaconda, you can navigate to the project root and run this command: `conda env create -f environment.yml`
1. This should create a new environment named `edx-clickstream`
1. Activate the environment: `conda activate edx-clickstream`.
1. Create a `data` directory on the project root. This is where the downloaded dataset will go. Note that the size of the dataset is about **600 MB** at the time of this writing.


### 2. Gaining permission
1. If you don't have one alraedy, create a free Azure account **using your GT email address**
1. Contact a dataset administrator to request access. Include your GT email address in the request.

### 3. Downloading the data
Once you have been notified that you have been granted access to the dataset:

1. [Download the Azure Storage Explorer](https://azure.microsoft.com/en-us/products/storage/storage-explorer/#Download-4) desktop app to your computer.
1. Open Azure Storage Explorer and log in, using your Azure account for your GT email address.
1. In the left-hand Explorer pane, find the subscription (key icon) for the dataset. 
1. In the left-hand pane, expand the key icon to find the storage location of the dataset: `Storage Accounts` > `synapseedxmbdl` > `Blob Containers` > `edx`

    ![Screen shot of Azure Storage Explorer navigation](./storage_explorer_01.png)
1. You should now see the `silver` folder in the right-hand pane. Right click and download it. Save it to the `data` directory you created earlier.

### 4. Querying the data
Once you have the data, you can use the sample notebook `query_downloaded_data.ipynb` to get started querying the data.

1. Navigate to the project root and make sure that the
the `edx-clickstream` Python environment has been activated.
1. Start up Jupyter Lab: `jupyter lab`. This should open up the Jupyter environment on `localhost:8888` of your web browser.
1. In Jupyter Lab, navigate to the `query_downloaded_data` notebook and run it.
1. You should see the samples queries succeed. You can replace these queries with your own code to research the dataset.

Note that it is normal to see red output during certain operations:

- When creating the spark session, including searching for Delta jarfiles.
- During compute-intenstive jobs, Spark will divide the operation into stages and update progress
- You can also ignore the message: `ERROR NonFateSharingFuture: Failed to get result from future`
