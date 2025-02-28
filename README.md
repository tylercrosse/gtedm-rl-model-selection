# <a id="top"></a> EdX Clickstream Data: Guide for Researchers

## Contents

1. [Getting started](#getting-started)
1. [Contributing](#contributing)
1. [About the courses](#about-the-courses)
1. [About the data](#about-the-data)
1. [Data pipeline and schema](#data-pipeline-and-schema)
1. [Undocumented event types](#undocumented-event-types)
1. [PII removal](#pii-removal)


## Overview
This guide is meant to help researchers:

- get access to the Edx Clickstream dataset
- get started querying this data on their own computer
- understand the courses represented in the dataset
- understand the dataset's structure and uses
- know how to contribute and report problems


## <a id="getting-started"></a> Getting started
[Back to top](#top)

### 1. Downloading the data
#### 1. Accessing the clicstream data
1. Clone this repo.
1. Create a `data` directory in the project root. This is where the downloaded dataset will go. Note that the size of the dataset is about **2.1 GB** at the time of this writing.
1. If you don't have one already, create a free Azure account **using your GT email address**
1. Contact a dataset administrator (Nick Lytle or Thomas Trask) to request access. Include your GT email address in the request.
1. Once you have been notified that you have been granted access to the dataset, [Download the Azure Storage Explorer](https://azure.microsoft.com/en-us/products/storage/storage-explorer/#Download-4) desktop app to your computer.
1. Open Azure Storage Explorer and log in, using your Azure account for your GT email address.
1. In the left-hand Explorer pane, find the `CoC - Production` subscription (key icon) for the dataset. 
1. In the left-hand pane, expand the key icon to find the storage location of the dataset: `Storage Accounts` > `edxclickstreamdl` > `Blob Containers` > `edx`

    ![Screen shot of Azure Storage Explorer navigation](./storage_explorer_01.png)
1. You should now see the `silver` folder in the right-hand pane. Right click and download it. (Choose `Download...` rather than `Download All...`.) Save it to the `data` directory you created earlier.

#### 2. Accessing the Course Structure data

First, reach out to the edx Research Group Administrators (Tom/Nick/Mike) to request access to the dataset (access is controlled by a different group).   
##### Connecting to the dataset
You need to be on GT's VPN to make any connection to the course structure dataset.  

- Download the GlobalProtect VPN Client from  [https://vpn.gatech.edu/global-protect/portal/portal.esp](https://vpn.gatech.edu/global-protect/portal/portal.esp)  and connect to the GT VPN ([vnp.gatech.edu](http://vnp.gatech.edu/)) using your GT username/password
##### Browsing the dataset
To browse the dataset:  
-   [Download PgAdmin](https://www.pgadmin.org/download/)  (or your preferred PostGres SQL tool)
-   Connect to the GT MOOC AWS instance:
    -   url:  [gatechmoocs.cjlu8nfb8vh0.us-east-1.rds.amazonaws.com](http://gatechmoocs.cjlu8nfb8vh0.us-east-1.rds.amazonaws.com/)
    -   username: your GT Username
    -   password: the password Stuart messaged you via Teams
##### Using with Python
To connect (and run queries) via Python:  

-   We have some very basic interface code here: [https://github.gatech.edu/edx-clickstream/edx_base_psql_client](https://github.gatech.edu/edx-clickstream/edx_base_psql_client)
-   Set up your .env file using the guide on the github repo above
-   
### 2. Setting up your environment

There are two ways to set up a local environment to analyze the dataset: **running natively** (installing dependencies directly in a Python env on your machine) or running in **a Docker container**.

#### Running in Anaconda
1. Set up your Python environment. Using Anaconda, you can navigate to the project root and run this command: `conda env create -f environment.yml`
1. This should create a new environment named `edx-research-base`
1. Activate the environment: `conda activate edx-research-base`.
1. Start up Jupyter Lab: `jupyter lab`. This should open up the Jupyter environment on `localhost:8888` of your web browser.

Note that the `environment.yml` file lists specific dependencies and builds that may not be available on your OS. If you are getting `ResolvePackageNotFound` errors, you can try building the environment from the `no-builds-environment.yml` file instead. This file does not specify exact build versions.

#### Running in Windows/VSCode
Running the project natively in Windows through VSCode requires a working Hadoop & Spark installation.  Theses 
The below instructiosn assume a base windows installation on a C:\ drive and the expectation that you'll create a local copy of hadoop within the edx_research_base project refernced as `project_base`.  .  Adjust accordingly as needed.  

##### Installing Apache Spark
1.[ Download Spark 3.5.4 from here](https://spark.apache.org/downloads.html).  Extract its content to `(project_base)/spark`

##### Installing Hadoop
1. [ Download Hadoop  3.4.0 from here.](https://hadoop.apache.org/release/3.4.0.html).  Extract its contents to `(project_base)/hadoop`
1. [ Download Hadoop WinUtils ](https://github.com/kontext-tech/winutils). Extract the contents of `hadoop-3.4.0-win10-x64/bin` to `(project_base)/hadoop/bin`, replacing files as needed
1. Copy `(project_base)/hadoop/bin/hadoop.dll' to `c:\windows\system32`
1. Set the **HADOOP_HOME** environmental variable to the full path to '(project_base/hadoop'
1. Add the full path to `(project_base)/hadoop/bin` to the **PATH** environmental variable

This is what my project_root looks like once everything is installed:


##### Installing Delta
1. Open the project in VSCode
1. Run the command `pip install delta-spark`

##### Runnign the project
You should be able to run the `query_download_table.py` file directly now, which is the consolidated code from the `query_download_table.ipynb` jupyter notebook.

#### Running in a Docker container

Another option for runinng the code is to pull the official [Delta docker image](https://github.com/delta-io/delta-docker?tab=readme-ov-file#docker-hub) and run this container on your computer.

1. [Install Docker Engine](https://docs.docker.com/engine/install/) on your computer and start the application 
2.  Download the image (this may take some time):

- `docker pull deltaio/delta-docker:latest` for standard Linux docker
- `docker pull deltaio/delta-docker:latest_arm64` for Macs with Apple Silicon (M1, M2, M3, etc.)

3. Navigate to the root of this repo. This is important so that you can map the container file system to the directories on your computer that hold the data and the notebook. For this to work, make sure you download the data to a directory called `data` in the project root.

4. Run the docker container

    #### For Mac (Intel) and Linux machines:
    ```
    docker run --name delta_quickstart --rm -it -p 8888-8889:8888-8889  -v $(pwd):/opt/spark/work-dir/edx-research-base/ deltaio/delta-docker:latest
    ```
    #### For Mac (Apple Silicon):
    ```
    docker run --name delta_quickstart --rm -it -p 8888-8889:8888-8889  -v $(pwd):/opt/spark/work-dir/edx-research-base/ deltaio/delta-docker:latest_arm64 
    ```
    #### For Windows machines:
    ```
    docker run --name delta_quickstart --rm -it -p 8888-8889:8888-8889  -v %cd%:/opt/spark/work-dir/edx-research-base/ deltaio/delta-docker:latest
    ```
    

5. Running the command starts up Jupyter Lab in the container and prints a notebook URL to the console. Copy that URL and visit it in a web browser.
6. In Jupyter lab in your browser, navigate to the `edx-research-base` directory. You should see the `data` directory and the `query_downloaded_data` sample notebook.

### 3. Querying the data
1. In Jupyter Lab, navigate to the `query_downloaded_data` notebook and run it.
1. You should see the sample queries succeed. You can replace these queries with your own code to research the dataset.

Note that it is normal to see red output during certain operations:

- When creating the spark session, including searching for Delta jarfiles.
- During compute-intenstive jobs, Spark will divide the operation into stages and update progress
- You can also ignore the message: `ERROR NonFateSharingFuture: Failed to get result from future`

## <a id="contributing"></a> Contributing
[Back to top](#top)

To make changes to the code or documentation in this repo, first ask a project administrator (Nick or Tom) to be added as a contributor to the repo with write permissions.

1. Make sure you have pulled the latest version of the `main` branch of this repo to your computer:

```
git checkout main
git pull origin main
```

2. Create a new branch based on the latest version of `main`. If there is a ticket for your change, include the ticket reference string in your branch name. Include your name or initials in the branch name and choose a descriptive name

```
# replace "EDX-01-mb-update-contributing" with your branch name
git checkout -b EDX-01-mb-update-contributing
```

3. Make your changes and commit them to the new branch. Please follow the best practice of making [atomic commits](https://www.aleksandrhovhannisyan.com/blog/atomic-git-commits/) so that each commit contains code related to only one single feature or change.

4. When you are finished with your code, go to the repository on GitHub and open a PR. Fill out the description field with a clear description of what your PR changes, why this change was needed, and how/why this change is implemented.

5. Please tag the project administrators (Tom or Nick) as reviewers.

6. When the PR has been approved, merge it into `main` and delete the branch on GitHub and on your computer.

## <a id="about-the-courses"></a> About the courses
[Back to top](#top)

### Courses offered and course ids

The dataset includes events from the CS-1301 series of courses hosted on the edX platform. CS 1301 is an Introduction to Python Programming course offered both to the public (as a MOOC) and to Georgia Tech undergrads (as an on-campus course). The university has offered several different instances of this course between 2021 and now. Each instance has its own id, which is found in the `context.course_id` field in the data.

Course_ids are structured to contain a `course code` (`CS1301`, `CS1301xI`, etc.) and a `term code` (`1T2021a`, `2T2022`, etc.). You can infer the year, term, and modality (on-campus or online).

- For **online** courses, the course code is appended with `xI`, `xII`, or `xIII`, or `xIV`. This is because the online course is divided into four subcourses on the edX platform.
- The **year** is given in the term code
- The **term** is as follows:
    - `1Txxxxa`: Spring
    - `2Txxxx`: Summer
    - `2Txxxxa`: Fall
- Online courses are open for the entire year and are not limited to a single academic term.

The table below shows the `course_id`s for 2021 and 2022. At this time the dataset includes courses offered up to June 2024.

|course id|year|term|modality|
|----|----|----|----|
|course-v1:GTx+CS1301+1T2021a|2021|Spring|on campus|
|course-v1:GTx+CS1301+2T2021|2021|Summer|on campus|
|course-v1:GTx+CS1301+2T2021a|2021|Fall|on campus|
|course-v1:GTx+CS1301+1T2022a|2022|Spring|on campus|
|course-v1:GTx+CS1301+2T2022|2022|Summer|on campus|
|course-v1:GTx+CS1301xI+1T2021|2021|n/a|online|
|course-v1:GTx+CS1301xII+1T2021|2021|n/a|online|
|course-v1:GTx+CS1301xIII+1T2021|2021|n/a|online|
|course-v1:GTx+CS1301xIV+1T2021|2021|n/a|online|
|course-v1:GTx+CS1301xI+1T2022|2022|n/a|online|
|course-v1:GTx+CS1301xII+1T2022|2022|n/a|online|
|course-v1:GTx+CS1301xIII+1T2022|2022|n/a|online|
|course-v1:GTx+CS1301xIV+1T2022|2022|n/a|online|

### Online vs on campus modalities

The course is offered both as a MOOC which is open to the public, and as an on-campus course for Georgia Tech undergrads. In both cases, students use the same content and assessments on the edX platform. On campus students may make use of additional platforms such as Canvas and Slack, but edX is still the primary way the course is delivered. Online students can take the course for free or for a fee. Paying online students are able to take the course exams and can receive a certificate. Free online students do not have access to exams or certificates.

### Exams and problem sets

The course exams are timed and (for on campus users only) proctored. Unless an accomodation has been granted, learners get only one attempt on an exam. Exams can include multiple choice questions as well as auto-graded coding exercises.

The course also contains many problem sets and coding exercises that go along with the video and text content. Because these are meant to be formative assessments (learning opportunities rather than evaluations), learners have **unlimited attempts** for these problem sets. This is good to keep in mind when desigining predictive models around performance on problem sets. You can expect that nearly all learners will eventually record a score of 100% on a problem set. However, the dataset contains the history of a learner's attempts on a given problem set, so you may want to consider metrics such as number of attempts, score on the initial attempt, and so on.

The coding assignments are autograded through a third party service, Vocareum, and unfortunately the clickstream data contains very little information on what learners do for these exercises. For example, you will not find the actual code the learner wrote or the specific tests the code passed or failed.


## <a id="about-the-data"></a> About the data
[Back to top](#top)

### Clickstream data and its uses 

This dataset consists of clickstream data for several Georgia Tech courses hosted on the EdX platform. When students or instructors interact with a course on the platform, that interaction is logged as a distinct event. Examples of events might include playing or pausing a video, attempting a problem set, navigating forward or backward, and starting or submitting an exam. The general idea is that this dataset should capture every meaningful action the user took in the course. 

This dataset best supports research into things students do, such as interaction patterns, study habits, and performance prediction. It may be possible to find metrics in the dataset that can serve as labels or prediction targets, for example scores on problem sets or course grades. 

If your research requires access to data that could include personally identifiable information (PII), you will need special permission to access the original unprocessed data. We have made every effort to exclude PII from this dataset. 

Research that is primarily about course content is not well supported by this dataset. Information about course content and structure is not easy to infer from clickstream data. For example, this dataset on its own will not support projects such as compiling course text content for use in an LLM. 

### What types of events can you find in the dataset? 

EdX’s documentation divides the event types into two main categories: Student Events and Course Team Events. [It puts the student events into categories](https://edx.readthedocs.io/projects/devdata/en/stable/internal_data_formats/tracking_logs.html#student-event-types) such as: 

- Enrollment Events 
- Navigational Events 
- Video Interaction Events 
- Problem Interaction Events 
- Timed and Proctored Exam Events 
- Bookmark Events
- Course Content Completion Events 

## <a id="data-pipeline-and-schema"></a> Data pipeline and schema 
[Back to top](#top)

### Data pipeline

The original event data is supplied by EdX in the form of line-delimited JSON log files. EdX generates one log file per day. We run a pipeline that reads these files as they arrive, cleans the data, removes personally identifiable information (PII), and adds the data to our dataset.

The dataset is stored as a single Delta Table backed by gzipped parquet files. It is intended to be read and queried using Spark. There is a sample PySpark notebook in this repo for reference.

### Data schema

Each row of this table is an **event**: a record of an action that a user took for a specific course at a specific time. The schema of an event [is documented here](https://edx.readthedocs.io/projects/devdata/en/stable/internal_data_formats/tracking_logs.html). An event has several straightforward fields and one complex field. The straightforward fields include `user_id`, `time`, `event_source` (browser or server), `context` (a dictionary of data that has common fields for all events, such as `context.course_id`), and `event_type`. There are dozens of types of events in the dataset, each with its own `event_type`. 

An event has a complex field, also called `event`. The content of the event field is different for each event type. This value will be a dictionary with one or more fields, and it can be nested several levels deep. In general you can expect that all events of the same `event_type` will have the same set of `event` member fields as documented by EdX. The overall schema for the dataset's `event` column is a superset of all of these possible member fields.

#### Handling nested fields

These member fields are represented in the dataset as nested columns. When you read the table into a Spark dataframe, you will notice that the `context` and `event` columns each have nested fields. For example, `df.select("context.course_id")` will select the values for the `course_id` field nested inside the `context` column.

The [`schema.txt` file](./schema.txt) in this repo contains the complete schema of the dataset as of the time of this writing. Notice that a column's nested fields includes every field that has ever been found nested under that column during the processing of the data. This means that for a given `event_type`, there will be many nested fields that you can try to access without getting an error, but will be `null` because the events of your given `event_type` do not use that event member field.

As an example, [the `play_video` event type](https://edx.readthedocs.io/projects/devdata/en/stable/internal_data_formats/tracking_logs.html#play-video-edx-video-played) has only 3 `event` member fields: `code`, `currentTime`, and `id`. You can expect these values to be non-null for events of type `play_video`. However, the other nested fields will be null. 

When you want to know which event member fields to expect to be non-null for a given event_type, you should refer to [the EdX documentation](https://edx.readthedocs.io/projects/devdata/en/stable/internal_data_formats/tracking_logs.html#student-event-types).

## <a id="undocumented-event-types"></a> Undocumented event types
[Back to top](#top)

The dataset includes many event types which are not covered in EdX’s documentation. For a complete list, see [undocumented_event_types.md](./undocumented_event_types.md) in this repo.


## <a id="pii-removal"></a> PII removal
[Back to top](#top)

Data has been excluded from this dataset to avoid exposing personally identifiable information (PII) about our users. For this reason, you may find that an event type you see in the edX documentation is not present in the dataset. If your research requires data which may include PII, you will have to go through a different process to get permission to access the original data before PII was removed, and you may need to do engineering work in order to unearth the data you need. 

PII was excluded using some guidelines: 

1. **Exclusion is temporary but inclusion is permanent.** Once data is included in the dataset, it enters the hands of many people. This means there is no realistic way to completely “un-include" data, so we err on the side of excluding data. 
1. **Exclude data that _could_ have PII.** Even if we do not think a column or event type currently contains PII, we want to avoid including it in case we are wrong, or in case this type of data does include PII in the future. 
1. **Exclude data that could enable academic dishonesty.** Although this is not PII, we do not want details like problem set content, answer keys, or grading policies to exist in the dataset. 

Implementing these guidelines meant generally excluding certain types of data, such as those listed below. For a complete list of all event types, columns, and member fields that have been removed, see  [the `pii_removal.md` document](./pii_removal.md) in this repo.

- **Free response text.** There is no way to guarantee that free response text entered by students is free of PII, and finding and obfuscating PII from free response text was outside the scope of the project at this early stage. Sources of free response text include: 

    - **Answers submitted by students.** Even though most answers are not free responses, free response answers are possible on the edX platform. For the sake of simplicity, all student responses are excluded, whether they are free response text or not. We have tried to do this so that other information about a student submission is still present, such as number of attempts, related problem ids, and scores. 
    - **Forum content.** Forum posts, comments, etc. have free response text. There are also notifications related to forum activity which quote free response text from posts and comments. We’ve excluded all events related to forum content. 
    - **Student notes.** Students can take notes on the edX platform. We have excluded all events related to student notes. 
    - **Search terms.** We have excluded teams related events, which include events that expose searches users have made on the platform. 
    - **Open response assessment events** 
    - **Peer instruction events** 
    - **Poll and survey events** 
    - Descriptions of **allowances (accommodations) for exams** 

- **URLs.** In cases where we can’t guarantee that the URL associated with the event is always an internal EdX course URL, or where an EdX URL itself may expose PII, we have excluded the URL. Some examples: 

    - **Referrer URLs.** The referrer URL often turned out to be a personal LinkedIn profile page, for example, which can identify a user. 
    - **Course completion certificate URLs.** These lead directly to a page that exposes the learner’s full name. 
    - **Proctored exam review URLs.** Some proctored exam events include a “review_video_url” field that is described in the docs as “URL of the proctored exam record.” We have removed this field from the event. 
    - **Instructor report download URLs.** When instructors generate a report on the dashboard, an event is logged which includes a signed URL to the report data. We have excluded all events related to instructor report generation. 
    - **Vocareum URLs.** Many courses use this third-party tool to allow learners to write code and submit it for grading. The tool is launched through an LTI integration, and we have excluded the “launch URLs” from events related to the use of these tools. 

- **Question content.** Clickstream data is not a good way to understand or reconstruct the content of the course. Even so, some event types include the HTML markup of the question that the student answered. We have kept the ids of those questions but have excluded the actual question content. 
- **Policy information.** Information related to a course’s grading policy is excluded. You can still see many events related to calculating a student’s grade, including the actual grades and scores. 
