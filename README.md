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

Please refer to [Setup guide: researchers](https://github.gatech.edu/edx-clickstream/documentation/wiki/Setup-guide:-researchers) for instructions on getting started.

## <a id="contributing"></a> Contributing
[Back to top](#top)

Please refer to [Setup guide: researchers](https://github.gatech.edu/edx-clickstream/documentation/wiki/Setup-guide:-researchers)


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
