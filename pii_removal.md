# PII Removal

Below is a list of data types excluded from the dataset. This list will be updated manually. The source of truth is in the code for the data processing pipeline (found in another repo).

## Excluded columns  

- `username`
- `ip` 
- `referer` 

## Excluded rows

Any event types with the following prefixes: 

- `edx.course.student_notes`
- `edx.forum` 
- `openassessmentblock` 
- `ubc.peer_instruction` 
- `xblock.poll` 
- `xblock.survey` 
- `edx.certificate` 
- `edx.instructor` 
- `edx.team` 
- `edx.special_exam.proctored.allowance` 
- `edx.special_exam.practice.allowance` 
- `edx.special_exam.timed.allowance` 

## Excluded `context` member fields

These columns are nested inside the `context` column for some events, and ar excluded from the dataset:

- `ip`

## Excluded `event` member fields

These columns are nested inside the `event` column for some events, and are excluded from the dataset: 

- `allowance_key` (exam accommodation description) 
- `allowance_user_id`
- `allowance_value` 
- `answers` (includes free response text) 
- `body` (includes free response text) 
- `certificate_id` (id to user's completion certificate, can construct full URL from this) 
- `certificate_url` (completion certificate URL) 
- `corrected_text` (includes free response text)
- `enrollment_mode` (as above) 
- `generation_mode` (related to certificate events) 
- `grading_policy_hash` (SHA-1 of grading policy) 
- `launch_url` (vocareum urls) 
- `new_state` (includes free response text) 
- `notification_metadata` (contains usernames and user entered text)
- `old_state` (includes free response text) 
- `query` (includes free response text)
- `report_url` (link to instructor dashboard report download) 
- `review_video_url` (link to record of proctored exam) 
- `search_term` (includes free response text)
- `search_text` (includes free response text)
- `state` (includes free response text) 
- `submission` (includes free response text) 
- `target_username`
- `title_truncated` (includes free response text)
- `title` (includes free response text)
- `url_name`
- `username`
