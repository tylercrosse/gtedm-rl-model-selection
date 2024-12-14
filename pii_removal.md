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

- `answers` (includes free response text) 
- `state` (includes free response text) 
- `new_state` (includes free response text) 
- `old_state` (includes free response text) 
- `submission` (includes free response text) 
- `review_video_url` (link to record of proctored exam) 
- `report_url` (link to instructor dashboard report download) 
- `certificate_id` (id to user's completion certificate, can construct full URL from this) 
- `certificate_url` (completion certificate URL) 
- `generation_mode` (related to certificate events) 
- `enrollment_mode` (as above) 
- `allowance_value` (exam accommodation description) 
- `allowance_user_id`
- `allowance_key` 
- `search_text` 
- `grading_policy_hash` (SHA-1 of grading policy) 
- `launch_url` (vocareum urls) 
- `notification_metadata` (contains usernames and user entered text)
- `body`
- `corrected_text`
- `query`
- `search_term`
- `target_username`
- `title`
- `title_truncated`
- `url_name`
- `username`