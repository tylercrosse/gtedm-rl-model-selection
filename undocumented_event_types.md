# Undocumented event types
The dataset includes many event types which are not covered in edX’s documentation. Below is a non-exhaustive list of event types we have identified, with their included fields. 

| Event type | Included event member fields |
| ----| ---- |
| complete_video | code, currentTime, id duration|
| edx.bi.app.course.shared | type, url |
| edx.bi.app.course.unit.locked.content.clicked | screen_name (note: this means app screen name), assignment_id |
| edx.bi.app.coursedates.unsupported.component.tapped | assignment_id, block-id, link |
| edx.bi.app.value.prop.learn.more.clicked | screen_name |
| edx.bi.app.video.delete.subsection | subsection_id |
| edx.bi.app.video.delete.unit | unit_id |
| edx.bi.app.videos.download.toggle.off | course_id , total_downloadable_videos, component |
| edx.bi.app.videos.download.toggle.on | course_id, total_downloadable_videos, component |
| edx.bi.course.upgrade.sidebarupsell.clicked | courseRunKey |
| edx.bi.course.upgrade.sidebarupsell.displayed | courseRunKey |
| edx.bi.video.download.requested | module_id |
| edx.bi.video.downloaded | module_id |
| edx.bi.video.screen.fullscreen.toggled | module_id |
| edx.bi.video.speed.changed | (same as speed_change_video event type) |
| edx.bi.video.subsection.bulkdownload.requested | code, course_section, course_subsection, number_of_videos |
| edx.bi.video.transcript.language.selected | code, current_time, module_id |
| edx.cohort.user_add_requested | user_id, cohort_name, cohort_id |
| edx.completion.block_completion.changed | completion, course_id, block_id, modified, block_type, created |
| edx.course.grade.now_failed | course_id, event_transaction_type,event_transaction_id |
| edx.course.grade.now_passed | course_id, event_transaction_type,event_transaction_id |
| edx.course.home.resume_course.clicked | event_type, url |
| edx.course.tool.accessed | (no fields included) |
| edx.grades.course.grade_calculated | course_id, event_transaction_type, course_edited_timestamp, course_version, percent_grade, event_transaction_id |
| edx.grades.problem.submitted | course_id, problem_id, event_transaction_type, event_transaction_id |
| edx.grades.subsection.grade_calculated | course_id, weighted_total_possible, weighted_total_earned, first_attempted, weighted_graded_possible, event_transaction_type, course_version, weighted_total_earned, event_transaction_id, subtree_edited_timestamp, block_id, visible_blocks_hash |
| edx.lti.xblock.launch_request | lti_version, user_roles |
| edx.notifications.preferences.updated | course_id, user_course_roles, user_forum_roles, value (true or false) |
| edx.notifications.preferences.viewed | course_id, user_course_roles, user_forum_roles |
| edx.notifications.read | course_id, notification_app, user_course_roles, notification_type, user_forum_roles, first_read |
| edx.special_exam.practice.attempt.reset_practice_exam | (same event member fields as edx.special_exam.\*.attempt.created) |
| edx.special_exam.proctored.attempt.onboarding_failed | (same event member fields as edx.special_exam.\*.attempt.created) |
| edx.special_exam.proctored.attempt.onboarding_missing | (same event member fields as edx.special_exam.\*.attempt.created) |
| edx.special_exam.proctored.attempt.onboarding_pending | (same event member fields as edx.special_exam.\*.attempt.created) |
| edx.special_exam.proctored.attempt.ready_to_resume | (same event member fields as edx.special_exam.\*.attempt.created) |
| edx.special_exam.proctored.attempt.resumed | (same event member fields as edx.special_exam.\*.attempt.created) |
| edx.special_exam.proctored.attempt.second_review_required | (same event member fields as edx.special_exam.\*.attempt.created) |